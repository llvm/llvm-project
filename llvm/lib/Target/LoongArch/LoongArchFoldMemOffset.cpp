//===- LoongArchFoldMemOffset.cpp - Fold ADDI.[WD] into memory offsets ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// Look for ADDI.W on LA32 and ADDI.D on LA64 that can be removed by folding
/// their immediate into later load/store offsets. There may be other
/// arithmetic instructions between the ADDI.[WD] and load/store that we need
/// to reassociate through. If the final result of the arithmetic is only used
/// by load/store addresses, we can fold the offset into the all the
/// load/store as long as it doesn't create an offset that is too large.
///
//===----------------------------------------------------------------------===//

#include "LoongArch.h"
#include "LoongArchSubtarget.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/Support/MathExtras.h"
#include <cassert>
#include <optional>
#include <queue>

using namespace llvm;

#define DEBUG_TYPE "loongarch-fold-mem-offset"
#define LOONGARCH_FOLD_MEM_OFFSET_NAME "LoongArch Fold Memory Offset Pass"

namespace {

class LoongArchFoldMemOffsetImpl {
public:
  explicit LoongArchFoldMemOffsetImpl(MachineFunction &MF);
  bool run();

private:
  MachineFunction &MF;
  bool IsLA64;
  bool Has32S;

  bool foldOffset(Register OrigReg, int64_t InitOffset,
                  const MachineRegisterInfo &MRI,
                  DenseMap<MachineInstr *, int64_t> &FoldableInstrs,
                  SmallVectorImpl<Register> &MovedRegs);
};

class LoongArchFoldMemOffsetLegacy : public MachineFunctionPass {
public:
  static char ID;

  LoongArchFoldMemOffsetLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    AU.addPreserved<MachineRegisterClassInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setIsSSA();
  }

  StringRef getPassName() const override {
    return LOONGARCH_FOLD_MEM_OFFSET_NAME;
  }
};

// Wrapper class around a std::optional to allow accumulation.
class FoldableOffset {
  std::optional<int64_t> Offset;

public:
  bool hasValue() const { return Offset.has_value(); }
  int64_t getValue() const { return *Offset; }

  FoldableOffset &operator=(int64_t RHS) {
    Offset = RHS;
    return *this;
  }

  FoldableOffset &operator+=(int64_t RHS) {
    if (!Offset)
      Offset = 0;
    Offset = static_cast<uint64_t>(*Offset) + static_cast<uint64_t>(RHS);
    return *this;
  }

  int64_t operator*() { return *Offset; }
};

} // end anonymous namespace

char LoongArchFoldMemOffsetLegacy::ID = 0;
INITIALIZE_PASS(LoongArchFoldMemOffsetLegacy, DEBUG_TYPE,
                LOONGARCH_FOLD_MEM_OFFSET_NAME, false, false)

FunctionPass *llvm::createLoongArchFoldMemOffsetLegacyPass() {
  return new LoongArchFoldMemOffsetLegacy();
}

bool LoongArchFoldMemOffsetImpl::foldOffset(
    Register OrigReg, int64_t InitialOffset, const MachineRegisterInfo &MRI,
    DenseMap<MachineInstr *, int64_t> &FoldableInstrs,
    SmallVectorImpl<Register> &MovedRegs) {
  // Only care about word-sized operations corresponding to each subtarget.
  const unsigned LegalAddOpc = IsLA64 ? LoongArch::ADD_D : LoongArch::ADD_W;
  const unsigned LegalAddiOpc = IsLA64 ? LoongArch::ADDI_D : LoongArch::ADDI_W;
  const unsigned LegalSlliOpc = IsLA64 ? LoongArch::SLLI_D : LoongArch::SLLI_W;
  // Some instructions may not be present. How irregular!
  const std::optional<unsigned> LegalAlslOpc =
      IsLA64 ? std::make_optional(LoongArch::ALSL_D)
             : (Has32S ? std::make_optional(LoongArch::ALSL_W) : std::nullopt);

  // Map to hold how much the offset contributes to the value of this register.
  DenseMap<Register, int64_t> RegToOffsetMap;

  // Insert root offset into the map.
  RegToOffsetMap[OrigReg] = InitialOffset;

  std::queue<Register> Worklist;
  Worklist.emplace(OrigReg);

  while (!Worklist.empty()) {
    Register Reg = Worklist.front();
    Worklist.pop();

    if (!Reg.isVirtual())
      return false;

    for (auto &User : MRI.use_nodbg_instructions(Reg)) {
      FoldableOffset Offset;

      const unsigned Opcode = User.getOpcode();
      switch (Opcode) {
      default:
        return false;
      case LoongArch::ADD_W:
      case LoongArch::ADD_D:
        if (Opcode != LegalAddOpc)
          return false;
        if (auto I = RegToOffsetMap.find(User.getOperand(1).getReg());
            I != RegToOffsetMap.end())
          Offset = I->second;
        if (auto I = RegToOffsetMap.find(User.getOperand(2).getReg());
            I != RegToOffsetMap.end())
          Offset += I->second;
        break;
      case LoongArch::ADDI_W:
      case LoongArch::ADDI_D:
        if (Opcode != LegalAddiOpc)
          return false;
        if (auto I = RegToOffsetMap.find(User.getOperand(1).getReg());
            I != RegToOffsetMap.end())
          Offset = I->second;
        break;
      case LoongArch::SLLI_W:
      case LoongArch::SLLI_D:
        if (Opcode != LegalSlliOpc)
          return false;
        if (auto I = RegToOffsetMap.find(User.getOperand(1).getReg());
            I != RegToOffsetMap.end())
          Offset = static_cast<uint64_t>(I->second)
                   << User.getOperand(2).getImm();
        break;
      case LoongArch::ALSL_W:
      case LoongArch::ALSL_D:
        if (!LegalAlslOpc || Opcode != LegalAlslOpc)
          return false;
        if (auto I = RegToOffsetMap.find(User.getOperand(1).getReg());
            I != RegToOffsetMap.end())
          Offset = static_cast<uint64_t>(I->second)
                   << User.getOperand(3).getImm();
        if (auto I = RegToOffsetMap.find(User.getOperand(2).getReg());
            I != RegToOffsetMap.end())
          Offset += I->second;
        break;
      case LoongArch::LD_B:
      case LoongArch::LD_BU:
      case LoongArch::LD_H:
      case LoongArch::LD_HU:
      case LoongArch::LD_W:
      case LoongArch::LD_WU:
      case LoongArch::LD_D:
      case LoongArch::ST_B:
      case LoongArch::ST_H:
      case LoongArch::ST_W:
      case LoongArch::ST_D:
      case LoongArch::FLD_S:
      case LoongArch::FLD_D:
      case LoongArch::FST_S:
      case LoongArch::FST_D:
      case LoongArch::VLD:
      case LoongArch::VST:
      case LoongArch::XVLD:
      case LoongArch::XVST: {
        // Can't fold into store value.
        if (User.getOperand(0).getReg() == Reg)
          return false;

        // Existing offset must be immediate.
        if (!User.getOperand(2).isImm())
          return false;

        auto I = RegToOffsetMap.find(User.getOperand(1).getReg());
        if (I == RegToOffsetMap.end())
          return false;

        const int64_t LocalOffset = User.getOperand(2).getImm();
        assert(isInt<12>(LocalOffset));
        const int64_t CombinedOffset =
            static_cast<int64_t>(static_cast<uint64_t>(LocalOffset) +
                                 static_cast<uint64_t>(I->second));
        if (!isInt<12>(CombinedOffset))
          return false;

        FoldableInstrs[&User] = CombinedOffset;
        continue;
      }
      }

      if (!Offset.hasValue())
        return false;

      const int64_t OffsetVal = Offset.getValue();
      auto P =
          RegToOffsetMap.try_emplace(User.getOperand(0).getReg(), OffsetVal);
      if (P.second) {
        Worklist.emplace(User.getOperand(0).getReg());
      } else if (P.first->second != OffsetVal) {
        P.first->second = OffsetVal;
        Worklist.emplace(User.getOperand(0).getReg());
      }
    }
  }

  MovedRegs.clear();
  for (const auto &[Reg, Offset] : RegToOffsetMap)
    if (Offset != 0)
      MovedRegs.emplace_back(Reg);

  return true;
}

LoongArchFoldMemOffsetImpl::LoongArchFoldMemOffsetImpl(MachineFunction &MF)
    : MF(MF) {
  const LoongArchSubtarget &ST = MF.getSubtarget<LoongArchSubtarget>();
  IsLA64 = ST.is64Bit();
  Has32S = ST.hasFeature(LoongArch::Feature32S);
}

bool LoongArchFoldMemOffsetImpl::run() {
  const unsigned LegalAddiOpc = IsLA64 ? LoongArch::ADDI_D : LoongArch::ADDI_W;

  MachineRegisterInfo &MRI = MF.getRegInfo();

  bool MadeChange = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
      if (MI.getOpcode() != LegalAddiOpc)
        continue;

      // We only want to optimize register ADDI.[WD].
      if (!MI.getOperand(1).isReg() || !MI.getOperand(2).isImm())
        continue;

      // Only vregs are safely replaceable.
      if (!MI.getOperand(0).getReg().isVirtual() ||
          !MI.getOperand(1).getReg().isVirtual())
        continue;

      const int64_t Offset = MI.getOperand(2).getImm();
      assert(isInt<12>(Offset));

      DenseMap<MachineInstr *, int64_t> FoldableInstrs;
      SmallVector<Register> MovedRegs;

      if (!foldOffset(MI.getOperand(0).getReg(), Offset, MRI, FoldableInstrs,
                      MovedRegs))
        continue;

      if (FoldableInstrs.empty())
        continue;

      for (const Register Reg : MovedRegs) {
        MRI.markUsesInDebugValueAsUndef(Reg);
        if (MachineInstr *DefMI = MRI.getVRegDef(Reg))
          DefMI->dropDebugNumber();
        for (MachineInstr &UseMI : MRI.use_nodbg_instructions(Reg))
          UseMI.clearFlags(MachineInstr::getPoisonGeneratingFlags());
      }

      for (auto &[MemMI, NewOffset] : FoldableInstrs)
        MemMI->getOperand(2).setImm(NewOffset);

      MRI.replaceRegWith(MI.getOperand(0).getReg(), MI.getOperand(1).getReg());
      MI.eraseFromParent();
      MadeChange = true;
    }
  }

  return MadeChange;
}

bool LoongArchFoldMemOffsetLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  return LoongArchFoldMemOffsetImpl(MF).run();
}

PreservedAnalyses
LoongArchFoldMemOffsetPass::run(MachineFunction &MF,
                                MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  bool Changed = LoongArchFoldMemOffsetImpl(MF).run();
  if (!Changed)
    return PreservedAnalyses::all();

  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<MachineRegisterClassAnalysis>();
  return PA;
}
