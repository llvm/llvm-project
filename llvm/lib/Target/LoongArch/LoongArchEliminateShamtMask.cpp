//===- LoongArchEliminateShamtMask.cpp - Remove ISA-covered shamt masks ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// Look for ANDI and BSTRPICK.[WD] whose sole (non-debug) users are RK of
/// shift instructions (shift amount). Since the LoongArch ISA guarantees
/// that only the 5/6 LSBs of RK are read, all such ANDI and BSTRPICK who
/// doesn't touch those LSBs can be eliminated. For example:
///
///         (SLL_W Rj (ANDI MaskSrc 0b1101_1111))
///         # ->
///         (SLL_W Rj MaskSrc)
///
/// In theory, *all* such eligible mask instructions' RJ can be forwarded
/// to the consuming shift's RK, but that may make |MaskSrc| live longer,
/// together with the mask's RD. That would potentially increase register
/// pressure and is not clearly a win. So we only apply such forwarding
/// when the mask instruction can definitely be eliminated.
///
//===----------------------------------------------------------------------===//

#include "LoongArch.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterClassInfo.h"

using namespace llvm;

#define DEBUG_TYPE "loongarch-eliminate-shamt-mask"
#define LOONGARCH_ELIMINATE_SHAMT_MASK_NAME                                    \
  "LoongArch Eliminate Shift Amount Mask"

static bool getShamtBits(unsigned Opc, unsigned &ShamtBits) {
  switch (Opc) {
  default:
    return false;
  case LoongArch::SLL_W:
  case LoongArch::SRL_W:
  case LoongArch::SRA_W:
  case LoongArch::ROTR_W:
    ShamtBits = 5;
    return true;
  case LoongArch::SLL_D:
  case LoongArch::SRL_D:
  case LoongArch::SRA_D:
  case LoongArch::ROTR_D:
    ShamtBits = 6;
    return true;
  }
}

static bool runImpl(MachineFunction &MF) {
  MachineRegisterInfo &MRI = MF.getRegInfo();
  bool Changed = false;

  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      Register ShamtReg;
      Register MaskSrcReg;
      unsigned TrailingOnes;
      switch (MI.getOpcode()) {
      default:
        continue;
      case LoongArch::ANDI: {
        const MachineOperand &ShamtMO = MI.getOperand(0);
        const MachineOperand &MaskSrcMO = MI.getOperand(1);
        const MachineOperand &MaskImmMO = MI.getOperand(2);
        if (!ShamtMO.isReg() || !MaskSrcMO.isReg() || !MaskImmMO.isImm())
          continue;
        ShamtReg = ShamtMO.getReg();
        MaskSrcReg = MaskSrcMO.getReg();
        TrailingOnes = static_cast<unsigned>(
            countr_one(static_cast<uint64_t>(MaskImmMO.getImm())));
        break;
      }
      case LoongArch::BSTRPICK_W:
      case LoongArch::BSTRPICK_D: {
        const MachineOperand &ShamtMO = MI.getOperand(0);
        const MachineOperand &MaskSrcMO = MI.getOperand(1);
        const MachineOperand &MsbMO = MI.getOperand(2);
        const MachineOperand &LsbMO = MI.getOperand(3);
        if (!ShamtMO.isReg() || !MaskSrcMO.isReg() || !MsbMO.isImm() ||
            !LsbMO.isImm())
          continue;
        if (LsbMO.getImm() != 0)
          continue;
        ShamtReg = ShamtMO.getReg();
        MaskSrcReg = MaskSrcMO.getReg();
        TrailingOnes = MsbMO.getImm() + 1;
        break;
      }
      }
      if (!ShamtReg.isVirtual() || !MaskSrcReg.isVirtual())
        continue;

      const auto isValidShiftUse = [&](const MachineOperand &UseMO) {
        unsigned ShamtBits;
        if (!getShamtBits(UseMO.getParent()->getOpcode(), ShamtBits))
          return false;
        // Rk of shift.
        if (UseMO.getOperandNo() != 2)
          return false;
        return TrailingOnes >= ShamtBits;
      };

      if (MRI.use_nodbg_empty(ShamtReg) ||
          !all_of(MRI.use_nodbg_operands(ShamtReg), isValidShiftUse))
        continue;

      MRI.markUsesInDebugValueAsUndef(ShamtReg);
      MRI.replaceRegWith(ShamtReg, MaskSrcReg);
      MI.dropDebugNumber();
      MI.eraseFromParent();

      Changed = true;
    }
  }

  return Changed;
}

namespace {

class LoongArchEliminateShamtMaskLegacy : public MachineFunctionPass {
public:
  static char ID;

  LoongArchEliminateShamtMaskLegacy() : MachineFunctionPass(ID) {}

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
    return LOONGARCH_ELIMINATE_SHAMT_MASK_NAME;
  }
};

} // end anonymous namespace

char LoongArchEliminateShamtMaskLegacy::ID = 0;
INITIALIZE_PASS(LoongArchEliminateShamtMaskLegacy, DEBUG_TYPE,
                LOONGARCH_ELIMINATE_SHAMT_MASK_NAME, false, false)

FunctionPass *llvm::createLoongArchEliminateShamtMaskLegacyPass() {
  return new LoongArchEliminateShamtMaskLegacy();
}

bool LoongArchEliminateShamtMaskLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  return runImpl(MF);
}

PreservedAnalyses
LoongArchEliminateShamtMaskPass::run(MachineFunction &MF,
                                     MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  if (!runImpl(MF))
    return PreservedAnalyses::all();

  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<MachineRegisterClassAnalysis>();
  return PA;
}
