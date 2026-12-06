//===- LoongArchPostRAFoldLoadOffset.cpp - Fold ADDI.[WD] into loads ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// Look for ADDI.W on LA32 and ADDI.D on LA64 that can be removed by folding
/// their immediate into later load offsets. Only chains that are killed by
/// the load are folded. This runs post-RA to take advantages of new
/// opportunities not observable previously.
///
//===----------------------------------------------------------------------===//

#include "LoongArch.h"
#include "LoongArchInstrInfo.h"
#include "LoongArchSubtarget.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/Analysis.h"
#include "llvm/Support/MathExtras.h"

using namespace llvm;

#define DEBUG_TYPE "loongarch-post-ra-fold-load-offset"
#define LOONGARCH_POST_RA_FOLD_LOAD_OFFSET_NAME                                \
  "LoongArch Post-RA Fold Load Offset Pass"

namespace {

struct LoongArchPostRAFoldLoadOffsetLegacy : public MachineFunctionPass {
  static char ID;

  LoongArchPostRAFoldLoadOffsetLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return LOONGARCH_POST_RA_FOLD_LOAD_OFFSET_NAME;
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override;
};

} // namespace

char LoongArchPostRAFoldLoadOffsetLegacy::ID = 0;
INITIALIZE_PASS(LoongArchPostRAFoldLoadOffsetLegacy, DEBUG_TYPE,
                LOONGARCH_POST_RA_FOLD_LOAD_OFFSET_NAME, false, false)

FunctionPass *llvm::createLoongArchPostRAFoldLoadOffsetLegacyPass() {
  return new LoongArchPostRAFoldLoadOffsetLegacy();
}

static bool foldAround(MachineInstr &Addi, MachineInstr &Load,
                       unsigned LegalAddiOpc) {
  if (Addi.getOpcode() != LegalAddiOpc || Addi.getNumOperands() < 3)
    return false;
  if (Addi.getFlag(MachineInstr::FrameSetup) ||
      Addi.getFlag(MachineInstr::FrameDestroy))
    return false;
  if (Addi.isBundledWithPred() || Addi.isBundledWithSucc() ||
      Load.isBundledWithPred() || Load.isBundledWithSucc())
    return false;

  switch (Load.getOpcode()) {
  default:
    return false;
  case LoongArch::LD_B:
  case LoongArch::LD_BU:
  case LoongArch::LD_H:
  case LoongArch::LD_HU:
  case LoongArch::LD_W:
  case LoongArch::LD_WU:
  case LoongArch::LD_D:
    break;
  }

  const MachineOperand &AddiDst = Addi.getOperand(0);
  const MachineOperand &AddiBase = Addi.getOperand(1);
  const MachineOperand &AddiImm = Addi.getOperand(2);
  if (!AddiDst.isReg() || !AddiBase.isReg() || !AddiImm.isImm())
    return false;

  const Register Dst = AddiDst.getReg();
  if (!Dst.isPhysical() || Dst == LoongArch::R0)
    return false;

  const MachineOperand &LoadDst = Load.getOperand(0);
  const MachineOperand &LoadBase = Load.getOperand(1);
  const MachineOperand &LoadImm = Load.getOperand(2);
  if (!LoadDst.isReg() || LoadDst.getReg() != Dst)
    return false;
  if (!LoadBase.isReg() || LoadBase.getReg() != Dst || !LoadImm.isImm())
    return false;

  const int64_t CombinedOffset = AddiImm.getImm() + LoadImm.getImm();
  if (!isInt<12>(CombinedOffset))
    return false;

  Load.getOperand(1).setReg(AddiBase.getReg());
  Load.getOperand(1).setIsUndef(false);
  Load.getOperand(1).setIsKill(false);
  Load.getOperand(2).setImm(CombinedOffset);
  Addi.eraseFromParent();
  return true;
}

static bool runPostRAFoldLoadOffset(MachineFunction &MF) {
  const unsigned LegalAddiOpc = MF.getSubtarget<LoongArchSubtarget>().is64Bit()
                                    ? LoongArch::ADDI_D
                                    : LoongArch::ADDI_W;

  bool Changed = false;
  bool LocalChange;
  do {
    LocalChange = false;
    for (MachineBasicBlock &MBB : MF) {
      for (auto I = MBB.begin(), E = MBB.end(); I != E;) {
        MachineInstr &Addi = *I++;
        if (I == E)
          break;
        if (!foldAround(Addi, *I, LegalAddiOpc))
          continue;
        LocalChange = true;
      }
    }
    Changed |= LocalChange;
  } while (LocalChange);
  return Changed;
}

bool LoongArchPostRAFoldLoadOffsetLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  return runPostRAFoldLoadOffset(MF);
}

PreservedAnalyses
LoongArchPostRAFoldLoadOffsetPass::run(MachineFunction &MF,
                                       MachineFunctionAnalysisManager &MFAM) {
  bool Changed = runPostRAFoldLoadOffset(MF);
  if (!Changed)
    return PreservedAnalyses::all();

  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
