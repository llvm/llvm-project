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
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/Analysis.h"
#include "llvm/Support/MathExtras.h"
#include <iterator>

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

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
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
  assert(isInt<12>(AddiImm.getImm()));

  const Register Dst = AddiDst.getReg();
  if (!Dst.isPhysical() ||
      is_contained({LoongArch::R0, /* $sp */ LoongArch::R3}, Dst))
    return false;

  const MachineOperand &LoadDst = Load.getOperand(0);
  const MachineOperand &LoadBase = Load.getOperand(1);
  const MachineOperand &LoadImm = Load.getOperand(2);
  if (!LoadDst.isReg() || LoadDst.getReg() != Dst)
    return false;
  if (!LoadBase.isReg() || LoadBase.getReg() != Dst || !LoadImm.isImm())
    return false;
  assert(isInt<12>(LoadImm.getImm()));

  const int64_t CombinedOffset =
      static_cast<int64_t>(static_cast<uint64_t>(AddiImm.getImm()) +
                           static_cast<uint64_t>(LoadImm.getImm()));
  if (!isInt<12>(CombinedOffset))
    return false;

  // Undefine all debug instructions using |Dst| as an operand.
  for (auto I = std::next(Addi.getIterator()), E = Load.getIterator(); I != E;
       ++I)
    if (I->isDebugValue() && I->hasDebugOperandForReg(Dst))
      I->setDebugValueUndef();

  Load.getOperand(1).setReg(AddiBase.getReg());
  Load.getOperand(1).setIsUndef(AddiBase.isUndef());
  Load.getOperand(1).setIsKill(AddiBase.isKill());
  Load.getOperand(1).setIsRenamable(AddiBase.isRenamable());
  Load.getOperand(2).setImm(CombinedOffset);
  Addi.eraseFromParent();
  return true;
}

static bool runPostRAFoldLoadOffset(MachineFunction &MF) {
  const unsigned LegalAddiOpc = MF.getSubtarget<LoongArchSubtarget>().is64Bit()
                                    ? LoongArch::ADDI_D
                                    : LoongArch::ADDI_W;

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    auto RInstrs = instructionsWithoutDebug(MBB.rbegin(), MBB.rend());
    for (auto I = RInstrs.begin(), E = RInstrs.end(); I != E; ++I)
      while (std::next(I) != E && foldAround(*std::next(I), *I, LegalAddiOpc))
        Changed = true;
  }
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
  MFPropsModifier _(*this, MF);

  bool Changed = runPostRAFoldLoadOffset(MF);
  if (!Changed)
    return PreservedAnalyses::all();

  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
