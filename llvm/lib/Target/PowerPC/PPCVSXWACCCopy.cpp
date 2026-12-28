//===---------- PPCVSXWACCCopy.cpp - Combine wacc/wacc_hi copies ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A pass which combines the wacc/wacc_hi copies when needed.
//
//===----------------------------------------------------------------------===//

#include "PPC.h"
#include "PPCInstrInfo.h"
#include "PPCTargetMachine.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

#define DEBUG_TYPE "ppc-vsx-wacc-copy"

static bool IsRegInClass(unsigned Reg, const TargetRegisterClass *RC,
                         MachineRegisterInfo &MRI) {
  if (Register::isVirtualRegister(Reg)) {
    return RC->hasSubClassEq(MRI.getRegClass(Reg));
  } else if (RC->contains(Reg)) {
    return true;
  }

  return false;
}

static bool processBlock(MachineBasicBlock &MBB) {
  bool Changed = false;

  MachineRegisterInfo &MRI = MBB.getParent()->getRegInfo();
  for (MachineInstr &MI : MBB) {
    if (!MI.isFullCopy())
      continue;

    MachineOperand &DstMO = MI.getOperand(0);
    MachineOperand &SrcMO = MI.getOperand(1);

    if (IsRegInClass(DstMO.getReg(), &PPC::WACC_HIRCRegClass, MRI) &&
        IsRegInClass(SrcMO.getReg(), &PPC::WACCRCRegClass, MRI)) {
      // Matches the pattern:
      //   %a:waccrc = COPY %b.sub_wacc_hi:dmrrc
      //   %c:wacc_hirc = COPY %a:waccrc
      // And replaces it with:
      //   %c:wacc_hirc = COPY %b.sub_wacc_hi:dmrrc
      MachineInstr *DefMI = MRI.getUniqueVRegDef(SrcMO.getReg());
      if (!DefMI || !DefMI->isCopy())
        continue;

      MachineOperand &OrigSrc = DefMI->getOperand(1);

      if (!IsRegInClass(OrigSrc.getReg(), &PPC::DMRRCRegClass, MRI))
        continue;

      if (OrigSrc.getSubReg() != PPC::sub_wacc_hi)
        continue;

      // Rewrite the second copy to use the original register's subreg
      SrcMO.setReg(OrigSrc.getReg());
      SrcMO.setSubReg(PPC::sub_wacc_hi);
      Changed = true;

      // Remove the intermediate copy if safe
      if (MRI.use_nodbg_empty(DefMI->getOperand(0).getReg()))
        DefMI->eraseFromParent();
    }
  }

  return Changed;
}

static bool legalizeVSXWACCCopies(MachineFunction &MF) {
  // If we don't have VSX on the subtarget, don't do anything.
  const PPCSubtarget &STI = MF.getSubtarget<PPCSubtarget>();
  if (!STI.hasVSX())
    return false;

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF)
    Changed |= processBlock(MBB);
  return Changed;
}

namespace {
// PPCVSXWACCCopy pass - Combine copies of the wacc_hi subregister of a DMR
// register through a wacc register.
struct PPCVSXWACCCopyLegacy : public MachineFunctionPass {
  static char ID;
  PPCVSXWACCCopyLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    return legalizeVSXWACCCopies(MF);
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};
} // end anonymous namespace

INITIALIZE_PASS(PPCVSXWACCCopyLegacy, DEBUG_TYPE,
                "PowerPC VSX Copy Legalization", false, false)

char PPCVSXWACCCopyLegacy::ID = 0;
FunctionPass *llvm::createPPCVSXWACCCopyLegacyPass() {
  return new PPCVSXWACCCopyLegacy();
}

PreservedAnalyses
PPCVSXWACCCopyPass::run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM) {
  if (!legalizeVSXWACCCopies(MF))
    return PreservedAnalyses::all();
  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
