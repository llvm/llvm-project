//===- CBcondPadding.cpp - Pad CBcond branches followed by another branch -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the SPARC pass of CBcondPadding.
//
// From OSA2011, §7.17 Compare and Branch:
// For optimal performance, CBcond should not be the next sequential instruction
// executed after any other control transfer instruction (including another
// CBcond).
//
// Practical testing also shows that there's a small improvement too for padding
// CBcond's that are followed by another CTI.
//
//===----------------------------------------------------------------------===//

#include "CBcondPadding.h"
#include "Sparc.h"
#include "SparcSubtarget.h"
#include "llvm/ADT/Statistic.h"

#define DEBUG_TYPE "cbcond-padding"

STATISTIC(PaddedBranches, "Number of CBcond branches padded");

using namespace llvm;

char SparcCBcondPaddingLegacy::ID = 0;

SparcCBcondPaddingLegacy::SparcCBcondPaddingLegacy() : MachineFunctionPass(ID) {
  initializeSparcCBcondPaddingLegacyPass(*PassRegistry::getPassRegistry());
}

INITIALIZE_PASS(SparcCBcondPaddingLegacy, "cbcond-padding", "CBcond padding",
                false, false)

static bool runCBcondPaddingOnMachineFunction(MachineFunction &MF) {
  const SparcSubtarget *Subtarget = &MF.getSubtarget<SparcSubtarget>();
  const SparcInstrInfo *TII = Subtarget->getInstrInfo();

  if (!Subtarget->isOSA2011() || MF.getFunction().hasOptSize()) {
    // If optimizing for size, we skip the padding to save some size.
    return false;
  }

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineBasicBlock::iterator I : MBB) {
      // If it's a branch, but it doesn't have a delay slot, then it must be a
      // CBcond.
      if (!I->isBranch() || I->hasDelaySlot())
        continue;

      auto IsCTI = [](const MachineInstr &MI) {
        return MI.isBranch() || MI.isCall() || MI.isReturn();
      };

      bool NextInstFound = false;
      bool IsFallingThroughToCTI = false;
      for (MachineBasicBlock::iterator J = std::next(I); J != MBB.end(); J++) {
        // The branch relaxation pass does *not* insert the range extender
        // branch in a separate basic block.
        if (!J->isMetaInstruction()) {
          IsFallingThroughToCTI = IsCTI(*J);
          NextInstFound = true;
          break;
        }
      }

      MachineBasicBlock *Fallthrough = MBB.getLogicalFallThrough();
      if (!NextInstFound && Fallthrough) {
        for (MachineBasicBlock::iterator J : *Fallthrough) {
          if (!J->isMetaInstruction()) {
            IsFallingThroughToCTI = IsCTI(*J);
            break;
          }
        }
      }

      if (IsFallingThroughToCTI) {
        MachineBasicBlock::iterator AfterBranch = std::next(I);
        BuildMI(MBB, AfterBranch, I->getDebugLoc(), TII->get(SP::NOP));
        MIBundleBuilder(MBB, I, AfterBranch);

        ++PaddedBranches;
        Changed = true;
      }
    }
  }

  return Changed;
}

bool SparcCBcondPaddingLegacy::runOnMachineFunction(MachineFunction &MF) {
  return runCBcondPaddingOnMachineFunction(MF);
}

PreservedAnalyses
SparcCBcondPaddingPass::run(MachineFunction &MF,
                            MachineFunctionAnalysisManager &MFAM) {
  return runCBcondPaddingOnMachineFunction(MF)
             ? getMachineFunctionPassPreservedAnalyses()
                   .preserveSet<CFGAnalyses>()
             : PreservedAnalyses::all();
}
