//===- llvm/CodeGen/GlobalISel/TypeBasedRegBankSelect.cpp -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// This file implements a RegBankSelect replacement that assigns register
/// banks from virtual-register type information.
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/GlobalISel/TypeBasedRegBankSelect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/GlobalISel/Utils.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineOptimizationRemarkEmitter.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterBank.h"
#include "llvm/CodeGen/RegisterBankInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/Debug.h"

using namespace llvm;

#define DEBUG_TYPE "type-based-regbankselect"

char TypeBasedRegBankSelectLegacy::ID = 0;

INITIALIZE_PASS(TypeBasedRegBankSelectLegacy, DEBUG_TYPE,
                "Type-based RegBankSelect", false, false)

TypeBasedRegBankSelectLegacy::TypeBasedRegBankSelectLegacy()
    : MachineFunctionPass(ID) {
  initializeTypeBasedRegBankSelectLegacyPass(*PassRegistry::getPassRegistry());
}

void TypeBasedRegBankSelectLegacy::getAnalysisUsage(AnalysisUsage &AU) const {
  AU.setPreservesCFG();
  getSelectionDAGFallbackAnalysisUsage(AU);
  MachineFunctionPass::getAnalysisUsage(AU);
}

bool TypeBasedRegBankSelectLegacy::runOnMachineFunction(MachineFunction &MF) {
  MachineFunctionProperties &Properties = MF.getProperties();
  Properties.resetRegBankSelected();
  if (Properties.hasFailedISel())
    return false;

  MachineRegisterInfo &MRI = MF.getRegInfo();
  const RegisterBankInfo *RBI = MF.getSubtarget().getRegBankInfo();

  LLVM_DEBUG(dbgs() << "Assign register banks from type information for: "
                    << MF.getName() << '\n');

  bool Changed = false;
  for (unsigned I = 0, E = MRI.getNumVirtRegs(); I != E; ++I) {
    Register Reg = Register::index2VirtReg(I);
    if (MRI.getRegClassOrRegBank(Reg))
      continue;

    const RegisterBank *RB =
        RBI ? RBI->getRegBankForType(MRI.getType(Reg)) : nullptr;
    if (!RB) {
      // Like the verifier, allow undefined DBG_VALUE operands until debug
      // user values are tracked.
      bool AllowUndefDebugValues =
          !Properties.hasTracksDebugUserValues() && MRI.def_empty(Reg);
      auto Operands = MRI.reg_operands(Reg);
      auto Op = llvm::find_if(Operands, [&](const MachineOperand &MO) {
        return !AllowUndefDebugValues || !MO.getParent()->isDebugValue();
      });
      if (Op == Operands.end())
        continue;

      MachineOptimizationRemarkEmitter MORE(MF, /*MBFI=*/nullptr);
      reportGISelFailure(
          MF, MORE, DEBUG_TYPE,
          "unable to assign a register bank from type information",
          *Op->getParent());
      return Changed;
    }

    MRI.setRegBank(Reg, *RB);
    Changed = true;
    LLVM_DEBUG(dbgs() << "  " << printReg(Reg) << " -> " << *RB << '\n');
  }

  Properties.setRegBankSelected();
  return Changed;
}
