//===-- M68kGlobalBaseReg.cpp - M68k Global Base Register Pass --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the M68k PIC global base register initialization pass.
///
//===----------------------------------------------------------------------===//

#include "M68k.h"
#include "M68kInstrInfo.h"
#include "M68kMachineFunction.h"
#include "M68kSubtarget.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"

using namespace llvm;

#define DEBUG_TYPE "m68k-create-global-base-reg"
#define PASS_NAME "M68k PIC Global Base Reg Initialization"

static bool runM68kGlobalBaseReg(MachineFunction &MF) {
  const M68kSubtarget &STI = MF.getSubtarget<M68kSubtarget>();
  M68kMachineFunctionInfo *MxFI = MF.getInfo<M68kMachineFunctionInfo>();

  unsigned GlobalBaseReg = MxFI->getGlobalBaseReg();

  // If we didn't need a GlobalBaseReg, don't insert code.
  if (GlobalBaseReg == 0)
    return false;

  // Insert the set of GlobalBaseReg into the first MBB of the function
  MachineBasicBlock &FirstMBB = MF.front();
  MachineBasicBlock::iterator MBBI = FirstMBB.begin();
  DebugLoc DL = FirstMBB.findDebugLoc(MBBI);
  const M68kInstrInfo *TII = STI.getInstrInfo();

  // Generate lea (__GLOBAL_OFFSET_TABLE_,%PC), %A5
  BuildMI(FirstMBB, MBBI, DL, TII->get(M68k::LEA32q), GlobalBaseReg)
      .addExternalSymbol("_GLOBAL_OFFSET_TABLE_", M68kII::MO_GOTPCREL);

  return true;
}

namespace {
/// This initializes the PIC global base register
class M68kGlobalBaseRegLegacy : public MachineFunctionPass {
public:
  M68kGlobalBaseRegLegacy() : MachineFunctionPass(ID) {}
  static char ID;

protected:
  bool runOnMachineFunction(MachineFunction &MF) override {
    return runM68kGlobalBaseReg(MF);
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};
char M68kGlobalBaseRegLegacy::ID = 0;
} // namespace

INITIALIZE_PASS(M68kGlobalBaseRegLegacy, DEBUG_TYPE, PASS_NAME, false, false)

PreservedAnalyses M68kGlobalBaseRegPass::run(MachineFunction &MF,
                                             MachineFunctionAnalysisManager &) {
  if (!runM68kGlobalBaseReg(MF))
    return PreservedAnalyses::all();
  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

FunctionPass *llvm::createM68kGlobalBaseRegLegacyPass() {
  return new M68kGlobalBaseRegLegacy();
}
