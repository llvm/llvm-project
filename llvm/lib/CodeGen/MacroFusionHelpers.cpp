//===- MacroFusionHelpers.cpp - Macro Fusion Helpers ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/MacroFusionHelpers.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"

using namespace llvm;

namespace {

const MachineOperand *getOperand(const MachineInstr &MI, unsigned Index) {
  return Index < MI.getNumOperands() ? &MI.getOperand(Index) : nullptr;
}

const MachineOperand *getRegisterOperand(const MachineInstr &MI,
                                         unsigned Index) {
  const MachineOperand *Op = getOperand(MI, Index);
  return Op && Op->isReg() ? Op : nullptr;
}

} // namespace

bool MacroFusionHelpers::checkSameReg(const MachineInstr &LHS, unsigned LHSIdx,
                                      const MachineInstr &RHS, unsigned RHSIdx,
                                      bool SkipVirtualLHS) {
  const MachineOperand *Left = getRegisterOperand(LHS, LHSIdx);
  if (!Left)
    return false;
  if (SkipVirtualLHS && Left->getReg().isVirtual())
    return true;
  const MachineOperand *Right = getRegisterOperand(RHS, RHSIdx);
  return Right && Left->getReg() == Right->getReg();
}

bool MacroFusionHelpers::checkDifferentReg(const MachineInstr &LHS,
                                           unsigned LHSIdx,
                                           const MachineInstr &RHS,
                                           unsigned RHSIdx) {
  const MachineOperand *Left = getRegisterOperand(LHS, LHSIdx);
  if (!Left)
    return false;
  const MachineOperand *Right = getRegisterOperand(RHS, RHSIdx);
  return Right && Left->getReg() != Right->getReg();
}

bool MacroFusionHelpers::checkImmLE(const MachineInstr &LHS, unsigned LHSIdx,
                                    const MachineInstr &RHS, unsigned RHSIdx) {
  const MachineOperand *Left = getOperand(LHS, LHSIdx);
  if (!Left || !Left->isImm())
    return false;
  const MachineOperand *Right = getOperand(RHS, RHSIdx);
  return Right && Right->isImm() && Left->getImm() <= Right->getImm();
}

bool MacroFusionHelpers::checkOneUse(const MachineInstr &MI, unsigned OpIdx,
                                     const MachineRegisterInfo &MRI) {
  const MachineOperand *Op = getRegisterOperand(MI, OpIdx);
  if (!Op)
    return false;
  Register Reg = Op->getReg();
  return !Reg.isVirtual() || MRI.hasOneNonDBGUse(Reg);
}

bool MacroFusionHelpers::matchWithCommute(
    const TargetInstrInfo &TII, const MachineInstr &MI, unsigned OpIdx,
    function_ref<bool(unsigned, unsigned)> Match) {
  if (Match(OpIdx, OpIdx))
    return true;
  unsigned OtherIdx = TargetInstrInfo::CommuteAnyOperandIndex;
  return !MI.isBundle() && MI.getDesc().isCommutable() &&
         OpIdx < MI.getNumOperands() &&
         TII.findCommutedOpIndices(MI, OpIdx, OtherIdx) &&
         Match(OpIdx, OtherIdx);
}
