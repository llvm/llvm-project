//===- MacroFusionHelpers.h - Macro Fusion Helpers --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_MACROFUSIONHELPERS_H
#define LLVM_CODEGEN_MACROFUSIONHELPERS_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class MachineInstr;
class MachineRegisterInfo;
class TargetInstrInfo;

namespace MacroFusionHelpers {

/// Check register equality. With SkipVirtualLHS, a virtual left operand passes.
LLVM_ABI bool checkSameReg(const MachineInstr &LHS, unsigned LHSIdx,
                           const MachineInstr &RHS, unsigned RHSIdx,
                           bool SkipVirtualLHS = false);

/// Check that both operands are registers with different IDs.
LLVM_ABI bool checkDifferentReg(const MachineInstr &LHS, unsigned LHSIdx,
                                const MachineInstr &RHS, unsigned RHSIdx);

/// Check that both operands are immediates and the left value is at most the
/// right value.
LLVM_ABI bool checkImmLE(const MachineInstr &LHS, unsigned LHSIdx,
                         const MachineInstr &RHS, unsigned RHSIdx);

/// Check for a register operand. A virtual register must have one non-debug
/// use.
LLVM_ABI bool checkOneUse(const MachineInstr &MI, unsigned OpIdx,
                          const MachineRegisterInfo &MRI);

/// Map an operand index through the given swap. Equal indices leave it intact.
inline unsigned getCommutedOperandIndex(unsigned Idx, unsigned FirstIdx,
                                        unsigned SecondIdx) {
  if (Idx == FirstIdx)
    return SecondIdx;
  if (Idx == SecondIdx)
    return FirstIdx;
  return Idx;
}

/// Try Match with the original operand order, then with a legal swap involving
/// OpIdx. Match receives the two operand indices to swap.
LLVM_ABI bool matchWithCommute(const TargetInstrInfo &TII,
                               const MachineInstr &MI, unsigned OpIdx,
                               function_ref<bool(unsigned, unsigned)> Match);

} // namespace MacroFusionHelpers
} // namespace llvm

#endif // LLVM_CODEGEN_MACROFUSIONHELPERS_H
