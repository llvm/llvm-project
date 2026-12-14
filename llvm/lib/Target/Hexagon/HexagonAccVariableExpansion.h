//===- HexagonAccVariableExpansion.h ----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// New pass manager interface of the Hexagon accumulator variable expansion
// pass. See HexagonAccVariableExpansion.cpp for a description of the
// transformation.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_HEXAGON_HEXAGONACCVARIABLEEXPANSION_H
#define LLVM_LIB_TARGET_HEXAGON_HEXAGONACCVARIABLEEXPANSION_H

#include "llvm/CodeGen/MachineFunctionProperties.h"
#include "llvm/CodeGen/MachinePassManager.h"

namespace llvm {

class HexagonAccVariableExpansionPass
    : public OptionalPassInfoMixin<HexagonAccVariableExpansionPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_HEXAGON_HEXAGONACCVARIABLEEXPANSION_H
