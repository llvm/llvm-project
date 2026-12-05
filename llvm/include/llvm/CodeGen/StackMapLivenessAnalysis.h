//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_STACKMAPLIVENESSANALYSIS_H
#define LLVM_CODEGEN_STACKMAPLIVENESSANALYSIS_H

#include "llvm/CodeGen/MachineFunctionProperties.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/PassManager.h"

namespace llvm {

class StackMapLivenessPass
    : public RequiredPassInfoMixin<StackMapLivenessPass> {
public:
  LLVM_ABI PreservedAnalyses
  run(MachineFunction &MachineFunction,
      MachineFunctionAnalysisManager &MachineFunctionAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setNoVRegs();
  }
};

} // namespace llvm

#endif // LLVM_CODEGEN_STACKMAPLIVENESSANALYSIS_H
