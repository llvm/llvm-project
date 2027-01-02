//===- llvm/CodeGen/MachineLICM.h -------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_MACHINELICM_H
#define LLVM_CODEGEN_MACHINELICM_H

#include "llvm/CodeGen/MachineFunctionProperties.h"
#include "llvm/CodeGen/MachinePassManager.h"

namespace llvm {

template <typename DerivedT, bool PreRegAlloc>
class MachineLICMBasePass : public OptionalPassInfoMixin<DerivedT> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

class EarlyMachineLICMPass;
class MachineLICMPass;

extern template class LLVM_TEMPLATE_ABI
    MachineLICMBasePass<EarlyMachineLICMPass, true>;
extern template class LLVM_TEMPLATE_ABI
    MachineLICMBasePass<MachineLICMPass, false>;

class EarlyMachineLICMPass
    : public MachineLICMBasePass<EarlyMachineLICMPass, true> {
public:
  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

class MachineLICMPass : public MachineLICMBasePass<MachineLICMPass, false> {};

} // namespace llvm

#endif // LLVM_CODEGEN_MACHINELICM_H
