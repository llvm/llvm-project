//===- llvm/CodeGen/TailDuplication.h ---------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_TAILDUPLICATIONPASS_H
#define LLVM_CODEGEN_TAILDUPLICATIONPASS_H

#include "llvm/CodeGen/MBFIWrapper.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachinePassManager.h"

namespace llvm {

template <typename DerivedT, bool PreRegAlloc>
class TailDuplicatePassBase : public OptionalPassInfoMixin<DerivedT> {
private:
  std::unique_ptr<MBFIWrapper> MBFIW;

public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

class EarlyTailDuplicatePass;
class TailDuplicatePass;

extern template class LLVM_TEMPLATE_ABI
    TailDuplicatePassBase<EarlyTailDuplicatePass, true>;
extern template class LLVM_TEMPLATE_ABI
    TailDuplicatePassBase<TailDuplicatePass, false>;

class EarlyTailDuplicatePass
    : public TailDuplicatePassBase<EarlyTailDuplicatePass, true> {
public:
  MachineFunctionProperties getClearedProperties() const {
    return MachineFunctionProperties().setNoPHIs();
  }

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

class TailDuplicatePass
    : public TailDuplicatePassBase<TailDuplicatePass, false> {};

} // namespace llvm

#endif // LLVM_CODEGEN_TAILDUPLICATIONPASS_H
