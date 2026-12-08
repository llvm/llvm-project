//===-- InlineAsmPrepare - Prepare inline asm for code gen ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_INLINEASMPREPARE_H
#define LLVM_CODEGEN_INLINEASMPREPARE_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class TargetMachine;

/// The target's lowering decides which inline asm outputs ISel puts in a
/// register, so the pass needs the TargetMachine to find a callbr's indirect
/// register outputs.
class InlineAsmPreparePass
    : public RequiredPassInfoMixin<InlineAsmPreparePass> {
  const TargetMachine *TM;

public:
  explicit InlineAsmPreparePass(const TargetMachine &TM) : TM(&TM) {}
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM);
};

} // namespace llvm

#endif // LLVM_CODEGEN_INLINEASMPREPARE_H
