//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_WINDOWSSECUREHOTPATCHING_H
#define LLVM_CODEGEN_WINDOWSSECUREHOTPATCHING_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class WindowsSecureHotPatchingPass
    : public RequiredPassInfoMixin<WindowsSecureHotPatchingPass> {
public:
  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM);
};

} // namespace llvm

#endif // LLVM_CODEGEN_WINDOWSSECUREHOTPATCHING_H
