//===- DeclareRuntimeLibcalls.h ---------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_UTILS_DECLARERUNTIMELIBCALLS_H
#define LLVM_TRANSFORMS_UTILS_DECLARERUNTIMELIBCALLS_H

#include "llvm/IR/PassManager.h"

namespace llvm {
class DeclareRuntimeLibcallsPass
    : public OptionalPassInfoMixin<DeclareRuntimeLibcallsPass> {
  /// Declare every available runtime symbol, not only the ones the compiler
  /// may introduce a reference to.
  bool DeclareAll;

public:
  explicit DeclareRuntimeLibcallsPass(bool DeclareAll = false)
      : DeclareAll(DeclareAll) {}

  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM);
  LLVM_ABI void
  printPipeline(raw_ostream &OS,
                function_ref<StringRef(StringRef)> MapClassName2PassName);
};

} // end namespace llvm

#endif // LLVM_TRANSFORMS_UTILS_DECLARERUNTIMELIBCALLS_H
