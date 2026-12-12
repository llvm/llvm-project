//===- DeclareRuntimeLibcalls.cpp -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Insert declarations for all runtime library calls known for the target.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Utils/DeclareRuntimeLibcalls.h"
#include "llvm/Analysis/RuntimeLibcallInfo.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/RuntimeLibcalls.h"

using namespace llvm;

PreservedAnalyses DeclareRuntimeLibcallsPass::run(Module &M,
                                                  ModuleAnalysisManager &MAM) {
  const RTLIB::RuntimeLibcallsInfo &RTLCI =
      MAM.getResult<RuntimeLibraryAnalysis>(M);

  unsigned End = DeclareAll ? RTLIB::NumRuntimeSymbols : RTLIB::NumLibcallImpls;
  for (RTLIB::RuntimeSymbol Sym : RTLIB::runtime_symbols(1, End)) {
    if (RTLCI.isAvailable(Sym))
      RTLCI.getOrInsertSymbolDecl(M, Sym);
  }

  return PreservedAnalyses::none();
}

void DeclareRuntimeLibcallsPass::printPipeline(
    raw_ostream &OS, function_ref<StringRef(StringRef)> MapClassName2PassName) {
  static_cast<PassInfoMixin<DeclareRuntimeLibcallsPass> *>(this)->printPipeline(
      OS, MapClassName2PassName);
  if (DeclareAll)
    OS << "<all>";
}
