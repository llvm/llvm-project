//===- IRPrintingPasses.h - Passes to print out IR constructs ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
///
/// This file defines passes to print out IR in various granularities. The
/// PrintModulePass pass simply prints out the entire module when it is
/// executed. The PrintFunctionPass class is designed to be pipelined with
/// other FunctionPass's, and prints out the functions of the module as they
/// are processed.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_IRPRINTER_IRPRINTINGPASSES_H
#define LLVM_IRPRINTER_IRPRINTINGPASSES_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"
#include <string>

namespace llvm {
class raw_ostream;
class Function;
class Module;
class Pass;

/// Pass (for the new pass manager) for printing a Module as
/// LLVM's text IR assembly.
class PrintModulePass : public RequiredPassInfoMixin<PrintModulePass> {
  raw_ostream &OS;
  std::string Banner;
  bool ShouldPreserveUseListOrder;
  bool EmitSummaryIndex;
  bool ShouldRenumberMetadata;

public:
  LLVM_ABI PrintModulePass();
  /// If \p ShouldRenumberMetadata, renumber metadata for canonical assembly
  /// output before printing.
  LLVM_ABI PrintModulePass(raw_ostream &OS, const std::string &Banner = "",
                           bool ShouldPreserveUseListOrder = false,
                           bool EmitSummaryIndex = false,
                           bool ShouldRenumberMetadata = false);
  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM);
};

/// Pass (for the new pass manager) for printing a Function as
/// LLVM's text IR assembly.
class PrintFunctionPass : public RequiredPassInfoMixin<PrintFunctionPass> {
  raw_ostream &OS;
  std::string Banner;

public:
  LLVM_ABI PrintFunctionPass();
  LLVM_ABI PrintFunctionPass(raw_ostream &OS, const std::string &Banner = "");

  LLVM_ABI PreservedAnalyses run(Function &F, AnalysisManager<Function> &);
};

} // namespace llvm

#endif
