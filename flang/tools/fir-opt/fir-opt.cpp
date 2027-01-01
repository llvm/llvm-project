//===- fir-opt.cpp - FIR Optimizer Driver -----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is to be like LLVM's opt program, only for FIR.  Such a program is
// required for roundtrip testing, etc.
//
//===----------------------------------------------------------------------===//

#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "flang/Optimizer/CodeGen/CodeGen.h"
#include "flang/Optimizer/HLFIR/Passes.h"
#include "flang/Optimizer/OpenACC/Passes.h"
#include "flang/Optimizer/OpenMP/Passes.h"
#include "flang/Optimizer/Passes/Pipelines.h"
#include "flang/Optimizer/Support/InitFIR.h"
#include "flang/Optimizer/Transforms/Passes.h"

using namespace mlir;
namespace fir {
namespace test {
void registerTestFIRAliasAnalysisPass();
void registerTestFIROpenACCInterfacesPass();
void registerTestFIROpenACCSupportPass();
void registerTestDoConcurrentForwardingPass();
} // namespace test
} // namespace fir

// Defined in mlir/test, no pulic header.
namespace mlir {
void registerSideEffectTestPasses();
namespace test {
void registerTestOpenACC();
} // namespace test
} // namespace mlir

int main(int argc, char **argv) {
  fir::support::registerMLIRPassesForFortranTools();
  fir::registerFlangPipelinePasses();
#ifdef FLANG_INCLUDE_TESTS
  fir::test::registerTestFIRAliasAnalysisPass();
  fir::test::registerTestFIROpenACCInterfacesPass();
  fir::test::registerTestFIROpenACCSupportPass();
  fir::test::registerTestDoConcurrentForwardingPass();
  mlir::registerSideEffectTestPasses();
  mlir::test::registerTestOpenACC();
#endif
  DialectRegistry registry;
  fir::support::registerDialects(registry);
  registry.insert<mlir::memref::MemRefDialect>();
  fir::support::addFIRExtensions(registry);
  return failed(
      MlirOptMain(argc, argv, "FIR modular optimizer driver\n", registry));
}
