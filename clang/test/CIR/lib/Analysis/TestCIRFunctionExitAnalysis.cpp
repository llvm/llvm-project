//===- TestCIRFunctionExitAnalysis.cpp - Test CIR function exit analysis --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "clang/CIR/Dialect/Analysis/CIRBlockAddressAnalysis.h"
#include "clang/CIR/Dialect/Analysis/CIRFunctionExitAnalysis.h"

using namespace mlir;

namespace {

/// Emits the function exit analysis of every function with a body as remarks.
struct TestCIRFunctionExitAnalysisPass
    : public PassWrapper<TestCIRFunctionExitAnalysisPass,
                         OperationPass<cir::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestCIRFunctionExitAnalysisPass)

  void runOnOperation() override {
    if (!getOperation().getBody().empty())
      getAnalysis<cir::FunctionExitAnalysis>().getResult().emitRemark();
    markAllAnalysesPreserved();
  }
};

} // namespace

namespace cir {
namespace test {
void registerTestCIRFunctionExitAnalysisPass() {
  // The analysis reads the module's GlobalBlockAddresses from the cache.
  PassPipelineRegistration<>(
      "test-cir-function-exit-analysis",
      "Test CIR function exit analysis results.", [](OpPassManager &pm) {
        pm.addPass(createGlobalBlockAddressesPass());
        pm.addNestedPass<FuncOp>(
            std::make_unique<TestCIRFunctionExitAnalysisPass>());
      });
}
} // namespace test
} // namespace cir
