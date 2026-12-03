//===- TestCIRPointsToAnalysis.cpp - Test CIR points-to analysis ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/Remarks.h"
#include "mlir/Pass/Pass.h"
#include "clang/CIR/Dialect/Analysis/CIRPointsToAnalysis.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"

using namespace mlir;

namespace {

/// Compute the points-to analysis of the operation, with limits that can be
/// overridden, and report the set of every loaded pointer as an analysis
/// remark. The results are checked through these remarks and the ones the
/// analysis emits.
struct TestCIRPointsToAnalysisPass
    : PassWrapper<TestCIRPointsToAnalysisPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestCIRPointsToAnalysisPass)

  TestCIRPointsToAnalysisPass() = default;
  TestCIRPointsToAnalysisPass(const TestCIRPointsToAnalysisPass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const final { return "test-cir-points-to"; }
  StringRef getDescription() const final {
    return "Test CIR points-to analysis results.";
  }

  Option<unsigned> maxOperations{
      *this, "max-operations",
      llvm::cl::desc("Override the operation limit of the analysis"),
      llvm::cl::init(cir::PointsToLimits().maxOperations)};
  Option<unsigned> minWork{
      *this, "min-work",
      llvm::cl::desc("Override the minimum work limit of the analysis"),
      llvm::cl::init(cir::PointsToLimits().minWork)};
  Option<unsigned> workPerOperation{
      *this, "work-per-operation",
      llvm::cl::desc("Override the work limit for each operation"),
      llvm::cl::init(cir::PointsToLimits().workPerOperation)};
  Option<unsigned> maxSetSize{
      *this, "max-set-size",
      llvm::cl::desc("Override the set size limit of the analysis"),
      llvm::cl::init(cir::PointsToLimits().maxSetSize)};

  void runOnOperation() override {
    cir::PointsToLimits limits;
    limits.maxOperations = maxOperations;
    limits.minWork = minWork;
    limits.workPerOperation = workPerOperation;
    limits.maxSetSize = maxSetSize;

    Operation *root = getOperation();
    cir::PointsToAnalysis pointsTo(root, limits);

    auto opts = remark::RemarkOpts::name("PointsTo").category("points-to");
    if (auto func = dyn_cast<cir::FuncOp>(root))
      opts = opts.function(func.getSymName());
    root->walk([&](cir::LoadOp load) {
      if (isa<cir::PointerType>(load.getType()))
        remark::analysis(load.getLoc(), opts)
            << remark::add("points to {0}", pointsTo.getPointsTo(load.getResult()));
    });
    markAllAnalysesPreserved();
  }
};

} // namespace

namespace cir {
namespace test {
void registerTestCIRPointsToAnalysisPass() {
  PassRegistration<TestCIRPointsToAnalysisPass>();
}
} // namespace test
} // namespace cir
