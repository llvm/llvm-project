//===- TestPDLByteCode.cpp - Test PDLL functionality ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TestOpsPatterns.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/PDLInterp/IR/PDLInterp.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

#include "TestPDLLPatterns.h.inc"

namespace {
/// Native constraint `GetRegion(op: Op, index: Attr) -> Region`: returns region
/// `index` of `op`, and fails if `op` has no such region.
static LogicalResult getRegionConstraint(PatternRewriter &rewriter,
                                         PDLResultList &results,
                                         ArrayRef<PDLValue> args) {
  auto *op = args[0].cast<Operation *>();
  auto index = dyn_cast<IntegerAttr>(args[1].cast<Attribute>());
  if (!index || index.getInt() < 0 ||
      index.getInt() >= static_cast<int64_t>(op->getNumRegions()))
    return failure();
  results.push_back(&op->getRegion(index.getInt()));
  return success();
}

/// Native constraint `GetValueType(v: Value) -> Type`: returns the type of `v`.
static LogicalResult getValueTypeConstraint(PatternRewriter &rewriter,
                                            PDLResultList &results,
                                            ArrayRef<PDLValue> args) {
  results.push_back(args[0].cast<Value>().getType());
  return success();
}

struct TestPDLLPass : public PassWrapper<TestPDLLPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestPDLLPass)

  StringRef getArgument() const final { return "test-pdll-pass"; }
  StringRef getDescription() const final { return "Test PDLL functionality"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<pdl::PDLDialect, pdl_interp::PDLInterpDialect, test::TestDialect>();
  }
  LogicalResult initialize(MLIRContext *ctx) override {
    // Build the pattern set within the `initialize` to avoid recompiling PDL
    // patterns during each `runOnOperation` invocation.
    RewritePatternSet patternList(ctx);
    patternList.getPDLPatterns().registerConstraintFunction(
        "GetRegion", getRegionConstraint);
    patternList.getPDLPatterns().registerConstraintFunction(
        "GetValueType", getValueTypeConstraint);
    populateGeneratedPDLLPatterns(patternList);
    patterns = std::move(patternList);
    return success();
  }

  void runOnOperation() final {
    // Invoke the pattern driver with the provided patterns.
    (void)applyPatternsGreedily(getOperation(), patterns);
  }

  FrozenRewritePatternSet patterns;
};
} // namespace

namespace mlir {
namespace test {
void registerTestPDLLPasses() { PassRegistration<TestPDLLPass>(); }
} // namespace test
} // namespace mlir
