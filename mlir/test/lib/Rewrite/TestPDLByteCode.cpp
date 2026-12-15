//===- TestPDLByteCode.cpp - Test rewriter bytecode functionality ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/PDLInterp/IR/PDLInterp.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

/// Custom constraint invoked from PDL.
static LogicalResult customSingleEntityConstraint(PatternRewriter &rewriter,
                                                  Operation *rootOp) {
  return success(rootOp->getName().getStringRef() == "test.op");
}
static LogicalResult customMultiEntityConstraint(PatternRewriter &rewriter,
                                                 Operation *root,
                                                 Operation *rootCopy) {
  return customSingleEntityConstraint(rewriter, rootCopy);
}
static LogicalResult customMultiEntityVariadicConstraint(
    PatternRewriter &rewriter, ValueRange operandValues, TypeRange typeValues) {
  if (operandValues.size() != 2 || typeValues.size() != 2)
    return failure();
  return success();
}

// Custom constraint that succeeds if `block` is the only block of `region`.
static LogicalResult customRegionBlockConstraint(PatternRewriter &rewriter,
                                                 Region *region, Block *block) {
  return success(region->hasOneBlock() && &region->front() == block);
}

// Custom constraint that returns the first region and its entry block if both
// exist.
static LogicalResult
customRegionBlockResultConstraint(PatternRewriter &rewriter,
                                  PDLResultList &results,
                                  ArrayRef<PDLValue> args) {
  auto *op = args[0].cast<Operation *>();
  if (op->getNumRegions() == 0 || op->getRegion(0).empty())
    return failure();
  Region &region = op->getRegion(0);
  results.push_back(&region);
  results.push_back(&region.front());
  return success();
}

// Custom constraint that returns a value if the op is named test.success_op
static LogicalResult customValueResultConstraint(PatternRewriter &rewriter,
                                                 PDLResultList &results,
                                                 ArrayRef<PDLValue> args) {
  auto *op = args[0].cast<Operation *>();
  if (op->getName().getStringRef() == "test.success_op") {
    StringAttr customAttr = rewriter.getStringAttr("test.success");
    results.push_back(customAttr);
    return success();
  }
  return failure();
}

// Custom constraint that returns a type if the op is named test.success_op
static LogicalResult customTypeResultConstraint(PatternRewriter &rewriter,
                                                PDLResultList &results,
                                                ArrayRef<PDLValue> args) {
  auto *op = args[0].cast<Operation *>();
  if (op->getName().getStringRef() == "test.success_op") {
    results.push_back(rewriter.getF32Type());
    return success();
  }
  return failure();
}

// Custom constraint that always returns failure
static LogicalResult customConstraintFailure(PatternRewriter & /*rewriter*/,
                                             PDLResultList & /*results*/,
                                             ArrayRef<PDLValue> /*args*/) {
  return failure();
}

// Custom constraint that returns a type range of variable length if the op is
// named test.success_op
static LogicalResult customTypeRangeResultConstraint(PatternRewriter &rewriter,
                                                     PDLResultList &results,
                                                     ArrayRef<PDLValue> args) {
  auto *op = args[0].cast<Operation *>();
  int numTypes = cast<IntegerAttr>(args[1].cast<Attribute>()).getInt();

  if (op->getName().getStringRef() == "test.success_op") {
    SmallVector<Type> types;
    for (int i = 0; i < numTypes; i++) {
      types.push_back(rewriter.getF32Type());
    }
    results.push_back(TypeRange(types));
    return success();
  }
  return failure();
}

// Custom constraint that returns a value range if the op is named
// test.success_op
static LogicalResult customValueRangeResultConstraint(PatternRewriter &rewriter,
                                                      PDLResultList &results,
                                                      ArrayRef<PDLValue> args) {
  auto *op = args[0].cast<Operation *>();
  if (op->getName().getStringRef() == "test.success_op") {
    results.push_back(op->getOperands()); // Returns ValueRange
    return success();
  }
  return failure();
}

// Custom creator invoked from PDL.
static Operation *customCreate(PatternRewriter &rewriter, Operation *op) {
  return rewriter.create(OperationState(op->getLoc(), "test.success"));
}
static auto customVariadicResultCreate(PatternRewriter &rewriter,
                                       Operation *root) {
  return std::make_pair(root->getOperands(), root->getOperands().getTypes());
}
static Type customCreateType(PatternRewriter &rewriter) {
  return rewriter.getF32Type();
}
static std::string customCreateStrAttr(PatternRewriter &rewriter) {
  return "test.str";
}
static Attribute customCreateNullAttr(PatternRewriter &rewriter) {
  return Attribute();
}

/// Custom rewriter invoked from PDL.
static void customRewriter(PatternRewriter &rewriter, Operation *root,
                           Value input) {
  rewriter.create(root->getLoc(), rewriter.getStringAttr("test.success"),
                  input);
  rewriter.eraseOp(root);
}

/// Custom rewriter that creates an operation at the start of `block`, and
/// returns the number of blocks of `region` as an attribute.
static Attribute customBlockRegionRewriter(PatternRewriter &rewriter,
                                           Block *block, Region *region) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(block);
  rewriter.create(OperationState(region->getLoc(), "test.created_in_block"));
  return rewriter.getI64IntegerAttr(region->getBlocks().size());
}

/// Custom rewriter that creates a single-region operation with an entry block
/// and returns both the region and the block.
static std::pair<Region *, Block *>
customRegionBlockCreator(PatternRewriter &rewriter, Operation *op) {
  OperationState state(op->getLoc(), "test.created_region_op");
  state.addRegion();
  Operation *newOp = rewriter.create(state);
  Region *region = &newOp->getRegion(0);
  OpBuilder::InsertionGuard guard(rewriter);
  Block *entry = rewriter.createBlock(region);
  return {region, entry};
}

namespace {
struct TestPDLByteCodePass
    : public PassWrapper<TestPDLByteCodePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestPDLByteCodePass)

  TestPDLByteCodePass() = default;
  TestPDLByteCodePass(const TestPDLByteCodePass &pass) : PassWrapper(pass) {}

  StringRef getArgument() const final { return "test-pdl-bytecode-pass"; }
  StringRef getDescription() const final {
    return "Test PDL ByteCode functionality";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    // Mark the pdl_interp dialect as a dependent. This is needed, because we
    // create ops from that dialect as a part of the PDL-to-PDLInterp lowering.
    registry.insert<pdl_interp::PDLInterpDialect>();
  }
  void runOnOperation() final {
    ModuleOp module = getOperation();

    // The test cases are encompassed via two modules, one containing the
    // patterns and one containing the operations to rewrite.
    ModuleOp patternModule = module.lookupSymbol<ModuleOp>(
        StringAttr::get(module->getContext(), "patterns"));
    ModuleOp irModule = module.lookupSymbol<ModuleOp>(
        StringAttr::get(module->getContext(), "ir"));
    if (!patternModule || !irModule)
      return;

    RewritePatternSet patternList(module->getContext());

    // Register ahead of time to test when functions are registered without a
    // pattern.
    patternList.getPDLPatterns().registerConstraintFunction(
        "multi_entity_constraint", customMultiEntityConstraint);
    patternList.getPDLPatterns().registerConstraintFunction(
        "single_entity_constraint", customSingleEntityConstraint);

    // Process the pattern module.
    patternModule.getOperation()->remove();
    PDLPatternModule pdlPattern(patternModule);

    // Note: This constraint was already registered, but we re-register here to
    // ensure that duplication registration is allowed (the duplicate mapping
    // will be ignored). This tests that we support separating the registration
    // of library functions from the construction of patterns, and also that we
    // allow multiple patterns to depend on the same library functions (without
    // asserting/crashing).
    pdlPattern.registerConstraintFunction("multi_entity_constraint",
                                          customMultiEntityConstraint);
    pdlPattern.registerConstraintFunction("multi_entity_var_constraint",
                                          customMultiEntityVariadicConstraint);
    pdlPattern.registerConstraintFunction("op_constr_return_attr",
                                          customValueResultConstraint);
    pdlPattern.registerConstraintFunction("op_constr_return_type",
                                          customTypeResultConstraint);
    pdlPattern.registerConstraintFunction("op_multiple_returns_failure",
                                          customConstraintFailure);
    pdlPattern.registerConstraintFunction("op_constr_return_type_range",
                                          customTypeRangeResultConstraint);
    pdlPattern.registerConstraintFunction("op_constr_return_value_range",
                                          customValueRangeResultConstraint);
    pdlPattern.registerConstraintFunction("region_block_constraint",
                                          customRegionBlockConstraint);
    pdlPattern.registerConstraintFunction("op_constr_return_region_block",
                                          customRegionBlockResultConstraint);
    pdlPattern.registerRewriteFunction("creator", customCreate);
    pdlPattern.registerRewriteFunction("var_creator",
                                       customVariadicResultCreate);
    pdlPattern.registerRewriteFunction("type_creator", customCreateType);
    pdlPattern.registerRewriteFunction("str_creator", customCreateStrAttr);
    pdlPattern.registerRewriteFunction("null_attr_creator",
                                       customCreateNullAttr);
    pdlPattern.registerRewriteFunction("rewriter", customRewriter);
    pdlPattern.registerRewriteFunction("block_region_rewriter",
                                       customBlockRegionRewriter);
    pdlPattern.registerRewriteFunction("region_block_creator",
                                       customRegionBlockCreator);
    patternList.add(std::move(pdlPattern));

    // Invoke the pattern driver with the provided patterns.
    if (!useConversion) {
      (void)applyPatternsGreedily(irModule.getBodyRegion(),
                                  std::move(patternList));
      return;
    }

    // Use a dialect conversion, which can recover from failed rewrites, to
    // legalize operations marked with `test.illegal`.
    ConversionTarget target(getContext());
    target.markUnknownOpDynamicallyLegal(
        [](Operation *op) { return !op->hasAttr("test.illegal"); });
    (void)applyPartialConversion(irModule, target, std::move(patternList));
  }

  Option<bool> useConversion{
      *this, "use-conversion",
      llvm::cl::desc("Apply the patterns with a partial dialect conversion "
                     "instead of the greedy driver"),
      llvm::cl::init(false)};
};
} // namespace

namespace mlir {
namespace test {
void registerTestPDLByteCodePass() { PassRegistration<TestPDLByteCodePass>(); }
} // namespace test
} // namespace mlir
