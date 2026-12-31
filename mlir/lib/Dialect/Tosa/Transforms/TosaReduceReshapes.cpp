//===- TosaReduceReshapes.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tosa/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tosa/Utils/ConversionUtils.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#define GEN_PASS_DEF_TOSAREDUCERESHAPES
#include "mlir/Dialect/Tosa/Transforms/Passes.h.inc"

using namespace mlir;
using namespace mlir::tosa;

namespace {
/// Computes a higher-rank operand shape that preserves broadcasting.
///
/// For example, expanding an operator result from [6, 4] to [2, 3, 4] gives
/// the reassociation {{0, 1}, {2}}. An operand with shape [6, 4] expands to
/// [2, 3, 4] because both of its dimensions match the source shape. A broadcast
/// operand with shape [1, 4] instead expands to [1, 1, 4]: the source dimension
/// of size 6 is split into two unit dimensions so that the operand continues to
/// broadcast over the corresponding target dimensions of sizes 2 and 3.
///
/// An operand dimension must therefore either match its source dimension or be
/// one. Any other dimension is incompatible with the source result shape.
static FailureOr<SmallVector<int64_t>> getExpandedBroadcastShape(
    RankedTensorType operandType, RankedTensorType sourceType,
    RankedTensorType targetType, ArrayRef<ReassociationIndices> reassociation) {
  SmallVector<int64_t> expandedShape;
  // A scalar has no source dimensions, so the loop below would leave its
  // operand scalar. Use the target shape to match the replacement op's rank.
  if (sourceType.getRank() == 0) {
    return SmallVector<int64_t>(targetType.getShape());
  }

  for (auto [sourceIndex, targetIndices] : llvm::enumerate(reassociation)) {
    if (operandType.getDimSize(sourceIndex) ==
        sourceType.getDimSize(sourceIndex)) {
      for (int64_t targetIndex : targetIndices) {
        expandedShape.push_back(targetType.getDimSize(targetIndex));
      }
    } else if (operandType.getDimSize(sourceIndex) == 1) {
      expandedShape.append(targetIndices.size(), 1);
    } else {
      return failure();
    }
  }
  return expandedShape;
}

static bool isSupportedProducer(Operation *op) {
  bool preservesRank = op->hasTrait<OpTrait::SameOperandsAndResultRank>() ||
                       op->hasTrait<OpTrait::SameOperandsAndResultShape>();

  bool isSupportedCast = false;
  if (auto castOp = dyn_cast<tosa::CastOp>(op)) {
    // Only ordinary scalar casts are independent of the tensor shape.
    auto inputType = cast<ShapedType>(castOp.getInput().getType());
    auto outputType = cast<ShapedType>(castOp.getOutput().getType());
    isSupportedCast = inputType.getElementType().isIntOrIndexOrFloat() &&
                      outputType.getElementType().isIntOrIndexOrFloat();
  }

  return preservesRank &&
         (isSupportedCast ||
          op->hasTrait<OpTrait::tosa::TosaElementwiseOperator>());
}

/// Whether reshaping `operand` avoids leaving an additional reshape. An
/// existing reshape must have one use so that it can be removed after the
/// inserted reshape folds. Match the constant cases handled by ReshapeOp::fold.
static bool canFoldOperandReshape(Value operand, RankedTensorType operandType) {
  if (isa_and_nonnull<tosa::ReshapeOp>(operand.getDefiningOp())) {
    return operand.hasOneUse();
  }

  auto constOp = operand.getDefiningOp<tosa::ConstOp>();
  if (!constOp || !operandType.getElementType().isIntOrIndexOrFloat()) {
    return false;
  }

  ElementsAttr values = constOp.getValues();
  if (isa<DenseResourceElementsAttr>(values)) {
    return true;
  }
  auto denseValues = dyn_cast<DenseElementsAttr>(values);
  return denseValues && (denseValues.isSplat() || operand.hasOneUse());
}

struct PropagateExpandingReshape : public OpRewritePattern<tosa::ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tosa::ReshapeOp reshape,
                                PatternRewriter &rewriter) const override {
    if (!reshape.getInput1().hasOneUse()) {
      return failure();
    }

    Operation *op = reshape.getInput1().getDefiningOp();
    if (!op || !isSupportedProducer(op) || op->getNumResults() != 1) {
      return failure();
    }

    auto sourceType = dyn_cast<RankedTensorType>(reshape.getInput1().getType());
    auto targetType = dyn_cast<RankedTensorType>(reshape.getOutput().getType());
    if (!sourceType || !targetType || !sourceType.hasStaticShape() ||
        !targetType.hasStaticShape() ||
        targetType.getRank() <= sourceType.getRank()) {
      return failure();
    }

    auto reassociation =
        getReassociationIndicesForReshape(sourceType, targetType);
    if (!reassociation) {
      return failure();
    }

    unsigned nonFoldableOperands = 0;
    SmallVector<RankedTensorType> expandedTypes;
    for (Value operand : op->getOperands()) {
      auto operandType = dyn_cast<RankedTensorType>(operand.getType());
      if (!operandType || !operandType.hasStaticShape()) {
        return failure();
      }
      if (!canFoldOperandReshape(operand, operandType) &&
          ++nonFoldableOperands > 1) {
        return failure();
      }
      FailureOr<SmallVector<int64_t>> expandedShape = getExpandedBroadcastShape(
          operandType, sourceType, targetType, *reassociation);
      if (failed(expandedShape)) {
        return failure();
      }
      expandedTypes.push_back(operandType.clone(*expandedShape));
    }

    SmallVector<Value> expandedOperands;
    for (auto [operand, expandedType] :
         llvm::zip_equal(op->getOperands(), expandedTypes)) {
      Value shape =
          getTosaConstShape(rewriter, op->getLoc(), expandedType.getShape());
      expandedOperands.push_back(tosa::ReshapeOp::create(
          rewriter, op->getLoc(), expandedType, operand, shape));
    }

    Value expandedResult =
        rewriter
            .create(op->getLoc(), op->getName().getIdentifier(),
                    expandedOperands, targetType, op->getAttrs())
            ->getResult(0);
    rewriter.replaceOp(reshape, expandedResult);
    rewriter.eraseOp(op);
    return success();
  }
};

// These operations are independent of tensor coordinates. In particular, do
// not include reductions, transposes, or operations with per-axis parameters.
static bool isSupportedElementwise(Operation *op) {
  return isa<tosa::ClampOp, tosa::AbsOp, tosa::NegateOp, tosa::SigmoidOp,
             tosa::TanhOp, tosa::ErfOp, tosa::ExpOp, tosa::LogOp,
             tosa::ReciprocalOp, tosa::RsqrtOp, tosa::CeilOp, tosa::FloorOp,
             tosa::SinOp, tosa::CosOp, tosa::AddOp, tosa::SubOp, tosa::MulOp,
             tosa::MaximumOp, tosa::MinimumOp, tosa::PowOp>(op);
}

/// MUL's shift and NEGATE's zero points are scalar parameters, rather than
/// broadcast data operands. All other supported operands are data tensors.
static unsigned getNumDataOperands(Operation *op) {
  if (isa<tosa::MulOp>(op))
    return 2;
  if (isa<tosa::NegateOp>(op))
    return 1;
  return op->getNumOperands();
}

static bool isBatchRestore(tosa::ReshapeOp reshape) {
  auto outputType = dyn_cast<RankedTensorType>(reshape.getType());
  auto flatType = dyn_cast<RankedTensorType>(reshape.getInput1().getType());
  // Match a flattened matmul result [1, rows, channels]. Require rank 3 as the
  // channel check below and broadcast adaptation in the rewrite assume it.
  return flatType && outputType && flatType.hasStaticShape() &&
         outputType.hasStaticShape() && outputType.getRank() >= 2 &&
         !flatType.getEncoding() && !outputType.getEncoding() &&
         flatType.getRank() == 3 && flatType.getDimSize(0) == 1 &&
         flatType != outputType &&
         flatType.getDimSize(2) == outputType.getShape().back() &&
         flatType.getNumElements() == outputType.getNumElements();
}

// Keep elementwise matmul epilogues flat, restoring the original shape only
// for consumers that still need it.
static FailureOr<tosa::ReshapeOp>
sinkMatmulReshapesThroughOp(Operation *op, IRRewriter &rewriter,
                            llvm::SmallDenseSet<Operation *, 16> &restores) {
  if (!isSupportedElementwise(op) || op->getNumResults() != 1)
    return failure();
  auto outputType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!outputType || !outputType.hasStaticShape() ||
      outputType.getNumElements() == 0)
    return failure();

  tosa::ReshapeOp anchor;
  for (auto operand : op->getOperands()) {
    if (auto reshape = operand.getDefiningOp<tosa::ReshapeOp>()) {
      if (restores.contains(reshape) && reshape.getType() == outputType) {
        anchor = reshape;
        break;
      }
    }
  }
  if (!anchor)
    return failure();
  auto flatType = cast<RankedTensorType>(anchor.getInput1().getType());

  // Plan every operand before changing IR. Full tensors must already have a
  // common flat view; only scalars and channel broadcasts can be reshaped
  // independently without introducing a new boundary on another producer.
  SmallVector<Value> inputs(op->getOperands());
  SmallVector<RankedTensorType> inputTypes;
  llvm::SmallSetVector<Operation *, 4> operandReshapes;
  for (auto [index, operand] :
       llvm::enumerate(op->getOperands().take_front(getNumDataOperands(op)))) {
    auto type = dyn_cast<RankedTensorType>(operand.getType());
    if (!type || !type.hasStaticShape() || type.getEncoding())
      return failure();
    if (auto reshape = operand.getDefiningOp<tosa::ReshapeOp>()) {
      if (reshape.getType() == outputType &&
          reshape.getInput1().getType() == flatType) {
        inputs[index] = reshape.getInput1();
        inputTypes.push_back(flatType);
        operandReshapes.insert(reshape);
        continue;
      }
    }
    if (type.getRank() > outputType.getRank() || type.getNumElements() == 0)
      return failure();
    // A single-element operand broadcasts over all flat rows and channels
    // as [1, 1, 1], regardless of its original rank.
    llvm::SmallVector<int64_t> shape(3, 1);
    if (type.getNumElements() != 1) {
      // Otherwise accept only a channel broadcast: the last dimension must
      // match N, and total elements == N means all leading dimensions are 1.
      // Batch/row-dependent operands cannot be mapped to [1, 1, N] safely.
      if (type.getRank() == 0 ||
          type.getShape().back() != outputType.getShape().back() ||
          type.getNumElements() != type.getShape().back())
        return failure();
      shape.back() = type.getShape().back();
    }
    inputTypes.push_back(type.clone(shape));
  }

  rewriter.setInsertionPoint(op);
  ImplicitLocOpBuilder builder(op->getLoc(), rewriter);
  for (auto [input, type] : llvm::zip(inputs, inputTypes)) {
    if (input.getType() != type)
      input = tosa::ReshapeOp::create(
          rewriter, op->getLoc(), type, input,
          tosa::getTosaConstShape(builder, type.getShape()));
  }
  Value result = op->getResult(0);
  rewriter.modifyOpInPlace(op, [&] {
    op->setOperands(inputs);
    result.setType(outputType.clone(flatType.getShape()));
  });
  rewriter.setInsertionPointAfter(op);
  auto restored = tosa::ReshapeOp::create(rewriter, op->getLoc(), outputType,
                                          result, anchor.getShape());
  rewriter.replaceAllUsesExcept(result, restored.getResult(), restored);
  restores.insert(restored);
  for (Operation *reshape : operandReshapes) {
    if (reshape->use_empty()) {
      restores.erase(reshape);
      rewriter.eraseOp(reshape);
    }
  }
  return restored;
}

static void sinkMatmulReshapes(func::FuncOp func) {
  llvm::SmallSetVector<Operation *, 16> worklist;
  llvm::SmallDenseSet<Operation *, 16> restores;
  auto enqueueUsers = [&](tosa::ReshapeOp reshape) {
    for (Operation *user : reshape->getUsers())
      if (isSupportedElementwise(user))
        worklist.insert(user);
  };

  // Discover matmul provenance once, including existing flat elementwise
  // tails. Follow only data operands, not MUL/NEGATE's scalar parameters.
  llvm::SmallSetVector<Value, 16> flatValues;
  func.walk(
      [&](tosa::MatMulOp matmul) { flatValues.insert(matmul.getResult()); });
  for (size_t i = 0; i < flatValues.size(); ++i) {
    Value value = flatValues[i];
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (auto reshape = dyn_cast<tosa::ReshapeOp>(user)) {
        if (isBatchRestore(reshape) && restores.insert(reshape).second)
          enqueueUsers(reshape);
        continue;
      }
      if (isSupportedElementwise(user) &&
          use.getOperandNumber() < getNumDataOperands(user))
        flatValues.insert(user->getResult(0));
    }
  }

  // Each successful rewrite carries provenance forward to its restoring
  // reshape. Retry a merge when another operand acquires a flat view.
  // Only elementwise consumers are queued, so erasing unused reshapes cannot
  // invalidate worklist entries.
  IRRewriter rewriter(func.getContext());
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (auto restored = sinkMatmulReshapesThroughOp(op, rewriter, restores);
        succeeded(restored))
      enqueueUsers(*restored);
  }
}

struct TosaReduceReshapes final
    : public tosa::impl::TosaReduceReshapesBase<TosaReduceReshapes> {
  using Base::Base;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<PropagateExpandingReshape>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // Run the opposite propagation direction only after backward reduction
    // converges, so the two phases cannot undo each other indefinitely.
    if (preferFlatMatmulEpilogues)
      sinkMatmulReshapes(getOperation());
  }
};
} // namespace
