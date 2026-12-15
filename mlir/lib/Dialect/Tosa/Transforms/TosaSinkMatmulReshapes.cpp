//===- TosaSinkMatmulReshapes.cpp - Sink matmul reshapes
//--------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Sink batch-restoring reshapes through elementwise matmul epilogues.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tosa/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Dialect/Tosa/Utils/ConversionUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#define GEN_PASS_DEF_TOSASINKMATMULRESHAPES
#include "mlir/Dialect/Tosa/Transforms/Passes.h.inc"

using namespace mlir;
using namespace mlir::tosa;

namespace {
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

static bool isBatchRestore(tosa::ReshapeOp reshape,
                           RankedTensorType outputType) {
  auto flatType = dyn_cast<RankedTensorType>(reshape.getInput1().getType());
  // Match a flattened matmul result [1, rows, channels]. Require rank 3 as the
  // channel check below and broadcast adaptation in the rewrite assume it.
  return flatType && flatType.hasStaticShape() && outputType.hasStaticShape() &&
         outputType.getRank() >= 2 && reshape.getType() == outputType &&
         !flatType.getEncoding() && !outputType.getEncoding() &&
         flatType.getRank() == 3 && flatType.getDimSize(0) == 1 &&
         flatType != outputType &&
         flatType.getDimSize(2) == outputType.getShape().back() &&
         flatType.getNumElements() == outputType.getNumElements();
}

// Keep a shared flat layout through an elementwise tail, for example:
//
//   Before:                            After:
//   a = matmul(x, w0) [1, B*M, N]      a = matmul(x, w0) [1, B*M, N]
//   b = matmul(x, w1) [1, B*M, N]      b = matmul(x, w1) [1, B*M, N]
//   a = reshape(a)    [B, M, N]        a = relu(a)       [1, B*M, N]
//   b = reshape(b)    [B, M, N]        y = mul(a, b)     [1, B*M, N]
//   a = relu(a)       [B, M, N]        y = reshape(y)    [B, M, N]
//   y = mul(a, b)     [B, M, N]
//
// Unary tails follow the same rule. Other users retain their public views.
static FailureOr<tosa::ReshapeOp>
sinkMatmulReshapes(Operation *op, IRRewriter &rewriter,
                   llvm::SmallDenseSet<Operation *, 16> &restores) {
  if (!isSupportedElementwise(op) || op->getNumResults() != 1)
    return failure();
  auto outputType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!outputType || !outputType.hasStaticShape() ||
      outputType.getNumElements() == 0)
    return failure();

  RankedTensorType flatType;
  for (auto operand : op->getOperands()) {
    if (auto reshape = operand.getDefiningOp<tosa::ReshapeOp>()) {
      if (restores.contains(reshape) && isBatchRestore(reshape, outputType)) {
        flatType = cast<RankedTensorType>(reshape.getInput1().getType());
        break;
      }
    }
  }
  if (!flatType)
    return failure();

  // Plan every operand before changing IR. Full tensors must already have a
  // common flat view; only scalars and channel broadcasts can be reshaped
  // independently without introducing a new boundary on another producer.
  llvm::SmallVector<Value> inputs;
  llvm::SmallVector<llvm::SmallVector<int64_t>> shapes;
  for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
    // MUL's shift and NEGATE's zero points are scalar parameters, not
    // broadcast data operands. Preserve their required rank-one types.
    if (index >= getNumDataOperands(op)) {
      inputs.push_back(operand);
      shapes.emplace_back();
      continue;
    }
    auto type = dyn_cast<RankedTensorType>(operand.getType());
    if (!type || !type.hasStaticShape() || type.getEncoding())
      return failure();
    if (auto reshape = operand.getDefiningOp<tosa::ReshapeOp>()) {
      if (reshape.getType() == outputType &&
          reshape.getInput1().getType() == flatType) {
        inputs.push_back(reshape.getInput1());
        shapes.emplace_back();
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
    inputs.push_back(operand);
    shapes.push_back(std::move(shape));
  }

  llvm::SmallSetVector<Operation *, 4> operandReshapes;
  for (Value operand : op->getOperands())
    if (auto reshape = operand.getDefiningOp<tosa::ReshapeOp>())
      operandReshapes.insert(reshape);

  rewriter.setInsertionPoint(op);
  ImplicitLocOpBuilder builder(op->getLoc(), rewriter);
  IRMapping mapping;
  for (auto [original, input, shape] :
       llvm::zip(op->getOperands(), inputs, shapes)) {
    if (!shape.empty()) {
      auto type = cast<RankedTensorType>(input.getType());
      if (type.getShape() != llvm::ArrayRef<int64_t>(shape))
        input = tosa::ReshapeOp::create(
            rewriter, op->getLoc(), type.clone(shape), input,
            tosa::getTosaConstShape(builder, shape));
    }
    mapping.map(original, input);
  }
  auto *flatOp = rewriter.clone(*op, mapping);
  flatOp->getResult(0).setType(outputType.clone(flatType.getShape()));
  auto restored = tosa::ReshapeOp::create(
      rewriter, op->getLoc(), outputType, flatOp->getResult(0),
      tosa::getTosaConstShape(builder, outputType.getShape()));
  rewriter.replaceOp(op, restored.getResult());
  restores.insert(restored);
  for (Operation *reshape : operandReshapes) {
    if (!reshape->use_empty())
      continue;
    Operation *shape =
        cast<tosa::ReshapeOp>(reshape).getShape().getDefiningOp();
    restores.erase(reshape);
    rewriter.eraseOp(reshape);
    if (shape && shape->use_empty() && isa<tosa::ConstShapeOp>(shape))
      rewriter.eraseOp(shape);
  }
  return restored;
}

struct TosaSinkMatmulReshapes final
    : public tosa::impl::TosaSinkMatmulReshapesBase<TosaSinkMatmulReshapes> {
  using Base::Base;

  void runOnOperation() override {
    llvm::SmallSetVector<Operation *, 16> worklist;
    llvm::SmallDenseSet<Operation *, 16> restores;
    auto enqueueUsers = [&](tosa::ReshapeOp reshape) {
      for (Operation *user : reshape->getUsers())
        if (isSupportedElementwise(user))
          worklist.insert(user);
    };

    // Discover matmul provenance once, including existing flat elementwise
    // tails. Follow only data operands, not MUL/NEGATE's scalar parameters.
    llvm::SmallVector<Value> pending;
    llvm::SmallDenseSet<Value, 16> visited;
    getOperation().walk([&](tosa::MatMulOp matmul) {
      pending.push_back(matmul.getResult());
      visited.insert(matmul.getResult());
    });
    while (!pending.empty()) {
      Value value = pending.pop_back_val();
      for (OpOperand &use : value.getUses()) {
        Operation *user = use.getOwner();
        if (auto reshape = dyn_cast<tosa::ReshapeOp>(user)) {
          auto type = dyn_cast<RankedTensorType>(reshape.getType());
          if (type && isBatchRestore(reshape, type) &&
              restores.insert(reshape).second)
            enqueueUsers(reshape);
          continue;
        }
        if (isSupportedElementwise(user) &&
            use.getOperandNumber() < getNumDataOperands(user) &&
            visited.insert(user->getResult(0)).second)
          pending.push_back(user->getResult(0));
      }
    }

    // Each successful rewrite carries provenance forward to its restoring
    // reshape. Retry a merge when another operand acquires a flat view.
    // Only elementwise consumers are queued, so erasing unused reshapes cannot
    // invalidate worklist entries.
    IRRewriter rewriter(&getContext());
    while (!worklist.empty()) {
      Operation *op = worklist.pop_back_val();
      if (auto restored = sinkMatmulReshapes(op, rewriter, restores);
          succeeded(restored))
        enqueueUsers(*restored);
    }
  }
};
} // namespace
