//===- Simplify.cpp - Shard Simplify ----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Shard/Transforms/Simplify.h"
#include "TransformsDetail.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Shard/IR/ShardDialect.h"
#include "mlir/Dialect/Shard/IR/ShardOps.h"
#include "mlir/Dialect/Shard/Transforms/Passes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <numeric>
#include <type_traits>

namespace mlir {
namespace shard {

#define GEN_PASS_DEF_SHARDSIMPLIFY
#include "mlir/Dialect/Shard/Transforms/Passes.h.inc"

namespace {

template <typename LhsOp, typename RhsOp>
static bool haveSameGridAndGridAxes(LhsOp lhsOp, RhsOp rhsOp) {
  return lhsOp.getGrid() == rhsOp.getGrid() &&
         lhsOp.getGridAxes() == rhsOp.getGridAxes();
}

static bool isAllGatherAllSliceFoldable(AllGatherOp gatherOp,
                                        AllSliceOp sliceOp) {
  return haveSameGridAndGridAxes(gatherOp, sliceOp) &&
         gatherOp.getGatherAxis() == sliceOp.getSliceAxis();
}

// An all_gather replicates its result across all devices of the group defined
// by its grid and grid axes, so a value it produces is replicated over that
// group.
static bool isReplicatedOverGroup(Value value, AllGatherOp withinGroup) {
  auto sourceGather = value.getDefiningOp<AllGatherOp>();
  return sourceGather && haveSameGridAndGridAxes(sourceGather, withinGroup);
}

template <typename OuterOp, typename InnerOp>
static LogicalResult foldAllGatherAllSlice(OuterOp outerOp, InnerOp innerOp,
                                           PatternRewriter &rewriter) {
  if (!innerOp)
    return failure();

  AllGatherOp gatherOp;
  AllSliceOp sliceOp;
  if constexpr (std::is_same_v<OuterOp, AllGatherOp>) {
    gatherOp = outerOp;
    sliceOp = innerOp;
  } else {
    gatherOp = innerOp;
    sliceOp = outerOp;
  }

  if (!isAllGatherAllSliceFoldable(gatherOp, sliceOp))
    return failure();

  // all_slice performs no communication: it crops each device's own local data
  // to the slice for its in-group index. So all_gather(all_slice(x)) returns x
  // only when x is replicated over the group, which an all_gather on the same
  // grid and grid axes establishes. The other direction holds for any x.
  if constexpr (std::is_same_v<OuterOp, AllGatherOp>) {
    if (!isReplicatedOverGroup(sliceOp.getInput(), gatherOp))
      return failure();
  }

  // The outer op is replaced by the input of the inner one, so their types must
  // agree. The op verifiers only constrain a result dimension that is static,
  // so a dynamic dimension can leave the two types unequal even for a legal op.
  if (outerOp.getResult().getType() != innerOp.getInput().getType())
    return failure();

  rewriter.replaceOp(outerOp, innerOp.getInput());
  return success();
}

// This folding can not be done with an operation's fold method or
// DialectFoldInterface, because it needs a SymbolTableCollection to cache the
// symbol tables.
// We can't use DialectFoldInterface since the cache may be invalidated by some
// pass changing the referenced GridOp ops.
struct GridShapeFolder
    : OpRewritePatternWithSymbolTableCollection<GridShapeOp> {
  using OpRewritePatternWithSymbolTableCollection::
      OpRewritePatternWithSymbolTableCollection;
  LogicalResult matchAndRewrite(GridShapeOp op,
                                PatternRewriter &rewriter) const override {
    ImplicitLocOpBuilder builder(op->getLoc(), rewriter);
    GridOp grid = symbolTableCollection.lookupNearestSymbolFrom<shard::GridOp>(
        op.getOperation(), op.getGridAttr());
    if (!grid) {
      return failure();
    }
    ArrayRef<GridAxis> opGridAxes = op.getAxes();
    SmallVector<GridAxis> opAxesIota;
    if (opGridAxes.empty()) {
      opAxesIota.resize(grid.getRank());
      std::iota(opAxesIota.begin(), opAxesIota.end(), 0);
      opGridAxes = opAxesIota;
    }
    if (llvm::all_of(opGridAxes, [&grid](GridAxis axis) {
          return ShapedType::isDynamic(grid.getShape()[axis]);
        })) {
      // All grid dimensions are dynamic. Nothing to fold.
      return failure();
    }

    SmallVector<Value> newResults(op->getResults().size());
    SmallVector<GridAxis> newShapeOpGridAxes;
    SmallVector<size_t> newToOldResultsIndexMap;

    for (size_t i = 0; i < opGridAxes.size(); ++i) {
      auto gridAxisSize = grid.getShape()[opGridAxes[i]];
      if (ShapedType::isDynamic(gridAxisSize)) {
        newToOldResultsIndexMap.push_back(i);
        newShapeOpGridAxes.push_back(opGridAxes[i]);
      } else {
        // Fold static grid axes.
        newResults[i] = arith::ConstantOp::create(
            builder, builder.getIndexAttr(gridAxisSize));
      }
    }

    // Leave only the dynamic grid axes to be queried.
    if (!newShapeOpGridAxes.empty()) {
      GridShapeOp newShapeOp =
          GridShapeOp::create(builder, grid.getSymName(), newShapeOpGridAxes);
      for (size_t i = 0; i < newShapeOp->getResults().size(); ++i) {
        newResults[newToOldResultsIndexMap[i]] = newShapeOp->getResults()[i];
      }
    }
    rewriter.replaceOp(op, newResults);

    return success();
  }
};

// Simplify AllSliceOp(AllReduceOp) -> ReduceScatterOp when both ops share the
// same grid and grid_axes.
//
// AllReduceOp performs an element-wise reduction across all devices in the
// group, and AllSliceOp then slices (scatters) the result along a tensor
// dimension. This is exactly what ReduceScatterOp does in a single collective.
//
// With a ring algorithm over N ranks and M elements:
//   AllReduce:      2*(N-1) steps of M/N each  =>  ~2M total data transferred
//   AllSlice:       local slice, no communication
//   ReduceScatter:  (N-1) steps of M/N each    =>  ~M total data transferred
// So this fusion roughly halves the communication volume.
//
// Memory-wise, AllReduce produces a full-sized M-element result that the
// subsequent AllSlice must keep alive until the slice is taken. ReduceScatter
// only materializes the M/N-element local slice, reducing peak memory by
// a factor of N.
struct AllReduceAllSliceSimplification : OpRewritePattern<AllSliceOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(AllSliceOp sliceOp,
                                PatternRewriter &rewriter) const override {
    // Check if the input to AllSliceOp is produced by an AllReduceOp.
    auto reduceOp = sliceOp.getInput().getDefiningOp<AllReduceOp>();
    if (!reduceOp || !reduceOp->hasOneUse())
      return failure();

    // Both ops must operate on the same grid and grid axes.
    if (!haveSameGridAndGridAxes(reduceOp, sliceOp))
      return failure();

    // Replace with a single ReduceScatterOp.
    rewriter.replaceOpWithNewOp<ReduceScatterOp>(
        sliceOp, sliceOp.getResult().getType(), sliceOp.getGridAttr(),
        sliceOp.getGridAxesAttr(), reduceOp.getInput(),
        reduceOp.getReductionAttr(), sliceOp.getSliceAxisAttr());

    return success();
  }
};

// Simplify all_slice(all_gather(x)) and all_gather(all_slice(x)) to x when both
// ops share grid, grid_axes, and axis. The second one additionally needs x to
// be replicated over the group, see foldAllGatherAllSlice.
template <typename OuterOp, typename InnerOp>
struct AllGatherAllSliceSimplification : OpRewritePattern<OuterOp> {
  using OpRewritePattern<OuterOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(OuterOp outerOp,
                                PatternRewriter &rewriter) const override {
    auto innerOp = outerOp.getInput().template getDefiningOp<InnerOp>();
    return foldAllGatherAllSlice(outerOp, innerOp, rewriter);
  }
};

} // namespace

void populateSimplifyPatterns(RewritePatternSet &patterns,
                              SymbolTableCollection &symbolTableCollection) {
  populateAllReduceEndomorphismSimplifyPatterns<arith::AddFOp>(
      patterns, ReductionKind::Sum);
  populateAllReduceEndomorphismSimplifyPatterns<arith::AddIOp>(
      patterns, ReductionKind::Sum);

  // arith.minui and arith.maxui are deliberately not registered: a reduction
  // of `min`/`max` lowers to MPI_MIN/MPI_MAX, which compare i32 as signed, so
  // the unsigned combiners are not the reduction's own operator.
  populateAllReduceEndomorphismSimplifyPatterns<arith::MinimumFOp>(
      patterns, ReductionKind::Min);
  populateAllReduceEndomorphismSimplifyPatterns<arith::MinSIOp>(
      patterns, ReductionKind::Min);

  populateAllReduceEndomorphismSimplifyPatterns<arith::MaximumFOp>(
      patterns, ReductionKind::Max);
  populateAllReduceEndomorphismSimplifyPatterns<arith::MaxSIOp>(
      patterns, ReductionKind::Max);

  // Both directions are registered, but all_gather(all_slice(x)) only folds
  // when foldAllGatherAllSlice can prove x to be replicated over the group.
  patterns.add<AllReduceAllSliceSimplification,
               AllGatherAllSliceSimplification<AllSliceOp, AllGatherOp>,
               AllGatherAllSliceSimplification<AllGatherOp, AllSliceOp>>(
      patterns.getContext());

  // TODO: add simplify patterns for all-gather and other collectives.

  populateFoldingPatterns(patterns, symbolTableCollection);
}

void populateFoldingPatterns(RewritePatternSet &patterns,
                             SymbolTableCollection &symbolTableCollection) {
  patterns.add<GridShapeFolder>(symbolTableCollection, patterns.getContext());
}

namespace {

struct ShardSimplifyPass : public impl::ShardSimplifyBase<ShardSimplifyPass> {

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    SymbolTableCollection symbolTableCollection;
    populateSimplifyPatterns(patterns, symbolTableCollection);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

} // namespace shard
} // namespace mlir
