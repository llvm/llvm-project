//===- ShardingInterfaceImpl.cpp - Tosa sharding models -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tosa/Extensions/ShardingInterfaceImpl.h"
#include "mlir/Dialect/Shard/IR/ShardOps.h"
#include "mlir/Dialect/Shard/Interfaces/ShardingInterface.h"
#include "mlir/Dialect/Shard/Interfaces/ShardingInterfaceImpl.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/DialectRegistry.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tosa-sharding-impl"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE << "]: ")

using namespace mlir;
using namespace mlir::tosa;
using namespace mlir::shard;

static bool isFullReplicationOrNull(Sharding sharding) {
  return !sharding || isFullReplication(sharding);
}

// The grid axes that dimension `dim` of a tensor with `sharding` is split
// over.
static ArrayRef<GridAxis> getSplitAxes(Sharding sharding, unsigned dim) {
  if (!sharding || dim >= sharding.getSplitAxes().size())
    return {};
  return sharding.getSplitAxes()[dim].asArrayRef();
}

namespace {
// For an output of rank R, use R parallel loops followed by one reduction
// loop. Right align the input batch dimensions with the output batch loops and
// map A[..., H, C] to [..., d(R-2), d(R)]. MATMUL maps B[..., C, W] to
// [..., d(R), d(R-1)], while MATMUL_T maps B[..., W, C] to
// [..., d(R-1), d(R)].
template <typename OpType, bool TransposeB>
struct MatMulSharding : public ShardingInterface::ExternalModel<
                            MatMulSharding<OpType, TransposeB>, OpType> {
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    auto tensorType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!tensorType)
      return {};

    SmallVector<utils::IteratorType> types(tensorType.getRank() + 1,
                                           utils::IteratorType::parallel);
    types[tensorType.getRank()] = utils::IteratorType::reduction;
    return types;
  }

  SmallVector<ReductionKind>
  getReductionLoopIteratorKinds(Operation *op) const {
    return SmallVector<ReductionKind>(1, ReductionKind::Sum);
  }

  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    auto aType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto bType = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
    auto outputType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!aType || !bType || !outputType || aType.getRank() < 2 ||
        bType.getRank() < 2 || outputType.getRank() < aType.getRank() ||
        outputType.getRank() < bType.getRank())
      return {};

    MLIRContext *ctx = op->getContext();
    const int64_t outputRank = outputType.getRank();
    const int64_t loopRank = outputRank + 1;
    const int64_t reductionLoop = outputRank;

    auto getOperandMap = [&](RankedTensorType operandType, bool isB) {
      const int64_t operandRank = operandType.getRank();
      const int64_t operandBatchRank = operandRank - 2;
      const int64_t batchRankDiff = outputRank - operandRank;
      SmallVector<AffineExpr> results;
      results.reserve(operandRank);
      for (int64_t i = 0; i < operandBatchRank; ++i) {
        // A statically sized batch dimension of one is broadcast and must
        // remain replicated rather than inherit the corresponding sharding.
        if (operandType.getDimSize(i) == 1)
          results.push_back(getAffineConstantExpr(0, ctx));
        else
          results.push_back(getAffineDimExpr(batchRankDiff + i, ctx));
      }
      if (isB) {
        if constexpr (TransposeB) {
          results.push_back(getAffineDimExpr(outputRank - 1, ctx));
          results.push_back(getAffineDimExpr(reductionLoop, ctx));
        } else {
          results.push_back(getAffineDimExpr(reductionLoop, ctx));
          results.push_back(getAffineDimExpr(outputRank - 1, ctx));
        }
      } else {
        results.push_back(getAffineDimExpr(outputRank - 2, ctx));
        results.push_back(getAffineDimExpr(reductionLoop, ctx));
      }
      return AffineMap::get(loopRank, 0, results, ctx);
    };

    SmallVector<unsigned> outputTargets;
    outputTargets.reserve(outputRank);
    for (int64_t i = 0; i < outputRank; ++i)
      outputTargets.push_back(i);

    SmallVector<AffineMap> maps;
    maps.push_back(getOperandMap(aType, /*isB=*/false));
    maps.push_back(getOperandMap(bType, /*isB=*/true));
    maps.push_back(AffineMap::get(loopRank, 0, {}, ctx));
    maps.push_back(AffineMap::get(loopRank, 0, {}, ctx));
    maps.push_back(
        AffineMap::getMultiDimMapWithTargets(loopRank, outputTargets, ctx));
    return maps;
  }

  FailureOr<ShardingOption>
  getShardingOption(Operation *op, ArrayRef<Sharding> operandShardings,
                    ArrayRef<Sharding> resultShardings) const {
    // Decline propagation for unsupported operand or result shapes.
    if (getIndexingMaps(op).empty())
      return ShardingOption::makeEmpty();
    FailureOr<ShardingOption> shardingOption =
        shard::detail::defaultGetShardingOption(op, operandShardings,
                                                resultShardings);
    if (failed(shardingOption) || shardingOption->empty)
      return shardingOption;

    auto aType = cast<RankedTensorType>(op->getOperand(0).getType());
    auto bType = cast<RankedTensorType>(op->getOperand(1).getType());
    const int64_t outputRank =
        cast<RankedTensorType>(op->getResult(0).getType()).getRank();
    auto getAlignedBatchDim = [&](RankedTensorType operandType,
                                  int64_t outputDim) {
      const int64_t operandDim =
          outputDim - (outputRank - operandType.getRank());
      return operandDim < 0 ? 1 : operandType.getDimSize(operandDim);
    };
    for (int64_t i = 0; i < outputRank - 2; ++i) {
      if (static_cast<size_t>(i) >= shardingOption->shardingArray.size() ||
          shardingOption->shardingArray[i].empty())
        continue;

      const int64_t aDim = getAlignedBatchDim(aType, i);
      const int64_t bDim = getAlignedBatchDim(bType, i);
      // A dynamic batch dimension may broadcast unless the other operand is
      // known to be a singleton. This only matters when the batch loop is
      // split.
      if ((ShapedType::isDynamic(aDim) && bDim != 1) ||
          (ShapedType::isDynamic(bDim) && aDim != 1)) {
        LLVM_DEBUG(DBGS() << "cannot shard batch dimension " << i
                          << ": its broadcast behavior is dynamic\n");
        return failure();
      }
    }
    return shardingOption;
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<Sharding> operandShardings,
                          ArrayRef<Sharding> resultShardings,
                          IRMapping &partitionMap,
                          SymbolTableCollection &symbolTable,
                          OpBuilder &builder) const {
    if (llvm::all_of(operandShardings, isFullReplicationOrNull) &&
        llvm::all_of(resultShardings, isFullReplicationOrNull)) {
      partitionFullyReplicatedOperation(*op, partitionedOperands,
                                        operandShardings, resultShardings,
                                        partitionMap, symbolTable, builder);
      return success();
    }

    SmallVector<AffineMap> maps = getIndexingMaps(op);
    if (maps.empty())
      return op->emitOpError()
             << "cannot be partitioned with these operand and result shapes";

    // Every tensor that indexes a loop must be split over the same grid axes
    // along it. A broadcast batch dimension has a constant index and indexes
    // no loop.
    SmallVector<std::optional<SmallVector<GridAxis>>> loopGridAxes(
        maps.front().getNumDims());
    for (auto [sharding, map] : llvm::zip_equal(
             llvm::concat<const Sharding>(operandShardings, resultShardings),
             maps)) {
      for (auto [dim, expr] : llvm::enumerate(map.getResults())) {
        auto dimExpr = dyn_cast<AffineDimExpr>(expr);
        if (!dimExpr)
          continue;
        ArrayRef<GridAxis> axes = getSplitAxes(sharding, dim);
        std::optional<SmallVector<GridAxis>> &loopAxes =
            loopGridAxes[dimExpr.getPosition()];
        if (!loopAxes)
          loopAxes = llvm::to_vector(axes);
        else if (!llvm::equal(*loopAxes, axes))
          return op->emitOpError()
                 << "operands and result must be split over the same grid "
                    "axes along each dimension of the matmul";
      }
    }

    // Splits of the batch, H and W dimensions only give each device a smaller
    // local matmul.
    partitionTriviallyShardableOperation(*op, partitionedOperands,
                                         operandShardings, resultShardings,
                                         partitionMap, symbolTable, builder);
    // The reduction loop over C is the last one.
    if (!loopGridAxes.back() || loopGridAxes.back()->empty())
      return success();

    // With C split, each device computes a partial sum over its slice of C,
    // so the partial results are summed over the grid axes of C. C is split
    // only through an operand sharding, so one of them is set.
    StringRef grid = operandShardings[0] ? operandShardings[0].getGrid()
                                         : operandShardings[1].getGrid();
    Value result = op->getResult(0);
    Value reduced =
        AllReduceOp::create(builder, op->getLoc(), partitionMap.lookup(result),
                            grid, *loopGridAxes.back(), ReductionKind::Sum);
    partitionMap.map(result, reduced);
    return success();
  }
};

using MatMulOpSharding = MatMulSharding<MatMulOp, /*TransposeB=*/false>;
using MatMulTOpSharding = MatMulSharding<MatMulTOp, /*TransposeB=*/true>;

struct NegateOpSharding
    : public ShardingInterface::ExternalModel<NegateOpSharding, NegateOp> {
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    Value val = op->getOperand(0);
    auto type = dyn_cast<RankedTensorType>(val.getType());
    if (!type)
      return {};
    SmallVector<utils::IteratorType> types(type.getRank(),
                                           utils::IteratorType::parallel);
    return types;
  }

  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    MLIRContext *ctx = op->getContext();
    Value val = op->getOperand(0);
    auto type = dyn_cast<RankedTensorType>(val.getType());
    if (!type)
      return {};
    int64_t rank = type.getRank();
    SmallVector<AffineMap> maps = {
        AffineMap::getMultiDimIdentityMap(rank, ctx),
        AffineMap::get(0, 0, {}, ctx), AffineMap::get(0, 0, {}, ctx),
        AffineMap::getMultiDimIdentityMap(rank, ctx)};
    return maps;
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitiondOperands,
                          ArrayRef<Sharding> operandShardings,
                          ArrayRef<Sharding> resultShardings,
                          IRMapping &partitionMap,
                          SymbolTableCollection &symbolTable,
                          OpBuilder &builder) const {
    partitionTriviallyShardableOperation(*op, partitiondOperands,
                                         operandShardings, resultShardings,
                                         partitionMap, symbolTable, builder);
    return success();
  }
};

template <typename OpType>
static void registerElemwiseOne(MLIRContext *ctx) {
  OpType::template attachInterface<ElementwiseShardingInterface<OpType>>(*ctx);
}

/// Variadic helper function.
template <typename... OpTypes>
static void registerElemwiseAll(MLIRContext *ctx) {
  (registerElemwiseOne<OpTypes>(ctx), ...);
}
} // namespace

void mlir::tosa::registerShardingInterfaceExternalModels(
    DialectRegistry &registry) {

  registry.addExtension(+[](MLIRContext *ctx, TosaDialect *dialect) {
    registerElemwiseAll<
        ClampOp, SigmoidOp, TanhOp, AddOp, ArithmeticRightShiftOp, BitwiseAndOp,
        BitwiseOrOp, BitwiseXorOp, IntDivOp, LogicalAndOp, LogicalLeftShiftOp,
        LogicalRightShiftOp, LogicalOrOp, LogicalXorOp, MaximumOp, MinimumOp,
        MulOp, PowOp, SubOp, AbsOp, BitwiseNotOp, CeilOp, ClzOp, ExpOp, FloorOp,
        LogOp, LogicalNotOp, ReciprocalOp, RsqrtOp, SelectOp, EqualOp,
        GreaterOp, GreaterEqualOp>(ctx);

    MatMulOp::attachInterface<MatMulOpSharding>(*ctx);
    MatMulTOp::attachInterface<MatMulTOpSharding>(*ctx);
    NegateOp::attachInterface<NegateOpSharding>(*ctx);
  });
}
