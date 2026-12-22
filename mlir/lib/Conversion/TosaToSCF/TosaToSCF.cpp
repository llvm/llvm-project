//===- TosaToSCF.cpp - Lowering Tosa to SCF Dialect -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// These rewriters lower from the Tosa to the SCF dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/TosaToSCF/TosaToSCF.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace tosa;

static void inlineIfCase(Region &srcRegion, Region &dstRegion,
                         OperandRange operands, PatternRewriter &rewriter) {
  rewriter.cloneRegionBefore(srcRegion, &dstRegion.front());
  rewriter.eraseBlock(&dstRegion.back());

  Block *headBlock = &dstRegion.front();
  for (auto it : llvm::zip(headBlock->getArguments(), operands))
    std::get<0>(it).replaceAllUsesWith(std::get<1>(it));

  auto yield = cast<YieldOp>(headBlock->getTerminator());
  rewriter.setInsertionPoint(yield);
  scf::YieldOp::create(rewriter, yield.getLoc(), yield.getInputs());
  rewriter.eraseOp(yield);

  headBlock->eraseArguments(0, headBlock->getNumArguments());
}

static bool areTypesCastCompatible(TypeRange srcTypes, TypeRange dstTypes) {
  if (srcTypes.size() != dstTypes.size())
    return false;
  for (auto [srcType, dstType] : llvm::zip(srcTypes, dstTypes)) {
    if (srcType != dstType &&
        !tensor::CastOp::areCastCompatible(srcType, dstType))
      return false;
  }
  return true;
}

static SmallVector<Value> castValuesToTypes(PatternRewriter &rewriter,
                                            Location loc, ValueRange values,
                                            TypeRange dstTypes) {
  SmallVector<Value> casted;
  casted.reserve(values.size());
  for (auto [val, dstType] : llvm::zip_equal(values, dstTypes)) {
    if (val.getType() == dstType)
      casted.push_back(val);
    else
      casted.push_back(tensor::CastOp::create(rewriter, loc, dstType, val));
  }
  return casted;
}

static void inlineWhileCond(Region &srcRegion, Region &dstRegion,
                            PatternRewriter &rewriter) {
  rewriter.cloneRegionBefore(srcRegion, &dstRegion.back());
  rewriter.eraseBlock(&dstRegion.back());

  Block *headBlock = &dstRegion.front();
  auto yield = cast<YieldOp>(headBlock->getTerminator());
  rewriter.setInsertionPoint(yield);
  auto condition =
      tensor::ExtractOp::create(rewriter, yield.getLoc(), yield.getOperand(0));
  scf::ConditionOp::create(rewriter, yield.getLoc(), condition,
                           headBlock->getArguments());
  rewriter.eraseOp(yield);
}

static void inlineWhileBody(Region &srcRegion, Region &dstRegion,
                            PatternRewriter &rewriter, Location loc,
                            TypeRange condArgTypes, TypeRange bodyArgTypes) {
  // Use `condArgTypes` for the `after` block so `scf.condition` needs no casts;
  // cast to `bodyArgTypes` on body entry.
  SmallVector<Location> argLocs =
      llvm::map_to_vector(srcRegion.front().getArguments(),
                          [](BlockArgument arg) { return arg.getLoc(); });
  Block *afterBlock =
      rewriter.createBlock(&dstRegion, dstRegion.end(), condArgTypes, argLocs);
  rewriter.eraseBlock(&dstRegion.front());

  rewriter.setInsertionPointToStart(afterBlock);
  SmallVector<Value> bodyArgs = castValuesToTypes(
      rewriter, loc, afterBlock->getArguments(), bodyArgTypes);

  rewriter.cloneRegionBefore(srcRegion, afterBlock);
  Block *clonedBlock = afterBlock->getPrevNode();
  rewriter.mergeBlocks(clonedBlock, afterBlock, bodyArgs);

  auto yield = cast<YieldOp>(afterBlock->getTerminator());
  rewriter.setInsertionPoint(yield);
  SmallVector<Value> yielded = castValuesToTypes(
      rewriter, yield.getLoc(), yield.getInputs(), condArgTypes);
  scf::YieldOp::create(rewriter, yield.getLoc(), yielded);
  rewriter.eraseOp(yield);
}

namespace {
class IfOpConverter : public OpRewritePattern<tosa::IfOp> {
public:
  using OpRewritePattern<tosa::IfOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tosa::IfOp op,
                                PatternRewriter &rewriter) const final {
    auto condition =
        tensor::ExtractOp::create(rewriter, op.getLoc(), op.getCondition());
    auto newIf = scf::IfOp::create(rewriter, op.getLoc(), op.getResultTypes(),
                                   condition, true);

    inlineIfCase(op.getThenGraph(), newIf.getThenRegion(), op.getInputList(),
                 rewriter);
    inlineIfCase(op.getElseGraph(), newIf.getElseRegion(), op.getInputList(),
                 rewriter);

    rewriter.replaceOp(op, newIf.getResults());
    return success();
  }
};

class ScatterOpConverter : public OpRewritePattern<tosa::ScatterOp> {
  static Value createTensorDim(OpBuilder &builder, Location loc, Value tensor,
                               int64_t dim) {
    return builder.createOrFold<tensor::DimOp>(loc, tensor, dim);
  }

  static Value createIndexConst(OpBuilder &builder, Location loc,
                                int64_t value) {
    return arith::ConstantIndexOp::create(builder, loc, value);
  }

public:
  using OpRewritePattern<tosa::ScatterOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tosa::ScatterOp scatter,
                                PatternRewriter &rewriter) const final {
    auto valuesIn = scatter.getValuesIn();
    auto indices = scatter.getIndices();
    auto input = scatter.getInput();
    auto loc = scatter.getLoc();

    if (!isa<RankedTensorType>(valuesIn.getType()) ||
        !isa<RankedTensorType>(indices.getType()) ||
        !isa<RankedTensorType>(input.getType())) {
      return rewriter.notifyMatchFailure(
          scatter, "expected ranked tensor operands for scatter lowering");
    }

    // N, W, C are chosen to match the TOSA spec
    auto dimN = createTensorDim(rewriter, loc, input, 0);
    auto dimW = createTensorDim(rewriter, loc, input, 1);
    auto dimC = createTensorDim(rewriter, loc, input, 2);

    auto zero = createIndexConst(rewriter, loc, 0);
    auto one = createIndexConst(rewriter, loc, 1);

    // Loop bounds
    auto lbs = Repeated<Value>(2, zero);
    auto steps = Repeated<Value>(2, one);
    auto ubs = llvm::SmallVector<Value>{{dimN, dimW}};

    auto buildBody = [&](OpBuilder &builder, Location loc, ValueRange ivs,
                         ValueRange args) -> scf::ValueVector {
      auto n = ivs[0];

      // Read the index and cast it to index type
      auto index = tensor::ExtractOp::create(builder, loc, indices, ivs);
      auto castIndex = arith::IndexCastOp::create(
          builder, loc, builder.getIndexType(), index);

      // Offset, sizes, and strides for the input tensor
      auto inputOffset = llvm::to_vector(ivs);
      inputOffset.push_back(zero);

      llvm::SmallVector<Value> sizes = {one, one, dimC};
      llvm::SmallVector<Value> strides = {one, one, one};

      auto slice = tensor::ExtractSliceOp::create(builder, loc, input,
                                                  inputOffset, sizes, strides);

      // Insert the slice into the output accumulator tensor.
      llvm::SmallVector<Value> outputOffset = {n, castIndex, zero};
      auto updated = tensor::InsertSliceOp::create(
          builder, loc, slice, args[0], outputOffset, sizes, strides);

      return {updated};
    };

    auto loops = scf::buildLoopNest(rewriter, loc, lbs, ubs, steps,
                                    ValueRange{valuesIn}, buildBody);
    rewriter.replaceOp(scatter, loops.results);

    return success();
  }
};

class WhileOpConverter : public OpRewritePattern<tosa::WhileOp> {
public:
  using OpRewritePattern<tosa::WhileOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tosa::WhileOp op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Type> condArgTypes(
        op.getCondGraph().front().getArgumentTypes());
    SmallVector<Type> bodyArgTypes(
        op.getBodyGraph().front().getArgumentTypes());
    auto bodyYield = cast<YieldOp>(op.getBodyGraph().front().getTerminator());
    SmallVector<Type> bodyYieldTypes(bodyYield.getInputs().getTypes());

    // `WhileOp::verify` only checks each edge against the input list, and shape
    // compatibility is not transitive, so two edges can still be incompatible.
    if (!areTypesCastCompatible(op.getInputList().getTypes(), condArgTypes) ||
        !areTypesCastCompatible(condArgTypes, bodyArgTypes) ||
        !areTypesCastCompatible(bodyYieldTypes, condArgTypes) ||
        !areTypesCastCompatible(condArgTypes, op.getResultTypes())) {
      return rewriter.notifyMatchFailure(
          op, "incompatible types across while loop edges");
    }

    Location loc = op.getLoc();
    SmallVector<Value> initArgs =
        castValuesToTypes(rewriter, loc, op.getInputList(), condArgTypes);

    // Carry the loop in `condArgTypes` so `before` forwards args directly to
    // `scf.condition` and `cond -> body` casts execute only when `cond` is
    // true.
    auto newWhile = scf::WhileOp::create(rewriter, loc, condArgTypes, initArgs);
    rewriter.createBlock(&newWhile.getBefore());
    rewriter.createBlock(&newWhile.getAfter());

    inlineWhileCond(op.getCondGraph(), newWhile.getBefore(), rewriter);
    inlineWhileBody(op.getBodyGraph(), newWhile.getAfter(), rewriter, loc,
                    condArgTypes, bodyArgTypes);

    rewriter.setInsertionPointAfter(newWhile);
    SmallVector<Value> results = castValuesToTypes(
        rewriter, loc, newWhile.getResults(), op.getResultTypes());
    rewriter.replaceOp(op, results);

    return success();
  }
};
} // namespace

void mlir::tosa::populateTosaToSCFConversionPatterns(
    RewritePatternSet *patterns) {
  patterns->add<IfOpConverter, ScatterOpConverter, WhileOpConverter>(
      patterns->getContext());
}
