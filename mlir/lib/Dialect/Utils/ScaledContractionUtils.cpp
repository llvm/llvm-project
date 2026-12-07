//===- ScaledContractionUtils.cpp - Scaled contraction utilities ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Utils/ScaledContractionUtils.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;

std::optional<std::pair<unsigned, int64_t>>
mlir::getScaleDimAndBlockSize(AffineExpr expr) {
  if (auto dimExpr = dyn_cast<AffineDimExpr>(expr))
    return std::make_pair(dimExpr.getPosition(), int64_t{1});
  auto binExpr = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!binExpr || binExpr.getKind() != AffineExprKind::FloorDiv)
    return std::nullopt;
  auto dimExpr = dyn_cast<AffineDimExpr>(binExpr.getLHS());
  auto blockSize = dyn_cast<AffineConstantExpr>(binExpr.getRHS());
  if (!dimExpr || !blockSize || blockSize.getValue() <= 0)
    return std::nullopt;
  return std::make_pair(dimExpr.getPosition(), blockSize.getValue());
}

/// Returns true if a scaling block of `blockSize` spans the whole static
/// `loopRange`, i.e., a single scale is used along the dim.
static bool isUniformScale(int64_t loopRange, int64_t blockSize) {
  return !ShapedType::isDynamic(loopRange) && loopRange <= blockSize;
}

/// Returns the shape of a dim of `size` elements expanded at the boundaries of
/// the given scaling blocks, e.g., [4, 2, 32] for 256 elements with scaling
/// blocks of 32 and 64. Returns std::nullopt if the dim cannot be expanded.
static std::optional<SmallVector<int64_t>>
getExpandedShapeOfDim(int64_t size, ArrayRef<int64_t> scalingBlockSizes) {
  // Nested scaling blocks form a chain where each block consists of whole
  // blocks of the next smaller size. Order the sizes from the smallest to the
  // largest to traverse the chain.
  SmallVector<int64_t> blockSizes(scalingBlockSizes);
  llvm::sort(blockSizes);
  blockSizes.erase(llvm::unique(blockSizes), blockSizes.end());

  // Scaling blocks must nest within each other and within the dim.
  if (ShapedType::isDynamic(size) || size % blockSizes.back() != 0)
    return std::nullopt;
  for (size_t i = 1, e = blockSizes.size(); i < e; ++i)
    if (blockSizes[i] % blockSizes[i - 1] != 0)
      return std::nullopt;

  // Expand from the largest to the smallest scaling block.
  SmallVector<int64_t> expandedShape = {size / blockSizes.back()};
  for (size_t i = blockSizes.size() - 1; i > 0; --i)
    expandedShape.push_back(blockSizes[i] / blockSizes[i - 1]);
  expandedShape.push_back(blockSizes.front());
  return expandedShape;
}

/// Rewrites a scale map result indexing `dim` with `blockSize` in terms of the
/// new iteration dims.
static SmallVector<AffineExpr>
expandScaleExpr(unsigned dim, int64_t blockSize,
                ArrayRef<SmallVector<AffineExpr>> expandedDims,
                ArrayRef<SmallVector<int64_t>> expandedShapes,
                ArrayRef<int64_t> loopRanges) {
  AffineExpr dimExpr = expandedDims[dim].front();
  // A scaling block spanning the whole dim has a single scale.
  if (isUniformScale(loopRanges[dim], blockSize))
    return {getAffineConstantExpr(0, dimExpr.getContext())};
  if (expandedShapes[dim].empty())
    return {blockSize == 1 ? dimExpr : dimExpr.floorDiv(blockSize)};

  // Index the expanded dims outside the scaling block.
  SmallVector<AffineExpr> newExprs;
  int64_t numScales = loopRanges[dim] / blockSize;
  for (auto [expandedDim, expandedSize] :
       llvm::zip_equal(expandedDims[dim], expandedShapes[dim])) {
    if (numScales == 1)
      break;
    newExprs.push_back(expandedDim);
    numScales /= expandedSize;
  }
  return newExprs;
}

/// Returns true if all operand dims indexed by the iteration `dim` are static.
static bool hasStaticOperandDims(IndexingMapOpInterface op, unsigned dim) {
  for (OpOperand &operand : op->getOpOperands()) {
    for (auto [size, expr] :
         llvm::zip_equal(op.getStaticOperandShape(&operand),
                         op.getMatchingIndexingMap(&operand).getResults()))
      if (expr.isFunctionOfDim(dim) && ShapedType::isDynamic(size))
        return false;
  }
  return true;
}

FailureOr<ScaledContractionExpansion>
mlir::expandScaledContraction(IndexingMapOpInterface op,
                              ArrayRef<OpOperand *> scales, OpOperand *acc) {
  MLIRContext *ctx = op->getContext();
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  SmallVector<unsigned> scaleOperands = llvm::map_to_vector(
      scales, [](OpOperand *scale) { return scale->getOperandNumber(); });
  // Dim and block size of each scale map result.
  SmallVector<SmallVector<std::pair<unsigned, int64_t>>> scaleDims(maps.size());
  for (auto [index, map] : llvm::enumerate(maps)) {
    if (!llvm::is_contained(scaleOperands, index)) {
      if (!map.isProjectedPermutation())
        return failure();
      continue;
    }
    for (AffineExpr expr : map.getResults()) {
      std::optional<std::pair<unsigned, int64_t>> dimAndBlockSize =
          getScaleDimAndBlockSize(expr);
      if (!dimAndBlockSize)
        return failure();
      scaleDims[index].push_back(*dimAndBlockSize);
    }
  }
  unsigned accOperand = acc->getOperandNumber();
  AffineMap accMap = maps[accOperand];
  unsigned numDims = accMap.getNumDims();
  SmallVector<int64_t> loopRanges = op.getStaticLoopRanges();
  SmallVector<bool> isReduction =
      llvm::map_to_vector(llvm::seq<unsigned>(numDims), [&](unsigned dim) {
        return !accMap.isFunctionOfDim(dim);
      });

  // Scaling block sizes of each dim. A scaling block spanning the whole dim
  // needs no expansion.
  SmallVector<SmallVector<int64_t>> scalingBlockSizes(numDims);
  for (unsigned scale : scaleOperands) {
    for (auto [dim, blockSize] : scaleDims[scale]) {
      if (blockSize > 1 && !isUniformScale(loopRanges[dim], blockSize))
        scalingBlockSizes[dim].push_back(blockSize);
    }
  }

  // Expand each block scaled dim at its scaling block boundaries. A parallel
  // dim which cannot be expanded keeps its semi-affine scale map, but a
  // reduction dim must be expanded to be contracted within scaling blocks.
  ScaledContractionExpansion expansion;
  expansion.expandedShapes.resize(numDims);
  for (unsigned dim = 0; dim < numDims; ++dim) {
    if (scalingBlockSizes[dim].empty())
      continue;
    std::optional<SmallVector<int64_t>> expandedShape;
    if (hasStaticOperandDims(op, dim))
      expandedShape =
          getExpandedShapeOfDim(loopRanges[dim], scalingBlockSizes[dim]);
    if (!expandedShape) {
      if (isReduction[dim])
        return failure();
      continue;
    }
    expansion.expandedShapes[dim] = std::move(*expandedShape);
  }

  SmallVector<SmallVector<AffineExpr>> expandedDims(numDims);
  for (unsigned dim = 0; dim < numDims; ++dim) {
    for (size_t i = 0,
                e = std::max<size_t>(expansion.expandedShapes[dim].size(), 1);
         i < e; ++i) {
      expandedDims[dim].push_back(
          getAffineDimExpr(expansion.originalDims.size(), ctx));
      expansion.originalDims.push_back(dim);
    }
  }
  unsigned numNewDims = expansion.originalDims.size();

  // Rewrite maps in the new iteration space. An operand dim expanded into
  // multiple dims is reshaped according to the reassociation.
  for (auto [index, map] : llvm::enumerate(maps)) {
    bool isScale = llvm::is_contained(scaleOperands, index);
    SmallVector<AffineExpr> results;
    SmallVector<ReassociationIndices> reassociation;
    for (auto [pos, expr] : llvm::enumerate(map.getResults())) {
      SmallVector<AffineExpr> newExprs =
          isScale ? expandScaleExpr(scaleDims[index][pos].first,
                                    scaleDims[index][pos].second, expandedDims,
                                    expansion.expandedShapes, loopRanges)
                  : expandedDims[cast<AffineDimExpr>(expr).getPosition()];
      ReassociationIndices &group = reassociation.emplace_back();
      for (AffineExpr newExpr : newExprs) {
        group.push_back(results.size());
        results.push_back(newExpr);
      }
    }
    expansion.maps.push_back(AffineMap::get(numNewDims, 0, results, ctx));
    expansion.reassociations.push_back(std::move(reassociation));
  }

  // Scales must be constant over the contracted dims. Reduction dims indexing
  // scales are therefore reduced after scaling instead.
  SmallVector<AffineExpr> partialResultExprs(
      expansion.maps[accOperand].getResults());
  bool hasContractedDim = false;
  for (unsigned dim = 0; dim < numNewDims; ++dim) {
    if (!isReduction[expansion.originalDims[dim]])
      continue;
    bool isUsedByScale = llvm::any_of(scaleOperands, [&](unsigned scale) {
      return expansion.maps[scale].isFunctionOfDim(dim);
    });
    if (isUsedByScale)
      partialResultExprs.push_back(getAffineDimExpr(dim, ctx));
    else
      hasContractedDim = true;
  }
  if (!hasContractedDim)
    return failure();
  expansion.partialResultsMap =
      AffineMap::get(numNewDims, 0, partialResultExprs, ctx);

  return expansion;
}

FloatType mlir::getScaledContractionComputeType(FloatType outType) {
  if (outType.getWidth() > 32)
    return outType;
  return Float32Type::get(outType.getContext());
}
