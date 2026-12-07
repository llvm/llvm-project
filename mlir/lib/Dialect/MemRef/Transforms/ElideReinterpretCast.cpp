//===-ElideReinterpretCast.cpp - Expansion patterns for MemRef operations-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"
#include <array>
#include <cassert>
#include <optional>

namespace mlir {
namespace memref {
#define GEN_PASS_DEF_ELIDEREINTERPRETCASTPASS
#include "mlir/Dialect/MemRef/Transforms/Passes.h.inc"
} // namespace memref
} // namespace mlir

using namespace mlir;

namespace {
//===----------------------------------------------------------------------===//
// Shared Helpers
//===----------------------------------------------------------------------===//

/// Returns delinearized offset indices for a static reinterpret_cast offset of
/// an identity-layout source.
static SmallVector<int64_t>
delinearizeStaticRCOffset(memref::ReinterpretCastOp rc) {
  ArrayRef<int64_t> rcOffsets = rc.getStaticOffsets();
  MemRefType srcType = dyn_cast<MemRefType>(rc.getSource().getType());
  // FIXME: Despite what `getStaticOffsets` implies, `reinterpret_cast` takes
  // only a single offset. That should be fixed at the op definition level.
  assert(rcOffsets.size() == 1 && "Expecting single offset");

  assert(ShapedType::isStatic(rcOffsets[0]) && "expected static offset");
  assert(rcOffsets[0] >= 0 &&
         "static reinterpret_cast offset must be non-negative");
  assert(srcType.getLayout().isIdentity() &&
         "Expecting identity source layout.");
  if (srcType.getRank() == 0) {
    assert(rcOffsets[0] == 0 &&
           "non-zero static offset is invalid for rank-0 source memref");
    return SmallVector<int64_t>{};
  }

  SmallVector<int64_t> offsetIdxs(srcType.getRank(), 0);
  int64_t remainder = rcOffsets[0];
  SmallVector<int64_t> srcStrides = computeStrides(srcType.getShape());
  // Convert the scalar reinterpret_cast offset to per-dimension source starting
  // indices.
  for (auto [dim, stride] : llvm::enumerate(srcStrides)) {
    offsetIdxs[dim] = remainder / stride;
    assert(offsetIdxs[dim] < srcType.getDimSize(dim) &&
           "static reinterpret_cast offset must delinearize to in-bounds "
           "source indices");
    remainder %= stride;
  }

  assert(remainder == 0 &&
         "Assuming identity source layout, the trailing stride == 1 "
         "so, the remainder should be 0 at the end of index calculation.");
  return offsetIdxs;
}

/// Returns the unique non-unit dim or nullopt if # non-unit-dims != 1.
static std::optional<unsigned> getSingleNonUnitDim(MemRefType type) {
  assert(type.hasStaticShape() && "expected static shape");
  ArrayRef<int64_t> shape = type.getShape();

  // Find all non-unit dims
  auto nonUnitDims = llvm::make_filter_range(
      llvm::enumerate(shape), [](auto it) { return it.value() != 1; });

  // Expect single non-unit dims
  if (llvm::range_size(nonUnitDims) != 1)
    return std::nullopt;

  // Return the index of the unique non-unit dim.
  return (*nonUnitDims.begin()).index();
}

struct RCSourceMapping {
  /// One (source dim, result dim) pair per non-unit result dim.
  SmallVector<std::pair<int64_t, int64_t>> dims;
  /// Where the first result element sits in the source.
  SmallVector<OpFoldResult> offsets;
};

/// Each non-unit result dim must map to a source dim, in order and in bounds.
/// A dynamic offset is only supported for a scalar result of an effectively-1D
/// source.
///
/// Example:
///   memref.reinterpret_cast %src to offset: [90], sizes: [4, 8],
///     strides: [40, 1] : memref<1x33x40xf32> to ...
///   returns dims [(1, 0), (2, 1)] and offsets [0, 2, 10].
static std::optional<RCSourceMapping>
getRCSourceMapping(memref::ReinterpretCastOp rc) {
  auto srcType = dyn_cast<MemRefType>(rc.getSource().getType());
  MemRefType resType = rc.getType();
  if (!srcType || !srcType.hasStaticShape() || !resType.hasStaticShape() ||
      !srcType.getLayout().isIdentity())
    return std::nullopt;

  ArrayRef<int64_t> rcOffsets = rc.getStaticOffsets();
  // FIXME: Despite what `getStaticOffsets` implies, `reinterpret_cast` takes
  // only a single offset. That should be fixed at the op definition level.
  assert(rcOffsets.size() == 1 && "Expecting single offset");

  RCSourceMapping mapping;
  if (ShapedType::isDynamic(rcOffsets[0])) {
    std::optional<unsigned> nonUnitDim = getSingleNonUnitDim(srcType);
    if (resType.getNumElements() != 1 || !nonUnitDim)
      return std::nullopt;
    mapping.offsets.assign(srcType.getRank(),
                           getAsIndexOpFoldResult(rc.getContext(), 0));
    mapping.offsets[*nonUnitDim] = rc.getOffsets().front();
    return mapping;
  }

  if (rcOffsets[0] < 0 || rcOffsets[0] >= srcType.getNumElements())
    return std::nullopt;
  SmallVector<int64_t> offsets = delinearizeStaticRCOffset(rc);

  SmallVector<int64_t> srcStrides = computeStrides(srcType.getShape());
  ArrayRef<int64_t> resStrides = rc.getStaticStrides();
  int64_t srcRank = srcType.getRank();
  int64_t srcDim = 0;
  for (auto [resDim, resSize] : llvm::enumerate(resType.getShape())) {
    if (resSize == 1)
      continue;
    if (ShapedType::isDynamic(resStrides[resDim]))
      return std::nullopt;
    // Identity strides only get smaller, so look further right for a match.
    while (srcDim < srcRank && (srcType.getDimSize(srcDim) == 1 ||
                                srcStrides[srcDim] > resStrides[resDim]))
      ++srcDim;
    if (srcDim == srcRank || srcStrides[srcDim] != resStrides[resDim] ||
        offsets[srcDim] + resSize > srcType.getDimSize(srcDim))
      return std::nullopt;
    mapping.dims.push_back({srcDim, resDim});
    ++srcDim;
  }
  mapping.offsets = getAsIndexOpFoldResult(rc.getContext(), offsets);
  return mapping;
}

static SmallVector<Value>
getIndexValues(ArrayRef<OpFoldResult> idxs,
               function_ref<Value(int64_t)> getIndexConstant) {
  return llvm::map_to_vector(idxs, [&](OpFoldResult idx) -> Value {
    if (auto value = dyn_cast<Value>(idx))
      return value;
    return getIndexConstant(*getConstantIntValue(idx));
  });
}

//===----------------------------------------------------------------------===//
// Copy Rewrite
//===----------------------------------------------------------------------===//

/// Rewrites supported copy operations through `memref.reinterpret_cast` to
/// scalar load/store operations.
///
///   // BEFORE (scalar-shaped result)
///   %strided = memref.reinterpret_cast %dst
///     to offset: [OFF], sizes: [1, ..., 1], strides: [...]
///   memref.copy %src, %strided
///
///   // AFTER
///   %v = memref.load %src[0, ..., 0]
///   memref.store %v, %dst[delinearized(OFF)]
///
///   // BEFORE (window)
///   %strided = memref.reinterpret_cast %dst
///     to offset: [OFF], sizes: [1, M, K], strides: [M*N, N, 1]
///     : memref<1xMxNxf32>
///       to memref<1xMxKxf32, strided<[M*N, N, 1], offset: OFF>>
///   memref.copy %src, %strided
///
///   // AFTER
///   // Assuming OFF delinearizes to [0, 0, DELIN_OFF]:
///   scf.for %i = 0 to M step 1 {
///     scf.for %k = 0 to K step 1 {
///       %v = memref.load %src[0, %i, %k]
///       memref.store %v, %dst[0, %i, DELIN_OFF + %k]
///     }
///   }
struct CopyToLoadAndStore : public OpRewritePattern<memref::CopyOp> {
public:
  using Base::Base;

  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter &rewriter) const final {
    Value src = op.getSource();
    auto cpSrcType = dyn_cast<MemRefType>(src.getType());
    if (!cpSrcType || !cpSrcType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "only ranked, static copy sources are supported.");

    Value rcOutput = op.getTarget();
    auto rc = rcOutput.getDefiningOp<memref::ReinterpretCastOp>();
    if (!rc)
      return rewriter.notifyMatchFailure(
          op, "target is not a memref.reinterpret_cast");

    std::optional<RCSourceMapping> mapping = getRCSourceMapping(rc);
    if (!mapping)
      return rewriter.notifyMatchFailure(
          op,
          "unsupported reinterpret_cast result dimensions, strides, or offset");

    Location loc = op.getLoc();
    Value dst = rc.getSource();
    MemRefType rcResType = cast<MemRefType>(rc.getType());

    // Constant Op cache to reuse common index constants across bounds, steps,
    // and static offsets: 0 is stored at index 0 and 1 is stored at index 1.
    std::array<Value, 2> cachedIndexConstants;
    auto getOrCreateIndexConstant = [&](int64_t value) -> Value {
      if (value == 0 || value == 1) {
        Value &cached = cachedIndexConstants[value];
        if (!cached)
          cached = arith::ConstantIndexOp::create(rewriter, loc, value);
        return cached;
      }
      return arith::ConstantIndexOp::create(rewriter, loc, value);
    };

    auto getZeroIdxs = [&](int64_t rank) {
      SmallVector<Value> idxs;
      idxs.reserve(rank);
      if (rank != 0)
        idxs.append(rank, getOrCreateIndexConstant(0));
      return idxs;
    };

    // Create loop bounds before moving the insertion point into the loop nest,
    // so loop-invariant constants are emitted outside the generated loops.
    SmallVector<Value> upperBounds;
    upperBounds.reserve(mapping->dims.size());
    for (int64_t resDim : llvm::make_second_range(mapping->dims)) {
      upperBounds.push_back(
          getOrCreateIndexConstant(rcResType.getDimSize(resDim)));
    }

    // Create the loop nest and emit the load/store at the innermost insertion
    // point.
    {
      OpBuilder::InsertionGuard guard(rewriter);

      SmallVector<Value> storeIdxs =
          getIndexValues(mapping->offsets, getOrCreateIndexConstant);
      SmallVector<Value> loadIdxs = getZeroIdxs(cpSrcType.getRank());

      // Build one nested loop per non-unit reinterpret_cast result dimension.
      for (auto [upperBound, dims] :
           llvm::zip_equal(upperBounds, mapping->dims)) {
        auto [srcDim, resDim] = dims;
        Value lowerBound = getOrCreateIndexConstant(0);
        Value step = getOrCreateIndexConstant(1);
        scf::ForOp loop =
            scf::ForOp::create(rewriter, loc, lowerBound, upperBound, step);

        rewriter.setInsertionPointToStart(loop.getBody());

        Value iv = loop.getInductionVar();
        loadIdxs[resDim] = iv;
        storeIdxs[srcDim] =
            rewriter.createOrFold<arith::AddIOp>(loc, iv, storeIdxs[srcDim]);
      }

      // Emit the scalar load/store at the innermost loop body, or directly at
      // the original copy location for scalar copies.
      Value val = memref::LoadOp::create(rewriter, loc, src, loadIdxs);
      memref::StoreOp::create(rewriter, loc, val, dst, storeIdxs);
    }

    // If the only user of `rc` is the current Op (which is about to be erased),
    // we can safely erase it.
    bool eraseRc = rcOutput.hasOneUse();
    rewriter.eraseOp(op);
    if (eraseRc)
      rewriter.eraseOp(rc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Load Rewrite Helpers
//===----------------------------------------------------------------------===//

static std::optional<int64_t> getConstantIndex(Value v) {
  if (auto cst = v.getDefiningOp<arith::ConstantIndexOp>())
    return cst.value();
  // Non-constant and dynamic indices
  return std::nullopt;
}

/// Return true if input index is in bounds, i.e. `0 <= idx < upperBound`.
/// Fully dynamic index values (i.e. non-constant) that cannot be analysed are
/// treated as in-bounds.
static bool isConstantIndexExplicitlyOutOfBounds(Value idx,
                                                 int64_t upperBound) {
  // Only statically known `arith.constant` indices are checked here.
  std::optional<int64_t> idxVal = getConstantIndex(idx);
  return idxVal && (*idxVal < 0 || *idxVal >= upperBound);
}

/// Checks statically known and constant indices accessed by a load from a
/// reinterpret_cast to ensure in-bounds only access.
/// Fully dynamic indices are skipped (there is no way to verify them).
[[maybe_unused]] static bool areIndicesInBounds(memref::LoadOp load) {
  auto rc = load.getMemRef().getDefiningOp<memref::ReinterpretCastOp>();
  auto rcOutputTy = cast<MemRefType>(rc.getResult().getType());

  for (auto [pos, idx] : llvm::enumerate(load.getIndices())) {
    // FIXME: This should be ensured by the memref.load semantics.
    // In the long term, this sanity-check may live in the same debug-only
    // checks as `MLIR_ENABLE_EXPENSIVE_PATTERN_API_CHECKS`. This rejects
    // only explicit constant OOB indices. Dynamic/non-constant indices are not
    // filtered here.
    if (isConstantIndexExplicitlyOutOfBounds(idx, rcOutputTy.getDimSize(pos)))
      return false;
  }
  return true;
}

/// Rewrites `memref.load` through a reinterpret_cast accepted by
/// getRCSourceMapping() by mapping the load indices directly onto the source
/// MemRef.
///
/// BEFORE (window with the identity strides of the source)
///   %view = memref.reinterpret_cast %src
///     to offset: [OFF], sizes: [1, K, L], strides: [M*N, N, 1]
///     : memref<1xMxNxf32>
///       to memref<1xKxLxf32, strided<[M*N, N, 1], offset: OFF>>
///   %v = memref.load %view[%c0, %i, %j]
///
/// AFTER
///   // Assuming OFF delinearizes to [0, OFF_1, OFF_2], i.e.
///   // OFF = OFF_1 * N + OFF_2:
///   %v = memref.load %src[%c0, %i + OFF_1, %j + OFF_2] : memref<1xMxNxf32>
///
/// BEFORE (rank expansion)
///   %view = memref.reinterpret_cast %src
///     : memref<1xNxMxf32> to memref<Nx1x1xMxf32>
///   %v = memref.load %view[%i, %c0, %c0, %j] : memref<Nx1x1xMxf32>
///
/// AFTER
///   %v = memref.load %src[%c0, %i, %j] : memref<1xNxMxf32>
///
/// BEFORE (rank collapsing)
///   %view = memref.reinterpret_cast %src
///     : memref<Nx1x1xMxf32> to memref<1xNxMxf32>
///   %v = memref.load %view[%c0, %i, %j] : memref<1xNxMxf32>
///
/// AFTER
///   %v = memref.load %src[%i, %c0, %c0, %j] : memref<Nx1x1xMxf32>
struct RewriteLoadFromReinterpretCast
    : public OpRewritePattern<memref::LoadOp> {
public:
  using Base::Base;

  LogicalResult matchAndRewrite(memref::LoadOp op,
                                PatternRewriter &rewriter) const override {
    auto rc = op.getMemRef().getDefiningOp<memref::ReinterpretCastOp>();
    if (!rc)
      return rewriter.notifyMatchFailure(
          op, "target is not a memref.reinterpret_cast");
    std::optional<RCSourceMapping> mapping = getRCSourceMapping(rc);
    if (!mapping)
      return rewriter.notifyMatchFailure(
          op,
          "unsupported reinterpret_cast result dimensions, strides, or offset");

    assert(areIndicesInBounds(op) &&
           "load from reinterpret_cast indexes out of bounds!");

    auto zeroIt = llvm::find_if(op.getIndices(), isZeroInteger);
    Value zeroIndex = zeroIt != op.getIndices().end() ? *zeroIt : Value();
    auto getIndexConstant = [&](int64_t value) -> Value {
      if (value != 0)
        return arith::ConstantIndexOp::create(rewriter, op.getLoc(), value);
      if (!zeroIndex)
        zeroIndex = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 0);
      return zeroIndex;
    };

    SmallVector<OpFoldResult> idxs = mapping->offsets;
    for (auto [srcDim, resDim] : mapping->dims) {
      Value idx = op.getIndices()[resDim];
      int64_t offset = *getConstantIntValue(idxs[srcDim]);
      if (offset != 0)
        idx = rewriter.createOrFold<arith::AddIOp>(op.getLoc(), idx,
                                                   getIndexConstant(offset));
      idxs[srcDim] = idx;
    }
    SmallVector<Value> rcInputIdxs = getIndexValues(idxs, getIndexConstant);

    auto rcInput = rc.getSource();
    // If the only user of rc is the current Op (which is about to be erased),
    // we can safely erase it.
    bool eraseRc = rc.getResult().hasOneUse();
    rewriter.replaceOpWithNewOp<memref::LoadOp>(
        op, rcInput, rcInputIdxs, op.getNontemporalAttr(),
        op.getAlignmentAttr(), op.getInvariantAttr());
    if (eraseRc)
      rewriter.eraseOp(rc);
    return success();
  }
};

struct ElideReinterpretCastPass
    : public memref::impl::ElideReinterpretCastPassBase<
          ElideReinterpretCastPass> {
  void runOnOperation() override {
    MLIRContext &ctx = getContext();

    RewritePatternSet patterns(&ctx);
    memref::populateElideReinterpretCastPatterns(patterns);
    ConversionTarget target(ctx);
    target.addDynamicallyLegalOp<memref::CopyOp>([](memref::CopyOp op) {
      auto rc = op.getTarget().getDefiningOp<memref::ReinterpretCastOp>();
      if (!rc)
        return true;
      // Pattern applies only when the copy source shape is static and the
      // reinterpret_cast result can be mapped back to base memref indices.
      MemRefType cpSrcType = dyn_cast<MemRefType>(op.getSource().getType());
      return !(cpSrcType && cpSrcType.hasStaticShape() &&
               getRCSourceMapping(rc));
    });
    target.addDynamicallyLegalOp<memref::LoadOp>([](memref::LoadOp op) {
      auto rc = op.getMemRef().getDefiningOp<memref::ReinterpretCastOp>();
      if (!rc)
        return true;
      return !getRCSourceMapping(rc);
    });
    target.addLegalDialect<arith::ArithDialect, memref::MemRefDialect,
                           scf::SCFDialect>();
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

void mlir::memref::populateElideReinterpretCastPatterns(
    RewritePatternSet &patterns) {
  patterns.add<CopyToLoadAndStore, RewriteLoadFromReinterpretCast>(
      patterns.getContext());
}
