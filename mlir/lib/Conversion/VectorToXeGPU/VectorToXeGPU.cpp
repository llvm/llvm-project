//===- VectorToXeGPU.cpp - Convert vector to XeGPU dialect ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements lowering of vector operations to XeGPU dialect ops.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/VectorToXeGPU/VectorToXeGPU.h"
#include "mlir/Conversion/VectorToGPU/VectorToGPU.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Dialect/XeGPU/Utils/XeGPUUtils.h"
#include "mlir/Dialect/XeGPU/uArch/uArchBase.h"
#include "mlir/Dialect/XeGPU/uArch/uArchCommon.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/TypeSwitch.h"

#include <algorithm>
#include <optional>

#define GEN_PASS_DEF_CONVERTVECTORTOXEGPU
#include "mlir/Conversion/Passes.h.inc"

using namespace mlir;

namespace {
// Returns true if `val` is a zero or poison constant, scalar or splat. An nd
// block load fills out-of-bounds elements with zero, which either matches.
// Floats must be +0.0: -0.0 is observable, e.g. 1 / -0.0 is -inf.
static bool isZeroOrPoison(Value val) {
  return matchPattern(val, m_Zero()) || matchPattern(val, m_PosZeroFloat()) ||
         val.getDefiningOp<ub::PoisonOp>();
}

// Return true if the permutation map keeps every dimension in place except the
// innermost two, which are swapped, e.g.:
//   (d0, d1) -> (d1, d0)
//   (d0, d1, d2) -> (d2, d1)
//   (d0, d1, d2, d3) -> (d0, d1, d3, d2)
// This is the only non-identity permutation an nd block load can realize (by
// loading the untransposed block and applying a trailing vector.transpose).
static bool isInnermostTwoDimsTransposed(AffineMap map) {
  unsigned numResults = map.getNumResults();
  if (numResults < 2)
    return false;
  MLIRContext *ctx = map.getContext();
  unsigned numInputs = map.getNumInputs();
  // All but the innermost two results must match the minor-identity map.
  for (unsigned i = 0; i + 2 < numResults; ++i)
    if (map.getResult(i) != getAffineDimExpr(numInputs - numResults + i, ctx))
      return false;
  // The innermost two results must be the last two input dims, swapped.
  return map.getResult(numResults - 2) ==
             getAffineDimExpr(numInputs - 1, ctx) &&
         map.getResult(numResults - 1) == getAffineDimExpr(numInputs - 2, ctx);
}

// Return true if `uArch` can transfer a `shape`-shaped tile of `elemTy`
// elements with the subgroup 2D block instruction `instKind`.
//
// A 2D block instruction accesses the two innermost dimensions of the tile;
// leading dimensions are unrolled into a sequence of 2D accesses. The
// innermost 2D tile does not have to match a hardware block exactly, because
// the later XeGPU passes (layout propagation and blocking) split it into
// hardware-sized blocks - but that split only exists when each of the two
// innermost extents is a multiple of a supported block extent. Transfers
// without such a split cannot be expressed with block instructions at all and
// must use a different lowering.
static bool isSupportedBlockShape(const xegpu::uArch::uArch *uArch,
                                  xegpu::uArch::InstructionKind instKind,
                                  ArrayRef<int64_t> shape, Type elemTy,
                                  bool hasTranspose = false) {
  if (shape.size() < 2)
    return false;
  if (!uArch || !uArch->isSupportedInstruction(instKind))
    return false;

  const auto *blockInst = dyn_cast<xegpu::uArch::BlockIOInstructionInterface>(
      uArch->getInstruction(instKind));
  if (!blockInst)
    return false;

  int width = static_cast<int>(shape.back());
  int height = static_cast<int>(shape[shape.size() - 2]);

  // A tile is accessible when both of its extents are multiples of a supported
  // block extent, so that the later XeGPU passes can split it into hardware
  // blocks. A missing entry means this variant does not support the element
  // type.
  auto fitsBlockShapes = [&](bool hasTransform) {
    std::optional<xegpu::uArch::BlockIOInstructionInterface::BlockShapes>
        blockShapes = blockInst->getBlockWidthHeightCount(elemTy, hasTransform,
                                                          hasTranspose);
    if (!blockShapes)
      return false;
    auto [widths, heights, counts] = *blockShapes;
    return xegpu::getLargestDivisor(width, widths) != -1 &&
           xegpu::getLargestDivisor(height, heights) != -1;
  };

  // Whether a tile is eventually loaded with the transformed (VNNI) variant is
  // only decided later, when layout propagation knows whether it feeds the B
  // operand of a matrix operation, so accept a tile that either variant can
  // access.
  return fitsBlockShapes(/*hasTransform=*/false) ||
         fitsBlockShapes(/*hasTransform=*/true);
}

static LogicalResult transferPreconditions(PatternRewriter &rewriter,
                                           VectorTransferOpInterface xferOp) {
  if (xferOp.getMask())
    return rewriter.notifyMatchFailure(xferOp, "Mask operand is not supported");

  auto srcTy = dyn_cast<MemRefType>(xferOp.getShapedType());
  if (!srcTy)
    return rewriter.notifyMatchFailure(xferOp, "Expects memref source");
  if (isa<VectorType>(srcTy.getElementType()))
    return rewriter.notifyMatchFailure(xferOp,
                                       "Expects a memref of scalar elements");

  // Validate further transfer op semantics.
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(srcTy.getStridesAndOffset(strides, offset)))
    return rewriter.notifyMatchFailure(xferOp,
                                       "The memref strides cannot be inferred");
  if (strides.empty())
    return rewriter.notifyMatchFailure(xferOp, "0D memref is not supported");
  if (strides.back() != 1)
    return rewriter.notifyMatchFailure(
        xferOp, "Buffer must be contiguous in the innermost dimension");

  VectorType vecTy = xferOp.getVectorType();
  unsigned vecRank = vecTy.getRank();
  if (vecRank == 0)
    return rewriter.notifyMatchFailure(xferOp, "0D vectors are not supported");

  AffineMap map = xferOp.getPermutationMap();
  if (!map.isProjectedPermutation(/*allowZeroInResults=*/true))
    return rewriter.notifyMatchFailure(xferOp, "Unsupported permutation map");
  // The transfer is built from a run of innermost source dimensions, as wide as
  // the vector, with one dimension of slack for a 1D transfer: dropping the
  // broadcast results of a map like (d1, 0) leaves a rank-1 transfer that still
  // reads d1, and the scattered path reads along any dimension anyway.
  unsigned numInputDims = map.getNumInputs();
  unsigned numAccessibleDims = std::max(vecRank, 2u);
  unsigned firstAccessibleDim =
      numInputDims > numAccessibleDims ? numInputDims - numAccessibleDims : 0;
  for (AffineExpr expr : map.getResults().take_back(vecRank)) {
    // A broadcast result names no source dimension, so it constrains nothing.
    auto dim = dyn_cast<AffineDimExpr>(expr);
    if (!dim)
      continue;
    if (dim.getPosition() < firstAccessibleDim)
      return rewriter.notifyMatchFailure(
          xferOp, "Only the innermost dimensions can be accessed");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Lowering masked transfers to 2D block IO
//===----------------------------------------------------------------------===//
//
// 2D block IO (xegpu.load_nd/store_nd) takes no mask, but the hardware has a
// boundary check: it reads zero, or writes nothing, past the end of the 2D
// surface. So a mask can be dropped if the boundary check leaves out the same
// elements. The lowering gets there in two steps.
//
// Step 1 drops the mask, as if the boundary check worked along every dim:
//  - NarrowSourceToMask narrows the source to what the mask keeps, along the
//    dims where we can't prove that the mask size >= the in-bounds size;
//  - is2DBlockLoadable/is2DBlockStorable check that the mask now keeps all that
//    is in bounds, so that it can be dropped;
//  - getInBoundsLeadingDims finds the leading dims the mask is known to keep,
//    so that step 2 need not guard them.
//
// Step 2 fits the access to the hardware, whose boundary check only works along
// the rows and columns of one plane: emit2DBlockIOWithGuard takes the access
// over a slice of its plane, and guards the leading offsets with an scf.if.
//
// E.g. for a read of a memref<?x?x128xf16>, where neither %batches nor %rows
// can be proved >= the in-bounds size:
//
//   %m = vector.create_mask %batches, %rows, %c64 : vector<1x32x64xi1>
//   vector.mask %m { vector.transfer_read %src[%b, %i, %k], %zero ... }
//
// Step 1 narrows both dims, for a load_nd that would check every dim (it is not
// emitted as such, only by step 2):
//
//   %nb = min(%batches, 1, dim(%src, 0) - %b)
//   %r = min(%rows, 32, dim(%src, 1) - %i)
//   %view = memref.subview %src[%b, %i, 0] [%nb, %r, 128] [1, 1, 1]
//       : memref<?x?x128xf16> to memref<?x?x128xf16, strided<...>>
//   %desc = xegpu.create_nd_tdesc %view
//   xegpu.load_nd %desc[0, 0, %k]
//
// Step 2 guards the batch and slices its plane:
//
//   scf.if (%nb > 0) {
//     %plane = memref.subview %view[0, 0, 0] [1, %r, 128] [1, 1, 1]
//         : memref<?x?x128xf16, strided<...>>
//           to memref<1x?x128xf16, strided<...>>
//     %desc = xegpu.create_nd_tdesc %plane
//     xegpu.load_nd %desc[0, 0, %k]
//   } else { zero }
//
// If %rows can be proved, e.g. as `affine.min (32, dim(%src, 1) - %i)`, step 1
// leaves the rows of %src whole, and the load is
//
//   xegpu.load_nd %desc[0, %i, %k]
//
// TODO: Support an access of several planes, e.g. vector<2x32x64xf16>, in step
// 2. Today only its innermost dim may be out of bounds or masked.
// TODO: Lower a masked transfer that cannot use 2D block IO to the scattered
// path with its mask, instead of leaving it as is.

// The `vector.mask` op wrapping a transfer, if there is one, and how its mask
// lines up with the memref.
struct TransferMask {
  // The `vector.mask` op wrapping the transfer, or null if it is not masked.
  vector::MaskingOpInterface maskingOp;
  // Its mask, or null if the transfer is not masked.
  Value mask;
  // The memref dimension each mask dimension covers.
  SmallVector<unsigned> memrefDimOfMaskDim;
};

// Returns the `vector.mask` op wrapping `xferOp`, if any, together with the
// memref dimension each of its mask dimensions covers.
static TransferMask getTransferMask(VectorTransferOpInterface xferOp) {
  TransferMask result;
  auto maskableOp = cast<vector::MaskableOpInterface>(xferOp.getOperation());
  if (!maskableOp.isMasked())
    return result;
  result.maskingOp = maskableOp.getMaskingOp();
  result.mask = result.maskingOp.getMask();

  // The mask lists the memref dims the map reads, in memref order; e.g. for
  // (d0, d1, d2) -> (d2, 0, d1), they are [d1, d2].
  AffineMap map = xferOp.getPermutationMap();
  for (AffineExpr expr : map.getResults())
    if (auto dim = dyn_cast<AffineDimExpr>(expr))
      result.memrefDimOfMaskDim.push_back(dim.getPosition());
  llvm::sort(result.memrefDimOfMaskDim);
  // An all-broadcast map reads a single element, e.g.
  //
  //   vector.transfer_read %src[%i, %j], %pad
  //     {permutation_map = affine_map<(d0, d1) -> (0, 0)>}
  //     : memref<?x?xf32>, vector<4x8xf32>
  //
  // reads %src[%i, %j] and has a vector<1xi1> mask. lowerBroadcastRead reads
  // that element as a vector<1xf32> along d1, so the mask covers d1.
  if (result.memrefDimOfMaskDim.empty() && map.getNumInputs() > 0)
    result.memrefDimOfMaskDim.push_back(map.getNumInputs() - 1);
  return result;
}

// Returns the size `mask` keeps along each dim, e.g. [%m, 16] for
// `vector.create_mask %m, %c16`. Fails unless `mask` is a create_mask, a
// constant_mask, or an all-true constant.
static FailureOr<SmallVector<OpFoldResult>> getMaskDimSizes(Value mask) {
  auto maskTy = cast<VectorType>(mask.getType());
  if (auto createMask = mask.getDefiningOp<vector::CreateMaskOp>())
    return getAsOpFoldResult(createMask.getOperands());
  if (auto constantMask = mask.getDefiningOp<vector::ConstantMaskOp>())
    return getAsIndexOpFoldResult(mask.getContext(),
                                  constantMask.getMaskDimSizes());
  DenseElementsAttr dense;
  if (matchPattern(mask, m_Constant(&dense)) && dense.isSplat() &&
      dense.getSplatValue<bool>())
    return getAsIndexOpFoldResult(mask.getContext(), maskTy.getShape());
  return failure();
}

// Returns true if `shape` covers a single plane, its dims before the last two
// all being 1, e.g. 1x1x32x64.
static bool isSinglePlane(ArrayRef<int64_t> shape) {
  return llvm::all_of(shape.drop_back(2),
                      [](int64_t size) { return size == 1; });
}

// Returns true if an `xferOp` that is out of bounds along memref dim
// `memrefDim` can be lowered to 2D block IO (xegpu.load_nd/store_nd): the
// elements past the bound read as zero, or are not written. E.g. for a
// vector.transfer_read of a memref<?x?x?x?xf16>:
//   vector<16x32xf16>: true for every dim
//   vector<1x2x16x32xf16>: true only for the innermost dim
//   vector<1x1x16x32xf16>: true for every dim
static bool isOutOfBoundsDimHandledBy2DBlockIO(VectorTransferOpInterface xferOp,
                                               unsigned memrefDim) {
  VectorType vecTy = xferOp.getVectorType();
  int64_t memRank = xferOp.getShapedType().getRank();
  if (std::min(memRank, vecTy.getRank()) <= 2 || memrefDim == memRank - 1)
    return true;
  // emit2DBlockIOWithGuard takes an access of one plane over a slice of that
  // plane.
  return isSinglePlane(vecTy.getShape());
}

// Returns true if `numEnabled` is at least min(`dimSize`, `numInBounds`): at
// least the in-bounds count, at least the whole dim, or a min of terms that
// each are. E.g. the usual tail mask `affine.min (16, %d - %j)` is, by its two
// terms, while ValueBounds gives no lower bound for a min to prove it whole.
static bool
keepsInBoundsElements(OpFoldResult numEnabled, int64_t dimSize,
                      const ValueBoundsConstraintSet::Variable &numInBounds) {
  using VBCS = ValueBoundsConstraintSet;
  auto isAtLeastInBoundsPart = [&](const VBCS::Variable &v) {
    return VBCS::compare(v, VBCS::GE, numInBounds) ||
           VBCS::compare(
               v, VBCS::GE,
               VBCS::Variable(
                   Builder(numInBounds.getContext()).getIndexAttr(dimSize)));
  };
  if (isAtLeastInBoundsPart(VBCS::Variable(numEnabled)))
    return true;
  auto value = dyn_cast<Value>(numEnabled);
  if (!value)
    return false;
  if (auto minOp = value.getDefiningOp<arith::MinSIOp>())
    return keepsInBoundsElements(minOp.getLhs(), dimSize, numInBounds) &&
           keepsInBoundsElements(minOp.getRhs(), dimSize, numInBounds);
  if (auto minOp = value.getDefiningOp<affine::AffineMinOp>()) {
    AffineMap map = minOp.getAffineMap();
    return llvm::all_of(map.getResults(), [&](AffineExpr expr) {
      return isAtLeastInBoundsPart(VBCS::Variable(
          AffineMap::get(map.getNumDims(), map.getNumSymbols(), expr),
          minOp.getOperands()));
    });
  }
  return false;
}

// Returns true if lowering `xferOp` to 2D block IO can drop its mask along
// memref dim `memrefDim`, where the mask keeps the first `numEnabled` of
// `dimSize` elements: it keeps them all, or provably all those in bounds, as
// the boundary check does. E.g. for an 8x16 read of a memref<?x?xf32> at [%i,
// %j]:
//   16 along the columns: true, the mask keeps them all
//   `dim(%src, 1) - %j` along the columns: true, the mask stops where the
//     bounds do
//   `affine.min (16, dim(%src, 1) - %j)` along the columns: true, the mask
//     keeps every in-bounds column of the tile
//   `%groupRows` along the rows: false unless ValueBounds proves it at least
//     `dim(%src, 0) - %i`, as the mask may stop before the bounds do
static bool isMaskDimHandledBy2DBlockIO(VectorTransferOpInterface xferOp,
                                        OpFoldResult numEnabled,
                                        int64_t dimSize, unsigned memrefDim) {
  std::optional<int64_t> constNumEnabled = getConstantIntValue(numEnabled);
  if (constNumEnabled && *constNumEnabled >= dimSize)
    return true;
  if (!isOutOfBoundsDimHandledBy2DBlockIO(xferOp, memrefDim))
    return false;
  using VBCS = ValueBoundsConstraintSet;
  AffineExpr d0, d1;
  bindDims(xferOp.getContext(), d0, d1);
  VBCS::Variable numInBounds(AffineMap::get(2, 0, d0 - d1),
                             {VBCS::Variable(xferOp.getBase(), memrefDim),
                              VBCS::Variable(xferOp.getIndices()[memrefDim])});
  return keepsInBoundsElements(numEnabled, dimSize, numInBounds);
}

// Succeeds if lowering `xferOp` to 2D block IO can drop the mask of
// `xferMask`: the block IO leaves out the same elements along every dim (see
// isMaskDimHandledBy2DBlockIO). A read must also fill them with zero or poison,
// as load_nd fills them with zero.
//
// E.g. for an 8x16 tile at [%i, %j] of a dynamic 2D memref:
//
//   %m0 = memref.dim %src, %c0
//   %m1 = memref.dim %src, %c1
//   %rows = arith.subi %m0, %i
//   %cols = arith.subi %m1, %j
//   %m = vector.create_mask %rows, %cols : vector<8x16xi1>
//   %v = vector.mask %m {
//     vector.transfer_read %src[%i, %j], %cst
//       : memref<?x?xf32>, vector<8x16xf32>
//   } : vector<8x16xi1> -> vector<8x16xf32>
//
// the mask only leaves out the rows and columns past the end of %src. So does
// the boundary check, so the mask can be dropped.
static LogicalResult
isMaskReplaceableBy2DBlockIO(PatternRewriter &rewriter,
                             VectorTransferOpInterface xferOp,
                             TransferMask &xferMask) {
  if (auto readOp = dyn_cast<vector::TransferReadOp>(xferOp.getOperation())) {
    Value fill = xferMask.maskingOp.hasPassthru()
                     ? xferMask.maskingOp.getPassthru()
                     : readOp.getPadding();
    if (!isZeroOrPoison(fill))
      return rewriter.notifyMatchFailure(
          xferOp, "Masked read needs a zero or poison fill value");
  }
  FailureOr<SmallVector<OpFoldResult>> enabledSizes =
      getMaskDimSizes(xferMask.mask);
  if (failed(enabledSizes))
    return rewriter.notifyMatchFailure(xferOp, "Unrecognized mask");
  ArrayRef<int64_t> maskShape =
      cast<VectorType>(xferMask.mask.getType()).getShape();
  for (auto [numEnabled, dimSize, memrefDim] :
       llvm::zip_equal(*enabledSizes, maskShape, xferMask.memrefDimOfMaskDim))
    if (!isMaskDimHandledBy2DBlockIO(xferOp, numEnabled, dimSize, memrefDim))
      return rewriter.notifyMatchFailure(xferOp,
                                         "2D block IO cannot replace the mask");
  return success();
}

// Returns the passthru of `xferMask` rebuilt at `type`, for a rewrite that
// moves the mask to a read of another type, or null if there is none. The
// caller has checked it is zero or poison (see
// isMaskReplaceableBy2DBlockIO), so it is a splat of that.
static Value getPassthruOfType(PatternRewriter &rewriter, Location loc,
                               TransferMask &xferMask, VectorType type) {
  if (!xferMask.maskingOp || !xferMask.maskingOp.hasPassthru())
    return Value();
  if (xferMask.maskingOp.getPassthru().getDefiningOp<ub::PoisonOp>())
    return ub::PoisonOp::create(rewriter, loc, type);
  return arith::ConstantOp::create(rewriter, loc, type,
                                   rewriter.getZeroAttr(type));
}

// Returns the memref strides in vector-dimension order: the stride at vector
// dimension `v` is the stride of the memref dimension the permutation map has
// `v` read, so that stepping one element along `v` steps that far in memory.
//
// Example:
//   For a memref of rank 3 with strides `[s0, s1, s2]` read into a rank-2
//   vector through `(d0, d1, d2) -> (d2, d1)`, the result is `[s2, s1]`.
//
static SmallVector<Value> getStridesInVectorOrder(AffineMap permMap,
                                                  ArrayRef<Value> strides) {
  return llvm::map_to_vector(permMap.getResults(), [&](AffineExpr expr) {
    return strides[cast<AffineDimExpr>(expr).getPosition()];
  });
}

// Computes memory strides and a memref offset for vector transfer operations,
// handling both static and dynamic memrefs while applying permutation
// transformations for XeGPU lowering.
template <
    typename OpType,
    typename = std::enable_if_t<llvm::is_one_of<
        std::decay_t<OpType>, vector::TransferReadOp, vector::TransferWriteOp,
        vector::GatherOp, vector::ScatterOp>::value>>
static std::pair<SmallVector<Value>, Value>
computeMemrefMeta(OpType xferOp, PatternRewriter &rewriter) {
  SmallVector<Value> strides;
  Value baseMemref = xferOp.getBase();
  MemRefType memrefType = dyn_cast<MemRefType>(baseMemref.getType());

  Location loc = xferOp.getLoc();
  Value offsetVal = nullptr;
  if (memrefType.hasStaticShape()) {
    int64_t offset;
    SmallVector<int64_t> intStrides;
    if (failed(memrefType.getStridesAndOffset(intStrides, offset)))
      return {{}, offsetVal};
    bool hasDynamicStrides = llvm::any_of(intStrides, [](int64_t strideVal) {
      return ShapedType::isDynamic(strideVal);
    });

    if (!hasDynamicStrides)
      for (int64_t s : intStrides)
        strides.push_back(arith::ConstantIndexOp::create(rewriter, loc, s));

    if (!ShapedType::isDynamic(offset))
      offsetVal = arith::ConstantIndexOp::create(rewriter, loc, offset);
  }

  if (strides.empty() || !offsetVal) {
    // For dynamic shape memref, use memref.extract_strided_metadata to get
    // stride values
    unsigned rank = memrefType.getRank();
    Type indexType = rewriter.getIndexType();

    // Result types: [base_memref, offset, stride0, stride1, ..., strideN-1,
    // size0, size1, ..., sizeN-1]
    SmallVector<Type> resultTypes;
    resultTypes.push_back(MemRefType::get(
        {}, memrefType.getElementType())); // base memref (unranked)
    resultTypes.push_back(indexType);      // offset

    for (unsigned i = 0; i < rank; ++i)
      resultTypes.push_back(indexType); // strides

    for (unsigned i = 0; i < rank; ++i)
      resultTypes.push_back(indexType); // sizes

    auto meta = memref::ExtractStridedMetadataOp::create(
        rewriter, loc, resultTypes, baseMemref);

    if (strides.empty())
      strides.append(meta.getStrides().begin(), meta.getStrides().end());

    if (!offsetVal)
      offsetVal = meta.getOffset();
  }

  // Strides are returned in original memref order; permutation is applied in
  // computeOffsets only where offsets are indexed in vector order.
  return {strides, offsetVal};
}

// Adds the transfer's indices to `baseOffset`, the memref's own element offset:
// the element at `indices` sits at `baseOffset + sum(indices[d] * strides[d])`.
static Value computeBaseOffset(VectorTransferOpInterface xferOp,
                               PatternRewriter &rewriter,
                               ArrayRef<Value> strides, Value baseOffset) {
  Location loc = xferOp.getLoc();
  for (auto [index, stride] : llvm::zip_equal(xferOp.getIndices(), strides)) {
    Value contrib = arith::MulIOp::create(rewriter, loc, index, stride);
    baseOffset = arith::AddIOp::create(rewriter, loc, baseOffset, contrib);
  }
  return baseOffset;
}

// This function compute the vectors of localOffsets for scattered load/stores.
// It is used in the lowering of vector.transfer_read/write to
// load_gather/store_scatter Example:
//   %0 = vector.transfer_read %expand_shape[%block_id_y, %c0, %c0, %c0, %c0],
//               %cst {in_bounds = [true, true, true, true]}>} :
//               memref<8x4x2x6x32xbf16>, vector<4x2x6x32xbf16>
//
//   %6 = vector.step: vector<4xindex>
//   %7 = vector.step: vector<2xindex>
//   %8 = vector.step: vector<6xindex>
//   %9 = vector.step: vector<32xindex>
//   %10 = arith.mul %6, 384
//   %11 = arith.mul %7, 192
//   %12 = arith.mul %8, 32
//   %13 = arith.mul %9, 1
//   %14 = vector.shape_cast %10: vector<4xindex> -> vector<4x1x1x1xbf16>
//   %15 = vector.shape_cast %11: vector<2xindex> -> vector<1x2x1x1xbf16>
//   %16 = vector.shape_cast %12: vector<6xindex> -> vector<1x1x6x1xbf16>
//   %17 = vector.shape_cast %13: vector<32xindex> -> vector<1x1x1x32xbf16>
//   %18 = vector.broadcast %14: vector<4x1x1x1xbf16> -> vector<4x2x6x32xindex>
//   %19 = vector.broadcast %15: vector<1x2x1x1xbf16> -> vector<4x2x6x32xindex>
//   %20 = vector.broadcast %16: vector<1x1x6x1xbf16> -> vector<4x2x6x32xindex>
//   %21 = vector.broadcast %17: vector<1x1x1x32xbf16> -> vector<4x2x6x32xindex>
//   %22 = arith.add %18, %19
//   %23 = arith.add %20, %21
//   %local_offsets = arith.add %22, %23
//   %orig_offset = %block_id_y * 4x2x6x32 // consider using affine map
//   %offsets =  memref_offset + orig_offset + local_offsets
static Value computeOffsets(VectorTransferOpInterface xferOp,
                            PatternRewriter &rewriter, ArrayRef<Value> strides,
                            Value baseOffset) {
  Location loc = xferOp.getLoc();
  VectorType vectorType = xferOp.getVectorType();
  ArrayRef<int64_t> vectorShape = vectorType.getShape();

  // Create vector.step operations for each dimension
  SmallVector<Value> stepVectors;
  llvm::map_to_vector(vectorShape, [&](int64_t dim) {
    auto stepType = VectorType::get({dim}, rewriter.getIndexType());
    auto stepOp = vector::StepOp::create(rewriter, loc, stepType);
    stepVectors.push_back(stepOp);
    return stepOp;
  });

  SmallVector<Value> vectorStrides =
      getStridesInVectorOrder(xferOp.getPermutationMap(), strides);

  // Multiply step vectors by corresponding strides
  size_t vectorRank = vectorShape.size();
  SmallVector<Value> strideMultiplied;
  for (size_t i = 0; i < vectorRank; ++i) {
    Value strideValue = vectorStrides[i];
    auto mulType = dyn_cast<VectorType>(stepVectors[i].getType());
    auto bcastOp =
        vector::BroadcastOp::create(rewriter, loc, mulType, strideValue);
    auto mulOp = arith::MulIOp::create(rewriter, loc, stepVectors[i], bcastOp);
    strideMultiplied.push_back(mulOp);
  }

  // Shape cast each multiplied vector to add singleton dimensions
  SmallVector<Value> shapeCasted;
  for (size_t i = 0; i < vectorRank; ++i) {
    SmallVector<int64_t> newShape(vectorRank, 1);
    newShape[i] = vectorShape[i];
    auto newType = VectorType::get(newShape, rewriter.getIndexType());
    auto castOp = vector::ShapeCastOp::create(rewriter, loc, newType,
                                              strideMultiplied[i]);
    shapeCasted.push_back(castOp);
  }

  // Broadcast each shape-casted vector to full vector shape
  SmallVector<Value> broadcasted;
  auto fullIndexVectorType =
      VectorType::get(vectorShape, rewriter.getIndexType());
  for (Value shapeCastVal : shapeCasted) {
    auto broadcastOp = vector::BroadcastOp::create(
        rewriter, loc, fullIndexVectorType, shapeCastVal);
    broadcasted.push_back(broadcastOp);
  }

  // Add all broadcasted vectors together to compute local offsets
  Value localOffsets = broadcasted[0];
  for (size_t i = 1; i < broadcasted.size(); ++i)
    localOffsets =
        arith::AddIOp::create(rewriter, loc, localOffsets, broadcasted[i]);

  // Broadcast base offset to match vector shape
  baseOffset = computeBaseOffset(xferOp, rewriter, strides, baseOffset);
  Value bcastBase = vector::BroadcastOp::create(
      rewriter, loc, fullIndexVectorType, baseOffset);
  localOffsets = arith::AddIOp::create(rewriter, loc, bcastBase, localOffsets);
  return localOffsets;
}

// Returns the size of memref dimension `dim` as a value.
static Value getMemrefDimSize(VectorTransferOpInterface xferOp, unsigned dim,
                              PatternRewriter &rewriter) {
  Location loc = xferOp.getLoc();
  auto memrefTy = cast<MemRefType>(xferOp.getShapedType());
  if (memrefTy.isDynamicDim(dim))
    return memref::DimOp::create(rewriter, loc, xferOp.getBase(), dim)
        .getResult();
  return arith::ConstantIndexOp::create(rewriter, loc, memrefTy.getDimSize(dim))
      .getResult();
}

// Builds the mask a scattered access needs to stay within the source bounds.
//
// The element at vector position `i` along vector dimension `v` accesses memref
// dimension `d` (the one `v` maps to) at `indices[d] + i`, so it is in bounds
// iff `0 <= indices[d] + i < dim(d)`; a start index may be negative, so both
// ends are checked, with one unsigned compare. Dimensions the transfer declares
// in-bounds are skipped; non-vector dimensions are always in bounds by the op's
// contract. The per-dimension masks are spread over the full vector shape and
// combined, the same way `computeOffsets` spreads the per-dimension offsets.
//
// Example, for a `vector<8xf32>` read of a `memref<?xf32>` at `%off`:
//   %dim = memref.dim %src, %c0
//   %step = vector.step : vector<8xindex>
//   %off_v = vector.broadcast %off : index to vector<8xindex>
//   %idx = arith.addi %step, %off_v : vector<8xindex>
//   %dim_v = vector.broadcast %dim : index to vector<8xindex>
//   %mask = arith.cmpi ult, %idx, %dim_v : vector<8xindex>
static Value computeInBoundsMask(VectorTransferOpInterface xferOp,
                                 PatternRewriter &rewriter) {
  Location loc = xferOp.getLoc();
  ArrayRef<int64_t> vectorShape = xferOp.getVectorType().getShape();
  auto maskType = VectorType::get(vectorShape, rewriter.getI1Type());
  AffineMap map = xferOp.getPermutationMap();
  OperandRange indices = xferOp.getIndices();

  Value mask;
  for (unsigned v = 0, e = vectorShape.size(); v < e; ++v) {
    if (xferOp.isDimInBounds(v))
      continue;
    unsigned d = cast<AffineDimExpr>(map.getResult(v)).getPosition();
    Value bound = getMemrefDimSize(xferOp, d, rewriter);
    auto stepType = VectorType::get({vectorShape[v]}, rewriter.getIndexType());
    Value step = vector::StepOp::create(rewriter, loc, stepType);
    Value startVec =
        vector::BroadcastOp::create(rewriter, loc, stepType, indices[d]);
    Value idx = arith::AddIOp::create(rewriter, loc, step, startVec);
    Value boundVec =
        vector::BroadcastOp::create(rewriter, loc, stepType, bound);
    Value dimMask = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, idx, boundVec);
    if (vectorShape.size() > 1) {
      SmallVector<int64_t> expandedShape(vectorShape.size(), 1);
      expandedShape[v] = vectorShape[v];
      dimMask = vector::ShapeCastOp::create(
          rewriter, loc, VectorType::get(expandedShape, rewriter.getI1Type()),
          dimMask);
      dimMask = vector::BroadcastOp::create(rewriter, loc, maskType, dimMask);
    }
    mask = mask
               ? arith::AndIOp::create(rewriter, loc, mask, dimMask).getResult()
               : dimMask;
  }
  if (mask)
    return mask;
  return vector::ConstantMaskOp::create(rewriter, loc, maskType, vectorShape);
}

// Builds that mask as a scalar `i1`, for a transfer of a single element. The
// element sits at `indices`, so the check at `i == 0` reduces to
// `0 <= indices[d] < dim(d)`, which needs no step vector. The dimensions
// checked are the same.
//
// Example, for a `vector<1xf32>` read of a `memref<?xf32>` at `%off`:
//   %dim = memref.dim %src, %c0
//   %mask = arith.cmpi ult, %off, %dim : index
static Value computeUnitInBoundsMask(VectorTransferOpInterface xferOp,
                                     PatternRewriter &rewriter) {
  Location loc = xferOp.getLoc();
  AffineMap map = xferOp.getPermutationMap();
  OperandRange indices = xferOp.getIndices();

  Value mask;
  for (unsigned v = 0, e = xferOp.getVectorType().getRank(); v < e; ++v) {
    if (xferOp.isDimInBounds(v))
      continue;
    unsigned d = cast<AffineDimExpr>(map.getResult(v)).getPosition();
    Value bound = getMemrefDimSize(xferOp, d, rewriter);
    Value dimMask = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, indices[d], bound);
    mask = mask
               ? arith::AndIOp::create(rewriter, loc, mask, dimMask).getResult()
               : dimMask;
  }
  if (mask)
    return mask;
  return arith::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(true));
}

// Compute the element-wise offsets for vector.gather or vector.scatter ops.
//
// This function linearizes the base offsets of the gather/scatter operation
// and combines them with the per-element indices to produce a final vector of
// memory offsets.
template <
    typename OpType,
    typename = std::enable_if_t<llvm::is_one_of<
        std::decay_t<OpType>, vector::GatherOp, vector::ScatterOp>::value>>
static Value computeOffsets(PatternRewriter &rewriter, OpType gatScatOp,
                            ArrayRef<Value> strides, Value baseOffset) {
  Location loc = gatScatOp.getLoc();
  SmallVector<Value> offsets = gatScatOp.getOffsets();
  for (size_t i = 0; i < offsets.size(); ++i) {
    Value offsetContrib =
        arith::MulIOp::create(rewriter, loc, offsets[i], strides[i]);
    baseOffset =
        arith::AddIOp::create(rewriter, loc, baseOffset, offsetContrib);
  }
  Value indices = gatScatOp.getIndices();
  VectorType vecType = cast<VectorType>(indices.getType());

  Value strideVector =
      vector::BroadcastOp::create(rewriter, loc, vecType, strides.back())
          .getResult();
  Value stridedIndices =
      arith::MulIOp::create(rewriter, loc, strideVector, indices).getResult();

  Value baseVector =
      vector::BroadcastOp::create(
          rewriter, loc,
          VectorType::get(vecType.getShape(), rewriter.getIndexType()),
          baseOffset)
          .getResult();
  return arith::AddIOp::create(rewriter, loc, baseVector, stridedIndices)
      .getResult();
}

// Collapses shapes of a nD memref to the target rank while applying offsets for
// the collapsed dimensions. Returns the new memref value and the remaining
// offsets for the last targetRank dimensions. For example:
//   input: %memref = memref<2x4x8x32xf32>, offsets=[%i0, %i1, %i2, %i3],
//   output: %memref[%i0, %i1, 0, 0] -> memref<8x32xf32>, offsets: [%i2, %i3]
static std::pair<Value, SmallVector<OpFoldResult>>
convertMemrefAndOffsetsToTargetRank(PatternRewriter &rewriter, Location loc,
                                    Value memref,
                                    SmallVector<OpFoldResult> offsets,
                                    int64_t targetRank) {
  auto memrefType = cast<MemRefType>(memref.getType());
  unsigned rank = memrefType.getRank();

  if (rank <= targetRank)
    return {memref, offsets};

  int64_t numCombinedDims = rank - targetRank;
  SmallVector<OpFoldResult> subviewOffsets;
  SmallVector<OpFoldResult> subviewSizes;
  SmallVector<OpFoldResult> subviewStrides;

  // For the combined dimensions: use the provided offsets, size=1, stride=1
  for (unsigned i = 0; i < numCombinedDims; ++i) {
    subviewOffsets.push_back(offsets[i]);
    subviewSizes.push_back(rewriter.getI64IntegerAttr(1));
    subviewStrides.push_back(rewriter.getI64IntegerAttr(1));
  }

  // For the last targetRank dimensions: offset=0, use full size, stride=1
  SmallVector<int64_t> resultShape;
  auto originalShape = memrefType.getShape();
  auto meta = memref::ExtractStridedMetadataOp::create(rewriter, loc, memref);
  for (unsigned i = numCombinedDims; i < rank; ++i) {
    subviewOffsets.push_back(rewriter.getI64IntegerAttr(0));
    if (ShapedType::isDynamic(originalShape[i])) {
      subviewSizes.push_back(meta.getSizes()[i]);
      resultShape.push_back(ShapedType::kDynamic);
    } else {
      subviewSizes.push_back(rewriter.getI64IntegerAttr(originalShape[i]));
      resultShape.push_back(originalShape[i]);
    }
    subviewStrides.push_back(rewriter.getI64IntegerAttr(1));
  }

  auto resultType = memref::SubViewOp::inferRankReducedResultType(
      resultShape, memrefType, subviewOffsets, subviewSizes, subviewStrides);
  auto subviewOp =
      memref::SubViewOp::create(rewriter, loc, resultType, memref,
                                subviewOffsets, subviewSizes, subviewStrides);

  // Return the remaining offsets for the last targetRank dimensions
  SmallVector<OpFoldResult> newOffsets(offsets.begin() + numCombinedDims,
                                       offsets.end());
  return {subviewOp.getResult(), newOffsets};
}

// Returns the slice of `memref` one access of `accessShape` touches, and the
// offsets the access takes into it, e.g. for a masked vector<1x1x16x32xf16>
// read of a memref<?x?x?x?xf16> at [%b, %h, %i, %j]:
//
//   %batches = affine.min (1, %d0 - %b)
//   %heads = affine.min (1, %d1 - %h)
//   %rows = affine.min (16, %d2 - %i)
//   %cols = affine.min (32, %d3 - %j)
//   %m = vector.create_mask %batches, %heads, %rows, %cols
//       : vector<1x1x16x32xi1>
//   vector.mask %m { vector.transfer_read %src[%b, %h, %i, %j], %zero ... }
//
// it returns %s and the offsets [0, 0, %i, %j], as if the read were
//
//   %s = memref.subview %src[%b, %h, 0, 0] [1, 1, %d2, %d3] [1, 1, 1, 1]
//       : memref<?x?x?x?xf16> to memref<1x1x?x?xf16, strided<...>>
//   vector.mask %m { vector.transfer_read %s[%c0, %c0, %i, %j], %zero ... }
//
// where %d0 to %d3 are the sizes of %src.
//
// The slice moves the base address to %b and %h, which may be out of bounds, so
// emit2DBlockIOWithGuard guards them. A vector<16x32xf16> access gets the same
// slice, rank-reduced to memref<?x?xf16>, but no guard: it does not have the
// dims of %b and %h, so the transfer requires them to be in bounds.
static std::pair<Value, SmallVector<OpFoldResult>>
sliceMemrefToAccessRegion(PatternRewriter &rewriter, Location loc, Value memref,
                          ArrayRef<OpFoldResult> offsets,
                          ArrayRef<int64_t> accessShape) {
  auto memrefType = cast<MemRefType>(memref.getType());
  int64_t rank = memrefType.getRank();
  int64_t targetRank = accessShape.size();
  int64_t numCollapsedDims = rank - targetRank;
  assert(rank > 2 && targetRank >= 2 && numCollapsedDims >= 0 &&
         "Expects a high-dimensional source and an at least 2D access");

  ArrayRef<int64_t> sourceShape = memrefType.getShape();
  auto meta = memref::ExtractStridedMetadataOp::create(rewriter, loc, memref);
  SmallVector<OpFoldResult> subviewOffsets;
  SmallVector<OpFoldResult> subviewSizes;
  SmallVector<OpFoldResult> subviewStrides(rank, rewriter.getI64IntegerAttr(1));
  SmallVector<int64_t> resultShape;
  for (int64_t d = 0; d < rank; ++d) {
    // The innermost two dimensions are the surface: they keep their offsets on
    // the access and stay at full extent. The leading ones are resolved here.
    bool isSurfaceDim = d >= rank - 2;
    subviewOffsets.push_back(isSurfaceDim ? rewriter.getI64IntegerAttr(0)
                                          : offsets[d]);
    if (d < numCollapsedDims) {
      // Collapsed away by the rank reduction below, so a single position.
      subviewSizes.push_back(rewriter.getI64IntegerAttr(1));
      continue;
    }
    if (!isSurfaceDim) {
      subviewSizes.push_back(
          rewriter.getI64IntegerAttr(accessShape[d - numCollapsedDims]));
      resultShape.push_back(accessShape[d - numCollapsedDims]);
      continue;
    }
    if (ShapedType::isDynamic(sourceShape[d])) {
      subviewSizes.push_back(meta.getSizes()[d]);
      resultShape.push_back(ShapedType::kDynamic);
    } else {
      subviewSizes.push_back(rewriter.getI64IntegerAttr(sourceShape[d]));
      resultShape.push_back(sourceShape[d]);
    }
  }

  auto resultType = memref::SubViewOp::inferRankReducedResultType(
      resultShape, memrefType, subviewOffsets, subviewSizes, subviewStrides);
  auto subviewOp =
      memref::SubViewOp::create(rewriter, loc, resultType, memref,
                                subviewOffsets, subviewSizes, subviewStrides);

  // The slice starts at the leading offsets, so only the innermost two are
  // still to be applied by the access itself.
  SmallVector<OpFoldResult> newOffsets(targetRank, rewriter.getIndexAttr(0));
  newOffsets[targetRank - 2] = offsets[rank - 2];
  newOffsets[targetRank - 1] = offsets[rank - 1];
  return {subviewOp.getResult(), newOffsets};
}

// Emits a 2D block load or store, built by `emit2DBlockIO`, on the plane it
// accesses, guarding the leading offsets that may be out of bounds. E.g. for a
// vector<1x1x16x32xf16> read of a memref<?x?x?x?xf16> at [%b, %h, %i, %j]:
//
//   %in0 = arith.cmpi ult, %b, %d0 : index
//   %in1 = arith.cmpi ult, %h, %d1 : index
//   %in = arith.andi %in0, %in1 : i1
//   %r = scf.if %in -> (vector<1x1x16x32xf16>) {
//     %s = memref.subview %src[%b, %h, 0, 0] [1, 1, %d2, %d3] [1, 1, 1, 1]
//         : memref<?x?x?x?xf16> to memref<1x1x?x?xf16, strided<...>>
//     <emit2DBlockIO(%s, [0, 0, %i, %j])>
//   } else {
//     scf.yield %zero
//   }
//
// Parameters:
//  - `accessShape`: the shape to load or store, in memory order: 16x32 for a
//    transposing read of a vector<32x16xf16>.
//  - `boundaryCheck`: whether the access is masked or may be out of bounds.
//  - `inBoundsLeadingDims`: for each memref dim, whether it is a leading dim
//    whose offset is known to be in bounds, so that it needs no guard.
//  - `resultType`: the type of the value read, or null for a write.
//  - `emit2DBlockIO`: builds the descriptor and the load or store for the given
//    memref and offsets. Returns the value read, or null for a write.
static Value emit2DBlockIOWithGuard(
    PatternRewriter &rewriter, Location loc, Value memref,
    SmallVector<OpFoldResult> offsets, ArrayRef<int64_t> accessShape,
    bool boundaryCheck, ArrayRef<bool> inBoundsLeadingDims,
    VectorType resultType,
    function_ref<Value(Value, ArrayRef<OpFoldResult>)> emit2DBlockIO) {
  auto memrefType = cast<MemRefType>(memref.getType());
  int64_t memrefRank = memrefType.getRank();
  int64_t vecRank = accessShape.size();
  // The boundary check only works along the rows and columns of one plane, so a
  // checked access of one plane needs a slice of it.
  bool needsPlaneSlice =
      boundaryCheck && memrefRank > 2 && isSinglePlane(accessShape);

  Value guard;
  // Skip the leading dims the memref has but the vector does not: the user must
  // guarantee that their offsets are in bounds.
  for (int64_t d = memrefRank - vecRank; d + 2 < memrefRank; ++d) {
    if (!needsPlaneSlice || inBoundsLeadingDims[d])
      continue;
    std::optional<int64_t> offset = getConstantIntValue(offsets[d]);
    bool isDynamic = memrefType.isDynamicDim(d);
    if (offset && !isDynamic && *offset >= 0 &&
        *offset < memrefType.getDimSize(d))
      continue;
    Value inBounds = rewriter.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ult,
        getValueOrCreateConstantIndexOp(rewriter, loc, offsets[d]),
        getValueOrCreateConstantIndexOp(
            rewriter, loc, memref::getMixedSize(rewriter, loc, memref, d)));
    guard = guard ? rewriter.createOrFold<arith::AndIOp>(loc, guard, inBounds)
                  : inBounds;
  }

  if (!guard) {
    bool isSliced =
        memrefRank == vecRank && isSinglePlane(memrefType.getShape());
    auto [src, indices] = needsPlaneSlice && !isSliced
                              ? sliceMemrefToAccessRegion(rewriter, loc, memref,
                                                          offsets, accessShape)
                              : convertMemrefAndOffsetsToTargetRank(
                                    rewriter, loc, memref, offsets, vecRank);
    return emit2DBlockIO(src, indices);
  }

  auto createZero = [&]() -> Value {
    return arith::ConstantOp::create(rewriter, loc, resultType,
                                     rewriter.getZeroAttr(resultType));
  };
  if (matchPattern(guard, m_Zero()))
    return resultType ? createZero() : Value();

  // Without results, the builder adds the then block's scf.yield.
  auto ifOp = resultType ? scf::IfOp::create(rewriter, loc, resultType, guard,
                                             /*addThenBlock=*/true,
                                             /*addElseBlock=*/true)
                         : scf::IfOp::create(rewriter, loc, guard,
                                             /*withElseRegion=*/false);
  OpBuilder::InsertionGuard insertGuard(rewriter);
  rewriter.setInsertionPointToStart(ifOp.thenBlock());
  auto [src, indices] =
      sliceMemrefToAccessRegion(rewriter, loc, memref, offsets, accessShape);
  Value loaded = emit2DBlockIO(src, indices);
  if (!resultType)
    return {};
  scf::YieldOp::create(rewriter, loc, loaded);
  rewriter.setInsertionPointToStart(ifOp.elseBlock());
  scf::YieldOp::create(rewriter, loc, createZero());
  return ifOp.getResult(0);
}

// Returns, per memref dim of `xferOp`, whether it is a leading dim whose offset
// is known to be in bounds: the dim is `in_bounds` and the mask, if any, keeps
// it. E.g. for a masked vector<1x1x16x32xf16> read of a memref<?x?x?x?xf16> at
// [%b, %h, %i, %j]:
//
//   %m = vector.create_mask %c1, %heads, %rows, %cols : vector<1x1x16x32xi1>
//   vector.mask %m { vector.transfer_read %src[%b, %h, %i, %j], %zero ... }
//
// it returns [true, false, false, false]: %b needs no guard, but %h does, as
// %heads may be 0. The rows and columns are left to the boundary check.
static SmallVector<bool>
getInBoundsLeadingDims(VectorTransferOpInterface xferOp,
                       TransferMask &xferMask) {
  int64_t rank = xferOp.getShapedType().getRank();
  SmallVector<bool> inBounds(rank, false);
  // The caller has checked the mask can be read (see
  // isMaskReplaceableBy2DBlockIO).
  SmallVector<OpFoldResult> enabledSizes;
  if (xferMask.mask)
    enabledSizes = *getMaskDimSizes(xferMask.mask);
  AffineMap map = xferOp.getPermutationMap();
  for (int64_t d = 0; d + 2 < rank; ++d) {
    std::optional<unsigned> vecDim =
        map.getResultPosition(getAffineDimExpr(d, map.getContext()));
    if (!vecDim || !xferOp.isDimInBounds(*vecDim))
      continue;
    if (xferMask.mask) {
      int64_t k = std::distance(xferMask.memrefDimOfMaskDim.begin(),
                                llvm::find(xferMask.memrefDimOfMaskDim, d));
      std::optional<int64_t> enabled = getConstantIntValue(enabledSizes[k]);
      if (!enabled || *enabled < 1)
        continue;
    }
    inBounds[d] = true;
  }
  return inBounds;
}

template <
    typename OpType,
    typename = std::enable_if_t<llvm::is_one_of<
        std::decay_t<OpType>, vector::TransferReadOp, vector::TransferWriteOp,
        vector::GatherOp, vector::ScatterOp>::value>>
// Convert memref to i64 base pointer
static Value memrefToIndexPtr(OpType xferOp, PatternRewriter &rewriter) {
  Location loc = xferOp.getLoc();
  auto indexPtr = memref::ExtractAlignedPointerAsIndexOp::create(
                      rewriter, loc, xferOp.getBase())
                      .getResult();
  return arith::IndexCastOp::create(rewriter, loc, rewriter.getI64Type(),
                                    indexPtr)
      .getResult();
}

// Returns true if every use of `vec` extracts a scalar element from it. An
// unused value does not qualify.
static bool isUsedAsScalar(Value vec) {
  if (vec.use_empty())
    return false;
  return llvm::all_of(vec.getUsers(), [](Operation *user) {
    auto extractOp = dyn_cast<vector::ExtractOp>(user);
    return extractOp && !isa<VectorType>(extractOp.getResult().getType());
  });
}

// Lowers a transfer of a single element to a scalar `xegpu.load`.
//
// The transfer touches one location, which its own indices name, so the load
// takes a scalar offset and a scalar mask - no descriptor, no lane vectors -
// and the result is broadcast back to the transfer's unit-size vector type.
//
//   %off = arith.addi %base, %contrib : index
//   %inb = arith.cmpi slt, %idx, %dim : index
//   %val = xegpu.load %src[%off], %inb : i64, index, i1 -> f32
//   %vec = vector.broadcast %val : f32 to vector<1xf32>
static LogicalResult lowerToScalarLoadOp(vector::TransferReadOp readOp,
                                         PatternRewriter &rewriter) {
  Location loc = readOp.getLoc();
  VectorType vectorType = readOp.getVectorType();
  if (!isa<MemRefType>(readOp.getShapedType()))
    return rewriter.notifyMatchFailure(readOp, "Expected memref source");

  auto meta = computeMemrefMeta(readOp, rewriter);
  if (meta.first.empty())
    return rewriter.notifyMatchFailure(readOp, "Failed to compute strides");

  Value offset = computeBaseOffset(readOp, rewriter, meta.first, meta.second);
  Value flatMemref = memrefToIndexPtr(readOp, rewriter);

  Value mask = computeUnitInBoundsMask(readOp, rewriter);
  auto loadOp = xegpu::LoadGatherOp::create(
      rewriter, loc, vectorType.getElementType(), flatMemref, offset, mask,
      /*l1_hint=*/xegpu::CachePolicyAttr{},
      /*l2_hint=*/xegpu::CachePolicyAttr{},
      /*l3_hint=*/xegpu::CachePolicyAttr{},
      /*layout=*/nullptr, /*contiguity=*/nullptr);

  // A masked-off xegpu.load is unspecified, so the padding has to be applied
  // explicitly, as in lowerToScatteredLoadOp. A poison padding is "don't care".
  Value scalar = loadOp.getResult();
  if (readOp.hasOutOfBoundsDim() &&
      !readOp.getPadding().getDefiningOp<ub::PoisonOp>())
    scalar = arith::SelectOp::create(rewriter, loc, mask, scalar,
                                     readOp.getPadding());

  rewriter.replaceOpWithNewOp<vector::BroadcastOp>(readOp, vectorType, scalar);
  return success();
}

static LogicalResult lowerToScatteredLoadOp(vector::TransferReadOp readOp,
                                            PatternRewriter &rewriter) {

  Location loc = readOp.getLoc();
  VectorType vectorType = readOp.getVectorType();
  auto memrefType = dyn_cast<MemRefType>(readOp.getShapedType());
  if (!memrefType)
    return rewriter.notifyMatchFailure(readOp, "Expected memref source");

  auto meta = computeMemrefMeta(readOp, rewriter);
  if (meta.first.empty())
    return rewriter.notifyMatchFailure(readOp, "Failed to compute strides");

  Value localOffsets =
      computeOffsets(readOp, rewriter, meta.first, meta.second);

  Value flatMemref = memrefToIndexPtr(readOp, rewriter);

  Value mask = computeInBoundsMask(readOp, rewriter);
  auto gatherOp = xegpu::LoadGatherOp::create(
      rewriter, loc, vectorType, flatMemref, localOffsets, mask,
      /*l1_hint=*/xegpu::CachePolicyAttr{},
      /*l2_hint=*/xegpu::CachePolicyAttr{},
      /*l3_hint=*/xegpu::CachePolicyAttr{},
      /*layout=*/nullptr, /*contiguity=*/nullptr);

  // The masked-off lanes of an xegpu.load are unspecified, so the transfer's
  // padding has to be applied explicitly. A poison padding leaves them "don't
  // care", so the select can be skipped.
  Value result = gatherOp.getResult();
  if (readOp.hasOutOfBoundsDim() &&
      !readOp.getPadding().getDefiningOp<ub::PoisonOp>()) {
    Value padding = vector::BroadcastOp::create(rewriter, loc, vectorType,
                                                readOp.getPadding());
    result = arith::SelectOp::create(rewriter, loc, mask, result, padding);
  }

  rewriter.replaceOp(readOp, result);
  return success();
}

// An nd block load fetches a 2D block, which a 1D transfer does not ask for -
// but a leading unit dimension gives it one:
//
//   %v = vector.transfer_read %src[%i0, %i1]
//     : memref<32x64xf32>, vector<16xf32>
// becomes
//   %b = vector.transfer_read %src[%i0, %i1]
//     : memref<32x64xf32>, vector<1x16xf32>
//   %v = vector.shape_cast %b : vector<1x16xf32> to vector<16xf32>
//
// A masked transfer gets a masked block read, its mask keeping the first `size`
// elements as a `1 x size` box, and its zero passthru rebuilt at the new type:
//
//   %m = vector.create_mask %n : vector<16xi1>
//   %pt = arith.constant dense<0.0> : vector<16xf32>
//   %v = vector.mask %m, %pt { vector.transfer_read ... vector<16xf32> }
// becomes
//   %m2 = vector.create_mask %c1, %n : vector<1x16xi1>
//   %pt2 = arith.constant dense<0.0> : vector<1x16xf32>
//   %b = vector.mask %m2, %pt2 { vector.transfer_read ... vector<1x16xf32> }
//   %v = vector.shape_cast %b : vector<1x16xf32> to vector<16xf32>
static LogicalResult lowerToUnitDimRead(vector::TransferReadOp readOp,
                                        TransferMask &xferMask,
                                        PatternRewriter &rewriter) {
  VectorType vecTy = readOp.getVectorType();
  AffineMap map = readOp.getPermutationMap();
  int64_t numInputs = map.getNumInputs();
  int64_t pos = cast<AffineDimExpr>(map.getResult(0)).getPosition();
  // Along another dim the read would need a <Nx1> block, which the layouts
  // downstream cannot distribute; the scattered path takes it instead.
  if (numInputs < 2 || pos != numInputs - 1)
    return rewriter.notifyMatchFailure(
        readOp, "1D transfer does not run along the innermost dimension");

  // The caller has checked the mask with isMaskReplaceableBy2DBlockIO,
  // which recognizes only masks getMaskDimSizes can read.
  Value mask = xferMask.mask;
  FailureOr<SmallVector<OpFoldResult>> enabledSizes;
  if (mask) {
    enabledSizes = getMaskDimSizes(mask);
    if (failed(enabledSizes))
      return rewriter.notifyMatchFailure(readOp, "Unrecognized mask");
  }

  Location loc = readOp.getLoc();
  Operation *opToReplace = vector::getMaskingOpOrSelf(readOp);
  rewriter.setInsertionPoint(opToReplace);
  int64_t numElems = vecTy.getDimSize(0);
  Operation *block = vector::TransferReadOp::create(
      rewriter, loc, VectorType::get({1, numElems}, vecTy.getElementType()),
      readOp.getBase(), readOp.getIndices(),
      AffineMapAttr::get(
          AffineMap::getMinorIdentityMap(numInputs, 2, map.getContext())),
      readOp.getPadding(), /*mask=*/Value(),
      rewriter.getBoolArrayAttr({true, readOp.isDimInBounds(0)}));
  if (mask) {
    OpFoldResult numEnabled = (*enabledSizes)[0];
    Value numEnabledValue =
        isa<Value>(numEnabled)
            ? cast<Value>(numEnabled)
            : arith::ConstantIndexOp::create(rewriter, loc,
                                             *getConstantIntValue(numEnabled))
                  .getResult();
    Value blockMask = vector::CreateMaskOp::create(
        rewriter, loc, VectorType::get({1, numElems}, rewriter.getI1Type()),
        {arith::ConstantIndexOp::create(rewriter, loc, 1), numEnabledValue});
    block = vector::maskOperation(
        rewriter, block, blockMask,
        getPassthruOfType(rewriter, loc, xferMask,
                          cast<VectorType>(block->getResult(0).getType())));
  }

  rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(opToReplace, vecTy,
                                                   block->getResult(0));
  return success();
}

// Lowers a transfer whose permutation map broadcasts some vector dims into a
// read of just the data, plus the vector ops that expand it back, e.g.:
//
//   %r = vector.transfer_read %src[%i0, %i1, %i2], %pad
//     {permutation_map = affine_map<(d0, d1, d2) -> (d2, 0)>}
//     : memref<256x32x512xf16>, vector<64x64xf16>
// becomes
//   %v = vector.transfer_read %src[%i0, %i1, %i2], %pad
//     {permutation_map = affine_map<(d0, d1, d2) -> (d2)>}
//     : memref<256x32x512xf16>, vector<64xf16>
//   %c = vector.shape_cast %v : vector<64xf16> to vector<1x64xf16>
//   %t = vector.transpose %c, [1, 0] : vector<1x64xf16> to vector<64x1xf16>
//   %r = vector.broadcast %t : vector<64x1xf16> to vector<64x64xf16>
//
// A mask has no dim for a broadcast result, so it already fits the smaller
// read: `vector.create_mask %n : vector<64xi1>` masks both. A passthru is
// rebuilt at the smaller read's type.
static LogicalResult lowerBroadcastRead(vector::TransferReadOp readOp,
                                        TransferMask &xferMask,
                                        PatternRewriter &rewriter) {
  Location loc = readOp.getLoc();
  Operation *opToReplace = vector::getMaskingOpOrSelf(readOp);
  rewriter.setInsertionPoint(opToReplace);
  VectorType vecTy = readOp.getVectorType();
  ArrayRef<int64_t> vecShape = vecTy.getShape();
  AffineMap map = readOp.getPermutationMap();
  int64_t vecRank = vecTy.getRank();

  SmallVector<int64_t> dataPos, bcastPos;
  for (int64_t i = 0; i < vecRank; ++i) {
    if (isa<AffineDimExpr>(map.getResult(i)))
      dataPos.push_back(i);
    else
      bcastPos.push_back(i);
  }

  SmallVector<AffineExpr> readExprs;
  SmallVector<int64_t> readShape;
  SmallVector<bool> readInBounds;
  for (int64_t i : dataPos) {
    readExprs.push_back(map.getResult(i));
    readShape.push_back(vecShape[i]);
    readInBounds.push_back(readOp.isDimInBounds(i));
  }
  // An all-broadcast map, e.g. (d0, d1) -> (0, 0), reads only %src[%i, %j].
  // A 0D read is not supported, so read that element as a vector<1xf32> along
  // the innermost dim.
  if (readExprs.empty()) {
    readExprs.push_back(rewriter.getAffineDimExpr(map.getNumInputs() - 1));
    readShape.push_back(1);
    readInBounds.push_back(true);
  }

  auto readTy = VectorType::get(readShape, vecTy.getElementType());
  AffineMap readMap =
      AffineMap::get(map.getNumInputs(), 0, readExprs, map.getContext());
  Value mask = xferMask.mask;
  if (mask &&
      mask.getType() != vector::inferTransferOpMaskType(readTy, readMap))
    return rewriter.notifyMatchFailure(readOp, "Mask does not fit the read");
  Operation *readOrMask = vector::TransferReadOp::create(
      rewriter, loc, readTy, readOp.getBase(), readOp.getIndices(),
      AffineMapAttr::get(readMap), readOp.getPadding(), /*mask=*/Value(),
      rewriter.getBoolArrayAttr(readInBounds));
  readOrMask =
      vector::maskOperation(rewriter, readOrMask, mask,
                            getPassthruOfType(rewriter, loc, xferMask, readTy));
  Value read = readOrMask->getResult(0);

  // Expand back as in the example above: vector<64xf16> to vector<1x64xf16>,
  // transposed to vector<64x1xf16>, then broadcast to vector<64x64xf16>.
  SmallVector<int64_t> order(bcastPos);
  llvm::append_range(order, dataPos);
  SmallVector<int64_t> castShape(bcastPos.size(), 1);
  for (int64_t i : dataPos)
    castShape.push_back(vecShape[i]);
  auto castTy = VectorType::get(castShape, vecTy.getElementType());
  Value cast = castTy == readTy
                   ? read
                   : vector::ShapeCastOp::create(rewriter, loc, castTy, read);

  if (!llvm::is_sorted(order)) {
    SmallVector<int64_t> perm(vecRank);
    for (int64_t i = 0; i < vecRank; ++i)
      perm[order[i]] = i;
    cast = vector::TransposeOp::create(rewriter, loc, cast, perm);
  }

  if (cast.getType() == vecTy)
    rewriter.replaceOp(opToReplace, cast);
  else
    rewriter.replaceOpWithNewOp<vector::BroadcastOp>(opToReplace, vecTy, cast);
  return success();
}

static LogicalResult lowerToScatteredStoreOp(vector::TransferWriteOp writeOp,
                                             PatternRewriter &rewriter) {

  Location loc = writeOp.getLoc();
  auto memrefType = dyn_cast<MemRefType>(writeOp.getShapedType());
  if (!memrefType)
    return rewriter.notifyMatchFailure(writeOp, "Expected memref source");

  auto meta = computeMemrefMeta(writeOp, rewriter);
  if (meta.first.empty())
    return rewriter.notifyMatchFailure(writeOp, "Failed to compute strides");

  Value localOffsets =
      computeOffsets(writeOp, rewriter, meta.first, meta.second);

  Value flatMemref = memrefToIndexPtr(writeOp, rewriter);

  // Out-of-bounds elements are simply not stored, so the mask is all this
  // needs - no counterpart to the read's padding.
  Value mask = computeInBoundsMask(writeOp, rewriter);
  xegpu::StoreScatterOp::create(rewriter, loc, writeOp.getVector(), flatMemref,
                                localOffsets, mask,
                                /*l1_hint=*/xegpu::CachePolicyAttr{},
                                /*l2_hint=*/xegpu::CachePolicyAttr{},
                                /*l3_hint=*/xegpu::CachePolicyAttr{},
                                /*layout=*/nullptr, /*contiguity=*/nullptr);
  rewriter.eraseOp(writeOp);
  return success();
}

// Rewrites a transfer_read whose permutation map broadcasts some vector
// dimensions into a transfer of just the data in memory plus the vector ops
// that expand it back (see lowerBroadcastRead), so that the conversion
// patterns only see maps without broadcast results.
struct LegalizeBroadcastTransferRead
    : public OpRewritePattern<vector::TransferReadOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    if (readOp.getPermutationMap().getBroadcastDims().empty())
      return rewriter.notifyMatchFailure(readOp, "No broadcast dimension");
    if (failed(transferPreconditions(rewriter, readOp)))
      return failure();
    // Masked reads end up as nd block loads, so only take a mask they can drop.
    TransferMask xferMask = getTransferMask(readOp);
    if (xferMask.maskingOp &&
        failed(isMaskReplaceableBy2DBlockIO(rewriter, readOp, xferMask)))
      return failure();
    return lowerBroadcastRead(readOp, xferMask, rewriter);
  }
};

// Returns the mask dims of `xferMask` along which NarrowSourceToMask has to
// narrow the source of `xferOp`: those where we can't prove that the mask size
// >= the in-bounds size. E.g. for the mask of a group's rows, for a group that
// may end before the memref does:
//
//   %m = vector.create_mask %groupRows, %c64 : vector<32x64xi1>
//   %v = vector.mask %m {
//     vector.transfer_read %src[%start, %k], %pad
//       : memref<?x128xf16>, vector<32x64xf16>
//   } : vector<32x64xi1> -> vector<32x64xf16>
//
// returns [0]: we can't prove that %groupRows >= `dim(%src, 0) - %start`.
//
// Fails if one of them can't be narrowed.
static FailureOr<SmallVector<int64_t>>
getMaskDimsToNarrow(VectorTransferOpInterface xferOp, TransferMask &xferMask) {
  if (!xferMask.mask)
    return failure();
  FailureOr<SmallVector<OpFoldResult>> enabledSizes =
      getMaskDimSizes(xferMask.mask);
  if (failed(enabledSizes))
    return failure();
  int64_t memRank = xferOp.getShapedType().getRank();
  AffineMap map = xferOp.getPermutationMap();
  ArrayRef<int64_t> maskShape =
      cast<VectorType>(xferMask.mask.getType()).getShape();
  SmallVector<int64_t> dims;
  for (auto [k, memrefDim] : llvm::enumerate(xferMask.memrefDimOfMaskDim)) {
    if (isMaskDimHandledBy2DBlockIO(xferOp, (*enabledSizes)[k], maskShape[k],
                                    memrefDim))
      continue;
    // The surface may get too narrow for 2D block IO.
    if (memrefDim == memRank - 1)
      return failure();
    // The offset may be negative, which narrowing would clamp to 0.
    unsigned vecDim =
        *map.getResultPosition(getAffineDimExpr(memrefDim, map.getContext()));
    if (!xferOp.isDimInBounds(vecDim))
      return failure();
    // Several planes share one surface, so the boundary check does not stop at
    // the end of each plane's rows.
    if (!isOutOfBoundsDimHandledBy2DBlockIO(xferOp, memrefDim))
      return failure();
    dims.push_back(k);
  }
  return dims;
}

// Narrows the source of a transfer to what its mask keeps, along the dims where
// we can't prove that the mask size >= the in-bounds size (see
// getMaskDimsToNarrow), so that the mask can be dropped later. E.g. for a
// vector<1x1x32x64xf16> read of a memref<?x?x?x128xf16>, where neither %batches
// nor %rows can be proved:
//
//   %m = vector.create_mask %batches, %c1, %rows, %c64
//   vector.mask %m { vector.transfer_read %src[%b, %h, %i, %k], %zero ... }
//
// becomes
//
//   %ob = clamp(%b, 0, %d0)
//   %nb = min(clamp(%batches, 0, 1), %d0 - %ob)
//   %oi = clamp(%i, 0, %d2)
//   %r = min(clamp(%rows, 0, 32), %d2 - %oi)
//   %view = memref.subview %src[%ob, 0, %oi, 0] [%nb, %d1, %r, 128]
//       [1, 1, 1, 1]
//       : memref<?x?x?x128xf16> to memref<?x?x?x128xf16, strided<...>>
//   %m2 = vector.create_mask %nb, %c1, %r, %c64
//   vector.mask %m2 { vector.transfer_read %view[%c0, %h, %c0, %k], %zero ... }
//
// where %d0 to %d2 are the sizes of %src. The clamps keep %view in bounds even
// if the mask keeps nothing, when the offsets may be past the end.
template <typename OpTy>
struct NarrowSourceToMask : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy xferOp,
                                PatternRewriter &rewriter) const override {
    // Only narrow a transfer that may become an nd block access.
    if (failed(transferPreconditions(rewriter, xferOp)))
      return failure();
    if (xegpu::XeGPUDialect::isSharedMemory(
            cast<MemRefType>(xferOp.getShapedType())))
      return rewriter.notifyMatchFailure(
          xferOp, "Shared local memory has no nd block access");
    TransferMask xferMask = getTransferMask(xferOp);
    FailureOr<SmallVector<int64_t>> dimsToNarrow =
        getMaskDimsToNarrow(xferOp, xferMask);
    if (failed(dimsToNarrow) || dimsToNarrow->empty())
      return rewriter.notifyMatchFailure(
          xferOp, "No mask dim to narrow the source along");
    if constexpr (std::is_same_v<OpTy, vector::TransferReadOp>) {
      Value fill = xferMask.maskingOp.hasPassthru()
                       ? xferMask.maskingOp.getPassthru()
                       : xferOp.getPadding();
      if (!isZeroOrPoison(fill))
        return rewriter.notifyMatchFailure(
            xferOp, "Masked read needs a zero or poison fill value");
    }
    auto maskOp = cast<vector::MaskOp>(xferMask.maskingOp.getOperation());

    Location loc = xferOp.getLoc();
    rewriter.setInsertionPoint(maskOp);
    auto toValue = [&](OpFoldResult v) -> Value {
      if (auto val = dyn_cast<Value>(v))
        return val;
      return arith::ConstantIndexOp::create(rewriter, loc,
                                            *getConstantIntValue(v));
    };
    auto clamp = [&](OpFoldResult v, OpFoldResult hi) -> Value {
      Value lo = arith::ConstantIndexOp::create(rewriter, loc, 0);
      Value clamped = arith::MaxSIOp::create(rewriter, loc, toValue(v), lo);
      return arith::MinSIOp::create(rewriter, loc, clamped, toValue(hi));
    };

    Value src = xferOp.getBase();
    int64_t memRank = xferOp.getShapedType().getRank();
    SmallVector<OpFoldResult> enabledSizes = *getMaskDimSizes(xferMask.mask);
    auto maskTy = cast<VectorType>(xferMask.mask.getType());

    SmallVector<OpFoldResult> offsets(memRank, rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes;
    for (int64_t d = 0; d < memRank; ++d)
      sizes.push_back(memref::getMixedSize(rewriter, loc, src, d));
    SmallVector<OpFoldResult> strides(memRank, rewriter.getIndexAttr(1));
    SmallVector<Value> indices(xferOp.getIndices());
    for (int64_t k : *dimsToNarrow) {
      unsigned d = xferMask.memrefDimOfMaskDim[k];
      Value kept =
          clamp(enabledSizes[k], rewriter.getIndexAttr(maskTy.getDimSize(k)));
      Value dimSize = toValue(sizes[d]);
      Value offset = clamp(indices[d], dimSize);
      Value left = arith::SubIOp::create(rewriter, loc, dimSize, offset);
      kept = arith::MinSIOp::create(rewriter, loc, kept, left);
      offsets[d] = offset;
      sizes[d] = kept;
      indices[d] = arith::ConstantIndexOp::create(rewriter, loc, 0);
      enabledSizes[k] = kept;
    }
    Value view =
        memref::SubViewOp::create(rewriter, loc, src, offsets, sizes, strides);
    SmallVector<Value> maskSizes = llvm::map_to_vector(enabledSizes, toValue);
    Value mask = vector::CreateMaskOp::create(rewriter, loc, maskTy, maskSizes);

    rewriter.modifyOpInPlace(xferOp, [&]() {
      xferOp.getBaseMutable().assign(view);
      xferOp.getIndicesMutable().assign(indices);
    });
    rewriter.modifyOpInPlace(maskOp,
                             [&]() { maskOp.getMaskMutable().assign(mask); });
    return success();
  }
};

// Rewrites a read from a memref whose innermost two dims are column-major into
// a transposing read of its row-major memref.transpose view, e.g.:
//
//   %v = vector.transfer_read %src[%i, %j], %pad
//       : memref<?x?xf16, strided<[1, ?]>>, vector<32x256xf16>
// becomes
//   %t = memref.transpose %src (d0, d1) -> (d1, d0)
//       : memref<?x?xf16, strided<[1, ?]>> to memref<?x?xf16, strided<[?, 1]>>
//   %v = vector.transfer_read %t[%j, %i], %pad
//       {permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
//       : memref<?x?xf16, strided<[?, 1]>>, vector<32x256xf16>
//
// TransferReadLowering then loads the 256x32 tile in memory order and
// transposes it. A mask lists its dims in memref order, so its innermost two
// sizes swap too:
//
//   %m = vector.create_mask %r, %c256 : vector<32x256xi1>
// becomes
//   %m = vector.create_mask %c256, %r : vector<256x32xi1>
//
// It is rebuilt as a create_mask rather than transposed, so that
// isMaskReplaceableBy2DBlockIO can still read it. A passthru keeps its
// type and stays as is.
struct LegalizeColumnMajorTransferRead
    : public OpRewritePattern<vector::TransferReadOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    auto srcTy = dyn_cast<MemRefType>(readOp.getShapedType());
    if (!srcTy || srcTy.getRank() < 2)
      return rewriter.notifyMatchFailure(readOp, "Expects a memref of rank 2+");
    if (readOp.getMask())
      return rewriter.notifyMatchFailure(readOp,
                                         "Mask operand is not supported");
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(srcTy.getStridesAndOffset(strides, offset)))
      return rewriter.notifyMatchFailure(
          readOp, "The memref strides cannot be inferred");
    int64_t rank = srcTy.getRank();
    if (strides[rank - 1] == 1 || strides[rank - 2] != 1)
      return rewriter.notifyMatchFailure(
          readOp, "Innermost two dims are not column-major");
    TransferMask xferMask = getTransferMask(readOp);
    Value mask = xferMask.mask;
    FailureOr<SmallVector<OpFoldResult>> enabledSizes;
    if (mask) {
      enabledSizes = getMaskDimSizes(mask);
      if (failed(enabledSizes))
        return rewriter.notifyMatchFailure(readOp, "Unrecognized mask");
    }

    // Swap the innermost two memref dims, then remap the indices and the
    // permutation map onto the swapped dims.
    SmallVector<unsigned> perm = llvm::to_vector(llvm::seq<unsigned>(0, rank));
    std::swap(perm[rank - 1], perm[rank - 2]);
    AffineMap swapMap =
        AffineMap::getPermutationMap(perm, rewriter.getContext());
    Location loc = readOp.getLoc();
    Operation *opToReplace = vector::getMaskingOpOrSelf(readOp);
    rewriter.setInsertionPoint(opToReplace);
    Value view = memref::TransposeOp::create(rewriter, loc, readOp.getBase(),
                                             AffineMapAttr::get(swapMap));
    SmallVector<Value> indices(readOp.getIndices());
    std::swap(indices[rank - 1], indices[rank - 2]);
    AffineMap permMap = readOp.getPermutationMap().compose(swapMap);

    auto newRead = vector::TransferReadOp::create(
        rewriter, loc, readOp.getVectorType(), view, indices,
        AffineMapAttr::get(permMap), readOp.getPadding(), /*mask=*/Value(),
        readOp.getInBoundsAttr());
    newRead->setDiscardableAttrs(readOp->getDiscardableAttrDictionary());
    Operation *readOrMask = newRead;
    if (mask) {
      // The view swaps the innermost two memref dims; when the read covers
      // both, they are the mask's last two dims.
      SmallVector<OpFoldResult> viewSizes = *enabledSizes;
      ArrayRef<unsigned> dims = xferMask.memrefDimOfMaskDim;
      int64_t n = dims.size();
      if (n >= 2 && dims[n - 1] == rank - 1 && dims[n - 2] == rank - 2)
        std::swap(viewSizes[n - 1], viewSizes[n - 2]);
      SmallVector<Value> sizes;
      for (OpFoldResult size : viewSizes)
        sizes.push_back(isa<Value>(size)
                            ? cast<Value>(size)
                            : arith::ConstantIndexOp::create(
                                  rewriter, loc, *getConstantIntValue(size))
                                  .getResult());
      Value viewMask = vector::CreateMaskOp::create(
          rewriter, loc,
          vector::inferTransferOpMaskType(readOp.getVectorType(), permMap),
          sizes);
      // The read keeps its result type, so it keeps the passthru as is.
      readOrMask = vector::maskOperation(rewriter, newRead, viewMask,
                                         xferMask.maskingOp.getPassthru());
    }
    rewriter.replaceOp(opToReplace, readOrMask->getResult(0));
    return success();
  }
};

// Returns true if the target's 2D block load can fetch the `tileShape` tile of
// a non-SLM transfer_read:
//  - the element type is a scalar int or float;
//  - every dim the read may go out of bounds along is handled (see
//    isOutOfBoundsDimHandledBy2DBlockIO), and its padding matches
//    load_nd's zero fill;
//  - 2D block IO can take the place of a mask (see
//    isMaskReplaceableBy2DBlockIO);
//  - the block load can access the tile shape.
static bool is2DBlockLoadable(PatternRewriter &rewriter,
                              vector::TransferReadOp readOp,
                              TransferMask &xferMask,
                              ArrayRef<int64_t> tileShape,
                              bool hasTranspose = false) {
  auto readMemTy = cast<MemRefType>(readOp.getShapedType());
  if (!readMemTy.getElementType().isIntOrFloat())
    return false;
  if (readOp.hasOutOfBoundsDim() && !isZeroOrPoison(readOp.getPadding()))
    return false;
  AffineMap map = readOp.getPermutationMap();
  for (unsigned v : llvm::seq<unsigned>(readOp.getVectorType().getRank()))
    if (!readOp.isDimInBounds(v) &&
        !isOutOfBoundsDimHandledBy2DBlockIO(
            readOp, cast<AffineDimExpr>(map.getResult(v)).getPosition()))
      return false;
  if (xferMask.maskingOp &&
      failed(isMaskReplaceableBy2DBlockIO(rewriter, readOp, xferMask)))
    return false;
  const xegpu::uArch::uArch *uArch =
      xegpu::uArch::getUArch(xegpu::getChipStr(readOp).value_or(""));
  return isSupportedBlockShape(
      uArch, xegpu::uArch::InstructionKind::Subgroup2DBlockLoad, tileShape,
      readOp.getVectorType().getElementType(), hasTranspose);
}

// Returns true if the target's 2D block store can write the tile of a non-SLM
// transfer_write:
//  - the element type is a scalar int or float;
//  - every dim the write may go out of bounds along is handled (see
//    isOutOfBoundsDimHandledBy2DBlockIO);
//  - 2D block IO can take the place of a mask (see
//    isMaskReplaceableBy2DBlockIO);
//  - the block store can access the tile shape.
static bool is2DBlockStorable(PatternRewriter &rewriter,
                              vector::TransferWriteOp writeOp,
                              TransferMask &xferMask) {
  VectorType vecTy = writeOp.getVectorType();
  if (!vecTy.getElementType().isIntOrFloat())
    return false;
  AffineMap map = writeOp.getPermutationMap();
  for (unsigned v : llvm::seq<unsigned>(vecTy.getRank()))
    if (!writeOp.isDimInBounds(v) &&
        !isOutOfBoundsDimHandledBy2DBlockIO(
            writeOp, cast<AffineDimExpr>(map.getResult(v)).getPosition()))
      return false;
  if (xferMask.maskingOp &&
      failed(isMaskReplaceableBy2DBlockIO(rewriter, writeOp, xferMask)))
    return false;
  const xegpu::uArch::uArch *uArch =
      xegpu::uArch::getUArch(xegpu::getChipStr(writeOp).value_or(""));
  return isSupportedBlockShape(
      uArch, xegpu::uArch::InstructionKind::Subgroup2DBlockStore,
      vecTy.getShape(), vecTy.getElementType());
}

// Gives a 1D transfer_read the leading unit dimension an nd block load needs
// (see lowerToUnitDimRead). Only worth it where the target's 2D block load can
// access the resulting <1xN> tile; otherwise TransferReadLowering takes the 1D
// vector as is on the scattered path.
struct PromoteTransferReadToUnitDim
    : public OpRewritePattern<vector::TransferReadOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    VectorType vecTy = readOp.getVectorType();
    if (vecTy.getRank() != 1)
      return rewriter.notifyMatchFailure(readOp, "Not a 1D transfer");
    // A broadcast map is left to LegalizeBroadcastTransferRead.
    if (!readOp.getPermutationMap().getBroadcastDims().empty())
      return rewriter.notifyMatchFailure(readOp, "Broadcast permutation map");
    if (failed(transferPreconditions(rewriter, readOp)))
      return failure();

    // SLM reads lower to load_matrix, which takes the 1D vector as is.
    if (xegpu::XeGPUDialect::isSharedMemory(
            cast<MemRefType>(readOp.getShapedType())))
      return rewriter.notifyMatchFailure(readOp, "SLM transfer");
    // A single element only extracted to a scalar becomes a scalar load.
    if (vecTy.getNumElements() == 1 && isUsedAsScalar(readOp.getResult()))
      return rewriter.notifyMatchFailure(readOp, "Used as a scalar");
    TransferMask xferMask = getTransferMask(readOp);
    if (!is2DBlockLoadable(rewriter, readOp, xferMask,
                           {1, vecTy.getDimSize(0)}))
      return rewriter.notifyMatchFailure(
          readOp, "<1xN> tile is not accessible by a 2D block load");

    return lowerToUnitDimRead(readOp, xferMask, rewriter);
  }
};

struct TransferReadLowering : public OpRewritePattern<vector::TransferReadOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    Location loc = readOp.getLoc();

    if (failed(transferPreconditions(rewriter, readOp)))
      return failure();

    // Broadcast maps are rewritten away by the transfer_read legalization that
    // runs ahead of this pattern.
    if (!readOp.getPermutationMap().getBroadcastDims().empty())
      return rewriter.notifyMatchFailure(
          readOp, "Broadcast permutation map must be legalized first");

    TransferMask xferMask = getTransferMask(readOp);
    bool isMasked = static_cast<bool>(xferMask.maskingOp);
    Operation *opToReplace = vector::getMaskingOpOrSelf(readOp);
    // The replacement goes in front of the vector.mask op, not into its body.
    rewriter.setInsertionPoint(opToReplace);

    auto readMemTy = cast<MemRefType>(readOp.getShapedType());
    VectorType loadedVecTy = readOp.getVectorType();
    bool needsBoundaryCheck = readOp.hasOutOfBoundsDim() || isMasked;
    bool isSharedMemory = xegpu::XeGPUDialect::isSharedMemory(readMemTy);

    // An nd block load can realize a minor-identity map directly, or an
    // innermost-two-dims transpose via a trailing vector.transpose. Any other
    // permutation (e.g. a mid-vector transpose of a high-dim load) is left to
    // the scattered path, which permutes strides explicitly.
    AffineMap readMap = readOp.getPermutationMap();
    bool isTransposeLoad = isInnermostTwoDimsTransposed(readMap);

    // A block load transfers the tile as it is laid out in memory, so a
    // transposing read describes a tile whose innermost two dims are swapped.
    Type elementType = loadedVecTy.getElementType();
    SmallVector<int64_t> descShape(loadedVecTy.getShape());
    if (isTransposeLoad) {
      size_t rank = descShape.size();
      assert(rank >= 2 && "Transpose requires at least 2 dimensions");
      std::swap(descShape[rank - 1], descShape[rank - 2]);
    }
    // Swapping a unit dimension moves no data - e.g. a <1x64> tile read as
    // <64x1> - so the tile is loaded as is and the trailing vector.transpose is
    // only a reshape, with no need for the transposing block load variant.
    bool needsTransposedBlockLoad = isTransposeLoad &&
                                    descShape[descShape.size() - 1] != 1 &&
                                    descShape[descShape.size() - 2] != 1;

    // Prefer an nd block load. It requires a non-SLM vector of rank >= 2, a
    // map the block load can realize, and a read the target's 2D block load
    // can fetch (see is2DBlockLoadable). 1D vectors use the scattered
    // xegpu.load path instead, which has a richer interface (e.g. layout
    // capabilities).
    bool canLowerToLoadNd =
        !isSharedMemory && loadedVecTy.getRank() > 1 &&
        (readMap.isMinorIdentity() || isTransposeLoad) &&
        is2DBlockLoadable(rewriter, readOp, xferMask, descShape,
                          /*hasTranspose=*/needsTransposedBlockLoad);

    // 2D block IO takes the place of the mask; no other path takes one.
    if (isMasked && !canLowerToLoadNd)
      return rewriter.notifyMatchFailure(
          readOp, "Masked read can only be lowered to an nd block load");

    // Handle the SLM case.
    if (isSharedMemory) {
      // load_matrix supports 1D and 2D loads from SLM.
      if (loadedVecTy.getRank() != 1 && loadedVecTy.getRank() != 2)
        return rewriter.notifyMatchFailure(
            readOp, "Only 1D and 2D vector loads are supported for SLM");
      if (!readMap.isMinorIdentity())
        return rewriter.notifyMatchFailure(
            readOp,
            "Non identity transposition is not supported for SLM loads.");
      // Out of bounds case is not supported for SLM loads.
      if (needsBoundaryCheck)
        return rewriter.notifyMatchFailure(
            readOp, "Out-of-bounds access is not supported for SLM loads");

      // Create mem_desc for SLM
      auto memDescType =
          xegpu::MemDescType::get(rewriter.getContext(), readMemTy.getShape(),
                                  readMemTy.getElementType(),
                                  /*mem_layout=*/nullptr);
      auto createMemDescOp = xegpu::CreateMemDescOp::create(
          rewriter, loc, memDescType, readOp.getBase());
      // Convert indices to OpFoldResult for LoadMatrixOp
      SmallVector<OpFoldResult> indices =
          getAsOpFoldResult(readOp.getIndices());
      auto loadMatrixOp = xegpu::LoadMatrixOp::create(
          rewriter, loc, loadedVecTy, createMemDescOp.getResult(), indices,
          /*layout=*/nullptr);

      rewriter.replaceOp(readOp, loadMatrixOp.getResult());
      return success();
    }

    // A transfer of a single element that is only ever extracted to a scalar
    // becomes a scalar load, at any rank: the vector is a wrapper its consumers
    // undo, so neither an nd descriptor nor a lane-vector gather buys anything.
    // A unit-size vector genuinely used as a vector keeps the paths below.
    if (!isMasked && loadedVecTy.getNumElements() == 1 &&
        isUsedAsScalar(readOp.getResult()))
      return lowerToScalarLoadOp(readOp, rewriter);

    if (canLowerToLoadNd) {
      // The load produces the memory-ordered tile; the transpose below restores
      // the shape the transfer_read asked for.
      if (isTransposeLoad)
        loadedVecTy = VectorType::get(descShape, elementType);
      auto descType = xegpu::TensorDescType::get(
          descShape, elementType, /*array_length=*/1,
          /*boundary_check=*/needsBoundaryCheck, xegpu::MemorySpace::Global);

      // Emits the descriptor and the block load, and returns the loaded tile in
      // the transfer's own vector type.
      auto emitLoad = [&](Value src, ArrayRef<OpFoldResult> indices) -> Value {
        // By default, no specific caching policy is assigned.
        xegpu::CachePolicyAttr hint = nullptr;
        xegpu::CreateNdDescOp ndDesc = xegpu::CreateNdDescOp::create(
            rewriter, loc, descType, dyn_cast<TypedValue<MemRefType>>(src));

        Value loaded =
            xegpu::LoadNdOp::create(rewriter, loc, loadedVecTy, ndDesc, indices,
                                    /*packed=*/nullptr, /*transpose=*/nullptr,
                                    /*l1_hint=*/hint,
                                    /*l2_hint=*/hint, /*l3_hint=*/hint,
                                    /*layout=*/nullptr);
        if (isTransposeLoad) {
          // Undo the innermost-two-dims swap with a trailing vector.transpose:
          // keep the leading dimensions in place and interchange only the last
          // two.
          int64_t rank = loadedVecTy.getRank();
          SmallVector<int64_t> perm(
              llvm::to_vector(llvm::seq<int64_t>(0, rank)));
          std::swap(perm[rank - 1], perm[rank - 2]);
          loaded = vector::TransposeOp::create(rewriter, loc, loaded, perm);
        }
        return loaded;
      };
      rewriter.replaceOp(
          opToReplace,
          emit2DBlockIOWithGuard(rewriter, loc, readOp.getBase(),
                                 getAsOpFoldResult(readOp.getIndices()),
                                 descShape, needsBoundaryCheck,
                                 getInBoundsLeadingDims(readOp, xferMask),
                                 readOp.getVectorType(), emitLoad));
      return success();
    }

    // Fall back to a scattered load. It supports arbitrary permutations and any
    // rank, and masks off the out-of-bounds elements.
    return lowerToScatteredLoadOp(readOp, rewriter);
  }
};

struct TransferWriteLowering
    : public OpRewritePattern<vector::TransferWriteOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                PatternRewriter &rewriter) const override {
    Location loc = writeOp.getLoc();

    if (failed(transferPreconditions(rewriter, writeOp)))
      return failure();

    TransferMask xferMask = getTransferMask(writeOp);
    bool isMasked = static_cast<bool>(xferMask.maskingOp);
    Operation *opToReplace = vector::getMaskingOpOrSelf(writeOp);
    // The replacement goes in front of the vector.mask op, not into its body.
    rewriter.setInsertionPoint(opToReplace);

    // Perform common data transfer checks.
    VectorType vecTy = writeOp.getVectorType();
    auto writeMemTy = cast<MemRefType>(writeOp.getShapedType());
    bool isSharedMemory = xegpu::XeGPUDialect::isSharedMemory(writeMemTy);

    // Prefer an nd block store. It requires a non-SLM vector of rank >= 2, a
    // minor-identity map (block stores have no transpose support), and a write
    // the target's 2D block store can make (see is2DBlockStorable). 1D vectors
    // use the scattered xegpu.store path instead, which has a richer interface.
    AffineMap map = writeOp.getPermutationMap();
    bool canLowerToStoreNd = !isSharedMemory && vecTy.getRank() > 1 &&
                             map.isMinorIdentity() &&
                             is2DBlockStorable(rewriter, writeOp, xferMask);

    // 2D block IO takes the place of the mask; no other path takes one.
    if (isMasked && !canLowerToStoreNd)
      return rewriter.notifyMatchFailure(
          writeOp, "Masked write can only be lowered to an nd block store");

    // For shared local memory (address space 3), use create_mem_desc +
    // store_matrix
    if (isSharedMemory) {
      // store_matrix supports 1D and 2D stores to SLM.
      if (vecTy.getRank() != 1 && vecTy.getRank() != 2)
        return rewriter.notifyMatchFailure(
            writeOp, "Only 1D and 2D vector stores are supported for SLM");
      // store_matrix writes the payload along the innermost dimensions of the
      // mem_desc, so it cannot express a transposed or strided store, e.g. a
      // 1D vector written along a non-innermost dimension.
      if (!writeOp.getPermutationMap().isMinorIdentity())
        return rewriter.notifyMatchFailure(
            writeOp,
            "Non identity transposition is not supported for SLM stores.");
      // Out of bounds case is not supported for SLM stores.
      if (writeOp.hasOutOfBoundsDim())
        return rewriter.notifyMatchFailure(
            writeOp, "Out-of-bounds access is not supported for SLM stores");
      // Create mem_desc for SLM
      auto memDescType =
          xegpu::MemDescType::get(rewriter.getContext(), writeMemTy.getShape(),
                                  writeMemTy.getElementType(),
                                  /*mem_layout=*/nullptr);

      auto createMemDescOp = xegpu::CreateMemDescOp::create(
          rewriter, loc, memDescType, writeOp.getBase());

      // Convert indices to OpFoldResult for StoreMatrixOp
      SmallVector<OpFoldResult> indices =
          getAsOpFoldResult(writeOp.getIndices());

      xegpu::StoreMatrixOp::create(rewriter, loc, writeOp.getVector(),
                                   createMemDescOp.getResult(), indices,
                                   /*layout=*/nullptr);

      rewriter.eraseOp(writeOp);
      return success();
    }

    if (canLowerToStoreNd) {
      bool needsBoundaryCheck = writeOp.hasOutOfBoundsDim() || isMasked;
      auto descType = xegpu::TensorDescType::get(
          vecTy.getShape(), vecTy.getElementType(),
          /*array_length=*/1,
          /*boundary_check=*/needsBoundaryCheck, xegpu::MemorySpace::Global);

      auto emitStore = [&](Value src, ArrayRef<OpFoldResult> indices) -> Value {
        // By default, no specific caching policy is assigned.
        xegpu::CachePolicyAttr hint = nullptr;
        xegpu::CreateNdDescOp ndDesc = xegpu::CreateNdDescOp::create(
            rewriter, loc, descType, dyn_cast<TypedValue<MemRefType>>(src));

        xegpu::StoreNdOp::create(rewriter, loc, writeOp.getVector(), ndDesc,
                                 indices,
                                 /*l1_hint=*/hint,
                                 /*l2_hint=*/hint, /*l3_hint=*/hint,
                                 /*layout=*/nullptr);
        return {};
      };

      emit2DBlockIOWithGuard(rewriter, loc, writeOp.getBase(),
                             getAsOpFoldResult(writeOp.getIndices()),
                             vecTy.getShape(), needsBoundaryCheck,
                             getInBoundsLeadingDims(writeOp, xferMask),
                             /*resultType=*/{}, emitStore);
      rewriter.eraseOp(opToReplace);
      return success();
    }

    // Fall back to a scattered store. It supports arbitrary permutations and
    // any rank, and masks off the out-of-bounds elements.
    return lowerToScatteredStoreOp(writeOp, rewriter);
  }
};

struct GatherLowering : public OpRewritePattern<vector::GatherOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::GatherOp gatherOp,
                                PatternRewriter &rewriter) const override {
    auto srcTy = dyn_cast<MemRefType>(gatherOp.getBase().getType());
    if (!srcTy)
      return rewriter.notifyMatchFailure(gatherOp, "Expects memref source");

    if (gatherOp.getVectorType().isScalable())
      return rewriter.notifyMatchFailure(gatherOp,
                                         "Scalable vectors are not supported");

    Location loc = gatherOp.getLoc();
    VectorType vectorType = gatherOp.getVectorType();

    auto meta = computeMemrefMeta(gatherOp, rewriter);
    if (meta.first.empty())
      return rewriter.notifyMatchFailure(gatherOp, "Failed to compute strides");

    Value localOffsets =
        computeOffsets(rewriter, gatherOp, meta.first, meta.second);
    Value flatMemref = memrefToIndexPtr(gatherOp, rewriter);

    auto xeGatherOp = xegpu::LoadGatherOp::create(
        rewriter, loc, vectorType, flatMemref, localOffsets, gatherOp.getMask(),
        /*l1_hint=*/xegpu::CachePolicyAttr{},
        /*l2_hint=*/xegpu::CachePolicyAttr{},
        /*l3_hint=*/xegpu::CachePolicyAttr{},
        /*layout=*/nullptr, /*contiguity=*/nullptr);

    auto selectOp =
        arith::SelectOp::create(rewriter, loc, gatherOp.getMask(),
                                xeGatherOp.getResult(), gatherOp.getPassThru());
    rewriter.replaceOp(gatherOp, selectOp.getResult());
    return success();
  }
};

struct ScatterLowering : public OpRewritePattern<vector::ScatterOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::ScatterOp scatterOp,
                                PatternRewriter &rewriter) const override {
    auto srcTy = dyn_cast<MemRefType>(scatterOp.getBase().getType());
    if (!srcTy)
      return rewriter.notifyMatchFailure(scatterOp, "Expects memref source");

    if (scatterOp.getVectorType().isScalable())
      return rewriter.notifyMatchFailure(scatterOp,
                                         "Scalable vectors are not supported");

    Location loc = scatterOp.getLoc();
    auto meta = computeMemrefMeta(scatterOp, rewriter);
    if (meta.first.empty())
      return rewriter.notifyMatchFailure(scatterOp,
                                         "Failed to compute strides");

    Value localOffsets =
        computeOffsets(rewriter, scatterOp, meta.first, meta.second);
    Value flatMemref = memrefToIndexPtr(scatterOp, rewriter);

    xegpu::StoreScatterOp::create(rewriter, loc, scatterOp.getValueToStore(),
                                  flatMemref, localOffsets, scatterOp.getMask(),
                                  /*l1_hint=*/xegpu::CachePolicyAttr{},
                                  /*l2_hint=*/xegpu::CachePolicyAttr{},
                                  /*l3_hint=*/xegpu::CachePolicyAttr{},
                                  /*layout=*/nullptr,
                                  /*contiguity=*/nullptr);
    rewriter.eraseOp(scatterOp);
    return success();
  }
};

struct LoadLowering : public OpRewritePattern<vector::LoadOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::LoadOp loadOp,
                                PatternRewriter &rewriter) const override {
    Location loc = loadOp.getLoc();

    VectorType vecTy = loadOp.getResult().getType();
    MemRefType memTy = loadOp.getBase().getType();
    // The plain vector.load lowering only supports 1D/2D block loads.
    if (vecTy.getRank() != 1 && vecTy.getRank() != 2)
      return rewriter.notifyMatchFailure(loadOp, "Expects 1D or 2D vector");
    if (!memTy.getElementType().isIntOrFloat())
      return rewriter.notifyMatchFailure(
          loadOp, "Unsupported memref element type: expected integer or float");

    // Boundary check is available only for block instructions.
    bool boundaryCheck = vecTy.getRank() > 1;
    // By default, no specific caching policy is assigned.
    xegpu::CachePolicyAttr hint = nullptr;

    auto [src, indices] = convertMemrefAndOffsetsToTargetRank(
        rewriter, loc, loadOp.getBase(), getAsOpFoldResult(loadOp.getIndices()),
        vecTy.getRank());

    auto descType = xegpu::TensorDescType::get(
        vecTy.getShape(), vecTy.getElementType(), /*array_length=*/1,
        boundaryCheck, xegpu::MemorySpace::Global);

    xegpu::CreateNdDescOp ndDesc = xegpu::CreateNdDescOp::create(
        rewriter, loc, descType, dyn_cast<TypedValue<MemRefType>>(src));
    auto loadNdOp =
        xegpu::LoadNdOp::create(rewriter, loc, vecTy, ndDesc, indices,
                                /*packed=*/nullptr, /*transpose=*/nullptr,
                                /*l1_hint=*/hint,
                                /*l2_hint=*/hint, /*l3_hint=*/hint,
                                /*layout=*/nullptr);
    rewriter.replaceOp(loadOp, loadNdOp);

    return success();
  }
};

struct StoreLowering : public OpRewritePattern<vector::StoreOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::StoreOp storeOp,
                                PatternRewriter &rewriter) const override {
    Location loc = storeOp.getLoc();

    TypedValue<VectorType> vector = storeOp.getValueToStore();
    VectorType vecTy = vector.getType();
    MemRefType memTy = storeOp.getBase().getType();
    // The plain vector.store lowering only supports 1D/2D block stores.
    if (vecTy.getRank() != 1 && vecTy.getRank() != 2)
      return rewriter.notifyMatchFailure(storeOp, "Expects 1D or 2D vector");
    if (!memTy.getElementType().isIntOrFloat())
      return rewriter.notifyMatchFailure(
          storeOp,
          "Unsupported memref element type: expected integer or float");

    // Boundary check is available only for block instructions.
    bool boundaryCheck = vecTy.getRank() > 1;

    auto [src, indices] = convertMemrefAndOffsetsToTargetRank(
        rewriter, loc, storeOp.getBase(),
        getAsOpFoldResult(storeOp.getIndices()), vecTy.getRank());

    auto descType = xegpu::TensorDescType::get(
        vecTy.getShape(), vecTy.getElementType(),
        /*array_length=*/1, boundaryCheck, xegpu::MemorySpace::Global);

    // By default, no specific caching policy is assigned.
    xegpu::CachePolicyAttr hint = nullptr;
    xegpu::CreateNdDescOp ndDesc = xegpu::CreateNdDescOp::create(
        rewriter, loc, descType, dyn_cast<TypedValue<MemRefType>>(src));

    auto storeNdOp =
        xegpu::StoreNdOp::create(rewriter, loc, vector, ndDesc, indices,
                                 /*l1_hint=*/hint,
                                 /*l2_hint=*/hint, /*l3_hint=*/hint,
                                 /*layout=*/nullptr);

    rewriter.replaceOp(storeOp, storeNdOp);

    return success();
  }
};

// If `indexingMaps` describe a (batched) row-major matmul
//   lhs[b..., m, k], rhs[b..., k, n], acc[b..., m, n]
// return the number of leading batch dims (0 for a plain 2D matmul);
// otherwise return std::nullopt.
static std::optional<int64_t>
getRowMajorMatmulBatchRank(ArrayAttr indexingMaps) {
  if (indexingMaps.size() != 3)
    return std::nullopt;

  AffineMap mapA = cast<AffineMapAttr>(indexingMaps[0]).getValue();
  AffineMap mapB = cast<AffineMapAttr>(indexingMaps[1]).getValue();
  AffineMap mapC = cast<AffineMapAttr>(indexingMaps[2]).getValue();

  // The result map exposes the batch dims followed by the core (m, n) dims.
  if (mapC.getNumResults() < 2)
    return std::nullopt;
  int64_t batchRank = mapC.getNumResults() - 2;

  // A single `k` reduction gives batchRank + 3 iteration dims; each operand
  // map exposes batchRank + 2 dims (batch dims + 2 core dims).
  unsigned numDims = static_cast<unsigned>(batchRank) + 3;
  unsigned numOperandResults = static_cast<unsigned>(batchRank) + 2;
  if (mapA.getNumInputs() != numDims || mapB.getNumInputs() != numDims ||
      mapC.getNumInputs() != numDims)
    return std::nullopt;
  if (mapA.getNumResults() != numOperandResults ||
      mapB.getNumResults() != numOperandResults)
    return std::nullopt;

  // Reconstruct the canonical maps from the batch/m/n dims of the result and
  // the k dim of lhs, then compare against the actual maps.
  MLIRContext *context = indexingMaps.getContext();
  ArrayRef<AffineExpr> batchDims = mapC.getResults().take_front(batchRank);
  AffineExpr m = mapC.getResult(batchRank);
  AffineExpr n = mapC.getResult(batchRank + 1);
  AffineExpr k = mapA.getResult(batchRank + 1);

  SmallVector<AffineExpr> aDims = llvm::to_vector(batchDims);
  aDims.push_back(m);
  aDims.push_back(k);
  SmallVector<AffineExpr> bDims = llvm::to_vector(batchDims);
  bDims.push_back(k);
  bDims.push_back(n);
  SmallVector<AffineExpr> cDims = llvm::to_vector(batchDims);
  cDims.push_back(m);
  cDims.push_back(n);

  auto expected = ArrayAttr::get(
      context,
      {AffineMapAttr::get(AffineMap::get(numDims, 0, aDims, context)),
       AffineMapAttr::get(AffineMap::get(numDims, 0, bDims, context)),
       AffineMapAttr::get(AffineMap::get(numDims, 0, cDims, context))});
  if (indexingMaps != expected)
    return std::nullopt;
  return batchRank;
}

struct ContractionLowering : public vector::AddContractionOpRewritePattern {
  using Base::Base;

  LogicalResult
  matchAndRewriteAddContractOp(vector::ContractionOp contractOp,
                               PatternRewriter &rewriter) const override {
    Location loc = contractOp.getLoc();

    TypedValue<VectorType> lhs = contractOp.getLhs();
    TypedValue<VectorType> rhs = contractOp.getRhs();
    TypedValue<Type> acc = contractOp.getAcc();
    VectorType accType = dyn_cast<VectorType>(acc.getType());
    if (!accType)
      return rewriter.notifyMatchFailure(contractOp, "Expects vector acc");

    std::optional<int64_t> batchRank =
        getRowMajorMatmulBatchRank(contractOp.getIndexingMapsAttr());
    if (!batchRank)
      return rewriter.notifyMatchFailure(
          contractOp,
          "Expects a (batched) row-major matmul: leading dims must "
          "be batch dims shared by lhs, rhs, and acc; innermost two "
          "dims must be (M, K), (K, N), and (M, N)");

    // xegpu.dpas operands are limited to 2 batch + 2 core dims.
    if (*batchRank > 2)
      return rewriter.notifyMatchFailure(contractOp,
                                         "Expects operands of rank 4 or less");

    auto dpasOp = xegpu::DpasOp::create(
        rewriter, loc, contractOp.getResultType(), lhs, rhs, acc,
        /*layout_a=*/nullptr, /*layout_b=*/nullptr, /*layout_cd=*/nullptr);
    rewriter.replaceOp(contractOp, dpasOp);

    return success();
  }
};

// Returns the `vector.shape_cast` that flattened a value of type `ndType` into
// `flat`, if that is how `flat` was produced.
static vector::ShapeCastOp getFlattenCast(Value flat, VectorType ndType) {
  auto shapeCast = flat.getDefiningOp<vector::ShapeCastOp>();
  if (shapeCast && shapeCast.getSourceVectorType() == ndType)
    return shapeCast;
  return nullptr;
}

static DenseElementsAttr getDenseConstant(Value flat) {
  DenseElementsAttr elements;
  if (matchPattern(flat, m_Constant(&elements)))
    return elements;
  return nullptr;
}

static vector::BroadcastOp getSplatBroadcast(Value flat) {
  auto broadcast = flat.getDefiningOp<vector::BroadcastOp>();
  if (broadcast && !isa<VectorType>(broadcast.getSourceType()))
    return broadcast;
  return nullptr;
}

// Returns true if the cast `unflatten` creates will fold away, i.e. if `flat`
// is a flattening cast, a constant or a splat.
static bool canUnflatten(Value flat, VectorType ndType) {
  return getFlattenCast(flat, ndType) || getDenseConstant(flat) ||
         getSplatBroadcast(flat);
}

// Reshape `flat` to `ndType`; `canUnflatten` must hold so the cast folds away.
static Value unflatten(PatternRewriter &rewriter, Value flat,
                       VectorType ndType) {
  assert(canUnflatten(flat, ndType) && "expected the cast to fold away");
  return vector::ShapeCastOp::create(rewriter, flat.getLoc(), ndType, flat);
}

// Restore the N-D form of a flattened `vector.gather` / `vector.scatter`.
//
// XeGPU layouts are expressed in terms of the N-D shape of the accessed data,
// so a flattened gather/scatter forces layout propagation to reason through the
// surrounding `vector.shape_cast` ops. That adds complexity and tends to yield
// layouts that lower to unoptimized code.
//
// Before:
//   %cst = arith.constant dense<0.0> : vector<8192xbf16>
//   %fi = vector.shape_cast %idx : vector<128x64xindex> to vector<8192xindex>
//   %fm = vector.shape_cast %mask : vector<128x64xi1> to vector<8192xi1>
//   %fr = vector.gather %src[%c0] [%fi], %fm, %cst : memref<?xbf16>,
//       vector<8192xindex>, vector<8192xi1>, vector<8192xbf16>
//       into vector<8192xbf16>
//   %res = vector.shape_cast %fr : vector<8192xbf16> to vector<128x64xbf16>
//
// After:
//   %cst = arith.constant dense<0.0> : vector<128x64xbf16>
//   %res = vector.gather %src[%c0] [%idx], %mask, %cst : memref<?xbf16>,
//       vector<128x64xindex>, vector<128x64xi1>, vector<128x64xbf16>
//       into vector<128x64xbf16>
template <typename OpTy>
struct UnflattenGatherScatter : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    constexpr bool isGather = std::is_same_v<OpTy, vector::GatherOp>;

    if (!isa<MemRefType>(op.getBase().getType()))
      return rewriter.notifyMatchFailure(op, "expects a memref source");

    if (op.getIndexVectorType().getRank() != 1)
      return rewriter.notifyMatchFailure(op, "index vector is not 1-D");

    // The N-D shape comes from the index operand's producer: this only undoes
    // a flattening that already happened, it never invents a shape.
    auto indexCast =
        op.getIndices().template getDefiningOp<vector::ShapeCastOp>();
    if (!indexCast || indexCast.getSourceVectorType().getRank() < 2)
      return rewriter.notifyMatchFailure(
          op, "index vector is not a shape_cast of an N-D vector");
    VectorType ndIndexType = indexCast.getSourceVectorType();
    VectorType ndMaskType =
        ndIndexType.cloneWith(std::nullopt, rewriter.getI1Type());
    VectorType ndType = ndIndexType.cloneWith(
        std::nullopt, op.getVectorType().getElementType());

    // Check everything before creating any IR: a partially applied rewrite
    // would leave dead ops behind.
    if (!canUnflatten(op.getMask(), ndMaskType))
      return rewriter.notifyMatchFailure(op, "cannot un-flatten the mask");

    if constexpr (isGather) {
      if (!canUnflatten(op.getPassThru(), ndType))
        return rewriter.notifyMatchFailure(op,
                                           "cannot un-flatten the pass-thru");

      Value mask = unflatten(rewriter, op.getMask(), ndMaskType);
      Value passThru = unflatten(rewriter, op.getPassThru(), ndType);
      auto ndGather = vector::GatherOp::create(
          rewriter, op.getLoc(), ndType, op.getBase(), op.getOffsets(),
          indexCast.getSource(), mask, passThru, op.getAlignmentAttr());
      ndGather->setDiscardableAttrs(op->getDiscardableAttrDictionary());
      rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(op, op.getVectorType(),
                                                       ndGather);
    } else {
      if (!canUnflatten(op.getValueToStore(), ndType))
        return rewriter.notifyMatchFailure(
            op, "cannot un-flatten the stored value");

      Value mask = unflatten(rewriter, op.getMask(), ndMaskType);
      Value valueToStore = unflatten(rewriter, op.getValueToStore(), ndType);
      // Only operand types change, and this keeps the optional tensor result
      // untouched.
      rewriter.modifyOpInPlace(op, [&] {
        op.getIndicesMutable().assign(indexCast.getSource());
        op.getMaskMutable().assign(mask);
        op.getValueToStoreMutable().assign(valueToStore);
      });
    }
    return success();
  }
};

// Bring the vector ops into a form the conversion patterns lower directly (see
// populateVectorToXeGPULegalizationPatterns).
static LogicalResult legalizeForVectorToXeGPU(Operation *root) {
  RewritePatternSet patterns(root->getContext());
  populateVectorToXeGPULegalizationPatterns(patterns);
  return applyPatternsGreedily(root, std::move(patterns));
}

// Returns `memrefTy` with its memory space replaced by `newMemSpace`.
static MemRefType withMemorySpace(MemRefType memrefTy, Attribute newMemSpace) {
  return MemRefType::get(memrefTy.getShape(), memrefTy.getElementType(),
                         memrefTy.getLayout(), newMemSpace);
}

// Rewrite every `memref.alloca` not already in shared local memory (SLM) to
// be in SLM (address space 3), and propagate the new memory space through
// memref-producing aliasing users (e.g. memref.cast, memref.subview,
// memref.expand_shape, ...). Consumers that take a memref operand but
// produce a non-memref result (e.g. vector.transfer_read, vector.load) are
// left untouched: their operand type simply reflects the new memory space.
//
// This makes `xegpu.load_matrix`/`xegpu.store_matrix` lowering work end-to-end
// for IR coming from bufferization, which by default assigns memory space 0/1
// to allocations.
static void promoteAllocasToSLM(Operation *root) {
  MLIRContext *ctx = root->getContext();
  Attribute slmAttr = IntegerAttr::get(IntegerType::get(ctx, 64), 3);

  // A user is treated as a memref-producing alias (e.g. memref.cast,
  // memref.subview, memref.expand_shape, ...) if it is side-effect free and
  // produces at least one memref result. This excludes ops like memref.copy
  // that have memory effects.
  auto isMemrefResultOp = [](Operation *op) {
    if (!isMemoryEffectFree(op))
      return false;
    return llvm::any_of(op->getResultTypes(),
                        [](Type t) { return isa<MemRefType>(t); });
  };

  // Update `v`'s type to have SLM memory space, then walk forward through
  // memref-producing users and update their result types accordingly.
  std::function<void(Value)> propagate = [&](Value v) {
    auto memrefTy = dyn_cast<MemRefType>(v.getType());
    if (!memrefTy || xegpu::XeGPUDialect::isSharedMemory(memrefTy))
      return;
    v.setType(withMemorySpace(memrefTy, slmAttr));
    for (Operation *user : v.getUsers()) {
      if (!isMemrefResultOp(user))
        continue;
      for (Value result : user->getResults())
        propagate(result);
    }
  };

  SmallVector<memref::AllocaOp> allocas;
  root->walk([&](memref::AllocaOp op) {
    auto memrefTy = dyn_cast<MemRefType>(op.getResult().getType());
    if (!memrefTy || xegpu::XeGPUDialect::isSharedMemory(memrefTy))
      return;
    allocas.push_back(op);
  });

  for (memref::AllocaOp alloca : allocas) {
    OpBuilder builder(alloca);
    auto memrefTy = cast<MemRefType>(alloca.getResult().getType());
    auto newTy = withMemorySpace(memrefTy, slmAttr);
    auto newOp = memref::AllocaOp::create(
        builder, alloca.getLoc(), newTy, alloca.getDynamicSizes(),
        alloca.getSymbolOperands(), alloca.getAlignmentAttr());
    alloca.getResult().replaceAllUsesWith(newOp.getResult());
    alloca.erase();
    // Propagate the new memory space through memref-producing consumers.
    for (Operation *user : newOp.getResult().getUsers()) {
      if (!isMemrefResultOp(user))
        continue;
      for (Value result : user->getResults())
        propagate(result);
    }
  }
}

struct ConvertVectorToXeGPUPass
    : public impl::ConvertVectorToXeGPUBase<ConvertVectorToXeGPUPass> {
  void runOnOperation() override {
    // Promote local allocations to SLM (address space 3) so that
    // load_matrix/store_matrix lowerings have well-typed memref operands.
    promoteAllocasToSLM(getOperation());

    // Undo any flattening of gather/scatter operands, so that the conversion
    // below sees the N-D shape the XeGPU layouts are expressed in, and rewrite
    // transfer_reads the conversion patterns cannot lower as they are.
    if (failed(legalizeForVectorToXeGPU(getOperation())))
      return signalPassFailure();

    RewritePatternSet patterns(&getContext());
    populateVectorToXeGPUConversionPatterns(patterns);
    populatePrepareVectorToMMAPatterns(patterns);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};
} // namespace

void mlir::populateVectorToXeGPUConversionPatterns(
    RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns
      .add<TransferReadLowering, TransferWriteLowering, LoadLowering,
           ScatterLowering, GatherLowering, StoreLowering, ContractionLowering>(
          ctx);
  // Tried ahead of TransferReadLowering, which would otherwise take a 1D
  // transfer on the scattered path.
  patterns.add<PromoteTransferReadToUnitDim>(ctx, /*benefit=*/2);
}

void mlir::populateVectorToXeGPULegalizationPatterns(
    RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  // Un-flatten every gather/scatter that was flattened to 1-D operands, so
  // that the conversion patterns and the XeGPU layouts downstream of them see
  // the N-D shape of the accessed data. The shape_cast canonicalizations clean
  // up the casts the un-flattening leaves behind.
  patterns.add<UnflattenGatherScatter<vector::GatherOp>,
               UnflattenGatherScatter<vector::ScatterOp>>(ctx);
  vector::ShapeCastOp::getCanonicalizationPatterns(patterns, ctx);
  // Rewrite transfer_reads with a broadcast permutation map into a transfer of
  // the data plus the vector ops that expand it.
  patterns.add<LegalizeBroadcastTransferRead>(ctx);
  // Rewrite transfer_reads from column-major memrefs into transposing reads of
  // a row-major view, which the conversion patterns lower as block loads.
  patterns.add<LegalizeColumnMajorTransferRead>(ctx);
  // Narrow the source of a transfer whose mask may keep fewer elements than are
  // in bounds to those, so that the boundary check implies the mask.
  patterns.add<NarrowSourceToMask<vector::TransferReadOp>,
               NarrowSourceToMask<vector::TransferWriteOp>>(ctx);
}
