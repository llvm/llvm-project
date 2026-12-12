//===- VectorContract16BitFPToFMA.cpp--------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/Dialect/X86/Transforms.h"
#include "mlir/Dialect/X86/Utils/X86Utils.h"
#include "mlir/Dialect/X86/X86Dialect.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Casting.h"

using namespace mlir;
using namespace mlir::vector;
using namespace mlir::x86;

// Verifies that the LHS and RHS operands of a vector.contract are load or
// vector.transfer_read operations on a memref source buffer, and checks
// their bounds, dimensions, offsets, and strides.
static bool validateVectorContractOperands(Value prodOp, bool isVnni) {
  Operation *defOp = prodOp.getDefiningOp();
  if (!defOp)
    return false;

  if (auto readOp = prodOp.getDefiningOp<mlir::vector::TransferReadOp>()) {
    if (readOp.hasOutOfBoundsDim())
      return false;

    // The x86 packed loads read every lane, so they cannot keep a mask. A read
    // in `vector.mask` never gets here: the operand is then the `vector.mask`
    // result, which is rejected below as it is not a load.
    if (readOp.getMask())
      return false;

    if (!readOp.getPermutationMap().isMinorIdentity())
      return false;
  }

  Value srcBuff;
  SmallVector<OpFoldResult> indexVals;
  llvm::TypeSwitch<Operation *>(defOp).Case<TransferReadOp, LoadOp>(
      [&](auto readOp) {
        srcBuff = readOp.getOperand(0);
        indexVals = SmallVector<OpFoldResult>(readOp.getIndices().begin(),
                                              readOp.getIndices().end());
      });

  if (!srcBuff)
    return false;

  // Return false, if the source is not a memref type
  Type srcType = srcBuff.getType();
  if (!llvm::isa<MemRefType>(srcType))
    return false;

  // Return false if the two innermost strides of the memref are not contiguous.
  // The x86.avx.cvt.packed.even/odd.indexed_to_f32 operations require
  // an eight-element tuple of bf16 values to be contiguous.
  int dimsToCheck = isVnni ? 2 : 1;
  if (!cast<mlir::MemRefType>(srcType).areTrailingDimsContiguous(dimsToCheck))
    return false;

  // Return false if the vnni offset of load or transfer_read is not zero.
  if (isVnni && getConstantIntValue(indexVals.back()) != 0)
    return false;

  return true;
}

// This function retrieves the source operation of the load or transfer
// reads and creates subviews for the BF16 packed-operations to
// broadcast or load BF16 elements as F32 packed elements.
//
// Example(1) Unit Dim:
// ```
//   vector.load %arg0[%c0, %c0, %c0]:memref<4x1x2xbf16>,vector<1x1x2xbf16>
// ```
// to
// ```
//   memref.subview %arg0[%c0,%c0,%c1]:memref<4x1x2xbf16> to memref<1x1x1xbf16>
//   memref.subview %arg0[%c0,%c0,%c0]:memref<4x1x2xbf16> to memref<1x1x1xbf16>
// ```
//
// Example(2) Non-unit Dim:
// ```
//   vector.load %arg1[%c0, %c0, %c0]:memref<1x32x2xbf16>,vector<1x8x2xbf16>
// ```
// to
// ```
//   memref.subview %arg1[%c0,%c0,%c0]:memref<1x32x2xbf16> to memref<1x8x2xbf16>
// ```
static SmallVector<memref::SubViewOp>
getSubviewFromVectorInput(Location loc, PatternRewriter &rewriter, Value prodOp,
                          ArrayRef<int64_t> nonUnitDimShape, bool isUnitDim,
                          bool isVNNI) {

  Operation *defOp = prodOp.getDefiningOp();

  Value srcBuff;
  SmallVector<OpFoldResult> indexVals;
  llvm::TypeSwitch<Operation *>(defOp).Case<TransferReadOp, LoadOp>(
      [&](auto readOp) {
        srcBuff = readOp.getOperand(0);
        indexVals = SmallVector<OpFoldResult>(readOp.getIndices().begin(),
                                              readOp.getIndices().end());
      });

  int64_t mnDimSize = 1;
  unsigned mnDimIdx = 0;

  if (!isUnitDim) {
    for (auto it : llvm::enumerate(nonUnitDimShape)) {
      if (it.value() != 1) {
        mnDimSize = it.value();
        mnDimIdx = it.index();
        break;
      }
    }
  }

  auto one = rewriter.getIndexAttr(1);
  SmallVector<memref::SubViewOp> subviews;

  if (!isVNNI) {
    SmallVector<OpFoldResult> strides(indexVals.size(), one);
    SmallVector<OpFoldResult> sizes(indexVals.size(), one);
    // Retrive twice the nonUnit dim BF16 element for both even and odd
    // index elements.
    if (!isUnitDim)
      mnDimSize = 2 * mnDimSize;
    sizes[mnDimIdx] = rewriter.getIndexAttr(mnDimSize);
    auto subview = memref::SubViewOp::create(rewriter, loc, srcBuff, indexVals,
                                             sizes, strides);
    subviews.push_back(subview);
    return subviews;
  }

  int vnniDimSize = isUnitDim ? 1 : 2;
  auto nonVNNIDimSize = indexVals.size() - 1;
  // Create the size and stride offsets.
  SmallVector<OpFoldResult> strides(indexVals.size(), one);
  SmallVector<OpFoldResult> sizes(nonVNNIDimSize, one);

  sizes.push_back(rewriter.getIndexAttr(vnniDimSize));

  // update the unit/nonUnit Dim size either it is A(LHS) or B(RHS).
  sizes[mnDimIdx] = rewriter.getIndexAttr(mnDimSize);

  // for unitDim, first broadcast odd element, so index is set to 1.
  if (isUnitDim)
    indexVals[indexVals.size() - 1] = rewriter.getIndexAttr(1);

  auto subview = memref::SubViewOp::create(rewriter, loc, srcBuff, indexVals,
                                           sizes, strides);
  subviews.push_back(subview);

  // For unit-dims, two subviews should be created for the odd and even
  // element in the VNNI tuple (2xbf16) because x86.avx.bcst_to_f32.packed
  // op loads and broadcast the first BF16 element into packed F32. It
  // cannot distinguish between even and odd BF16 elements within a
  // packed pair.
  //
  // Example:
  // memref.subview %arg0[%c0,%c1]:memref<1x2xbf16> to memref<1x1xbf16> // Odd
  // memref.subview %arg0[%c0,%c0]:memref<1x2xbf16> to memref<1x1xbf16> // Even
  if (mnDimSize == 1) {
    indexVals[indexVals.size() - 1] = rewriter.getIndexAttr(0);
    sizes[indexVals.size() - 1] = rewriter.getIndexAttr(1);

    auto unitDimEvenIdxSubview = memref::SubViewOp::create(
        rewriter, loc, srcBuff, indexVals, sizes, strides);
    subviews.push_back(unitDimEvenIdxSubview);
  }

  return subviews;
}

// Lowers a BF16 vector.contract to FMAs by up-converting BF16 to F32 with
// integer bit ops (BF16 is the upper half of F32), without AVX2_BF16 ops2_BF16
// ops.
//
// VNNI: each i32 holds an (even, odd) BF16 pair; `shl 16` yields the even
// element and `and 0xFFFF0000` the odd one. Flat: `extui` + `shl 16`.
static void upconvertBF16ToFMA(PatternRewriter &rewriter,
                               vector::ContractionOp contractOp, Value unitSrc,
                               Value nonUnitSrc, int64_t vecLen, bool isVnni) {
  Location loc = contractOp.getLoc();
  Type i16Ty = rewriter.getI16Type();
  Type i32Ty = rewriter.getI32Type();
  auto i32VecTy = VectorType::get(vecLen, i32Ty);
  auto f32VecTy = VectorType::get(vecLen, rewriter.getF32Type());
  auto accTy = cast<VectorType>(contractOp.getAccType());

  auto flatten = [&](Value v) -> Value {
    auto ty = cast<VectorType>(v.getType());
    return vector::ShapeCastOp::create(
        rewriter, loc,
        VectorType::get(ty.getNumElements(), ty.getElementType()), v);
  };
  auto splat = [&](uint32_t v) -> Value {
    return arith::ConstantOp::create(
        rewriter, loc, i32VecTy,
        DenseElementsAttr::get(i32VecTy, static_cast<int32_t>(v)));
  };
  auto toF32 = [&](Value v) -> Value {
    return vector::BitCastOp::create(rewriter, loc, f32VecTy, v);
  };

  Value shift16 = splat(16);
  Value acc =
      vector::ShapeCastOp::create(rewriter, loc, f32VecTy, contractOp.getAcc());
  Value result;

  if (isVnni) {
    Value unitI32 = vector::BitCastOp::create(
        rewriter, loc, VectorType::get(1, i32Ty), flatten(unitSrc));
    Value unitBcst =
        vector::BroadcastOp::create(rewriter, loc, i32VecTy, unitI32);
    Value nonUnitI32 =
        vector::BitCastOp::create(rewriter, loc, i32VecTy, flatten(nonUnitSrc));

    Value oddMask = splat(0xFFFF0000u);
    Value unitOdd =
        toF32(arith::AndIOp::create(rewriter, loc, unitBcst, oddMask));
    Value nonUnitOdd =
        toF32(arith::AndIOp::create(rewriter, loc, nonUnitI32, oddMask));
    Value oddFma =
        vector::FMAOp::create(rewriter, loc, unitOdd, nonUnitOdd, acc);

    Value unitEven =
        toF32(arith::ShLIOp::create(rewriter, loc, unitBcst, shift16));
    Value nonUnitEven =
        toF32(arith::ShLIOp::create(rewriter, loc, nonUnitI32, shift16));
    result =
        vector::FMAOp::create(rewriter, loc, unitEven, nonUnitEven, oddFma);
  } else {
    auto extToI32 = [&](Value v, int64_t len) -> Value {
      Value i16 = vector::BitCastOp::create(
          rewriter, loc, VectorType::get(len, i16Ty), flatten(v));
      return arith::ExtUIOp::create(rewriter, loc, VectorType::get(len, i32Ty),
                                    i16);
    };
    Value unitBcst = vector::BroadcastOp::create(rewriter, loc, i32VecTy,
                                                 extToI32(unitSrc, 1));
    Value unitF32 =
        toF32(arith::ShLIOp::create(rewriter, loc, unitBcst, shift16));
    Value nonUnitF32 = toF32(arith::ShLIOp::create(
        rewriter, loc, extToI32(nonUnitSrc, vecLen), shift16));
    result = vector::FMAOp::create(rewriter, loc, unitF32, nonUnitF32, acc);
  }

  rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(contractOp, accTy, result);
}

// Implements outer product contraction as a sequence of BF16-packed
// operation even/odd loads and FMA operations.
//
// For example (VNNI packed):
// ```
//   %1 = vector.load from memref (%m1) -> vector<1x1x2xbf16>
//   %2 = vector.load from memref (%m2) -> vector<1x8x2xbf16>
//   return vector.contract %1, %2, %arg1
// ```
// to
// ```
//   %1 = x86.avx.bcst_to_f32.packed %m1[c1] -> vector<8xf32>
//   %2 = x86.avx.cvt.packed.odd.indexed_to_f32 %m2 -> vector<8xf32>
//   %3 = vector.fma %1, %2, %arg1
//   %4 = x86.avx.bcst_to_f32.packed %m1[c0] -> vector<8xf32>
//   %5 = x86.avx.cvt.packed.even.indexed_to_f32 %m2 -> vector<8xf32>
//   return vector.fma %4, %5, %3
// ```
//
// For example (Flat layout):
// ```
//   %1 = vector.load from memref (%m1) -> vector<1x1xbf16>
//   %2 = vector.load from memref (%m2) -> vector<1x8xbf16>
//   %3 = vector.contract %1, %2, %arg1
//   %4 = vector.load from memref (%m2) -> vector<1x8xbf16>
//   %5 = vector.contract %1, %4, %arg2
//   scf.yield %3, %4
// ```
// to
// ```
//   %1 = x86.avx.bcst_to_f32.packed %m1[c0] -> vector<8xf32>
//   %2 = x86.avx.cvt.packed.even.indexed_to_f32 %m2 -> vector<8xf32>
//   %3 = vector.fma %1, %2, %arg1
//   %4 = x86.avx.cvt.packed.odd.indexed_to_f32 %m2 -> vector<8xf32>
//   %5 = vector.fma %1, %4, %arg2
//   scf.yield %3, %5
struct VectorContract16BitFPToFMA : public AddContractionOpRewritePattern {
  VectorContract16BitFPToFMA(MLIRContext *ctx, bool fallback)
      : AddContractionOpRewritePattern(ctx), fallback(fallback) {}

  LogicalResult
  matchAndRewriteAddContractOp(vector::ContractionOp contractOp,
                               PatternRewriter &rewriter) const override {

    // TODO: Move this validation to a common utility folder. Planned to
    // do once (code refactoring), all architecture specific nanokernel
    // passes are merged into the repo.
    VectorType lhsTy = contractOp.getLhsType();
    Type elemTy = lhsTy.getElementType();
    if (!elemTy.isBF16() && !elemTy.isF16())
      return rewriter.notifyMatchFailure(
          contractOp, "Only BF16/F16 lowering is supported.");

    if (fallback && elemTy.isF16())
      return rewriter.notifyMatchFailure(
          contractOp, "The BF16 fallback does not support F16.");

    bool isVnni = isInVnniLayout(contractOp.getOperation(),
                                 contractOp.getIndexingMapsArray(),
                                 /*blockingFactor=*/2);

    VectorType accTy = dyn_cast<VectorType>(contractOp.getAccType());
    if (!accTy)
      return rewriter.notifyMatchFailure(contractOp, "Wrong accmulator type.");

    if (!accTy.getElementType().isF32())
      return rewriter.notifyMatchFailure(
          contractOp, "Only F32 acumulation supported for BF16/F16 type.");

    ArrayRef<int64_t> accShape = accTy.getShape();
    llvm::SmallVector<int64_t> nonUnitDimAcc;
    llvm::copy_if(accShape, std::back_inserter(nonUnitDimAcc),
                  [](int64_t dim) { return dim != 1; });
    if (nonUnitDimAcc.size() != 1)
      return rewriter.notifyMatchFailure(
          contractOp, "A or B should be a non-unit dim in acc.");

    ArrayRef<int64_t> lhsShape = lhsTy.getShape();
    llvm::SmallVector<int64_t> nonUnitDimLhs;
    llvm::copy_if(lhsShape, std::back_inserter(nonUnitDimLhs),
                  [](int64_t dim) { return dim != 1; });

    VectorType rhsTy = contractOp.getRhsType();
    ArrayRef<int64_t> rhsShape = rhsTy.getShape();
    llvm::SmallVector<int64_t> nonUnitDimRhs;
    llvm::copy_if(rhsShape, std::back_inserter(nonUnitDimRhs),
                  [](int64_t dim) { return dim != 1; });

    if (isVnni && (nonUnitDimLhs.size() - 1) > 0 &&
        (nonUnitDimRhs.size() - 1) > 0)
      return rewriter.notifyMatchFailure(contractOp,
                                         "Excepts unit dimensions for either "
                                         "LHS or RHS shape other than VNNI.");

    if (isVnni && (nonUnitDimLhs.size() - 1) != 1 &&
        (nonUnitDimRhs.size() - 1) != 1)
      return rewriter.notifyMatchFailure(
          contractOp,
          "Excepts a one non-unit A/B dimension for either LHS or RHS shape.");

    if (!isVnni && nonUnitDimLhs.size() > 0 && nonUnitDimRhs.size() > 0)
      return rewriter.notifyMatchFailure(contractOp,
                                         "Excepts unit dimensions for either "
                                         "LHS or RHS shape.");

    if (!isVnni && nonUnitDimLhs.size() != 1 && nonUnitDimRhs.size() != 1)
      return rewriter.notifyMatchFailure(
          contractOp,
          "Excepts a one non-unit A/B dimension for either LHS or RHS shape.");

    // Non-unit dimensions should match the vector length of BF16.
    unsigned int nonUnitDim = nonUnitDimAcc.front();
    // The fallback uses generic vector ops, so it can also target AVX512.
    if (fallback && nonUnitDim != 4 && nonUnitDim != 8 && nonUnitDim != 16)
      return rewriter.notifyMatchFailure(
          contractOp, "BF16 fallback expects non-unit (LHS or RHS) dim and "
                      "acc dim of size 4/8/16.");

    if (!fallback && nonUnitDim != 4 && nonUnitDim != 8)
      return rewriter.notifyMatchFailure(
          contractOp, "BF16 packed load operation expects non-unit (LHR or "
                      "RHS) dim and acc dim of size 4/8.");

    if (!validateVectorContractOperands(contractOp.getLhs(), isVnni) ||
        !validateVectorContractOperands(contractOp.getRhs(), isVnni)) {
      return rewriter.notifyMatchFailure(
          contractOp, "The LHS or RHS is in an invalid format. Either it has "
                      "false in-bounds, a mask, "
                      "a non-identity permutation map, a non-zero VNNI offset, "
                      "a non-memref "
                      "source, or a non-unit VNNI stride");
    }

    // Lower vector.contract to FMAs with help of BF16 packed ops.
    auto loc = contractOp.getLoc();

    // create the unit-dimension LHS or RHS subview and the
    // corresponding non-unit dimension LHS or RHS subview on the other-side.
    // For example, if LHS has type vector<1x1x2xbf16> and RHS has type
    // vector<1x8x2xbf16>, we create two subview for the LHS and one subview
    // for the RHS. In the opposite case (non-unit dimension on the LHS), we
    // do vice-versa.

    bool rhsHasMultipleNonUnitDims = nonUnitDimRhs.size() > 0;
    if (isVnni) {
      rhsHasMultipleNonUnitDims = (nonUnitDimRhs.size() - 1) > 0;
    }

    // Select which operand is "unit" and which is "non-unit".
    Value unitSrc =
        rhsHasMultipleNonUnitDims ? contractOp.getLhs() : contractOp.getRhs();
    Value nonUnitSrc =
        rhsHasMultipleNonUnitDims ? contractOp.getRhs() : contractOp.getLhs();

    ArrayRef<int64_t> nonUnitDimShape =
        rhsHasMultipleNonUnitDims ? rhsShape : lhsShape;

    // The fallback rewrites each contract alone, so flat layouts need no pair.
    if (fallback) {
      upconvertBF16ToFMA(rewriter, contractOp, unitSrc, nonUnitSrc, nonUnitDim,
                         isVnni);
      return success();
    }

    // Get the pair vector.contract operation. The pair is decided on:
    //  (1) - the unitDim operand Lhs or Rhs should be same,
    //  (2) - the defining source memref should be same for nonUnitDim
    //  operation, (3) - the nonUnit dim offset difference between the
    //  vector.contracts should be 8.
    vector::ContractionOp pairContractOp;
    if (!isVnni) {
      Operation *nextOp = contractOp;
      while ((nextOp = nextOp->getNextNode())) {
        auto contOp = dyn_cast<vector::ContractionOp>(nextOp);

        if (!contOp)
          continue;

        if (validatePairVectorContract(contractOp, contOp,
                                       rhsHasMultipleNonUnitDims,
                                       nonUnitDimAcc.front())) {
          pairContractOp = contOp;
          break;
        }
      }

      if (!pairContractOp)
        return failure();

      // The pair is rewritten too, so its reads need the same checks.
      if (!validateVectorContractOperands(pairContractOp.getLhs(), isVnni) ||
          !validateVectorContractOperands(pairContractOp.getRhs(), isVnni))
        return rewriter.notifyMatchFailure(
            contractOp, "The LHS or RHS of the pair contract is in an invalid "
                        "format.");

      Operation *accReadOp0 =
          traceToVectorReadLikeParentOperation(contractOp.getAcc());
      Operation *accReadOp1 =
          traceToVectorReadLikeParentOperation(pairContractOp.getAcc());

      // Iterate down to find the users of contact operations until it is store
      // or transfer_write.
      Operation *resultWriteOp0 =
          traceToVectorWriteLikeUserOperation(contractOp.getResult());
      Operation *resultWriteOp1 =
          traceToVectorWriteLikeUserOperation(pairContractOp.getResult());

      if (!accReadOp0 || !accReadOp1)
        return rewriter.notifyMatchFailure(
            contractOp,
            "Operand doesn't have load or transfer_read as its parent op");

      if (!resultWriteOp0 || !resultWriteOp1)
        return rewriter.notifyMatchFailure(
            contractOp,
            "The use of contract operations are neither vector.store "
            "or transfer_write or has multiple users");

      if (contractOp->getBlock() == accReadOp1->getBlock() &&
          contractOp->isBeforeInBlock(accReadOp1))
        return rewriter.notifyMatchFailure(
            contractOp, "The load/read operation of pair contract operation is "
                        "after the contractOp");

      Operation *rootWriteOp0 = vector::getMaskingOpOrSelf(resultWriteOp0);
      if (pairContractOp->getBlock() == rootWriteOp0->getBlock() &&
          rootWriteOp0->isBeforeInBlock(pairContractOp)) {
        return rewriter.notifyMatchFailure(
            contractOp, "The store/write operation of contract operation is "
                        "before the pair contract operation");
      }
    }

    // Build subviews.
    auto unitDimSubview = getSubviewFromVectorInput(
        loc, rewriter, unitSrc, nonUnitDimShape, true, isVnni);

    auto nonUnitDimSubview = getSubviewFromVectorInput(
        loc, rewriter, nonUnitSrc, nonUnitDimShape, false, isVnni);

    auto castAcc = vector::ShapeCastOp::create(
        rewriter, loc,
        VectorType::get(nonUnitDimAcc.front(), accTy.getElementType()),
        contractOp.getAcc());
    VectorType dstType =
        VectorType::get(nonUnitDimAcc.front(), rewriter.getF32Type());

    if (!isVnni) {

      // Validate and shuffle the accumulator
      Operation *accReadOp0 =
          traceToVectorReadLikeParentOperation(contractOp.getAcc());
      Operation *accReadOp1 =
          traceToVectorReadLikeParentOperation(pairContractOp.getAcc());

      if (!isa<arith::ConstantOp>(accReadOp0)) {
        // Shuffle the accumulators of the contract operations.
        LogicalResult readShuffle =
            shuffleAfterReadLikeOp(rewriter, accReadOp0, accReadOp1, contractOp,
                                   pairContractOp, nonUnitDim, accTy);

        if (failed(readShuffle))
          return rewriter.notifyMatchFailure(
              contractOp, "Accumulator read is not by transfer_read or load");
      }

      // Shuffle the output of contract operations before its use.
      LogicalResult writeShuffle = shuffleBeforeWriteLikeOp(
          rewriter, contractOp.getResult(), pairContractOp.getResult(),
          nonUnitDim, accTy);

      if (failed(writeShuffle))
        return rewriter.notifyMatchFailure(
            contractOp,
            "Write to accumulator is not by transfer_write or store");

      rewriter.setInsertionPoint(contractOp);
      castAcc = vector::ShapeCastOp::create(
          rewriter, loc,
          VectorType::get(nonUnitDimAcc.front(), accTy.getElementType()),
          contractOp.getAcc());

      auto loadBcstBF16ElementToF32 = x86::avx::BcstToPackedF32Op::create(
          rewriter, loc, dstType, unitDimSubview[0]);
      auto loadEvenIdxElementF32 =
          x86::avx::CvtPackedEvenIndexedToF32Op::create(rewriter, loc, dstType,
                                                        nonUnitDimSubview[0]);
      auto evenIdxFMA =
          vector::FMAOp::create(rewriter, loc, loadBcstBF16ElementToF32,
                                loadEvenIdxElementF32, castAcc);
      auto castEvenFma =
          vector::ShapeCastOp::create(rewriter, loc, accTy, evenIdxFMA);
      rewriter.replaceOp(contractOp, castEvenFma);

      rewriter.setInsertionPoint(pairContractOp);
      auto pairContOpLoc = pairContractOp.getLoc();
      VectorType accTyPairCont =
          dyn_cast<VectorType>(pairContractOp.getAccType());
      auto castAccPairCont = vector::ShapeCastOp::create(
          rewriter, pairContOpLoc,
          VectorType::get(nonUnitDimAcc.front(),
                          accTyPairCont.getElementType()),
          pairContractOp.getAcc());

      auto loadOddIdxElementF32 = x86::avx::CvtPackedOddIndexedToF32Op::create(
          rewriter, pairContOpLoc, dstType, nonUnitDimSubview[0]);
      auto oddIdxFMA = vector::FMAOp::create(
          rewriter, pairContOpLoc, loadBcstBF16ElementToF32,
          loadOddIdxElementF32, castAccPairCont);
      auto castOddFma = vector::ShapeCastOp::create(rewriter, pairContOpLoc,
                                                    accTyPairCont, oddIdxFMA);
      rewriter.replaceOp(pairContractOp, castOddFma);

      return success();
    }

    // Load, broadcast, and do FMA for odd indexed BF16 elements.
    auto loadBcstOddIdxElementToF32 = x86::avx::BcstToPackedF32Op::create(
        rewriter, loc, dstType, unitDimSubview[0]);
    auto loadOddIdxElementF32 = x86::avx::CvtPackedOddIndexedToF32Op::create(
        rewriter, loc, dstType, nonUnitDimSubview[0]);
    auto oddIdxFMA =
        vector::FMAOp::create(rewriter, loc, loadBcstOddIdxElementToF32,
                              loadOddIdxElementF32, castAcc);

    // Load, broadcast, and do FMA for even indexed BF16 elements.
    auto loadBcstEvenIdxElementToF32 = x86::avx::BcstToPackedF32Op::create(
        rewriter, loc, dstType, unitDimSubview[1]);
    auto loadEvenIdxElementF32 = x86::avx::CvtPackedEvenIndexedToF32Op::create(
        rewriter, loc, dstType, nonUnitDimSubview[0]);
    vector::FMAOp fma =
        vector::FMAOp::create(rewriter, loc, loadBcstEvenIdxElementToF32,
                              loadEvenIdxElementF32, oddIdxFMA);

    auto castFma = vector::ShapeCastOp::create(rewriter, loc, accTy, fma);
    rewriter.replaceOp(contractOp, castFma);
    return success();
  }

private:
  bool fallback;
};

void x86::populateVectorContract16BitFPToFMAPatterns(
    RewritePatternSet &patterns, bool fallback) {
  patterns.add<VectorContract16BitFPToFMA>(patterns.getContext(), fallback);
}
