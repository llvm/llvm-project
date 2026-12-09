//===- VectorContractToACEOuterProduct.cpp---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/Dialect/X86/Transforms.h"
#include "mlir/Dialect/X86/Utils/X86Utils.h"
#include "mlir/Dialect/X86/X86Dialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::vector;
using namespace mlir::x86;

namespace {
// Returns the write of a contraction result if it stores the whole 16x16 tile
// to a memref with unit-stride rows, so tile rows can be stored to it directly.
static Operation *getDirectResultWrite(vector::ContractionOp op) {
  Value result = contractionUsersAfterYield(op.getResult());
  if (!result || !result.hasOneUse())
    return nullptr;

  Operation *write = *result.user_begin();
  Value base;
  VectorType vecTy;
  if (auto transfer = dyn_cast<vector::TransferWriteOp>(write)) {
    if (transfer.getMask() || transfer.hasOutOfBoundsDim() ||
        !transfer.getPermutationMap().isMinorIdentity())
      return nullptr;
    base = transfer.getBase();
    vecTy = transfer.getVectorType();
  } else if (auto store = dyn_cast<vector::StoreOp>(write)) {
    base = store.getBase();
    vecTy = store.getVectorType();
  } else {
    return nullptr;
  }

  if (write->getOperand(0) != result)
    return nullptr;

  auto memrefTy = dyn_cast<MemRefType>(base.getType());
  ArrayRef<int64_t> shape = vecTy.getShape();
  if (!memrefTy || memrefTy.getRank() < 2 || !memrefTy.isLastDimUnitStride() ||
      shape.size() < 2 || shape.end()[-1] != 16 || shape.end()[-2] != 16 ||
      llvm::any_of(shape.drop_back(2), [](int64_t d) { return d != 1; }))
    return nullptr;

  return write;
}

// Returns the memref read by a transfer_read/load operand, or null.
static Value getSourceBuffer(Value operand) {
  Operation *defOp = operand.getDefiningOp();
  if (!defOp)
    return nullptr;

  Value srcBuff;
  llvm::TypeSwitch<Operation *>(defOp).Case<TransferReadOp, LoadOp>(
      [&](auto readOp) { srcBuff = readOp.getBase(); });
  return srcBuff;
}

static SmallVector<int64_t> getNonUnitDims(VectorType type) {
  SmallVector<int64_t> dims;
  llvm::copy_if(type.getShape(), std::back_inserter(dims),
                [](int64_t dim) { return dim != 16 && dim != 1; });
  return dims;
}

// Checks that a contraction reads from the expected buffers, has a single
// result chain and operates on 16x16 tiles whose only other dim is `kDim`.
static LogicalResult validateContractOp(vector::ContractionOp contractOp,
                                        int64_t kDim, Value srcBuffLhs,
                                        Value srcBuffRhs) {
  if (getSourceBuffer(contractOp.getLhs()) != srcBuffLhs ||
      getSourceBuffer(contractOp.getRhs()) != srcBuffRhs)
    return failure();

  if (!contractionUsersAfterYield(contractOp.getResult()))
    return failure();

  auto accTy = dyn_cast<VectorType>(contractOp.getAccType());
  if (!accTy || !getNonUnitDims(accTy).empty())
    return failure();

  // Flat i8/f8 operands have K == 16, so no extra dim is expected.
  auto hasValidKDim = [&](VectorType type) {
    SmallVector<int64_t> dims = getNonUnitDims(type);
    if (kDim == 16)
      return dims.empty();
    return dims.size() == 1 && dims[0] == kDim;
  };

  if (!hasValidKDim(contractOp.getLhsType()) ||
      !hasValidKDim(contractOp.getRhsType()))
    return failure();

  return success();
}

static SmallVector<Value> createTileZeros(OpBuilder &rewriter, Location loc,
                                          Type ipType, Type opType,
                                          scf::ForOp loop, int64_t size) {
  rewriter.setInsertionPoint(loop);
  // The block-scale registers are only consumed by the f8 MX outer products.
  if (ipType.isF8E5M2() || ipType.isF8E4M3FN())
    ace::BlockScaleInitOp::create(rewriter, loc);

  SmallVector<Value> loopItrArgs;
  auto zeroTileType = amx::TileType::get({16, 16}, opType);

  for (int i = 0; i < size; i++) {
    auto zeroTile = amx::TileZeroOp::create(rewriter, loc, zeroTileType);
    loopItrArgs.push_back(zeroTile);
  }

  return loopItrArgs;
}

static SmallVector<Value> loadMasks(OpBuilder &rewriter, Location loc,
                                    MemRefType memrefTy) {
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  auto vecTy = VectorType::get({16}, rewriter.getI32Type());

  SmallVector<Value> masks;
  for (StringRef name : {"mask_1", "mask_2", "mask_3"}) {
    Value global = memref::GetGlobalOp::create(rewriter, loc, memrefTy, name);
    masks.push_back(
        vector::LoadOp::create(rewriter, loc, vecTy, global, ValueRange{c0}));
  }
  return masks;
}

// Loads the next row (4 x i32), broadcasts it to all four 128-bit lanes and
// selects it into `currentVec` where `cmp` is set.
static Value loadShuffleSelect(OpBuilder &rewriter, Location loc,
                               Value currentVec, Value cmp, Value memref,
                               SmallVector<Value> &loadOffsets, Value c1,
                               VectorType vecTy, VectorType vecTy4) {
  int rowIdx = loadOffsets.size() - 2;
  loadOffsets[rowIdx] =
      arith::AddIOp::create(rewriter, loc, loadOffsets[rowIdx], c1);

  Value v = vector::LoadOp::create(rewriter, loc, vecTy4, memref, loadOffsets);

  Value shuffled = vector::ShuffleOp::create(
      rewriter, loc, vecTy, v, v,
      ArrayRef<int64_t>{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3});

  return arith::SelectOp::create(rewriter, loc, cmp, shuffled, currentVec);
}

// Transposes a flat row-major [rows, K] operand into per-tile VNNI vectors.
// Each 16-row block yields 4 vectors, one per K step (index = tile * 4 + k).
//
// For example, one 16-row block of a bf16 A (K = 8 per contraction):
// ```
//   %ptr = builtin.unrealized_conversion_cast %A
//       : memref<32x128x128xbf16> to !llvm.ptr
//   %A32 = builtin.unrealized_conversion_cast %ptr
//       : !llvm.ptr to memref<32x128x64xi32>
//   // Rows 0..3: 16 x i32 (8 x 2 bf16 K values) each.
//   %r0 = vector.load %A32[%b, %m, %k] : memref<32x128x64xi32>, vector<16xi32>
//   ...
//   // Rows 4..15: 4 x i32, broadcast to all lanes and selected into lanes
//   // [4j, 4j+3] of vector r for row 4j + r, using mask_1..mask_3.
//   %cmp = arith.cmpi eq, %mask_1, %ones : vector<16xi32>
//   %r4 = vector.load %A32[%b, %m4, %k] : memref<32x128x64xi32>, vector<4xi32>
//   %b4 = vector.shuffle %r4, %r4 [0, 1, 2, 3, 0, 1, 2, 3, ...]
//   %v0 = arith.select %cmp, %b4, %r0 : vector<16xi1>, vector<16xi32>
//   ...
//   %w0 = vector.bitcast %v0 : vector<16xi32> to vector<32xbf16>
//   ...
//   // Two shuffle stages produce one VNNI vector per K step.
//   %s0 = vector.shuffle %w0, %w1 [0, 1, 32, 33, 2, 3, 34, 35, ...]
//   ...
//   %k0 = vector.shuffle %s0, %s2 [0, 1, 2, 3, 32, 33, 34, 35, ...]
//       : vector<32xbf16>, vector<32xbf16>
//   ... (%k1, %k2, %k3)
// ```
static SmallVector<Value> transposeShuffle(OpBuilder &rewriter, Location loc,
                                           Value matrix, Type ipType,
                                           Value mask1, Value mask2,
                                           Value mask3, int64_t upperBound,
                                           int64_t blockingFactor) {
  SmallVector<Value> transposedValue;

  auto subview = matrix.getDefiningOp<memref::SubViewOp>();
  ValueRange offsets = subview.getOffsets();
  Value source = subview.getSource();
  Type llvmPtrType = LLVM::LLVMPointerType::get(rewriter.getContext());

  // View the source as i32 so each element packs `blockingFactor` K values.
  auto castOp =
      UnrealizedConversionCastOp::create(rewriter, loc, llvmPtrType, source);

  SmallVector<int64_t> newShape(cast<MemRefType>(source.getType()).getShape());
  newShape.back() /= blockingFactor;
  auto targetMemRefType = MemRefType::get(newShape, rewriter.getI32Type());

  Value i32Matrix =
      UnrealizedConversionCastOp::create(rewriter, loc, targetMemRefType,
                                         ValueRange{castOp.getResult(0)})
          .getResult(0);

  SmallVector<Value> loadOffsets(offsets.begin(), offsets.end());
  size_t rowDim = loadOffsets.size() - 2;
  Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  auto vecTy = VectorType::get({16}, rewriter.getI32Type());
  auto vecTy4 = VectorType::get({4}, rewriter.getI32Type());
  Value cstOne = arith::ConstantOp::create(rewriter, loc, vecTy,
                                           DenseIntElementsAttr::get(vecTy, 1));

  Value blk = arith::ConstantIndexOp::create(rewriter, loc, blockingFactor);
  loadOffsets.back() =
      arith::DivUIOp::create(rewriter, loc, loadOffsets.back(), blk);

  int64_t elemNumber = ipType.isBF16() ? 32 : 64;
  auto elemVecTy = VectorType::get({elemNumber}, ipType);

  for (int i = 0; i < upperBound; i = i + 16) {
    SmallVector<Value> vecs;
    for (int r = 0; r < 4; r++) {
      if (r > 0)
        loadOffsets[rowDim] =
            arith::AddIOp::create(rewriter, loc, loadOffsets[rowDim], c1);
      vecs.push_back(
          vector::LoadOp::create(rewriter, loc, vecTy, i32Matrix, loadOffsets));
    }

    // Lanes [4m, 4m+3] of vecs[r] take row 4m + r of the 16-row block.
    for (Value mask : {mask1, mask2, mask3}) {
      Value cmp = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                        mask, cstOne);
      for (Value &vec : vecs)
        vec = loadShuffleSelect(rewriter, loc, vec, cmp, i32Matrix, loadOffsets,
                                c1, vecTy, vecTy4);
    }

    for (Value &vec : vecs)
      vec = vector::BitCastOp::create(rewriter, loc, elemVecTy, vec);

    // rowGroup<r> holds rows r, r + 4, r + 8 and r + 12 of the block.
    Value rowGroup0 = vecs[0];
    Value rowGroup1 = vecs[1];
    Value rowGroup2 = vecs[2];
    Value rowGroup3 = vecs[3];

    Value kStep0;
    Value kStep1;
    Value kStep2;
    Value kStep3;

    if (ipType.isBF16()) {
      auto rows01Lo = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), rowGroup0, rowGroup1,
          ArrayRef<int64_t>{0,  1,  32, 33, 2,  3,  34, 35, 8,  9,  40,
                            41, 10, 11, 42, 43, 16, 17, 48, 49, 18, 19,
                            50, 51, 24, 25, 56, 57, 26, 27, 58, 59});
      auto rows01Hi = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), rowGroup0, rowGroup1,
          ArrayRef<int64_t>{4,  5,  36, 37, 6,  7,  38, 39, 12, 13, 44,
                            45, 14, 15, 46, 47, 20, 21, 52, 53, 22, 23,
                            54, 55, 28, 29, 60, 61, 30, 31, 62, 63});
      auto rows23Lo = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), rowGroup2, rowGroup3,
          ArrayRef<int64_t>{0,  1,  32, 33, 2,  3,  34, 35, 8,  9,  40,
                            41, 10, 11, 42, 43, 16, 17, 48, 49, 18, 19,
                            50, 51, 24, 25, 56, 57, 26, 27, 58, 59});
      auto rows23Hi = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), rowGroup2, rowGroup3,
          ArrayRef<int64_t>{4,  5,  36, 37, 6,  7,  38, 39, 12, 13, 44,
                            45, 14, 15, 46, 47, 20, 21, 52, 53, 22, 23,
                            54, 55, 28, 29, 60, 61, 30, 31, 62, 63});

      kStep0 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), rows01Lo, rows23Lo,
          ArrayRef<int64_t>{0,  1,  2,  3,  32, 33, 34, 35, 8,  9,  10,
                            11, 40, 41, 42, 43, 16, 17, 18, 19, 48, 49,
                            50, 51, 24, 25, 26, 27, 56, 57, 58, 59});
      kStep1 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), rows01Lo, rows23Lo,
          ArrayRef<int64_t>{4,  5,  6,  7,  36, 37, 38, 39, 12, 13, 14,
                            15, 44, 45, 46, 47, 20, 21, 22, 23, 52, 53,
                            54, 55, 28, 29, 30, 31, 60, 61, 62, 63});
      kStep2 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), rows01Hi, rows23Hi,
          ArrayRef<int64_t>{0,  1,  2,  3,  32, 33, 34, 35, 8,  9,  10,
                            11, 40, 41, 42, 43, 16, 17, 18, 19, 48, 49,
                            50, 51, 24, 25, 26, 27, 56, 57, 58, 59});
      kStep3 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), rows01Hi, rows23Hi,
          ArrayRef<int64_t>{4,  5,  6,  7,  36, 37, 38, 39, 12, 13, 14,
                            15, 44, 45, 46, 47, 20, 21, 22, 23, 52, 53,
                            54, 55, 28, 29, 30, 31, 60, 61, 62, 63});
    } else {
      auto rows01Lo = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({64}, ipType), rowGroup0, rowGroup1,
          ArrayRef<int64_t>{
              0,   1,   2,   3,   64, 65,  66,  67,  4,   5,   6,   7,  68,
              69,  70,  71,  16,  17, 18,  19,  80,  81,  82,  83,  20, 21,
              22,  23,  84,  85,  86, 87,  32,  33,  34,  35,  96,  97, 98,
              99,  36,  37,  38,  39, 100, 101, 102, 103, 48,  49,  50, 51,
              112, 113, 114, 115, 52, 53,  54,  55,  116, 117, 118, 119});

      auto rows01Hi = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({64}, ipType), rowGroup0, rowGroup1,
          ArrayRef<int64_t>{
              8,   9,   10,  11,  72, 73,  74,  75,  12,  13,  14,  15,  76,
              77,  78,  79,  24,  25, 26,  27,  88,  89,  90,  91,  28,  29,
              30,  31,  92,  93,  94, 95,  40,  41,  42,  43,  104, 105, 106,
              107, 44,  45,  46,  47, 108, 109, 110, 111, 56,  57,  58,  59,
              120, 121, 122, 123, 60, 61,  62,  63,  124, 125, 126, 127});

      auto rows23Lo = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({64}, ipType), rowGroup2, rowGroup3,
          ArrayRef<int64_t>{
              0,   1,   2,   3,   64, 65,  66,  67,  4,   5,   6,   7,  68,
              69,  70,  71,  16,  17, 18,  19,  80,  81,  82,  83,  20, 21,
              22,  23,  84,  85,  86, 87,  32,  33,  34,  35,  96,  97, 98,
              99,  36,  37,  38,  39, 100, 101, 102, 103, 48,  49,  50, 51,
              112, 113, 114, 115, 52, 53,  54,  55,  116, 117, 118, 119});

      auto rows23Hi = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({64}, ipType), rowGroup2, rowGroup3,
          ArrayRef<int64_t>{
              8,   9,   10,  11,  72, 73,  74,  75,  12,  13,  14,  15,  76,
              77,  78,  79,  24,  25, 26,  27,  88,  89,  90,  91,  28,  29,
              30,  31,  92,  93,  94, 95,  40,  41,  42,  43,  104, 105, 106,
              107, 44,  45,  46,  47, 108, 109, 110, 111, 56,  57,  58,  59,
              120, 121, 122, 123, 60, 61,  62,  63,  124, 125, 126, 127});

      kStep0 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({64}, ipType), rows01Lo, rows23Lo,
          ArrayRef<int64_t>{0,   1,   2,   3,   4,   5,   6,   7,   64, 65, 66,
                            67,  68,  69,  70,  71,  16,  17,  18,  19, 20, 21,
                            22,  23,  80,  81,  82,  83,  84,  85,  86, 87, 32,
                            33,  34,  35,  36,  37,  38,  39,  96,  97, 98, 99,
                            100, 101, 102, 103, 48,  49,  50,  51,  52, 53, 54,
                            55,  112, 113, 114, 115, 116, 117, 118, 119});

      kStep1 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({64}, ipType), rows01Lo, rows23Lo,
          ArrayRef<int64_t>{
              8,  9,   10,  11,  12,  13,  14,  15,  72,  73,  74,  75, 76,
              77, 78,  79,  24,  25,  26,  27,  28,  29,  30,  31,  88, 89,
              90, 91,  92,  93,  94,  95,  40,  41,  42,  43,  44,  45, 46,
              47, 104, 105, 106, 107, 108, 109, 110, 111, 56,  57,  58, 59,
              60, 61,  62,  63,  120, 121, 122, 123, 124, 125, 126, 127});

      kStep2 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({64}, ipType), rows01Hi, rows23Hi,
          ArrayRef<int64_t>{0,   1,   2,   3,   4,   5,   6,   7,   64, 65, 66,
                            67,  68,  69,  70,  71,  16,  17,  18,  19, 20, 21,
                            22,  23,  80,  81,  82,  83,  84,  85,  86, 87, 32,
                            33,  34,  35,  36,  37,  38,  39,  96,  97, 98, 99,
                            100, 101, 102, 103, 48,  49,  50,  51,  52, 53, 54,
                            55,  112, 113, 114, 115, 116, 117, 118, 119});

      kStep3 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({64}, ipType), rows01Hi, rows23Hi,
          ArrayRef<int64_t>{
              8,  9,   10,  11,  12,  13,  14,  15,  72,  73,  74,  75, 76,
              77, 78,  79,  24,  25,  26,  27,  28,  29,  30,  31,  88, 89,
              90, 91,  92,  93,  94,  95,  40,  41,  42,  43,  44,  45, 46,
              47, 104, 105, 106, 107, 108, 109, 110, 111, 56,  57,  58, 59,
              60, 61,  62,  63,  120, 121, 122, 123, 124, 125, 126, 127});
    }

    transposedValue.append({kStep0, kStep1, kStep2, kStep3});

    loadOffsets[rowDim] =
        arith::AddIOp::create(rewriter, loc, loadOffsets[rowDim], c1);
  }

  return transposedValue;
}

/// Helper to generate a strided prefetch. Updates the selected index in
/// `loadOffsets`, emits `memref.prefetch`, and restores the original offset.
static void createStridedPrefetch(bool isStrided, bool leastOffset,
                                  int64_t offset, int64_t preOffset,
                                  Value restoreOffset, OpBuilder &rewriter,
                                  Location loc, Value matrix,
                                  SmallVectorImpl<Value> &loadOffsets) {
  if (!isStrided)
    return;

  size_t dim = leastOffset ? loadOffsets.size() - 1 : loadOffsets.size() - 2;
  Value pOffset =
      arith::ConstantIndexOp::create(rewriter, loc, preOffset + offset);
  loadOffsets[dim] = pOffset;
  memref::PrefetchOp::create(rewriter, loc, matrix, loadOffsets, false, 3,
                             true);
  loadOffsets[dim] = restoreOffset;
}

// Packs K rows `kOffset..` of a flat row-major [K, cols] operand into per-tile
// VNNI vectors. Full 32 (bf16) / 64 (i8/f8) column chunks use lane-local
// interleaves that permute columns, except the group 4 i8/f8 path, which keeps
// natural order; see the writeback fix-up.
//
// For example, one 32-column chunk of a bf16 B (two K rows per K step):
// ```
//   %k0 = vector.load %B[%c0, %c0, %c0]
//       : memref<1x8x64xbf16, strided<...>>, vector<32xbf16>
//   memref.prefetch %B[%c0, %c32, %c0], read, locality<3>, data : ...
//   %k1 = vector.load %B[%c0, %c1, %c0]
//       : memref<1x8x64xbf16, strided<...>>, vector<32xbf16>
//   // Interleave the two K rows per column, 4 columns per 128-bit lane.
//   %p0 = vector.shuffle %k0, %k1 [0, 32, 1, 33, 2, 34, 3, 35, 8, 40, ...]
//       : vector<32xbf16>, vector<32xbf16>
//   %p1 = vector.shuffle %k0, %k1 [4, 36, 5, 37, 6, 38, 7, 39, 12, 44, ...]
//       : vector<32xbf16>, vector<32xbf16>
// ```
// i8/f8 interleave four K rows the same way into vector<64xi8/f8>.
static SmallVector<Value> vnniShuffle(OpBuilder &rewriter, Location loc,
                                      Value matrix, Type ipType,
                                      int64_t upperBound, int64_t kOffset,
                                      int group) {
  int loopStep = 32;
  if (!ipType.isBF16()) {
    kOffset = kOffset * 2;
    loopStep = 64;
  }

  auto matrixTy = cast<MemRefType>(matrix.getType());
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  SmallVector<Value> loadOffsets(matrixTy.getRank(), c0);

  SmallVector<Value> shuffledValue;

  Value kRowIdx0 = arith::ConstantIndexOp::create(rewriter, loc, kOffset);
  Value kRowIdx1 = arith::ConstantIndexOp::create(rewriter, loc, kOffset + 1);
  Value kRowIdx2 = arith::ConstantIndexOp::create(rewriter, loc, kOffset + 2);
  Value kRowIdx3 = arith::ConstantIndexOp::create(rewriter, loc, kOffset + 3);

  bool isStrided = true;
  int64_t offset;
  SmallVector<int64_t> strides;
  if (failed(matrixTy.getStridesAndOffset(strides, offset)))
    isStrided = false;

  // Prefetch 4 KiB ahead, along rows when the row stride allows it.
  int64_t preOffset = 0;
  bool leastOffset = false;

  if (isStrided) {
    if (strides[strides.size() - 1] != 1)
      isStrided = false;

    if (strides[strides.size() - 2] < 4096) {
      preOffset = 4096 / strides[strides.size() - 2];
    } else {
      leastOffset = true;
      preOffset = 4096;
    }
  }

  for (int i = 0; i + loopStep <= upperBound; i = i + loopStep) {
    Value colIdx = arith::ConstantIndexOp::create(rewriter, loc, i);
    loadOffsets[loadOffsets.size() - 1] = colIdx;
    loadOffsets[loadOffsets.size() - 2] = kRowIdx0;

    Value kRow0 = vector::LoadOp::create(rewriter, loc,
                                         VectorType::get({loopStep}, ipType),
                                         matrix, loadOffsets);
    createStridedPrefetch(isStrided, leastOffset, leastOffset ? i : kOffset,
                          preOffset, leastOffset ? colIdx : kRowIdx0, rewriter,
                          loc, matrix, loadOffsets);

    loadOffsets[loadOffsets.size() - 2] = kRowIdx1;
    Value kRow1 = vector::LoadOp::create(rewriter, loc,
                                         VectorType::get({loopStep}, ipType),
                                         matrix, loadOffsets);
    createStridedPrefetch(isStrided, leastOffset, leastOffset ? i : kOffset + 1,
                          preOffset, leastOffset ? colIdx : kRowIdx1, rewriter,
                          loc, matrix, loadOffsets);

    // One VNNI vector per 16-column tile.
    Value packed0;
    Value packed1;
    Value packed2;
    Value packed3;

    if (ipType.isBF16()) {
      packed0 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), kRow0, kRow1,
          ArrayRef<int64_t>{0,  32, 1,  33, 2,  34, 3,  35, 8,  40, 9,
                            41, 10, 42, 11, 43, 16, 48, 17, 49, 18, 50,
                            19, 51, 24, 56, 25, 57, 26, 58, 27, 59});
      packed1 = vector::ShuffleOp::create(
          rewriter, loc, VectorType::get({32}, ipType), kRow0, kRow1,
          ArrayRef<int64_t>{4,  36, 5,  37, 6,  38, 7,  39, 12, 44, 13,
                            45, 14, 46, 15, 47, 20, 52, 21, 53, 22, 54,
                            23, 55, 28, 60, 29, 61, 30, 62, 31, 63});
    } else {

      loadOffsets[loadOffsets.size() - 2] = kRowIdx2;
      Value kRow2 = vector::LoadOp::create(rewriter, loc,
                                           VectorType::get({loopStep}, ipType),
                                           matrix, loadOffsets);
      createStridedPrefetch(
          isStrided, leastOffset, leastOffset ? i : kOffset + 2, preOffset,
          leastOffset ? colIdx : kRowIdx2, rewriter, loc, matrix, loadOffsets);

      loadOffsets[loadOffsets.size() - 2] = kRowIdx3;
      Value kRow3 = vector::LoadOp::create(rewriter, loc,
                                           VectorType::get({loopStep}, ipType),
                                           matrix, loadOffsets);
      createStridedPrefetch(
          isStrided, leastOffset, leastOffset ? i : kOffset + 3, preOffset,
          leastOffset ? colIdx : kRowIdx3, rewriter, loc, matrix, loadOffsets);

      if (group == 4) {
        auto rows02Lo = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), kRow0, kRow2,
            ArrayRef<int64_t>{0,  64, 1,  65, 2,  66, 3,  67, 4,  68, 5,
                              69, 6,  70, 7,  71, 8,  72, 9,  73, 10, 74,
                              11, 75, 12, 76, 13, 77, 14, 78, 15, 79, 16,
                              80, 17, 81, 18, 82, 19, 83, 20, 84, 21, 85,
                              22, 86, 23, 87, 24, 88, 25, 89, 26, 90, 27,
                              91, 28, 92, 29, 93, 30, 94, 31, 95});

        auto rows02Hi = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), kRow0, kRow2,
            ArrayRef<int64_t>{
                32,  96,  33,  97,  34,  98,  35,  99,  36,  100, 37,  101, 38,
                102, 39,  103, 40,  104, 41,  105, 42,  106, 43,  107, 44,  108,
                45,  109, 46,  110, 47,  111, 48,  112, 49,  113, 50,  114, 51,
                115, 52,  116, 53,  117, 54,  118, 55,  119, 56,  120, 57,  121,
                58,  122, 59,  123, 60,  124, 61,  125, 62,  126, 63,  127});

        auto rows13Lo = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), kRow1, kRow3,
            ArrayRef<int64_t>{0,  64, 1,  65, 2,  66, 3,  67, 4,  68, 5,
                              69, 6,  70, 7,  71, 8,  72, 9,  73, 10, 74,
                              11, 75, 12, 76, 13, 77, 14, 78, 15, 79, 16,
                              80, 17, 81, 18, 82, 19, 83, 20, 84, 21, 85,
                              22, 86, 23, 87, 24, 88, 25, 89, 26, 90, 27,
                              91, 28, 92, 29, 93, 30, 94, 31, 95});

        auto rows13Hi = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), kRow1, kRow3,
            ArrayRef<int64_t>{
                32,  96,  33,  97,  34,  98,  35,  99,  36,  100, 37,  101, 38,
                102, 39,  103, 40,  104, 41,  105, 42,  106, 43,  107, 44,  108,
                45,  109, 46,  110, 47,  111, 48,  112, 49,  113, 50,  114, 51,
                115, 52,  116, 53,  117, 54,  118, 55,  119, 56,  120, 57,  121,
                58,  122, 59,  123, 60,  124, 61,  125, 62,  126, 63,  127});

        packed0 = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), rows02Lo, rows13Lo,
            ArrayRef<int64_t>{0,  1,  64, 65, 2,  3,  66, 67, 4,  5,  68,
                              69, 6,  7,  70, 71, 8,  9,  72, 73, 10, 11,
                              74, 75, 12, 13, 76, 77, 14, 15, 78, 79, 16,
                              17, 80, 81, 18, 19, 82, 83, 20, 21, 84, 85,
                              22, 23, 86, 87, 24, 25, 88, 89, 26, 27, 90,
                              91, 28, 29, 92, 93, 30, 31, 94, 95});

        packed1 = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), rows02Lo, rows13Lo,
            ArrayRef<int64_t>{
                32,  33,  96,  97,  34,  35,  98,  99,  36,  37,  100, 101, 38,
                39,  102, 103, 40,  41,  104, 105, 42,  43,  106, 107, 44,  45,
                108, 109, 46,  47,  110, 111, 48,  49,  112, 113, 50,  51,  114,
                115, 52,  53,  116, 117, 54,  55,  118, 119, 56,  57,  120, 121,
                58,  59,  122, 123, 60,  61,  124, 125, 62,  63,  126, 127});

        packed2 = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), rows02Hi, rows13Hi,
            ArrayRef<int64_t>{0,  1,  64, 65, 2,  3,  66, 67, 4,  5,  68,
                              69, 6,  7,  70, 71, 8,  9,  72, 73, 10, 11,
                              74, 75, 12, 13, 76, 77, 14, 15, 78, 79, 16,
                              17, 80, 81, 18, 19, 82, 83, 20, 21, 84, 85,
                              22, 23, 86, 87, 24, 25, 88, 89, 26, 27, 90,
                              91, 28, 29, 92, 93, 30, 31, 94, 95});

        packed3 = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), rows02Hi, rows13Hi,
            ArrayRef<int64_t>{
                32,  33,  96,  97,  34,  35,  98,  99,  36,  37,  100, 101, 38,
                39,  102, 103, 40,  41,  104, 105, 42,  43,  106, 107, 44,  45,
                108, 109, 46,  47,  110, 111, 48,  49,  112, 113, 50,  51,  114,
                115, 52,  53,  116, 117, 54,  55,  118, 119, 56,  57,  120, 121,
                58,  59,  122, 123, 60,  61,  124, 125, 62,  63,  126, 127});
      } else {
        auto rows01Lo = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), kRow0, kRow1,
            ArrayRef<int64_t>{
                0,  64,  1,   65,  2,   66,  3,   67,  4,   68,  5,   69, 6,
                70, 7,   71,  16,  80,  17,  81,  18,  82,  19,  83,  20, 84,
                21, 85,  22,  86,  23,  87,  32,  96,  33,  97,  34,  98, 35,
                99, 36,  100, 37,  101, 38,  102, 39,  103, 48,  112, 49, 113,
                50, 114, 51,  115, 52,  116, 53,  117, 54,  118, 55,  119});

        auto rows01Hi = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), kRow0, kRow1,
            ArrayRef<int64_t>{
                8,   72,  9,   73,  10,  74,  11,  75,  12,  76,  13,  77,  14,
                78,  15,  79,  24,  88,  25,  89,  26,  90,  27,  91,  28,  92,
                29,  93,  30,  94,  31,  95,  40,  104, 41,  105, 42,  106, 43,
                107, 44,  108, 45,  109, 46,  110, 47,  111, 56,  120, 57,  121,
                58,  122, 59,  123, 60,  124, 61,  125, 62,  126, 63,  127});

        auto rows23Lo = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), kRow2, kRow3,
            ArrayRef<int64_t>{
                0,  64,  1,   65,  2,   66,  3,   67,  4,   68,  5,   69, 6,
                70, 7,   71,  16,  80,  17,  81,  18,  82,  19,  83,  20, 84,
                21, 85,  22,  86,  23,  87,  32,  96,  33,  97,  34,  98, 35,
                99, 36,  100, 37,  101, 38,  102, 39,  103, 48,  112, 49, 113,
                50, 114, 51,  115, 52,  116, 53,  117, 54,  118, 55,  119});

        auto rows23Hi = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), kRow2, kRow3,
            ArrayRef<int64_t>{
                8,   72,  9,   73,  10,  74,  11,  75,  12,  76,  13,  77,  14,
                78,  15,  79,  24,  88,  25,  89,  26,  90,  27,  91,  28,  92,
                29,  93,  30,  94,  31,  95,  40,  104, 41,  105, 42,  106, 43,
                107, 44,  108, 45,  109, 46,  110, 47,  111, 56,  120, 57,  121,
                58,  122, 59,  123, 60,  124, 61,  125, 62,  126, 63,  127});

        packed0 = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), rows01Lo, rows23Lo,
            ArrayRef<int64_t>{
                0,  1,  64,  65,  2,   3,  66,  67,  4,   5,  68,  69,  6,
                7,  70, 71,  16,  17,  80, 81,  18,  19,  82, 83,  20,  21,
                84, 85, 22,  23,  86,  87, 32,  33,  96,  97, 34,  35,  98,
                99, 36, 37,  100, 101, 38, 39,  102, 103, 48, 49,  112, 113,
                50, 51, 114, 115, 52,  53, 116, 117, 54,  55, 118, 119});
        packed1 = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), rows01Lo, rows23Lo,
            ArrayRef<int64_t>{
                8,   9,  72,  73,  10,  11, 74,  75,  12,  13,  76,  77,  14,
                15,  78, 79,  24,  25,  88, 89,  26,  27,  90,  91,  28,  29,
                92,  93, 30,  31,  94,  95, 40,  41,  104, 105, 42,  43,  106,
                107, 44, 45,  108, 109, 46, 47,  110, 111, 56,  57,  120, 121,
                58,  59, 122, 123, 60,  61, 124, 125, 62,  63,  126, 127});

        packed2 = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), rows01Hi, rows23Hi,
            ArrayRef<int64_t>{
                0,  1,  64,  65,  2,   3,  66,  67,  4,   5,  68,  69,  6,
                7,  70, 71,  16,  17,  80, 81,  18,  19,  82, 83,  20,  21,
                84, 85, 22,  23,  86,  87, 32,  33,  96,  97, 34,  35,  98,
                99, 36, 37,  100, 101, 38, 39,  102, 103, 48, 49,  112, 113,
                50, 51, 114, 115, 52,  53, 116, 117, 54,  55, 118, 119});
        packed3 = vector::ShuffleOp::create(
            rewriter, loc, VectorType::get({64}, ipType), rows01Hi, rows23Hi,
            ArrayRef<int64_t>{
                8,   9,  72,  73,  10,  11, 74,  75,  12,  13,  76,  77,  14,
                15,  78, 79,  24,  25,  88, 89,  26,  27,  90,  91,  28,  29,
                92,  93, 30,  31,  94,  95, 40,  41,  104, 105, 42,  43,  106,
                107, 44, 45,  108, 109, 46, 47,  110, 111, 56,  57,  120, 121,
                58,  59, 122, 123, 60,  61, 124, 125, 62,  63,  126, 127});
      }
    }

    shuffledValue.append({packed0, packed1});
    if (!ipType.isBF16())
      shuffledValue.append({packed2, packed3});
  }

  // Remaining columns (< 64, i8/f8 only) are packed in natural column order.
  auto vecTy16 = VectorType::get({16}, ipType);
  auto vecTy32 = VectorType::get({32}, ipType);
  auto vecTy64 = VectorType::get({64}, ipType);
  SmallVector<int64_t> interleave16, interleave32;
  for (int64_t t = 0; t < 16; ++t) {
    interleave16.append({t, t + 16});
    interleave32.append({2 * t, 2 * t + 1, 32 + 2 * t, 32 + 2 * t + 1});
  }

  for (int64_t i = upperBound - upperBound % loopStep; i < upperBound;
       i += 16) {
    loadOffsets[loadOffsets.size() - 1] =
        arith::ConstantIndexOp::create(rewriter, loc, i);

    SmallVector<Value> kRows;
    for (Value off : {kRowIdx0, kRowIdx1, kRowIdx2, kRowIdx3}) {
      loadOffsets[loadOffsets.size() - 2] = off;
      kRows.push_back(
          vector::LoadOp::create(rewriter, loc, vecTy16, matrix, loadOffsets));
    }

    // Group 4 packs the K rows as (0, 2, 1, 3); keep the same order here.
    if (group == 4)
      std::swap(kRows[1], kRows[2]);

    Value p01 = vector::ShuffleOp::create(rewriter, loc, vecTy32, kRows[0],
                                          kRows[1], interleave16);
    Value p23 = vector::ShuffleOp::create(rewriter, loc, vecTy32, kRows[2],
                                          kRows[3], interleave16);
    shuffledValue.push_back(vector::ShuffleOp::create(rewriter, loc, vecTy64,
                                                      p01, p23, interleave32));
  }

  return shuffledValue;
}

// Loads one VNNI vector per 16 rows of an already VNNI-packed operand.
static SmallVector<Value> loadData(OpBuilder &rewriter, Location loc,
                                   Value matrix, Type ipType,
                                   int64_t upperBound) {
  SmallVector<Value> matrixValue;
  auto memrefType = cast<MemRefType>(matrix.getType());
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  SmallVector<Value> loadOffsets(memrefType.getRank(), c0);
  auto vecTy = VectorType::get({ipType.isBF16() ? 32 : 64}, ipType);

  for (int i = 0; i < upperBound; i = i + 16) {
    loadOffsets[loadOffsets.size() - 2] =
        arith::ConstantIndexOp::create(rewriter, loc, i);
    matrixValue.push_back(
        vector::LoadOp::create(rewriter, loc, vecTy, matrix, loadOffsets));
  }

  return matrixValue;
}

// Creates the ACE outer product for one tile and K step.
static Value createTileMulOutProdOp(OpBuilder &rewriter, Location loc,
                                    Type ipType, Value lhs, Value rhs,
                                    Value acc, unsigned tileRow,
                                    unsigned tileCol) {
  if (ipType.isBF16())
    return ace::TileMulFOutProdOp::create(rewriter, loc, lhs, rhs, acc,
                                          /*lhsScaleGroup=*/IntegerAttr(),
                                          /*rhsScaleGroup=*/IntegerAttr());

  if (ipType.isSignlessInteger(8))
    return ace::TileMulIOutProdOp::create(rewriter, loc, lhs, rhs, acc,
                                          /*isZextLhs=*/false,
                                          /*isZextRhs=*/false,
                                          /*lhsScaleGroup=*/IntegerAttr(),
                                          /*rhsScaleGroup=*/IntegerAttr());

  // Matched-type f8E5M2 (bf8) and f8E4M3FN (hf8) outer products; the mixed
  // bf8/hf8 forms are left for future work. The destination tile's row picks
  // the lhs (A) BSR scale group and its column the rhs (B) group.
  if (ipType.isF8E5M2() || ipType.isF8E4M3FN())
    return ace::TileMulFOutProdOp::create(rewriter, loc, lhs, rhs, acc,
                                          rewriter.getI8IntegerAttr(tileRow),
                                          rewriter.getI8IntegerAttr(tileCol));

  llvm_unreachable("Unsupported input type");
}

// Builds the reduction loop that replaces `innerLoop`, re-creating the A/B
// subviews for the new induction variables and emitting the ACE outer
// products for every 16x16 accumulator tile.
static scf::ForOp createLoops(OpBuilder &rewriter, Location loc,
                              Value lowerBound, Value upperBound, Value step,
                              ValueRange loopItrArgs, Type ipType,
                              Operation *vectorOpLhs, Operation *vectorOpRhs,
                              vector::ContractionOp contractOp,
                              scf::ForOp outerLoop, scf::ForOp innerLoop,
                              Value ivOuterLoop, Value mask1, Value mask2,
                              Value mask3, int group, unsigned blockingFactor,
                              unsigned M, unsigned N) {

  auto newLoop = scf::ForOp::create(
      rewriter, loc, lowerBound, upperBound, step, loopItrArgs,
      [&](OpBuilder &rewriterNewInnerLoop, Location locNewInnerLoop,
          Value ivNewInnerLoop, ValueRange iterArgsNewInnerLoop) {
        // Clones the operand's source subview with the new loop IVs.
        auto cloneSource = [&](Operation *srcOp, Value operand) -> Value {
          if (srcOp->getNumOperands() == 0)
            return srcOp->getResult(0);

          IRMapping mapping;
          auto mapIv = [&](scf::ForOp loop, Value iv) {
            unsigned operandIdx = getIndexPosition(operand, loop) + 1;
            if (operandIdx < srcOp->getNumOperands())
              mapping.map(srcOp->getOperand(operandIdx), iv);
          };
          if (outerLoop)
            mapIv(outerLoop, ivOuterLoop);
          mapIv(innerLoop, ivNewInnerLoop);
          return rewriterNewInnerLoop.clone(*srcOp, mapping)->getResult(0);
        };

        Value matA = cloneSource(vectorOpLhs, contractOp.getLhs());
        Value matB = cloneSource(vectorOpRhs, contractOp.getRhs());
        unsigned numRows = M / 16;
        unsigned numCols = N / 16;

        // Operand vectors are indexed per 16-row/col tile; transposeShuffle
        // returns 4 K-steps per tile (tile * 4 + kStep).
        SmallVector<Value> matAValue, matBValue;
        if (group == 1) {
          matAValue = loadData(rewriter, loc, matA, ipType, M);
          matBValue = loadData(rewriter, loc, matB, ipType, N);
        }
        if (group == 4) {
          matAValue = vnniShuffle(rewriter, loc, matA, ipType, M, 0, group);
          matBValue = vnniShuffle(rewriter, loc, matB, ipType, N, 0, group);
        }
        if (group == 3 || group == 5)
          matAValue = transposeShuffle(rewriter, loc, matA, ipType, mask1,
                                       mask2, mask3, M, blockingFactor);
        if (group == 5 || group == 6)
          matBValue = transposeShuffle(rewriter, loc, matB, ipType, mask1,
                                       mask2, mask3, N, blockingFactor);

        int numKSteps = (group == 1 || group == 4) ? 1 : 4;
        SmallVector<Value> ops(iterArgsNewInnerLoop.begin(),
                               iterArgsNewInnerLoop.end());

        for (int kStep = 0; kStep < numKSteps; kStep++) {
          SmallVector<Value> aStep, bStep;
          if (group == 3)
            bStep =
                vnniShuffle(rewriter, loc, matB, ipType, N, 2 * kStep, group);
          if (group == 6)
            aStep =
                vnniShuffle(rewriter, loc, matA, ipType, M, 2 * kStep, group);

          for (unsigned i = 0; i < numRows; i++) {
            for (unsigned j = 0; j < numCols; j++) {
              Value lhs = !aStep.empty()   ? aStep[i]
                          : numKSteps == 1 ? matAValue[i]
                                           : matAValue[i * 4 + kStep];
              Value rhs = !bStep.empty()   ? bStep[j]
                          : numKSteps == 1 ? matBValue[j]
                                           : matBValue[j * 4 + kStep];
              unsigned k = i * numCols + j;
              ops[k] = createTileMulOutProdOp(rewriter, loc, ipType, lhs, rhs,
                                              ops[k], i, j);
            }
          }
        }

        scf::YieldOp::create(rewriterNewInnerLoop, locNewInnerLoop, ops);
      });

  return newLoop;
}

// Classifies the operand layouts of the contraction into the cases listed in
// the table above VectorContractToACEOuterProduct. Returns 0 if unsupported.
static int caseValue(vector::ContractionOp contractOp) {
  auto isVnniDim = [](int64_t dim) { return dim == 2 || dim == 4; };
  bool isLhsVnni = isVnniDim(contractOp.getLhsType().getShape().back());
  bool isRhsVnni = isVnniDim(contractOp.getRhsType().getShape().back());

  SmallVector<AffineMap> maps = contractOp.getIndexingMapsArray();
  ArrayRef<AffineExpr> resA = maps[0].getResults();
  ArrayRef<AffineExpr> resB = maps[1].getResults();
  ArrayRef<AffineExpr> resAcc = maps[2].getResults();

  // A is non-transposed when M is its second-innermost non-VNNI dim, B when N
  // is its innermost non-VNNI dim.
  bool isLhsTransposed =
      resAcc[resAcc.size() - 2] != resA[resA.size() - (isLhsVnni ? 3 : 2)];
  bool isRhsTransposed =
      resAcc[resAcc.size() - 1] != resB[resB.size() - (isRhsVnni ? 2 : 1)];

  // Case 1:
  if (isLhsVnni && isRhsVnni)
    return (isLhsTransposed && !isRhsTransposed) ? 1 : 0;

  if (isLhsVnni || isRhsVnni)
    return 0;

  // Cases 3-6: flat A and B.
  if (!isLhsTransposed)
    return isRhsTransposed ? 5 : 3;
  return isRhsTransposed ? 6 : 4;
}

// Implements the ACE tiled outer-product for a sequence of register-blocked
// vector.contracts (one per 16x16 accumulator tile) inside at most two
// reduction loops. The M x N accumulator block must be a multiple of 32 in
// both dims and K per contraction must be one VNNI group (cases 1/4) or four
// VNNI groups (cases 3/5/6); VNNI is 2 for bf16 and 4 for i8/f8.
//
// Supported operand layouts:
// ------------------------------------------------
// Case |  A                    |  B
// -----|-----------------------|------------------
// 1    |  VNNI, transposed     |  VNNI
// 2    |  flat                 |  VNNI (TODO)
// 3    |  flat                 |  flat
// 4    |  flat, transposed     |  flat
// 5    |  flat                 |  flat, transposed
// 6    |  flat, transposed     |  flat, transposed
// ------------------------------------------------
//
// For example, case 3 (bf16, M = N = 32, K = 8):
// ```
//   scf.for %k = ... iter_args(%c0..%c3) {
//     %a0, %a1 = vector.transfer_read %A : vector<1x16x8xbf16>
//     %b0, %b1 = vector.transfer_read %B : vector<1x8x16xbf16>
//     %c0' = vector.contract %a0, %b0, %c0 : ... into vector<16x16xf32>
//     ... (one contraction per tile)
//   }
//   vector.transfer_write %c0..%c3, %C
// ```
// to
// ```
//   %t0..%t3 = x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
//   scf.for %k = ... iter_args(%t0..%t3) {
//     - pack A/B into per-tile VNNI vector<32xbf16> (transposeShuffle for
//       flat A, vnniShuffle for flat B), one vector per K step
//     - %t0' = x86.ace.tile_mulf %a, %b, %t0 for every tile and K step
//   }
//   scf.for %row = 0 to 16 {
//     - x86.amx.tile_mov_row each tile row, undo the B column permutation
//       (case 3 and bf16 case 4), add the initial C row unless it is zero and
//       store into a 16x16 buffer
//   }
//   - forward the buffers to the users of the original results
// ```
// Zero-initialized tiles without a cross-tile fix-up are instead stored row by
// row in place of their result writes.
//
// The below table outlines the shuffle methods which are invoked for different
// cases (1, 3-6) on A and B matrices:
// --------------------------------------------
// Case |  A                |  B
// -----|-------------------|------------------
// 1    |  -                | -
// 3    |  transposeShuffle |  vnniShuffle
// 4    |  vnniShuffle      |  vnniShuffle
// 5    |  transposeShuffle |  transposeShuffle
// 6    |  vnniShuffle      |  transposeShuffle
// --------------------------------------------
struct VectorContractToACEOuterProduct
    : public OpRewritePattern<vector::ContractionOp> {
  using OpRewritePattern<vector::ContractionOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ContractionOp contractOp,
                                PatternRewriter &rewriter) const override {

    if (contractOp.getKind() != vector::CombiningKind::ADD)
      return rewriter.notifyMatchFailure(contractOp,
                                         "Expects add combining kind.");

    Type ipType = contractOp.getLhsType().getElementType();
    bool isF8 = ipType.isF8E5M2() || ipType.isF8E4M3FN();
    if (!ipType.isBF16() && !ipType.isSignlessInteger(8) && !isF8)
      return rewriter.notifyMatchFailure(
          contractOp, "Only BF16/Int8/F8 lowering is supported.");

    if (ipType != contractOp.getRhsType().getElementType())
      return rewriter.notifyMatchFailure(
          contractOp, "Contraction should have same lhs and rhs type.");

    unsigned blockingFactor = ipType.isBF16() ? 2 : 4;
    bool isVnni =
        isInVnniLayout(contractOp.getOperation(),
                       contractOp.getIndexingMapsArray(), blockingFactor);

    int group = caseValue(contractOp);
    if (group == 0)
      return rewriter.notifyMatchFailure(contractOp,
                                         "Unsupported operand layout.");

    auto accTy = dyn_cast<VectorType>(contractOp.getAccType());
    if (!accTy)
      return rewriter.notifyMatchFailure(contractOp, "Wrong accumulator type.");

    Type opType = accTy.getElementType();
    if ((ipType.isSignlessInteger(8) && !opType.isSignlessInteger(32)) ||
        (!ipType.isSignlessInteger(8) && !opType.isF32()))
      return rewriter.notifyMatchFailure(
          contractOp, "Only F32 for BF16/F8 or Int32 for "
                      "Int8 accumulation type is supported.");

    Operation *accReadOp =
        traceToVectorReadLikeParentOperation(contractOp.getAcc());

    // Only the contract result's first consumer is needed, not the final
    // store, so epilogue ops may sit between the contraction and the write.
    Value resultChainEnd = contractionUsersAfterYield(contractOp.getResult());

    if (!accReadOp || !resultChainEnd)
      return rewriter.notifyMatchFailure(
          contractOp, "The ACC operand of the vector.contract should be a "
                      "transfer_read, a load or a zero constant. And, the "
                      "result should have a single-use chain to its consumer.");

    bool isAccZeroVectorConstant = isZeroVectorConstant(accReadOp);
    Block *resultBlock = resultChainEnd.user_begin()->getBlock();

    if (accReadOp->getBlock() == contractOp->getBlock() &&
        resultBlock != contractOp->getBlock())
      return rewriter.notifyMatchFailure(
          contractOp, "The accumulator store is in different block.");

    if (accReadOp->getBlock() != contractOp->getBlock() &&
        resultBlock == contractOp->getBlock())
      return rewriter.notifyMatchFailure(
          contractOp, "The accumulator read is in different block.");

    // K extent of each contraction: one VNNI group for cases 1/4, four for
    // the flat-K cases.
    unsigned kDim =
        (group == 1 || group == 4) ? blockingFactor : 4 * blockingFactor;

    SmallVector<int64_t> iterationBounds;
    contractOp.getIterationBounds(iterationBounds);
    int64_t contractK = 1;
    for (auto [bound, iterType] :
         llvm::zip(iterationBounds, contractOp.getIteratorTypesArray()))
      if (iterType == vector::IteratorType::reduction)
        contractK *= bound;

    if (contractK != kDim)
      return rewriter.notifyMatchFailure(
          contractOp, "Expected K=" + Twine(kDim) +
                          " per contraction for this layout and type, got K=" +
                          Twine(contractK) + ".");

    // The accumulators are carried as iter_args through at most two
    // reduction loops between the result consumer and the contraction.
    // TODO: Support a single contraction with the accumulator read/write in
    // the same block.
    SmallVector<scf::ForOp> loopLists;
    Operation *current = contractOp;
    while (true) {
      auto parent = current->getParentOfType<scf::ForOp>();
      if (!parent) {
        // The accumulator init may be hoisted above an enclosing parallel
        // region; the reduction loops collected so far are still valid.
        if (!loopLists.empty())
          break;
        return rewriter.notifyMatchFailure(
            contractOp,
            "Accumulator read and contract op not within scf.for op");
      }

      loopLists.push_back(parent);
      if (resultBlock == parent->getBlock())
        break;

      current = parent;
    }

    if (loopLists.size() > 2)
      return rewriter.notifyMatchFailure(
          contractOp, "Rewrite is supported until reduction loop depth of 2.");

    Value srcBuffLhs = getSourceBuffer(contractOp.getLhs());
    if (!srcBuffLhs)
      return rewriter.notifyMatchFailure(contractOp,
                                         "The LHS src is not a MemRef type.");

    Value srcBuffRhs = getSourceBuffer(contractOp.getRhs());
    if (!srcBuffRhs)
      return rewriter.notifyMatchFailure(contractOp,
                                         "The RHS src is not a MemRef type.");

    Operation *vectorOpLhs = srcBuffLhs.getDefiningOp();
    Operation *vectorOpRhs = srcBuffRhs.getDefiningOp();
    if (!vectorOpLhs || !vectorOpRhs)
      return rewriter.notifyMatchFailure(
          contractOp, "The LHS/RHS src should be defined inside the loop.");

    // Collect all the contractions of the reduction loop body.
    SmallVector<vector::ContractionOp> ops;
    for (Operation &op : loopLists[0].getBody()->getOperations()) {
      auto contract = dyn_cast<vector::ContractionOp>(op);
      if (!contract)
        continue;

      if (failed(validateContractOp(contract, kDim, srcBuffLhs, srcBuffRhs)))
        return rewriter.notifyMatchFailure(
            contractOp, "The associated contract operations doesn't satisfy "
                        "the re-write conditions either the dimensions are "
                        "wrong or MemRef source are different or many users.");

      Operation *contractReadOp =
          traceToVectorReadLikeParentOperation(contract.getAcc());
      if (!contractReadOp ||
          isAccZeroVectorConstant != isZeroVectorConstant(contractReadOp))
        return rewriter.notifyMatchFailure(
            contractOp, "The input acc should be a zero constant or "
                        "transfer_read for all contracts");

      ops.push_back(contract);
    }

    if (ops.size() <= 1)
      return rewriter.notifyMatchFailure(
          contractOp, "Expected two or more valid contract operation.");

    // The contractions form a row-major grid of 16x16 tiles: one LHS per tile
    // row and one RHS per tile column.
    SmallVector<Value> lhsTiles, rhsTiles;
    for (vector::ContractionOp op : ops) {
      if (!llvm::is_contained(lhsTiles, op.getLhs()))
        lhsTiles.push_back(op.getLhs());
      if (!llvm::is_contained(rhsTiles, op.getRhs()))
        rhsTiles.push_back(op.getRhs());
    }
    unsigned M = lhsTiles.size() * 16;
    unsigned N = rhsTiles.size() * 16;
    if (ops.size() != lhsTiles.size() * rhsTiles.size())
      return rewriter.notifyMatchFailure(
          contractOp, "Expected one 16x16 contract per accumulator tile.");

    for (auto [k, op] : llvm::enumerate(ops))
      if (op.getLhs() != lhsTiles[k / rhsTiles.size()] ||
          op.getRhs() != rhsTiles[k % rhsTiles.size()])
        return rewriter.notifyMatchFailure(
            contractOp, "Expected the contractions in row-major tile order.");

    if (M % 32 != 0 || N % 32 != 0)
      return rewriter.notifyMatchFailure(
          contractOp, "The M and N tile sizes should be multiples of 32.");

    // FP8 tiles select their BSR scale groups by tile row and column, and
    // there are four groups per operand.
    if (isF8 && (M / 16 > 4 || N / 16 > 4))
      return rewriter.notifyMatchFailure(
          contractOp, "The f8 scale groups support up to M=64 and N=64.");

    // Accumulators read from memory are added back from the MxN buffer.
    Value srcBuffAcc;
    SmallVector<Value> indicesAcc;
    if (!isAccZeroVectorConstant) {
      llvm::TypeSwitch<Operation *>(accReadOp).Case<TransferReadOp, LoadOp>(
          [&](auto readOp) {
            srcBuffAcc = readOp.getBase();
            for (Value index : readOp.getIndices())
              indicesAcc.push_back(index);
          });
      auto accTy = dyn_cast_if_present<MemRefType>(
          srcBuffAcc ? srcBuffAcc.getType() : Type());
      if (!accTy || accTy.getRank() < 2 || accTy.getShape().end()[-2] != M ||
          accTy.getShape().end()[-1] != N)
        return rewriter.notifyMatchFailure(
            contractOp, "The accumulator buffer should be an MxN memref.");
    }

    if (!isVnni) {
      SmallVector<vector::ContractionOp> checkOps(ops.begin(), ops.end());
      unsigned pairCount = 0;
      for (size_t j = 0; j < checkOps.size(); j++) {
        if (!checkOps[j])
          continue;
        for (size_t i = j + 1; i < checkOps.size(); i++) {
          if (checkOps[i] &&
              validatePairVectorContract(checkOps[j], checkOps[i], true, 16)) {
            checkOps[i] = nullptr;
            pairCount += 2;
          }
        }
      }

      if (pairCount != ops.size())
        return rewriter.notifyMatchFailure(
            contractOp, "Couldn't find the pair vector contract.");
    }

    scf::ForOp innerLoop = loopLists[0];
    // With a single reduction loop the write back is placed after it.
    scf::ForOp outerLoop = loopLists.back();
    scf::ForOp newLoop;

    SmallVector<Value> loopItrArgs = createTileZeros(
        rewriter, outerLoop.getLoc(), ipType, opType, outerLoop, ops.size());

    // Lane-group masks used by transposeShuffle to gather 4 rows per vector.
    SmallVector<Value> mask(3);
    if (group == 3 || group == 5 || group == 6) {
      auto module = contractOp->getParentOfType<ModuleOp>();
      OpBuilder builder(module.getBodyRegion());
      auto memrefTy = MemRefType::get({16}, builder.getI32Type());
      auto tensorTy = RankedTensorType::get({16}, builder.getI32Type());
      for (int m = 1; m <= 3; m++) {
        std::string name = "mask_" + std::to_string(m);
        if (module.lookupSymbol(name))
          continue;
        SmallVector<int32_t> values(16, 0);
        std::fill_n(values.begin() + 4 * m, 4, 1);
        memref::GlobalOp::create(
            builder, contractOp.getLoc(), name,
            builder.getStringAttr("private"), memrefTy,
            DenseIntElementsAttr::get(tensorTy, ArrayRef<int32_t>(values)),
            /*constant=*/true, IntegerAttr());
      }
      mask = loadMasks(rewriter, innerLoop.getLoc(), memrefTy);
    }

    if (loopLists.size() == 2) {
      // Batch-reduce matmul: rebuild both reduction loops.
      newLoop = scf::ForOp::create(
          rewriter, outerLoop.getLoc(), outerLoop.getLowerBound(),
          outerLoop.getUpperBound(), outerLoop.getStep(), loopItrArgs,
          [&](OpBuilder &rewriterOuterLoop, Location locOuterLoop,
              Value ivOuterLoop, ValueRange iterArgsOuterLoop) {
            auto newInnerLoop = createLoops(
                rewriter, innerLoop.getLoc(), innerLoop.getLowerBound(),
                innerLoop.getUpperBound(), innerLoop.getStep(),
                iterArgsOuterLoop, ipType, vectorOpLhs, vectorOpRhs, contractOp,
                outerLoop, innerLoop, ivOuterLoop, mask[0], mask[1], mask[2],
                group, blockingFactor, M, N);

            scf::YieldOp::create(rewriterOuterLoop, locOuterLoop,
                                 newInnerLoop.getResults());
          });
    } else {
      // Matmul and batch matmul: a single reduction loop.
      newLoop = createLoops(
          rewriter, innerLoop.getLoc(), innerLoop.getLowerBound(),
          innerLoop.getUpperBound(), innerLoop.getStep(), loopItrArgs, ipType,
          vectorOpLhs, vectorOpRhs, contractOp, nullptr, innerLoop, nullptr,
          mask[0], mask[1], mask[2], group, blockingFactor, M, N);
    }

    // Write back: move each tile row out, add the initial C value (unless it
    // is zero), and either store it directly to the result write or stage it
    // in a 16x16 buffer and forward it to the original result users.
    Location loc = outerLoop.getLoc();

    SmallVector<Value> dps = newLoop.getResults();
    auto bufferType = MemRefType::get({16, 16}, opType);

    auto c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    auto c16 = arith::ConstantIndexOp::create(rewriter, loc, 16);
    auto one = arith::ConstantIndexOp::create(rewriter, loc, 1);

    // Groups 3 and 4 (bf16) produce B columns permuted within each 32 (bf16,
    // tile pairs) or 64 (i8/f8, tile quads) column chunk; undo it per row.
    bool permutedB = group == 3 || (group == 4 && ipType.isBF16());
    unsigned numCols = N / 16;
    unsigned fullQuadCols = (numCols / 4) * 4;
    auto rowTy = VectorType::get(16, opType);

    // Undoes the bf16 B column permutation across a pair of tiles.
    auto fixPair = [&](Value &r0, Value &r1) {
      const int64_t lo[] = {0,  1,  2,  3,  4,  5,  6,  7,
                            16, 17, 18, 19, 20, 21, 22, 23};
      const int64_t hi[] = {8,  9,  10, 11, 12, 13, 14, 15,
                            24, 25, 26, 27, 28, 29, 30, 31};
      auto a0 = vector::ShuffleOp::create(rewriter, loc, rowTy, r0, r1, lo);
      auto a1 = vector::ShuffleOp::create(rewriter, loc, rowTy, r0, r1, hi);
      const int64_t mask[] = {0, 1, 2, 3, 8,  9,  10, 11,
                              4, 5, 6, 7, 12, 13, 14, 15};
      r0 = vector::ShuffleOp::create(rewriter, loc, rowTy, a0, a0, mask);
      r1 = vector::ShuffleOp::create(rewriter, loc, rowTy, a1, a1, mask);
    };

    // Undoes the i8/f8 B column permutation across a quad of tiles.
    auto fixQuad = [&](MutableArrayRef<Value> r) {
      const int64_t lo[] = {0,  1,  2,  3,  4,  5,  6,  7,
                            16, 17, 18, 19, 20, 21, 22, 23};
      const int64_t hi[] = {8,  9,  10, 11, 12, 13, 14, 15,
                            24, 25, 26, 27, 28, 29, 30, 31};
      auto a0 = vector::ShuffleOp::create(rewriter, loc, rowTy, r[0], r[1], lo);
      auto a1 = vector::ShuffleOp::create(rewriter, loc, rowTy, r[0], r[1], hi);
      auto a2 = vector::ShuffleOp::create(rewriter, loc, rowTy, r[2], r[3], lo);
      auto a3 = vector::ShuffleOp::create(rewriter, loc, rowTy, r[2], r[3], hi);
      const int64_t even[] = {0,  1,  2,  3,  8,  9,  10, 11,
                              16, 17, 18, 19, 24, 25, 26, 27};
      const int64_t odd[] = {4,  5,  6,  7,  12, 13, 14, 15,
                             20, 21, 22, 23, 28, 29, 30, 31};
      r[0] = vector::ShuffleOp::create(rewriter, loc, rowTy, a0, a2, even);
      r[1] = vector::ShuffleOp::create(rewriter, loc, rowTy, a0, a2, odd);
      r[2] = vector::ShuffleOp::create(rewriter, loc, rowTy, a1, a3, even);
      r[3] = vector::ShuffleOp::create(rewriter, loc, rowTy, a1, a3, odd);
    };

    // Groups 4 (bf16) and 6 pack A with vnniShuffle, whose lane-local
    // interleave spreads the M rows of a block of `aGroup` tiles: tile k, row
    // 4h + q holds block row 4 * aGroup * h + 4k + q. i8/f8 rows past the last
    // full 64-row block are packed in natural order.
    bool permutedA = group == 6 || (group == 4 && ipType.isBF16());
    unsigned aGroup = ipType.isBF16() ? 2 : 4;
    unsigned permutedTileRows = permutedA ? (M / (16 * aGroup)) * aGroup : 0;
    Value c4 =
        permutedA ? arith::ConstantIndexOp::create(rewriter, loc, 4) : Value();

    // Zero-initialized tiles whose rows need no cross-tile fix-up are stored
    // row by row in place of each result write.
    SmallVector<Operation *> directWrites;
    if (isAccZeroVectorConstant && !permutedB && permutedTileRows == 0) {
      for (vector::ContractionOp op : ops) {
        Operation *write = getDirectResultWrite(op);
        if (!write) {
          directWrites.clear();
          break;
        }
        directWrites.push_back(write);
      }
    }

    if (!directWrites.empty()) {
      for (auto [k, write] : llvm::enumerate(directWrites)) {
        Value base;
        SmallVector<Value> indices;
        if (auto transfer = dyn_cast<vector::TransferWriteOp>(write)) {
          base = transfer.getBase();
          indices = llvm::to_vector(transfer.getIndices());
        } else {
          auto store = cast<vector::StoreOp>(write);
          base = store.getBase();
          indices = llvm::to_vector(store.getIndices());
        }

        rewriter.setInsertionPoint(write);
        Location writeLoc = write->getLoc();
        Value rowOffset = indices[indices.size() - 2];
        Value tile = dps[k];
        scf::ForOp::create(
            rewriter, writeLoc, c0, c16, one, ValueRange{},
            [&](OpBuilder &nestedBuilder, Location loc, Value iv,
                ValueRange iterArgs) {
              Value row =
                  amx::TileMovRowOp::create(rewriter, loc, rowTy, tile, iv);
              SmallVector<Value> rowIndices(indices);
              rowIndices[rowIndices.size() - 2] =
                  arith::AddIOp::create(rewriter, loc, rowOffset, iv);
              vector::StoreOp::create(rewriter, loc, row, base, rowIndices);
              scf::YieldOp::create(nestedBuilder, loc);
            });
        rewriter.eraseOp(write);
      }
      return success();
    }

    SmallVector<OpFoldResult> strides(indicesAcc.size(),
                                      rewriter.getIndexAttr(1));
    SmallVector<OpFoldResult> sizes(indicesAcc.size(),
                                    rewriter.getIndexAttr(1));
    if (!isAccZeroVectorConstant) {
      sizes[sizes.size() - 1] = rewriter.getIndexAttr(16);
      sizes[sizes.size() - 2] = rewriter.getIndexAttr(16);
    }

    SmallVector<memref::SubViewOp> subviews;
    SmallVector<memref::AllocaOp> allocas;

    for (unsigned i = 0; i < M; i += 16) {
      for (unsigned j = 0; j < N; j += 32) {
        if (!isAccZeroVectorConstant) {
          auto offsetI = arith::ConstantIndexOp::create(rewriter, loc, i);
          auto offsetJ = arith::ConstantIndexOp::create(rewriter, loc, j);
          auto offsetJ16 =
              arith::ConstantIndexOp::create(rewriter, loc, j + 16);

          indicesAcc[indicesAcc.size() - 2] = offsetI;
          for (Value offsetCol : {Value(offsetJ), Value(offsetJ16)}) {
            indicesAcc[indicesAcc.size() - 1] = offsetCol;
            subviews.push_back(memref::SubViewOp::create(
                rewriter, loc, srcBuffAcc, getAsOpFoldResult(indicesAcc), sizes,
                strides));
          }
        }

        allocas.push_back(memref::AllocaOp::create(rewriter, loc, bufferType));
        allocas.push_back(memref::AllocaOp::create(rewriter, loc, bufferType));
      }
    }

    auto vectorType = mlir::VectorType::get({16, 16}, opType);
    auto map = AffineMap::getMinorIdentityMap(
        bufferType.getRank(), vectorType.getRank(), rewriter.getContext());
    SmallVector<bool> inBounds(vectorType.getRank(), true);

    // Forwards the staged buffers of tiles [first, last) to the result users.
    auto forwardResults = [&](unsigned first, unsigned last) {
      Value padding = ub::PoisonOp::create(rewriter, loc, opType);
      for (unsigned t = first; t < last; t++) {
        auto vec = vector::TransferReadOp::create(
            rewriter, loc, vectorType, allocas[t], ValueRange{c0, c0}, padding,
            map, inBounds);

        Value resultWrite = contractionUsersAfterYield(ops[t].getResult());
        if (auto vecType = llvm::dyn_cast<VectorType>(resultWrite.getType())) {
          auto vecRow =
              mlir::vector::ShapeCastOp::create(rewriter, loc, vecType, vec);
          rewriter.replaceAllUsesWith(resultWrite, vecRow);
        }
      }
    };

    // Process up to 4 tiles of the same tile-row per loop over the 16 rows.
    for (unsigned tileRow = 0; tileRow < M / 16; tileRow++) {
      bool rowPermuted = tileRow < permutedTileRows;
      for (unsigned col = 0; col < numCols; col += 4) {
        unsigned start = tileRow * numCols + col;
        unsigned count = std::min(4u, numCols - col);

        // Permuted tile rows iterate q and unroll h, so that each group of
        // 4 rows has a static destination tile.
        scf::ForOp::create(
            rewriter, loc, c0, rowPermuted ? c4 : c16, one, ValueRange{},
            [&](OpBuilder &nestedBuilder, Location loc, Value iv,
                ValueRange iterArgs) {
              for (unsigned h = 0; h < (rowPermuted ? 4u : 1u); h++) {
                Value srcRow = iv;
                Value dstRow = iv;
                unsigned dstStart = start;
                if (rowPermuted) {
                  unsigned blockRow = 4 * aGroup * h + 4 * (tileRow % aGroup);
                  unsigned dstTileRow =
                      (tileRow / aGroup) * aGroup + blockRow / 16;
                  srcRow = arith::AddIOp::create(
                      rewriter, loc, iv,
                      arith::ConstantIndexOp::create(rewriter, loc, 4 * h));
                  dstRow =
                      arith::AddIOp::create(rewriter, loc, iv,
                                            arith::ConstantIndexOp::create(
                                                rewriter, loc, blockRow % 16));
                  dstStart = dstTileRow * numCols + col;
                }

                SmallVector<Value> rows;
                for (unsigned t = 0; t < count; t++)
                  rows.push_back(amx::TileMovRowOp::create(
                      rewriter, loc, rowTy, dps[start + t], srcRow));

                if (permutedB && ipType.isBF16()) {
                  for (unsigned t = 0; t < count; t += 2)
                    fixPair(rows[t], rows[t + 1]);
                } else if (permutedB && col + 4 <= fullQuadCols) {
                  fixQuad(rows);
                }

                if (!isAccZeroVectorConstant) {
                  indicesAcc[indicesAcc.size() - 2] = dstRow;
                  indicesAcc[indicesAcc.size() - 1] = c0;
                }

                for (unsigned t = 0; t < count; t++) {
                  if (isAccZeroVectorConstant) {
                    vector::StoreOp::create(rewriter, loc, rows[t],
                                            allocas[dstStart + t],
                                            ValueRange{dstRow, c0});
                    continue;
                  }
                  Value valueC = vector::LoadOp::create(
                      rewriter, loc, rowTy, subviews[dstStart + t], indicesAcc);
                  Value sum = ipType.isSignlessInteger(8)
                                  ? arith::AddIOp::create(rewriter, loc,
                                                          rows[t], valueC)
                                        .getResult()
                                  : arith::AddFOp::create(rewriter, loc,
                                                          rows[t], valueC)
                                        .getResult();
                  vector::StoreOp::create(rewriter, loc, sum,
                                          allocas[dstStart + t],
                                          ValueRange{dstRow, c0});
                }
              }

              scf::YieldOp::create(nestedBuilder, loc);
            });

        if (!rowPermuted)
          forwardResults(start, start + count);
      }

      // A permuted block fills its buffers across all of its tile rows.
      if (rowPermuted && tileRow % aGroup == aGroup - 1)
        forwardResults((tileRow + 1 - aGroup) * numCols,
                       (tileRow + 1) * numCols);
    }
    return success();
  }
};
} // namespace

void x86::populateVectorContractToACEOuterProductPatterns(
    RewritePatternSet &patterns) {
  patterns.add<VectorContractToACEOuterProduct>(patterns.getContext());
}
