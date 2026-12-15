//===- VectorContractToACEOuterProduct.cpp---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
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
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::vector;
using namespace mlir::x86;

namespace {
// Supported layouts of the A and B contraction operands, named after the
// table above VectorContractToACEOuterProduct.
enum class OperandLayout {
  Unsupported,
  AVnniTrans_BVnni,
  AFlat_BFlat,
  AFlatTrans_BFlat,
  AFlat_BFlatTrans,
  AFlatTrans_BFlatTrans,
};

// Returns the write of a contraction result if it stores the whole 16x16 tile
// to a memref with unit-stride rows, so tile rows can be stored to it directly.
static Operation *getDirectResultWrite(vector::ContractionOp op) {
  Value result = contractionUsersAfterYield(op.getResult());
  if (!result || !result.hasOneUse())
    return nullptr;

  Operation *write = *result.user_begin();
  if (!isa<vector::TransferWriteOp, vector::StoreOp>(write) ||
      write->getOperand(0) != result || !getTileAccess(write))
    return nullptr;

  return write;
}

// Returns true if `operand` is read from `buffer` at constant indices that are
// zero except `offset` on the memref dim of vector dim `vecDim`.
static bool isReadAtTileOffset(Value operand, Value buffer, unsigned vecDim,
                               int64_t offset) {
  Operation *defOp = operand.getDefiningOp();
  Value base;
  ValueRange indices;
  if (auto read = dyn_cast_if_present<vector::TransferReadOp>(defOp)) {
    if (!read.getPermutationMap().isMinorIdentity())
      return false;
    base = read.getBase();
    indices = read.getIndices();
  } else if (auto load = dyn_cast_if_present<vector::LoadOp>(defOp)) {
    base = load.getBase();
    indices = load.getIndices();
  } else {
    return false;
  }

  // Rank-reducing reads drop leading memref dims.
  int64_t vecRank = cast<VectorType>(operand.getType()).getRank();
  int64_t tileDim = indices.size() - vecRank + vecDim;
  if (base != buffer || tileDim < 0)
    return false;

  for (auto [dim, index] : llvm::enumerate(indices)) {
    std::optional<int64_t> cst = getConstantIntValue(index);
    if (!cst || *cst != (static_cast<int64_t>(dim) == tileDim ? offset : 0))
      return false;
  }
  return true;
}

// Checks that a contraction reads from the expected buffers, has a single
// result chain and operates on 16x16 tiles whose only other dim is `kDim`.
static LogicalResult validateContractOp(vector::ContractionOp contractOp,
                                        int64_t kDim, Value srcBuffLhs,
                                        Value srcBuffRhs) {
  if (getReadSourceMemref(contractOp.getLhs()) != srcBuffLhs ||
      getReadSourceMemref(contractOp.getRhs()) != srcBuffRhs)
    return failure();

  return validateContractTiles(contractOp, kDim);
}

// Returns the names of the private constant globals holding the lane-group
// masks, where mask m (1..3) is 1 in lanes [4m, 4m+3]. Identical existing
// globals are reused; otherwise a new global gets a unique name.
static SmallVector<StringAttr> getOrCreateMaskGlobals(RewriterBase &rewriter,
                                                      Operation *op,
                                                      MemRefType memrefTy) {
  auto module = op->getParentOfType<ModuleOp>();
  auto tensorTy = RankedTensorType::get({16}, rewriter.getI32Type());
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());

  SmallVector<StringAttr> names;
  for (int m = 1; m <= 3; m++) {
    SmallVector<int32_t> values(16, 0);
    std::fill_n(values.begin() + 4 * m, 4, 1);
    auto initValue =
        DenseIntElementsAttr::get(tensorTy, ArrayRef<int32_t>(values));

    std::string base = "mask_" + std::to_string(m);
    std::string name = base;
    unsigned suffix = 0;
    memref::GlobalOp global;
    while (Operation *symbol = module.lookupSymbol(name)) {
      auto existing = dyn_cast<memref::GlobalOp>(symbol);
      if (existing && existing.getConstant() &&
          existing.getType() == memrefTy &&
          existing.getInitialValueAttr() == initValue) {
        global = existing;
        break;
      }
      name = base + "_" + std::to_string(suffix++);
    }

    if (!global)
      global = memref::GlobalOp::create(
          rewriter, op->getLoc(), name, rewriter.getStringAttr("private"),
          memrefTy, initValue, /*constant=*/true, IntegerAttr());
    names.push_back(global.getSymNameAttr());
  }
  return names;
}

// Loads the lane-group masks from the `names` globals as vector<16xi32>.
static SmallVector<Value> loadMasks(OpBuilder &rewriter, Location loc,
                                    MemRefType memrefTy,
                                    ArrayRef<StringAttr> names) {
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  auto vecTy = VectorType::get({16}, rewriter.getI32Type());

  SmallVector<Value> masks;
  for (StringAttr name : names) {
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

// Returns the type of an i32 view of `type` whose elements each pack
// `blockingFactor` elements of the innermost dim, keeping its static layout.
// The view is built from the aligned pointer, so the layout must be static.
static FailureOr<MemRefType> getI32ViewType(MemRefType type,
                                            int64_t blockingFactor) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (!type.hasStaticShape() ||
      failed(type.getStridesAndOffset(strides, offset)) ||
      ShapedType::isDynamic(offset) || offset % blockingFactor != 0 ||
      strides.back() != 1 || type.getShape().back() % blockingFactor != 0 ||
      llvm::any_of(ArrayRef<int64_t>(strides).drop_back(), [&](int64_t s) {
        return ShapedType::isDynamic(s) || s % blockingFactor != 0;
      }))
    return failure();

  SmallVector<int64_t> shape(type.getShape());
  shape.back() /= blockingFactor;
  Type i32Ty = IntegerType::get(type.getContext(), 32);
  if (type.getLayout().isIdentity())
    return MemRefType::get(shape, i32Ty);

  for (int64_t &stride : MutableArrayRef<int64_t>(strides).drop_back())
    stride /= blockingFactor;
  return MemRefType::get(shape, i32Ty,
                         StridedLayoutAttr::get(type.getContext(),
                                                offset / blockingFactor,
                                                strides));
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
  Value source = subview.getSource();
  Type llvmPtrType = LLVM::LLVMPointerType::get(rewriter.getContext());

  // View the source as i32 so each element packs `blockingFactor` K values.
  auto castOp =
      UnrealizedConversionCastOp::create(rewriter, loc, llvmPtrType, source);

  MemRefType targetMemRefType =
      *getI32ViewType(cast<MemRefType>(source.getType()), blockingFactor);

  Value i32Matrix =
      UnrealizedConversionCastOp::create(rewriter, loc, targetMemRefType,
                                         ValueRange{castOp.getResult(0)})
          .getResult(0);

  SmallVector<Value> loadOffsets =
      getValueOrCreateConstantIndexOp(rewriter, loc, subview.getMixedOffsets());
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
      const int64_t rowsLo[] = {0,  1,  32, 33, 2,  3,  34, 35, 8,  9,  40,
                                41, 10, 11, 42, 43, 16, 17, 48, 49, 18, 19,
                                50, 51, 24, 25, 56, 57, 26, 27, 58, 59};
      const int64_t rowsHi[] = {4,  5,  36, 37, 6,  7,  38, 39, 12, 13, 44,
                                45, 14, 15, 46, 47, 20, 21, 52, 53, 22, 23,
                                54, 55, 28, 29, 60, 61, 30, 31, 62, 63};
      const int64_t kStepLo[] = {0,  1,  2,  3,  32, 33, 34, 35, 8,  9,  10,
                                 11, 40, 41, 42, 43, 16, 17, 18, 19, 48, 49,
                                 50, 51, 24, 25, 26, 27, 56, 57, 58, 59};
      const int64_t kStepHi[] = {4,  5,  6,  7,  36, 37, 38, 39, 12, 13, 14,
                                 15, 44, 45, 46, 47, 20, 21, 22, 23, 52, 53,
                                 54, 55, 28, 29, 30, 31, 60, 61, 62, 63};

      auto rows01Lo = vector::ShuffleOp::create(rewriter, loc, elemVecTy,
                                                rowGroup0, rowGroup1, rowsLo);
      auto rows01Hi = vector::ShuffleOp::create(rewriter, loc, elemVecTy,
                                                rowGroup0, rowGroup1, rowsHi);
      auto rows23Lo = vector::ShuffleOp::create(rewriter, loc, elemVecTy,
                                                rowGroup2, rowGroup3, rowsLo);
      auto rows23Hi = vector::ShuffleOp::create(rewriter, loc, elemVecTy,
                                                rowGroup2, rowGroup3, rowsHi);

      kStep0 = vector::ShuffleOp::create(rewriter, loc, elemVecTy, rows01Lo,
                                         rows23Lo, kStepLo);
      kStep1 = vector::ShuffleOp::create(rewriter, loc, elemVecTy, rows01Lo,
                                         rows23Lo, kStepHi);
      kStep2 = vector::ShuffleOp::create(rewriter, loc, elemVecTy, rows01Hi,
                                         rows23Hi, kStepLo);
      kStep3 = vector::ShuffleOp::create(rewriter, loc, elemVecTy, rows01Hi,
                                         rows23Hi, kStepHi);
    } else {
      const int64_t rowsLo[] = {
          0,   1,   2,   3,   64, 65,  66,  67,  4,   5,   6,   7,  68,
          69,  70,  71,  16,  17, 18,  19,  80,  81,  82,  83,  20, 21,
          22,  23,  84,  85,  86, 87,  32,  33,  34,  35,  96,  97, 98,
          99,  36,  37,  38,  39, 100, 101, 102, 103, 48,  49,  50, 51,
          112, 113, 114, 115, 52, 53,  54,  55,  116, 117, 118, 119};
      const int64_t rowsHi[] = {
          8,   9,   10,  11,  72, 73,  74,  75,  12,  13,  14,  15,  76,
          77,  78,  79,  24,  25, 26,  27,  88,  89,  90,  91,  28,  29,
          30,  31,  92,  93,  94, 95,  40,  41,  42,  43,  104, 105, 106,
          107, 44,  45,  46,  47, 108, 109, 110, 111, 56,  57,  58,  59,
          120, 121, 122, 123, 60, 61,  62,  63,  124, 125, 126, 127};
      const int64_t kStepLo[] = {
          0,  1,  2,  3,  4,   5,   6,   7,   64,  65,  66,  67, 68,
          69, 70, 71, 16, 17,  18,  19,  20,  21,  22,  23,  80, 81,
          82, 83, 84, 85, 86,  87,  32,  33,  34,  35,  36,  37, 38,
          39, 96, 97, 98, 99,  100, 101, 102, 103, 48,  49,  50, 51,
          52, 53, 54, 55, 112, 113, 114, 115, 116, 117, 118, 119};
      const int64_t kStepHi[] = {
          8,  9,   10,  11,  12,  13,  14,  15,  72,  73,  74,  75, 76,
          77, 78,  79,  24,  25,  26,  27,  28,  29,  30,  31,  88, 89,
          90, 91,  92,  93,  94,  95,  40,  41,  42,  43,  44,  45, 46,
          47, 104, 105, 106, 107, 108, 109, 110, 111, 56,  57,  58, 59,
          60, 61,  62,  63,  120, 121, 122, 123, 124, 125, 126, 127};

      auto rows01Lo = vector::ShuffleOp::create(rewriter, loc, elemVecTy,
                                                rowGroup0, rowGroup1, rowsLo);
      auto rows01Hi = vector::ShuffleOp::create(rewriter, loc, elemVecTy,
                                                rowGroup0, rowGroup1, rowsHi);
      auto rows23Lo = vector::ShuffleOp::create(rewriter, loc, elemVecTy,
                                                rowGroup2, rowGroup3, rowsLo);
      auto rows23Hi = vector::ShuffleOp::create(rewriter, loc, elemVecTy,
                                                rowGroup2, rowGroup3, rowsHi);

      kStep0 = vector::ShuffleOp::create(rewriter, loc, elemVecTy, rows01Lo,
                                         rows23Lo, kStepLo);
      kStep1 = vector::ShuffleOp::create(rewriter, loc, elemVecTy, rows01Lo,
                                         rows23Lo, kStepHi);
      kStep2 = vector::ShuffleOp::create(rewriter, loc, elemVecTy, rows01Hi,
                                         rows23Hi, kStepLo);
      kStep3 = vector::ShuffleOp::create(rewriter, loc, elemVecTy, rows01Hi,
                                         rows23Hi, kStepHi);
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
// interleaves that permute columns, unless `naturalColumnOrder` is set for
// i8/f8, which packs the K rows as (0, 2, 1, 3) across the whole chunk instead;
// see the writeback fix-up.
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
                                      bool naturalColumnOrder) {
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

      auto vecTy = VectorType::get({64}, ipType);
      if (naturalColumnOrder) {
        const int64_t rowsLo[] = {
            0,  64, 1,  65, 2,  66, 3,  67, 4,  68, 5,  69, 6,  70, 7,  71,
            8,  72, 9,  73, 10, 74, 11, 75, 12, 76, 13, 77, 14, 78, 15, 79,
            16, 80, 17, 81, 18, 82, 19, 83, 20, 84, 21, 85, 22, 86, 23, 87,
            24, 88, 25, 89, 26, 90, 27, 91, 28, 92, 29, 93, 30, 94, 31, 95};
        const int64_t rowsHi[] = {
            32,  96,  33,  97,  34,  98,  35,  99,  36,  100, 37,  101, 38,
            102, 39,  103, 40,  104, 41,  105, 42,  106, 43,  107, 44,  108,
            45,  109, 46,  110, 47,  111, 48,  112, 49,  113, 50,  114, 51,
            115, 52,  116, 53,  117, 54,  118, 55,  119, 56,  120, 57,  121,
            58,  122, 59,  123, 60,  124, 61,  125, 62,  126, 63,  127};
        const int64_t packedLo[] = {
            0,  1,  64, 65, 2,  3,  66, 67, 4,  5,  68, 69, 6,  7,  70, 71,
            8,  9,  72, 73, 10, 11, 74, 75, 12, 13, 76, 77, 14, 15, 78, 79,
            16, 17, 80, 81, 18, 19, 82, 83, 20, 21, 84, 85, 22, 23, 86, 87,
            24, 25, 88, 89, 26, 27, 90, 91, 28, 29, 92, 93, 30, 31, 94, 95};
        const int64_t packedHi[] = {
            32,  33,  96,  97,  34,  35,  98,  99,  36,  37,  100, 101, 38,
            39,  102, 103, 40,  41,  104, 105, 42,  43,  106, 107, 44,  45,
            108, 109, 46,  47,  110, 111, 48,  49,  112, 113, 50,  51,  114,
            115, 52,  53,  116, 117, 54,  55,  118, 119, 56,  57,  120, 121,
            58,  59,  122, 123, 60,  61,  124, 125, 62,  63,  126, 127};

        auto rows02Lo = vector::ShuffleOp::create(rewriter, loc, vecTy, kRow0,
                                                  kRow2, rowsLo);
        auto rows02Hi = vector::ShuffleOp::create(rewriter, loc, vecTy, kRow0,
                                                  kRow2, rowsHi);
        auto rows13Lo = vector::ShuffleOp::create(rewriter, loc, vecTy, kRow1,
                                                  kRow3, rowsLo);
        auto rows13Hi = vector::ShuffleOp::create(rewriter, loc, vecTy, kRow1,
                                                  kRow3, rowsHi);

        packed0 = vector::ShuffleOp::create(rewriter, loc, vecTy, rows02Lo,
                                            rows13Lo, packedLo);
        packed1 = vector::ShuffleOp::create(rewriter, loc, vecTy, rows02Lo,
                                            rows13Lo, packedHi);
        packed2 = vector::ShuffleOp::create(rewriter, loc, vecTy, rows02Hi,
                                            rows13Hi, packedLo);
        packed3 = vector::ShuffleOp::create(rewriter, loc, vecTy, rows02Hi,
                                            rows13Hi, packedHi);
      } else {
        const int64_t rowsLo[] = {
            0,  64,  1,   65,  2,   66,  3,   67,  4,   68,  5,   69, 6,
            70, 7,   71,  16,  80,  17,  81,  18,  82,  19,  83,  20, 84,
            21, 85,  22,  86,  23,  87,  32,  96,  33,  97,  34,  98, 35,
            99, 36,  100, 37,  101, 38,  102, 39,  103, 48,  112, 49, 113,
            50, 114, 51,  115, 52,  116, 53,  117, 54,  118, 55,  119};
        const int64_t rowsHi[] = {
            8,   72,  9,   73,  10,  74,  11,  75,  12,  76,  13,  77,  14,
            78,  15,  79,  24,  88,  25,  89,  26,  90,  27,  91,  28,  92,
            29,  93,  30,  94,  31,  95,  40,  104, 41,  105, 42,  106, 43,
            107, 44,  108, 45,  109, 46,  110, 47,  111, 56,  120, 57,  121,
            58,  122, 59,  123, 60,  124, 61,  125, 62,  126, 63,  127};
        const int64_t packedLo[] = {
            0,  1,  64,  65,  2,   3,  66,  67,  4,   5,  68,  69,  6,
            7,  70, 71,  16,  17,  80, 81,  18,  19,  82, 83,  20,  21,
            84, 85, 22,  23,  86,  87, 32,  33,  96,  97, 34,  35,  98,
            99, 36, 37,  100, 101, 38, 39,  102, 103, 48, 49,  112, 113,
            50, 51, 114, 115, 52,  53, 116, 117, 54,  55, 118, 119};
        const int64_t packedHi[] = {
            8,   9,  72,  73,  10,  11, 74,  75,  12,  13,  76,  77,  14,
            15,  78, 79,  24,  25,  88, 89,  26,  27,  90,  91,  28,  29,
            92,  93, 30,  31,  94,  95, 40,  41,  104, 105, 42,  43,  106,
            107, 44, 45,  108, 109, 46, 47,  110, 111, 56,  57,  120, 121,
            58,  59, 122, 123, 60,  61, 124, 125, 62,  63,  126, 127};

        auto rows01Lo = vector::ShuffleOp::create(rewriter, loc, vecTy, kRow0,
                                                  kRow1, rowsLo);
        auto rows01Hi = vector::ShuffleOp::create(rewriter, loc, vecTy, kRow0,
                                                  kRow1, rowsHi);
        auto rows23Lo = vector::ShuffleOp::create(rewriter, loc, vecTy, kRow2,
                                                  kRow3, rowsLo);
        auto rows23Hi = vector::ShuffleOp::create(rewriter, loc, vecTy, kRow2,
                                                  kRow3, rowsHi);

        packed0 = vector::ShuffleOp::create(rewriter, loc, vecTy, rows01Lo,
                                            rows23Lo, packedLo);
        packed1 = vector::ShuffleOp::create(rewriter, loc, vecTy, rows01Lo,
                                            rows23Lo, packedHi);
        packed2 = vector::ShuffleOp::create(rewriter, loc, vecTy, rows01Hi,
                                            rows23Hi, packedLo);
        packed3 = vector::ShuffleOp::create(rewriter, loc, vecTy, rows01Hi,
                                            rows23Hi, packedHi);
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

    // Keep the K row order of the full chunks.
    if (naturalColumnOrder)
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

// Packs A and B as needed by `layout` and emits the ACE outer products of every
// 16x16 accumulator tile and K step. Returns the updated tiles.
static SmallVector<Value>
emitOuterProducts(OpBuilder &rewriter, Location loc, Value matA, Value matB,
                  ValueRange tiles, Type ipType, Value mask1, Value mask2,
                  Value mask3, OperandLayout layout, unsigned blockingFactor,
                  unsigned M, unsigned N) {
  unsigned numRows = M / 16;
  unsigned numCols = N / 16;

  // Operand vectors are indexed per 16-row/col tile; transposeShuffle
  // returns 4 K-steps per tile (tile * 4 + kStep).
  SmallVector<Value> matAValue, matBValue;
  switch (layout) {
  case OperandLayout::AVnniTrans_BVnni:
    matAValue = loadData(rewriter, loc, matA, ipType, M);
    matBValue = loadData(rewriter, loc, matB, ipType, N);
    break;
  case OperandLayout::AFlatTrans_BFlat:
    matAValue = vnniShuffle(rewriter, loc, matA, ipType, M, 0,
                            /*naturalColumnOrder=*/true);
    matBValue = vnniShuffle(rewriter, loc, matB, ipType, N, 0,
                            /*naturalColumnOrder=*/true);
    break;
  case OperandLayout::AFlat_BFlat:
    matAValue = transposeShuffle(rewriter, loc, matA, ipType, mask1, mask2,
                                 mask3, M, blockingFactor);
    break;
  case OperandLayout::AFlat_BFlatTrans:
    matAValue = transposeShuffle(rewriter, loc, matA, ipType, mask1, mask2,
                                 mask3, M, blockingFactor);
    matBValue = transposeShuffle(rewriter, loc, matB, ipType, mask1, mask2,
                                 mask3, N, blockingFactor);
    break;
  case OperandLayout::AFlatTrans_BFlatTrans:
    matBValue = transposeShuffle(rewriter, loc, matB, ipType, mask1, mask2,
                                 mask3, N, blockingFactor);
    break;
  case OperandLayout::Unsupported:
    llvm_unreachable("Unsupported operand layout");
  }

  // A (or B) packed per K step with vnniShuffle.
  bool packAPerKStep = layout == OperandLayout::AFlatTrans_BFlatTrans;
  bool packBPerKStep = layout == OperandLayout::AFlat_BFlat;
  int numKSteps = (layout == OperandLayout::AVnniTrans_BVnni ||
                   layout == OperandLayout::AFlatTrans_BFlat)
                      ? 1
                      : 4;
  SmallVector<Value> ops(tiles);

  for (int kStep = 0; kStep < numKSteps; kStep++) {
    SmallVector<Value> aStep, bStep;
    if (packBPerKStep)
      bStep = vnniShuffle(rewriter, loc, matB, ipType, N, 2 * kStep,
                          /*naturalColumnOrder=*/false);
    if (packAPerKStep)
      aStep = vnniShuffle(rewriter, loc, matA, ipType, M, 2 * kStep,
                          /*naturalColumnOrder=*/false);

    for (unsigned i = 0; i < numRows; i++) {
      for (unsigned j = 0; j < numCols; j++) {
        Value lhs = !aStep.empty()   ? aStep[i]
                    : numKSteps == 1 ? matAValue[i]
                                     : matAValue[i * 4 + kStep];
        Value rhs = !bStep.empty()   ? bStep[j]
                    : numKSteps == 1 ? matBValue[j]
                                     : matBValue[j * 4 + kStep];
        unsigned k = i * numCols + j;
        ops[k] = createTileMulOutProdOp(rewriter, loc, ipType, lhs, rhs, ops[k],
                                        i, j);
      }
    }
  }

  return ops;
}

// Classifies the operand layouts of the contraction into the layouts listed in
// the table above VectorContractToACEOuterProduct.
static OperandLayout getOperandLayout(vector::ContractionOp contractOp) {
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

  if (isLhsVnni && isRhsVnni)
    return (isLhsTransposed && !isRhsTransposed)
               ? OperandLayout::AVnniTrans_BVnni
               : OperandLayout::Unsupported;

  if (isLhsVnni || isRhsVnni)
    return OperandLayout::Unsupported;

  if (!isLhsTransposed)
    return isRhsTransposed ? OperandLayout::AFlat_BFlatTrans
                           : OperandLayout::AFlat_BFlat;
  return isRhsTransposed ? OperandLayout::AFlatTrans_BFlatTrans
                         : OperandLayout::AFlatTrans_BFlat;
}

// Implements the ACE tiled outer-product for a sequence of register-blocked
// vector.contracts (one per 16x16 accumulator tile) inside at most two
// reduction loops. The M x N accumulator block must be a multiple of 32 in
// both dims and K per contraction must be one VNNI group (AVnniTrans_BVnni,
// AFlatTrans_BFlat) or four VNNI groups (the other layouts); VNNI is 2 for
// bf16 and 4 for i8/f8.
//
// Supported operand layouts:
// ------------------------------------------------------------------
// Layout                 |  A                    |  B
// -----------------------|-----------------------|------------------
// AVnniTrans_BVnni       |  VNNI, transposed     |  VNNI
// AFlat_BVnni (TODO)     |  flat                 |  VNNI
// AFlat_BFlat            |  flat                 |  flat
// AFlatTrans_BFlat       |  flat, transposed     |  flat
// AFlat_BFlatTrans       |  flat                 |  flat, transposed
// AFlatTrans_BFlatTrans  |  flat, transposed     |  flat, transposed
// ------------------------------------------------------------------
//
// For example, AFlat_BFlat (bf16, M = N = 32, K = 8):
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
//       (AFlat_BFlat and bf16 AFlatTrans_BFlat), add the initial C row unless
//       it is zero and store into a 16x16 buffer
//   }
//   - forward the buffers to the users of the original results
// ```
// Zero-initialized tiles without a cross-tile fix-up are instead stored row by
// row in place of their result writes.
//
// The below table outlines the shuffle methods which are invoked for each
// layout on A and B matrices:
// --------------------------------------------------------------
// Layout                 |  A                |  B
// -----------------------|-------------------|------------------
// AVnniTrans_BVnni       |  -                |  -
// AFlat_BFlat            |  transposeShuffle |  vnniShuffle
// AFlatTrans_BFlat       |  vnniShuffle      |  vnniShuffle
// AFlat_BFlatTrans       |  transposeShuffle |  transposeShuffle
// AFlatTrans_BFlatTrans  |  vnniShuffle      |  transposeShuffle
// --------------------------------------------------------------
struct VectorContractToACEOuterProduct : public AddContractionOpRewritePattern {
  using Base::Base;

  LogicalResult
  matchAndRewriteAddContractOp(vector::ContractionOp contractOp,
                               PatternRewriter &rewriter) const override {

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

    OperandLayout layout = getOperandLayout(contractOp);
    if (layout == OperandLayout::Unsupported)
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
    Block *resultBlock =
        vector::getMaskingOpOrSelf(*resultChainEnd.user_begin())->getBlock();

    if (accReadOp->getBlock() == contractOp->getBlock() &&
        resultBlock != contractOp->getBlock())
      return rewriter.notifyMatchFailure(
          contractOp, "The accumulator store is in different block.");

    if (accReadOp->getBlock() != contractOp->getBlock() &&
        resultBlock == contractOp->getBlock())
      return rewriter.notifyMatchFailure(
          contractOp, "The accumulator read is in different block.");

    // K extent of each contraction: one VNNI group when K is already blocked,
    // four for the flat-K layouts.
    bool singleKStep = layout == OperandLayout::AVnniTrans_BVnni ||
                       layout == OperandLayout::AFlatTrans_BFlat;
    unsigned kDim = singleKStep ? blockingFactor : 4 * blockingFactor;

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
    if (failed(getReductionLoops(contractOp, resultBlock, loopLists)))
      return rewriter.notifyMatchFailure(
          contractOp, "Accumulator read and contract op not within scf.for op");

    if (loopLists.size() > 2)
      return rewriter.notifyMatchFailure(
          contractOp, "Rewrite is supported until reduction loop depth of 2.");

    Value srcBuffLhs = getReadSourceMemref(contractOp.getLhs());
    if (!srcBuffLhs)
      return rewriter.notifyMatchFailure(contractOp,
                                         "The LHS src is not a MemRef type.");

    Value srcBuffRhs = getReadSourceMemref(contractOp.getRhs());
    if (!srcBuffRhs)
      return rewriter.notifyMatchFailure(contractOp,
                                         "The RHS src is not a MemRef type.");

    // transposeShuffle reads the subview's source directly, viewed as i32.
    bool transposeA = layout == OperandLayout::AFlat_BFlat ||
                      layout == OperandLayout::AFlat_BFlatTrans;
    bool transposeB = layout == OperandLayout::AFlat_BFlatTrans ||
                      layout == OperandLayout::AFlatTrans_BFlatTrans;
    for (auto [transpose, srcBuff] : {std::pair(transposeA, srcBuffLhs),
                                      std::pair(transposeB, srcBuffRhs)}) {
      if (!transpose)
        continue;
      auto subview = srcBuff.getDefiningOp<memref::SubViewOp>();
      if (!subview)
        return rewriter.notifyMatchFailure(
            contractOp, "The flat A/B src should be a memref.subview.");
      MemRefType sourceTy = subview.getSourceType();
      if (!sourceTy.hasStaticShape())
        return rewriter.notifyMatchFailure(contractOp,
                                           "Dynamic shapes are not supported.");
      if (failed(getI32ViewType(sourceTy, blockingFactor)))
        return rewriter.notifyMatchFailure(
            contractOp, "The A/B source should have a static layout with "
                        "unit innermost stride, and other strides, offset and "
                        "innermost dim divisible by the VNNI factor.");
      if (!llvm::all_of(subview.getMixedStrides(), isOneInteger))
        return rewriter.notifyMatchFailure(
            contractOp, "The A/B subview should have unit strides.");
      // transposeShuffle steps rows and K on the two innermost source dims.
      llvm::SmallBitVector droppedDims = subview.getDroppedDims();
      int64_t rank = sourceTy.getRank();
      if (rank < 2 || droppedDims.test(rank - 1) || droppedDims.test(rank - 2))
        return rewriter.notifyMatchFailure(
            contractOp,
            "The A/B subview should keep the two innermost source dims.");
    }

    // loadData reads the VNNI rows of a tile with one 1-D load across the two
    // innermost dims, so they must be contiguous.
    if (layout == OperandLayout::AVnniTrans_BVnni) {
      for (Value srcBuff : {srcBuffLhs, srcBuffRhs}) {
        auto type = cast<MemRefType>(srcBuff.getType());
        SmallVector<int64_t> strides;
        int64_t offset;
        if (type.getRank() < 2 ||
            type.getShape().back() != static_cast<int64_t>(blockingFactor) ||
            failed(type.getStridesAndOffset(strides, offset)) ||
            strides.end()[-2] != static_cast<int64_t>(blockingFactor) ||
            strides.back() != 1)
          return rewriter.notifyMatchFailure(
              contractOp, "The VNNI rows of the A/B source should be "
                          "contiguous.");
      }
    }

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

      // A, B and C are reloaded straight from their buffers.
      if (hasMaskedOrOutOfBoundsRead({contract.getLhs(), contract.getRhs(),
                                      contractReadOp->getResult(0)}))
        return rewriter.notifyMatchFailure(
            contractOp, "The reads should be unmasked and in bounds.");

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

    // The A/B packing and the writeback address the tiles by their grid
    // position, so tile (i, j) must read A rows and B columns at 16 * i and
    // 16 * j, and C at (16 * i, 16 * j) of the MxN buffer.
    for (auto [k, op] : llvm::enumerate(ops)) {
      unsigned tileRow = k / rhsTiles.size();
      unsigned tileCol = k % rhsTiles.size();
      SmallVector<AffineMap> maps = op.getIndexingMapsArray();
      ArrayRef<AffineExpr> accExprs = maps[2].getResults();
      std::optional<unsigned> lhsMDim =
          maps[0].getResultPosition(accExprs.end()[-2]);
      std::optional<unsigned> rhsNDim =
          maps[1].getResultPosition(accExprs.back());
      if (!lhsMDim || !rhsNDim ||
          !isReadAtTileOffset(op.getLhs(), srcBuffLhs, *lhsMDim,
                              16 * tileRow) ||
          !isReadAtTileOffset(op.getRhs(), srcBuffRhs, *rhsNDim, 16 * tileCol))
        return rewriter.notifyMatchFailure(
            contractOp, "The A/B reads should be at constant offsets that "
                        "match the tile grid.");

      if (isAccZeroVectorConstant)
        continue;

      Operation *accRead = traceToVectorReadLikeParentOperation(op.getAcc());
      auto access = getTileAccess(accRead);
      if (!access || access->first != srcBuffAcc)
        return rewriter.notifyMatchFailure(
            contractOp, "The accumulators should be 16x16 tiles of the same "
                        "MxN buffer.");

      ArrayRef<Value> indices = access->second;
      auto sameIndex = [](Value a, Value b) {
        std::optional<int64_t> cstA = getConstantIntValue(a);
        return a == b || (cstA && cstA == getConstantIntValue(b));
      };
      if (indices.size() != indicesAcc.size() ||
          !llvm::all_of_zip(indices.drop_back(2),
                            ArrayRef<Value>(indicesAcc).drop_back(2),
                            sameIndex) ||
          getConstantIntValue(indices.end()[-2]) !=
              static_cast<int64_t>(16 * tileRow) ||
          getConstantIntValue(indices.back()) !=
              static_cast<int64_t>(16 * tileCol))
        return rewriter.notifyMatchFailure(
            contractOp, "The accumulator reads should match the tile grid.");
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

    // The loop bodies are moved into new loops that carry the tiles instead,
    // so the loops may only carry the accumulators of the contractions.
    auto isContractAcc = [&](BlockArgument arg) {
      if (!arg.hasOneUse())
        return false;
      auto contract =
          dyn_cast<vector::ContractionOp>(arg.use_begin()->getOwner());
      return contract && contract.getAcc() == arg &&
             llvm::is_contained(ops, contract);
    };
    auto isYielded = [](Value value, scf::ForOp loop) {
      return value.hasOneUse() &&
             *value.user_begin() == loop.getBody()->getTerminator();
    };
    if (innerLoop.getNumRegionIterArgs() != ops.size() ||
        !llvm::all_of(innerLoop.getRegionIterArgs(), isContractAcc) ||
        !llvm::all_of(ops, [&](vector::ContractionOp op) {
          return isYielded(op.getResult(), innerLoop);
        }))
      return rewriter.notifyMatchFailure(
          contractOp, "The reduction loops should only carry the "
                      "accumulators of the contractions.");
    if (loopLists.size() == 2 &&
        (outerLoop.getNumRegionIterArgs() != ops.size() ||
         !llvm::all_of(outerLoop.getRegionIterArgs(),
                       [&](BlockArgument arg) {
                         return arg.hasOneUse() &&
                                arg.use_begin()->getOwner() == innerLoop;
                       }) ||
         !llvm::all_of(innerLoop.getResults(), [&](Value result) {
           return isYielded(result, outerLoop);
         })))
      return rewriter.notifyMatchFailure(
          contractOp, "The reduction loops should only carry the "
                      "accumulators of the contractions.");

    // The outer products reload A and B from memory at the first contraction,
    // so nothing in the loop body may write memory before the last one.
    auto mayWriteMemory = [](Operation *op) {
      if (isMemoryEffectFree(op))
        return false;
      auto effects = dyn_cast<MemoryEffectOpInterface>(op);
      return !effects || effects.hasEffect<MemoryEffects::Write>() ||
             effects.hasEffect<MemoryEffects::Free>();
    };
    for (Operation &op : innerLoop.getBody()->without_terminator()) {
      if (&op == ops.back().getOperation())
        break;
      if (mayWriteMemory(&op))
        return rewriter.notifyMatchFailure(
            contractOp, "The reduction loop body should not write memory "
                        "before the contractions.");
    }

    // AFlat_BFlat and bf16 AFlatTrans_BFlat produce B columns permuted within
    // each 32 (bf16, tile pairs) or 64 (i8/f8, tile quads) column chunk; undo
    // it per row.
    bool permutedB =
        layout == OperandLayout::AFlat_BFlat ||
        (layout == OperandLayout::AFlatTrans_BFlat && ipType.isBF16());

    // AFlatTrans_BFlatTrans and bf16 AFlatTrans_BFlat pack A with vnniShuffle,
    // whose lane-local interleave spreads the M rows of a block of `aGroup`
    // tiles: tile k, row 4h + q holds block row 4 * aGroup * h + 4k + q. i8/f8
    // rows past the last full 64-row block are packed in natural order.
    bool permutedA =
        layout == OperandLayout::AFlatTrans_BFlatTrans ||
        (layout == OperandLayout::AFlatTrans_BFlat && ipType.isBF16());
    unsigned aGroup = ipType.isBF16() ? 2 : 4;
    unsigned permutedTileRows = permutedA ? (M / (16 * aGroup)) * aGroup : 0;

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

    // The contractions are erased below, so keep the ends of their result
    // chains for the write back.
    SmallVector<Value> resultEnds =
        llvm::map_to_vector(ops, [](vector::ContractionOp op) {
          return contractionUsersAfterYield(op.getResult());
        });
    Location innerLoc = innerLoop.getLoc();

    rewriter.setInsertionPoint(outerLoop);
    // The block-scale registers are only consumed by the f8 MX outer products.
    if (isF8)
      ace::BlockScaleInitOp::create(rewriter, outerLoop.getLoc());
    SmallVector<Value> loopItrArgs = createTileZeros(
        rewriter, outerLoop.getLoc(), opType, outerLoop, ops.size());

    // Lane-group masks used by transposeShuffle to gather 4 rows per vector.
    SmallVector<Value> mask(3);
    if (layout == OperandLayout::AFlat_BFlat ||
        layout == OperandLayout::AFlat_BFlatTrans ||
        layout == OperandLayout::AFlatTrans_BFlatTrans) {
      auto memrefTy = MemRefType::get({16}, rewriter.getI32Type());
      SmallVector<StringAttr> names =
          getOrCreateMaskGlobals(rewriter, contractOp, memrefTy);
      mask = loadMasks(rewriter, innerLoc, memrefTy, names);
    }

    // Moves the body of `oldLoop` into a new loop that carries `tiles`. The
    // old iter_args are replaced by their init values, which are only used by
    // the contractions (or the inner loop) erased below.
    auto moveIntoNewLoop = [&](scf::ForOp oldLoop, ValueRange tiles) {
      auto loop = scf::ForOp::create(
          rewriter, oldLoop.getLoc(), oldLoop.getLowerBound(),
          oldLoop.getUpperBound(), oldLoop.getStep(), tiles);
      SmallVector<Value> argValues{loop.getInductionVar()};
      llvm::append_range(argValues, oldLoop.getInitArgs());
      rewriter.mergeBlocks(oldLoop.getBody(), loop.getBody(), argValues);
      return loop;
    };

    scf::ForOp newLoop = moveIntoNewLoop(outerLoop, loopItrArgs);
    scf::ForOp newInnerLoop = newLoop;
    if (loopLists.size() == 2) {
      rewriter.setInsertionPoint(innerLoop);
      newInnerLoop = moveIntoNewLoop(innerLoop, newLoop.getRegionIterArgs());
      Operation *outerYield = newLoop.getBody()->getTerminator();
      rewriter.setInsertionPoint(outerYield);
      rewriter.replaceOpWithNewOp<scf::YieldOp>(outerYield,
                                                newInnerLoop.getResults());
      rewriter.eraseOp(innerLoop);
    }

    // Replace the contractions by the outer products, emitted where the first
    // contraction was.
    rewriter.setInsertionPoint(ops.front());
    SmallVector<Value> tiles =
        emitOuterProducts(rewriter, innerLoc, srcBuffLhs, srcBuffRhs,
                          newInnerLoop.getRegionIterArgs(), ipType, mask[0],
                          mask[1], mask[2], layout, blockingFactor, M, N);
    Operation *innerYield = newInnerLoop.getBody()->getTerminator();
    rewriter.setInsertionPoint(innerYield);
    rewriter.replaceOpWithNewOp<scf::YieldOp>(innerYield, tiles);
    for (vector::ContractionOp op : ops)
      rewriter.eraseOp(op);
    rewriter.setInsertionPoint(outerLoop);

    // Write back: move each tile row out, add the initial C value (unless it
    // is zero), and either store it directly to the result write or stage it
    // in a 16x16 buffer and forward it to the original result users.
    Location loc = outerLoop.getLoc();

    SmallVector<Value> dps = newLoop.getResults();
    auto bufferType = MemRefType::get({16, 16}, opType);

    auto c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    auto c16 = arith::ConstantIndexOp::create(rewriter, loc, 16);
    auto one = arith::ConstantIndexOp::create(rewriter, loc, 1);

    unsigned numCols = N / 16;
    unsigned fullQuadCols = (numCols / 4) * 4;
    auto rowTy = VectorType::get(16, opType);
    const int64_t lo[] = {0,  1,  2,  3,  4,  5,  6,  7,
                          16, 17, 18, 19, 20, 21, 22, 23};
    const int64_t hi[] = {8,  9,  10, 11, 12, 13, 14, 15,
                          24, 25, 26, 27, 28, 29, 30, 31};

    // Undoes the bf16 B column permutation across a pair of tiles.
    auto fixPair = [&](Value &r0, Value &r1) {
      auto a0 = vector::ShuffleOp::create(rewriter, loc, rowTy, r0, r1, lo);
      auto a1 = vector::ShuffleOp::create(rewriter, loc, rowTy, r0, r1, hi);
      const int64_t mask[] = {0, 1, 2, 3, 8,  9,  10, 11,
                              4, 5, 6, 7, 12, 13, 14, 15};
      r0 = vector::ShuffleOp::create(rewriter, loc, rowTy, a0, a0, mask);
      r1 = vector::ShuffleOp::create(rewriter, loc, rowTy, a1, a1, mask);
    };

    // Undoes the i8/f8 B column permutation across a quad of tiles.
    auto fixQuad = [&](MutableArrayRef<Value> r) {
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

    Value c4 =
        permutedA ? arith::ConstantIndexOp::create(rewriter, loc, 4) : Value();

    if (!directWrites.empty()) {
      for (auto [k, write] : llvm::enumerate(directWrites)) {
        Value base;
        SmallVector<Value> indices;
        std::tie(base, indices) = *getTileAccess(write);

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
      rewriter.eraseOp(outerLoop);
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
        replaceContractResult(rewriter, loc, resultEnds[t], vec);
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
    rewriter.eraseOp(outerLoop);
    return success();
  }
};
} // namespace

void x86::populateVectorContractToACEOuterProductPatterns(
    RewritePatternSet &patterns) {
  patterns.add<VectorContractToACEOuterProduct>(patterns.getContext());
}
