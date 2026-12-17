//===- VectorContractMultiLevelUnroll.cpp ---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/Dialect/X86/Transforms.h"
#include "mlir/Dialect/X86/Utils/X86Utils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"

#define DEBUG_TYPE "x86-vector-contract-multi-level-unroll"

using namespace mlir;

using llvm::all_of;
using llvm::drop_begin;

// Discardable attribute to control vector unroll patterns.
static constexpr auto nativeShapeAttrName = "x86_vcmlu_native_shape";

namespace {
// Shared state for the pattern match and IR transformation.
struct MLUCandidate {
  // Anchor operation.
  vector::ContractionOp contract;
  bool isInVnniLayout = false;

  // Shape of the original contraction.
  VectorType accType;
  VectorType lhsType;
  VectorType rhsType;
  int64_t contractK;

  // Shape of the register-tiled contraction. We'll insert a loop nest to cover
  // the original shape.
  VectorType accRegTileType;
  VectorType lhsRegTileType;
  VectorType rhsRegTileType;

  // Shape of the native contraction (for the X86 nanokernel patterns). We'll
  // unroll the register-tiled contraction to this shape.
  VectorType accNativeType;
  VectorType lhsNativeType;
  VectorType rhsNativeType;
  SmallVector<int64_t> contractNativeShape;

  // Bookkeeping for the accumulation loop and operands.
  scf::ForOp accLoop;

  bool accIsZeroInit = false;
  vector::TransferReadOp lhsRead;
  vector::TransferReadOp rhsRead;

  // Memory backing the accumulator.
  Value accMemIn;
  Value accMemOut;

  // Reconstructed accumulation loop(s) with native-shaped iter_args.
  scf::ForOp slicedAccLoop;
  scf::ForOp slicedInnerAccLoop;

  // An optional epilogue sequence, i.e. a single-user chain of operations that
  // we can safely reconstruct with the native accumulator shape inside the loop
  // nest. The original ops will be deleted.
  SmallVector<Operation *> epilogueOps;

  // Track the original accumulator write to mark it for deletion if it can be
  // fused into the loop nest.
  vector::TransferWriteOp accWrite;
};

// A target-specific function that inspects the given types and shape of a
// candidate contraction, and tries to compute a decomposition strategy encoded
// as the desired register-tiled and native shapes. If successful, the result is
// filled into the `contractRegTileShape` and `contractNativeShape` containers.
using MatchTypesAndShapeFn = std::function<LogicalResult(
    Type inputElemType, Type accumulatorElemType, bool isInVnniLayout,
    ArrayRef<int64_t> contractShape,
    SmallVectorImpl<int64_t> &contractRegTileShape,
    SmallVectorImpl<int64_t> &contractNativeShape)>;
} // anonymous namespace

//----------------------------------------------------------------------------//
// Forward declarations                                                       //
//----------------------------------------------------------------------------//

static void buildMNLoopBody(MLUCandidate &candidate, OpBuilder &b, Location loc,
                            Value ivM, Value ivN);
static SmallVector<Value> buildKLLoopBody(MLUCandidate &candidate, OpBuilder &b,
                                          Location loc, Value ivM, Value ivN,
                                          Value ivK, Value ivL,
                                          ValueRange iterArgs);

//----------------------------------------------------------------------------//
// Utilities                                                                  //
//----------------------------------------------------------------------------//

// Return true if the argument is an all-zero vector.
static bool isZeroVector(Value v) {
  auto constOp = v.getDefiningOp<arith::ConstantOp>();
  if (!constOp)
    return false;
  auto denseAttr = dyn_cast<DenseElementsAttr>(constOp.getValue());
  if (!denseAttr || !denseAttr.isSplat())
    return false;

  return isZeroIntegerOrFloat(denseAttr.getSplatValue<Attribute>());
}

// Return true if given vector.transfer_read/write has a default permutation
// map, no mask and no out-of-bounds check.
static bool isSimpleTransferOp(VectorTransferOpInterface op) {
  return op.getPermutationMap().isMinorIdentity() && !op.getMask() &&
         !op.hasOutOfBoundsDim();
}

// Return true if start and end are in the same block and there are no ops with
// memory effects between them.
static bool noMemoryEffectsBetween(Operation *start, Operation *end) {
  if (start->getBlock() != end->getBlock() || !start->isBeforeInBlock(end))
    return false;

  for (Operation *op = start->getNextNode(); op && op != end;
       op = op->getNextNode()) {
    if (!isMemoryEffectFree(op))
      return false;
  }
  return true;
}

// An operation can be fused into the loop nest if it is free of side-effects
// and its semantics allow it to be reconstructed with a smaller shape. The
// unary op restriction is an implementation limitation that could be relaxed in
// the future.
static bool isFusable(Operation *op) {
  return op->getNumOperands() == 1 && op->getNumResults() == 1 &&
         isa<VectorType>(op->getOperand(0).getType()) && isPure(op) &&
         OpTrait::hasElementwiseMappableTraits(op);
}

// Create a rank-reducing subview of a memref that matches the target vector
// type, e.g. with targetType = vector<64x32xbf16>:
//
//   memref.subview %A[%block_m, %block_k, 0, 0] [1, 1, 64, 32] [1, 1, 1, 1]
//     : memref<?x?x64x32xbf16> to
//       memref<64x32xbf16, strided<[32, 1], offset: ?>>
static Value makeRankReducingSubview(OpBuilder &b, Location loc, Value base,
                                     ValueRange indices,
                                     VectorType targetType) {
  auto *ctx = b.getContext();

  auto baseType = dyn_cast<MemRefType>(base.getType());
  assert(baseType && "base must be a MemRefType");

  int64_t baseRank = baseType.getRank();
  int64_t targetRank = targetType.getRank();
  assert(targetRank <= baseRank && "target shape's rank > memref's rank");

  ArrayRef<int64_t> targetShape = targetType.getShape();

  SmallVector<int64_t> sizesInt(baseType.getRank(), 1);
  copy(targetShape, sizesInt.begin() + baseRank - targetRank);
  SmallVector<int64_t> stridesInt(baseRank, 1);

  auto offsets = getAsOpFoldResult(indices);
  auto sizes = getAsIndexOpFoldResult(ctx, sizesInt);
  auto strides = getAsIndexOpFoldResult(ctx, stridesInt);

  MemRefType rankReducedType = memref::SubViewOp::inferRankReducedResultType(
      targetShape, baseType, offsets, sizes, strides);
  return memref::SubViewOp::create(b, loc, rankReducedType, base, offsets,
                                   sizes, strides);
}

// Slice a 2D vector into smaller tiles of the given native type.
static SmallVector<Value> slice(OpBuilder &b, Location loc, Value value,
                                VectorType nativeType) {
  VectorType regTileType = dyn_cast<VectorType>(value.getType());
  assert(regTileType && "can only slice vector values");
  ArrayRef<int64_t> regTileShape = regTileType.getShape();
  ArrayRef<int64_t> nativeShape = nativeType.getShape();

  assert(regTileShape.size() == 2 && nativeShape.size() == 2 &&
         "Only 2D shapes are supported");

  int64_t regTileM = regTileShape[0];
  int64_t regTileN = regTileShape[1];
  int64_t nativeM = nativeShape[0];
  int64_t nativeN = nativeShape[1];

  SmallVector<Value> result;
  result.reserve((regTileM / nativeM) * (regTileN / nativeN));

  for (int64_t m = 0; m < regTileM; m += nativeM)
    for (int64_t n = 0; n < regTileN; n += nativeN)
      result.push_back(vector::ExtractStridedSliceOp::create(
          b, loc, value, ArrayRef<int64_t>{m, n}, nativeShape,
          ArrayRef<int64_t>{1, 1}));

  return result;
}

// Splice smaller tiles back into a 2D vector of the given register tile type.
static Value splice(OpBuilder &b, Location loc, ValueRange values,
                    VectorType regTileType) {
  auto types = values.getTypes();
  assert(!types.empty() && all_equal(types) &&
         "All values must have the same type");

  VectorType nativeType = dyn_cast<VectorType>(types.front());
  assert(nativeType && "can only splice vector values");

  ArrayRef<int64_t> nativeShape = nativeType.getShape();
  ArrayRef<int64_t> regTileShape = regTileType.getShape();

  assert(nativeShape.size() == 2 && regTileShape.size() == 2 &&
         "Only 2D shapes are supported");

  int64_t nativeM = nativeShape[0];
  int64_t nativeN = nativeShape[1];
  int64_t regTileM = regTileShape[0];
  int64_t regTileN = regTileShape[1];

  assert((regTileM / nativeM) * (regTileN / nativeN) ==
             static_cast<int64_t>(values.size()) &&
         "The number of values must match the number of slices");

  Value result = ub::PoisonOp::create(b, loc, regTileType);

  auto valueIt = values.begin();
  for (int64_t m = 0; m < regTileM; m += nativeM)
    for (int64_t n = 0; n < regTileN; n += nativeN) {
      result = vector::InsertStridedSliceOp::create(b, loc, *valueIt, result,
                                                    ArrayRef<int64_t>{m, n},
                                                    ArrayRef<int64_t>{1, 1});
      ++valueIt;
    }

  return result;
}

static std::optional<SmallVector<int64_t>>
getFromNativeShapeAttr(Operation *op) {
  auto attr = op->getAttrOfType<DenseI64ArrayAttr>(nativeShapeAttrName);
  if (!attr)
    return std::nullopt;
  return SmallVector<int64_t>(attr.asArrayRef());
}

static void setNativeShapeAttr(VectorTransferOpInterface op,
                               VectorType nativeType) {
  if (op.getVectorType() != nativeType)
    op->setAttr(
        nativeShapeAttrName,
        DenseI64ArrayAttr::get(nativeType.getContext(), nativeType.getShape()));
}

//----------------------------------------------------------------------------//
// Pattern match and target shape computation                                 //
//----------------------------------------------------------------------------//

// Establish whether the candidate contraction is a canonical matrix
// multiplication on flat or VNNI-packed vectors. If successful, the discovered
// operand/accumulator types and the extent of the main reduction dimension are
// recorded in the candidate struct.
//
// Example (flat):
//   vector.contract {
//     kind = #vector.kind<add>, indexing_maps = [
//       affine_map<(dm, dn, dk) -> (dm, dk)>,
//       affine_map<(dm, dn, dk) -> (dk, dn)>,
//       affine_map<(dm, dn, dk) -> (dm, dn)>],
//     iterator_types = ["parallel", "parallel", "reduction"],
//   } %lhs, %rhs, %acc : !lhsType, !rhsType into !accType
//
// Example (VNNI-packed):
//   vector.contract {
//     kind = #vector.kind<add>, indexing_maps = [
//       affine_map<(dm, dn, dk, dvnni) -> (dm, dk, dvnni)>,
//       affine_map<(dm, dn, dk, dvnni) -> (dk, dn, dvnni)>,
//       affine_map<(dm, dn, dk, dvnni) -> (dm, dn)>],
//     iterator_types = ["parallel", "parallel", "reduction", "reduction"],
//   } %lhs, %rhs, %acc : !lhsType, !rhsType into !accType
static LogicalResult matchCanonicalMatmul(MLUCandidate &candidate,
                                          PatternRewriter &rewriter) {
  vector::ContractionOp contract = candidate.contract;
  if (!contract.isAddKind())
    return rewriter.notifyMatchFailure(contract,
                                       "not using ADD combining kind");

  VectorType accType = dyn_cast<VectorType>(contract.getAccType());
  if (!accType || accType.getRank() != 2)
    return rewriter.notifyMatchFailure(contract,
                                       "accumulator is not a 2D vector");

  VectorType lhsType = contract.getLhsType();
  VectorType rhsType = contract.getRhsType();
  if (lhsType.getElementType() != rhsType.getElementType())
    return rewriter.notifyMatchFailure(
        contract, "LHS and RHS element types do not match");

  auto iteratorTypes = contract.getIteratorTypesArray();
  auto indexingMaps = contract.getIndexingMapsArray();
  assert(indexingMaps.size() == 3 && "expected 3 indexing maps");
  bool isInVnniLayout = x86::isInVnniLayout(contract, indexingMaps);

  auto par = vector::IteratorType::parallel;
  auto red = vector::IteratorType::reduction;
  auto m = rewriter.getAffineDimExpr(0);
  auto n = rewriter.getAffineDimExpr(1);
  auto k = rewriter.getAffineDimExpr(2);
  auto vnni = rewriter.getAffineDimExpr(3);

  if (!isInVnniLayout) {
    if (!equal(indexingMaps[0].getResults(), ArrayRef{m, k}) ||
        !equal(indexingMaps[1].getResults(), ArrayRef{k, n}) ||
        !equal(indexingMaps[2].getResults(), ArrayRef{m, n}))
      return rewriter.notifyMatchFailure(contract,
                                         "indexing maps are not canonical");

    if (!equal(iteratorTypes, ArrayRef{par, par, red}))
      return rewriter.notifyMatchFailure(contract,
                                         "iterator types are not canonical");
  } else {
    if (!equal(indexingMaps[0].getResults(), ArrayRef{m, k, vnni}) ||
        !equal(indexingMaps[1].getResults(), ArrayRef{k, n, vnni}) ||
        !equal(indexingMaps[2].getResults(), ArrayRef{m, n}))
      return rewriter.notifyMatchFailure(
          contract, "indexing maps are not canonical (VNNI)");

    if (!equal(iteratorTypes, ArrayRef{par, par, red, red}))
      return rewriter.notifyMatchFailure(
          contract, "iterator types are not canonical (VNNI)");
  }

  candidate.isInVnniLayout = isInVnniLayout;
  candidate.accType = accType;
  candidate.lhsType = lhsType;
  candidate.rhsType = rhsType;
  candidate.contractK = lhsType.getShape()[1];

  return success();
}

// Invoke the target-specific hook to compute a tiling and unrolling strategy
// for the contraction, and check that it is consistent and compatible with the
// current capabilities of this pattern. The result is recorded in the
// `*regTileType`, `*nativeType`, and `nativeContractShape` fields of the
// candidate struct.
static LogicalResult
matchTypesAndShape(MLUCandidate &candidate,
                   const MatchTypesAndShapeFn &matchTypesAndShapeForTarget,
                   PatternRewriter &rewriter) {
  vector::ContractionOp contract = candidate.contract;

  Type inpElemType = candidate.lhsType.getElementType();
  Type accElemType = candidate.accType.getElementType();

  // Contraction shape is {m, n, k} or {m, n, k, vnni}.
  ArrayRef<int64_t> rhsShape = candidate.rhsType.getShape();
  ArrayRef<int64_t> lhsShape = candidate.lhsType.getShape();
  SmallVector<int64_t, 4> contractShape = {lhsShape[0], rhsShape[1],
                                           lhsShape[1]};
  if (candidate.isInVnniLayout)
    contractShape.push_back(lhsShape[2]);

  SmallVector<int64_t, 4> contractRegTileShape, contractNativeShape;
  if (failed(matchTypesAndShapeForTarget(
          inpElemType, accElemType, candidate.isInVnniLayout, contractShape,
          contractRegTileShape, contractNativeShape)) ||
      contractRegTileShape.size() < contractShape.size() ||
      contractNativeShape.size() < contractShape.size())
    return rewriter.notifyMatchFailure(
        contract, "no tiling and unrolling strategy found");

  auto maybeTileShapeRatio =
      computeShapeRatio(contractShape, contractRegTileShape);
  auto maybeUnrollShapeRatio =
      computeShapeRatio(contractRegTileShape, contractNativeShape);

  if (!maybeTileShapeRatio || !maybeUnrollShapeRatio)
    return rewriter.notifyMatchFailure(
        contract, "incompatible or inconsistent tiling and unrolling strategy");

  auto isOne = [](int64_t v) { return v == 1; };
  if (all_of(*maybeTileShapeRatio, isOne) &&
      all_of(*maybeUnrollShapeRatio, isOne))
    return rewriter.notifyMatchFailure(
        contract, "contraction is already in native shape");

  if (!all_of(drop_begin(*maybeUnrollShapeRatio, 2), isOne))
    return rewriter.notifyMatchFailure(
        contract, "cannot unroll in the reduction dimensions");

  if (candidate.isInVnniLayout && (maybeTileShapeRatio->back() != 1))
    return rewriter.notifyMatchFailure(contract,
                                       "cannot tile in the VNNI dimension");

  int64_t regTileM = contractRegTileShape[0];
  int64_t regTileN = contractRegTileShape[1];
  int64_t regTileK = contractRegTileShape[2];

  int64_t nativeM = contractNativeShape[0];
  int64_t nativeN = contractNativeShape[1];
  int64_t nativeK = contractNativeShape[2];

  candidate.accRegTileType = VectorType::get({regTileM, regTileN}, accElemType);
  candidate.accNativeType = VectorType::get({nativeM, nativeN}, accElemType);

  auto getOperandType = [&](ArrayRef<int64_t> shape) {
    if (candidate.isInVnniLayout) {
      SmallVector<int64_t, 3> newShape(shape.begin(), shape.end());
      newShape.push_back(contractNativeShape[3]);
      return VectorType::get(newShape, inpElemType);
    }
    return VectorType::get(shape, inpElemType);
  };

  candidate.lhsRegTileType = getOperandType({regTileM, regTileK});
  candidate.rhsRegTileType = getOperandType({regTileK, regTileN});

  candidate.lhsNativeType = getOperandType({nativeM, nativeK});
  candidate.rhsNativeType = getOperandType({nativeK, nativeN});

  candidate.contractNativeShape.append(contractNativeShape.begin(),
                                       contractNativeShape.end());

  return success();
}

// Check constraints on the accumulation loop. We're looking for an index-based
// for-loop with a step of 1 or K, a single accumulator block argument. The body
// shall only contain the transfer_reads for the operands, the contraction and
// the yield operation. This restriction is in place because the pattern
// rebuilds the accumulation loop from scratch with the known operations.
//
// For the operand reads, we require that they have a minor identity permutation
// map, impose no bounds checks and don't carry a mask. In addition, they shall
// use the induction variable as exactly one of their indices. This covers plain
// 2D memrefs as well as block-based layouts.
//
// If all these conditions are met, the loop op, initial value of the
// accumulator and the operand reads are recorded in the candidate struct.
//
// Example:
//   !accType = vector<64x128xf32>
//   !lhsType = vector<64x32xbf16>
//   !rhsType = vector<32x128xbf16>
//   ...
//   %res = scf.for %k = %k_start to %k_end step %c1 iter_args(%acc = %c)
//            -> (!accType) {
//     %a = vector.transfer_read %A[%m, %k, %c0, %c0], %c0_0
//            {in_bounds = [true, true]} : memref<?x?x64x32xbf16>, !lhsType
//     %b = vector.transfer_read %B[%n, %k, %c0, %c0], %c0_0
//            {in_bounds = [true, true]} : memref<?x?x32x128xbf16>, !rhsType
//     %d = vector.contract { ... } %a, %b, %acc
//            : !lhsType, !rhsType into !accType
//     scf.yield %d : !accType
//   }
static LogicalResult matchAccumulationLoop(MLUCandidate &candidate,
                                           PatternRewriter &rewriter) {
  auto &contract = candidate.contract;

  auto accLoop = dyn_cast_if_present<scf::ForOp>(contract->getParentOp());
  if (!accLoop || !accLoop.getInductionVar().getType().isIndex())
    return rewriter.notifyMatchFailure(contract,
                                       "is not in an index-based for-loop");

  if (auto step = getConstantIntValue(accLoop.getStep());
      !step || (*step != 1 && *step != candidate.contractK))
    return rewriter.notifyMatchFailure(contract,
                                       "accumulation loop step is not 1 or K");

  BlockArgument accIterArg = dyn_cast<BlockArgument>(contract.getAcc());
  if (!accIterArg || accIterArg.getOwner() != accLoop.getBody())
    return rewriter.notifyMatchFailure(contract,
                                       "accumulator is not a block argument");

  if (accLoop.getNumRegionIterArgs() != 1 ||
      accLoop.getBody()->getOperations().size() != 4)
    return rewriter.notifyMatchFailure(
        contract, "accumulation loop has additional iter_args or operations");

  if (!contract->getResult(0).hasOneUse())
    return rewriter.notifyMatchFailure(contract,
                                       "result does not have exactly one use");

  Operation *user = *contract->getResult(0).getUsers().begin();
  if (!isa<scf::YieldOp>(user))
    return rewriter.notifyMatchFailure(contract,
                                       "accumulator is not loop-carried");

  Value accInitVal = accLoop.getTiedLoopInit(accIterArg)->get();
  bool accIsZeroInit = isZeroVector(accInitVal);

  auto lhsRead = contract.getLhs().getDefiningOp<vector::TransferReadOp>();
  auto rhsRead = contract.getRhs().getDefiningOp<vector::TransferReadOp>();
  if (!lhsRead || !rhsRead)
    return rewriter.notifyMatchFailure(
        contract, "LHS/RHS are not vector.transfer_read ops");

  auto checkOperandRead = [&](vector::TransferReadOp read, unsigned kVecDim) {
    if (!isSimpleTransferOp(read))
      return rewriter.notifyMatchFailure(
          contract, "operand read has non-identity permutation, mask, or "
                    "out-of-bounds check");

    auto indices = read.getIndices();
    if (candidate.isInVnniLayout && !isZeroInteger(indices.back()))
      return rewriter.notifyMatchFailure(
          contract, "operand read VNNI dimension offset must be zero");

    auto ivIt =
        std::find(indices.begin(), indices.end(), accLoop.getInductionVar());
    if (ivIt == indices.end())
      return rewriter.notifyMatchFailure(
          contract, "operand read does not use loop index");
    if (std::find(ivIt + 1, indices.end(), accLoop.getInductionVar()) !=
        indices.end())
      return rewriter.notifyMatchFailure(
          contract, "operand read uses loop index more than once");

    // The following situation is a limitation in the implementation, so detect
    // and bail out:
    //
    // If the loop index selects a block in a blocked layout, and tiling of the
    // contraction dimension is required, we have to construct a new innermost
    // tiling loop over the result vector's K dimension (called "L-loop" in the
    // transformation later). Now if the operand read has a non-zero offset in
    // that dimension, we would have to insert an addition into the new loop,
    // which currently would prevent application of the nanokernel pattern.
    //
    // Sketch:
    //         non-zero offset in the vector's K dimension
    //        IV used in non-vector dimension,          |
    //                        selects a block           |
    //                                     |            |
    //                                     v            v
    //  vector.transfer_read %A[%block_M, %IV, %c0, %offset_k] ...
    //                        : memref<?x?x?x?xi8>, vector<64x64xi8>
    unsigned firstVecDimPos = read.getLeadingShapedRank();
    unsigned ivPos = std::distance(indices.begin(), ivIt);
    if (ivPos < firstVecDimPos &&
        candidate.contractK > candidate.contractNativeShape[2] &&
        !isZeroInteger(indices[firstVecDimPos + kVecDim]))
      return rewriter.notifyMatchFailure(contract,
                                         "operand read from blocked layout has "
                                         "offset in vector's K dimension");

    return success();
  };

  if (failed(checkOperandRead(lhsRead, /*[m, k] -> kVecDim=*/1)) ||
      failed(checkOperandRead(rhsRead, /*[k, n] -> kVecDim=*/0)))
    return failure();

  candidate.accLoop = accLoop;
  candidate.accIsZeroInit = accIsZeroInit;
  candidate.lhsRead = lhsRead;
  candidate.rhsRead = rhsRead;

  return success();
}

//----------------------------------------------------------------------------//
// Transformation
//----------------------------------------------------------------------------//

// Scan for a single-user chain of operations that can be fused into the loop
// nest, and record it in the candidate struct.
static void discoverEpilogue(MLUCandidate &candidate) {
  Block *block = candidate.accLoop->getBlock();
  Value curRes = candidate.accLoop->getResult(0);
  while (curRes.hasOneUse()) {
    Operation *user = *curRes.getUsers().begin();
    if (user->getBlock() != block || !isFusable(user))
      break;

    candidate.epilogueOps.push_back(user);
    curRes = user->getResult(0);
  }
}

// Ensure that the initial accumulator value can be sliced into register-tile
// shaped vectors. Unless it is zero-initialized, we need it to be backed
// by memory so that the slice can be loaded via a vector.transfer_read inside
// the loop nest.
//
// If the initial value is produced by a simple vector.transfer_read, we can
// simply derive a subview from its base and indices. Otherwise, we fall back to
// allocating a new buffer on stack and store the initial value into it.
static void makeAccInitializationBackedByMemory(MLUCandidate &candidate,
                                                PatternRewriter &rewriter) {
  if (candidate.accIsZeroInit)
    return;

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(candidate.accLoop);
  auto loc = candidate.accLoop.getLoc();

  Value accInit = candidate.accLoop.getInitArgs()[0];
  if (auto accRead = accInit.getDefiningOp<vector::TransferReadOp>();
      accRead && isSimpleTransferOp(accRead) &&
      noMemoryEffectsBetween(accRead, candidate.accLoop)) {
    candidate.accMemIn =
        makeRankReducingSubview(rewriter, loc, accRead.getBase(),
                                accRead.getIndices(), accRead.getVectorType());
    return;
  }

  auto accBufferType = MemRefType::get(candidate.accType.getShape(),
                                       candidate.accType.getElementType());
  candidate.accMemIn = memref::AllocaOp::create(rewriter, loc, accBufferType);

  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  SmallVector<Value, 2> zeroIndices(candidate.accType.getRank(), c0);
  vector::TransferWriteOp::create(rewriter, loc, accInit, candidate.accMemIn,
                                  zeroIndices);
}

// Ensure that slices of the result of the accumulator loop can be stored, so
// again we need it to be backed by memory.
//
// If the only user of the loop result (or the last epilogue operation) is a
// simple vector.transfer_write, and its base and indices are defined before the
// accumulator loop, we can derive a subview. The transfer_write will be deleted
// after building the loop nest, which at that point incorporates its effect.
//
// Otherwise, we fall back to buffering the result and rematerializing it after
// the loop. If we already had a stack allocation for the initial value, we
// reuse it.
static void makeAccResultBackedByMemory(MLUCandidate &candidate,
                                        PatternRewriter &rewriter) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(candidate.accLoop);
  auto loc = candidate.accLoop.getLoc();

  // Final accumulation result after optional epilogue.
  Value accRes = candidate.epilogueOps.empty()
                     ? candidate.accLoop->getResult(0)
                     : candidate.epilogueOps.back()->getResult(0);

  vector::TransferWriteOp accWrite;
  if (accRes.hasOneUse())
    accWrite = dyn_cast<vector::TransferWriteOp>(*accRes.getUsers().begin());

  // Subview case: if the write is present and suitable, create a subview into
  // its base memref and reconstruct the write inside of the loop nest.
  if (accWrite && isSimpleTransferOp(accWrite) &&
      noMemoryEffectsBetween(candidate.accLoop, accWrite)) {

    Value accWriteBase = accWrite.getBase();
    ValueRange accWriteIndices = accWrite.getIndices();

    auto isSafeToUseView = [&]() {
      // A single register tile reads all of its input before writing.
      if (candidate.accIsZeroInit ||
          candidate.accType == candidate.accRegTileType)
        return true;
      auto accMemInView = candidate.accMemIn.getDefiningOp<memref::SubViewOp>();
      if (!accMemInView)
        return true;

      return accMemInView.getSource() == accWriteBase &&
             isEqualConstantIntOrValueArray(accMemInView.getMixedOffsets(),
                                            getAsOpFoldResult(accWriteIndices));
    };

    Block *accLoopBlock = candidate.accLoop->getBlock();
    auto isDefinedBeforeAccLoop = [&](Value v) {
      Operation *defOp = v.getDefiningOp();
      // No need for full dominance check, as we already know that accLoop and
      // accWrite are in the same block.
      return !defOp || defOp->getBlock() != accLoopBlock ||
             defOp->isBeforeInBlock(candidate.accLoop);
    };

    if (isSafeToUseView() && isDefinedBeforeAccLoop(accWriteBase) &&
        all_of(accWriteIndices, isDefinedBeforeAccLoop)) {
      candidate.accMemOut =
          makeRankReducingSubview(rewriter, loc, accWriteBase, accWriteIndices,
                                  accWrite.getVectorType());
      // Mark for deletion.
      candidate.accWrite = accWrite;
      return;
    }
  }

  // Fallback case: Rematerialize the result of the accumulation and epilogue
  // from a temporary buffer after the loop nest. The buffer for the initial
  // value can only be reused if types match (e.g. they wouldn't if the epilogue
  // contains a type conversion).
  VectorType accResType = cast<VectorType>(accRes.getType());
  auto accBufferType =
      MemRefType::get(accResType.getShape(), accResType.getElementType());
  if (!candidate.accIsZeroInit &&
      isa<memref::AllocaOp>(candidate.accMemIn.getDefiningOp()) &&
      candidate.accMemIn.getType() == accBufferType)
    candidate.accMemOut = candidate.accMemIn;
  else
    candidate.accMemOut =
        memref::AllocaOp::create(rewriter, loc, accBufferType);

  rewriter.setInsertionPointAfter(candidate.accLoop);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  SmallVector<Value, 2> zeroIndices(accResType.getRank(), c0);
  auto accRemat = vector::TransferReadOp::create(
      rewriter, loc, accResType, candidate.accMemOut, zeroIndices,
      /*padding=*/std::nullopt);

  rewriter.replaceAllUsesWith(accRes, accRemat);
}

// Create the loop nest for iterating over the M and N dimensions of the
// accumulator. Construction continues in buildMNLoopBody.
static void buildLoopNestForCandidate(MLUCandidate &candidate,
                                      PatternRewriter &rewriter) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(candidate.accLoop);
  auto loc = candidate.accLoop.getLoc();

  ArrayRef<int64_t> accShape = candidate.accType.getShape();
  ArrayRef<int64_t> accRegTileShape = candidate.accRegTileType.getShape();

  auto makeIndexConst = [&](int64_t v) {
    return arith::ConstantIndexOp::create(rewriter, loc, v);
  };

  Value c0 = makeIndexConst(0);
  Value ubM = makeIndexConst(accShape[0]);
  Value stepM = makeIndexConst(accRegTileShape[0]);
  Value ubN = makeIndexConst(accShape[1]);
  Value stepN = makeIndexConst(accRegTileShape[1]);

  scf::ForOp::create(
      rewriter, loc, c0, ubM, stepM, {},
      [&](OpBuilder &b, Location loc, Value ivM, ValueRange iterArgs) {
        scf::ForOp::create(
            b, loc, c0, ubN, stepN, {},
            [&](OpBuilder &b, Location loc, Value ivN, ValueRange iterArgs) {
              buildMNLoopBody(candidate, b, loc, ivM, ivN);
              scf::YieldOp::create(b, loc);
            });
        scf::YieldOp::create(b, loc);
      });
}

// Create the body for M-N-loop nest according to the following scheme:
//
// 1. Load a accRegTileType-shaped slice of the accumulator from memory (or make
//    a zero constant).
// 2. Split the initial value into accNativeType-shaped slices.
// 3. Create the K-loop with the initial value slices as loop-carried arguments,
//    i.e. the iter_args have accNativeType. Tiling along the K-dimension
//    depends on the step:
//     K:  Use the same bounds but smaller steps/more iterations.
//     1:  Nest an additional L-loop to traverse the block in smaller steps.
// 4. -> buildKLLoopBody
// 5. Splice the final value slices back into an accRegTileType-shaped value and
//    write it back to memory.
//
// The accRegTileType-shaped operations are annotated with an attribute in order
// to unroll them with the vector-dialect's unroll patterns.
static void buildMNLoopBody(MLUCandidate &candidate, OpBuilder &b, Location loc,
                            Value ivM, Value ivN) {
  ArrayRef<int64_t> accRegTileShape = candidate.accRegTileType.getShape();

  Value c0 = arith::ConstantIndexOp::create(b, loc, 0);

  SmallVector<OpFoldResult, 2> accViewOffsets = {ivM, ivN};
  SmallVector<OpFoldResult, 2> accViewSizes = {
      b.getI64IntegerAttr(accRegTileShape[0]),
      b.getI64IntegerAttr(accRegTileShape[1])};
  SmallVector<OpFoldResult, 2> accViewStrides = {b.getI64IntegerAttr(1),
                                                 b.getI64IntegerAttr(1)};

  Value accInit;
  if (candidate.accIsZeroInit) {
    accInit = arith::ConstantOp::create(
        b, loc, b.getZeroAttr(candidate.accRegTileType));
  } else {
    Value accViewIn =
        memref::SubViewOp::create(b, loc, candidate.accMemIn, accViewOffsets,
                                  accViewSizes, accViewStrides);
    auto accInitRead = vector::TransferReadOp::create(
        b, loc, candidate.accRegTileType, accViewIn, ValueRange{c0, c0},
        /*padding=*/std::nullopt);
    setNativeShapeAttr(accInitRead, candidate.accNativeType);
    accInit = accInitRead;
  }

  SmallVector<Value> accInitSliced =
      slice(b, loc, accInit, candidate.accNativeType);

  // Iteration space for accumulation loop (nest).
  Value lbK = candidate.accLoop.getLowerBound();
  Value ubK = candidate.accLoop.getUpperBound();
  Value stepK = candidate.accLoop.getStep();
  Value lbL;
  Value ubL;
  Value stepL;

  // If we need to tile the K dimension, the simplest way is to adjust the
  // step to the native K extent. However, if the original accumulation loop
  // uses unit steps, we have to insert an inner loop to handle the tiling
  // explicitly.
  //
  // Note: Using _native_ shape here as we never unroll along the reduction
  // dimension, so the K extents of the register-tile and native shapes match.
  int64_t contractNativeK = candidate.contractNativeShape[2];
  bool needToTileK = candidate.contractK > contractNativeK;
  bool needLLoop = false;
  if (needToTileK) {
    needLLoop = *getConstantIntValue(stepK) % contractNativeK != 0;
    Value cContractNativeK =
        arith::ConstantIndexOp::create(b, loc, contractNativeK);
    if (needLLoop) {
      lbL = c0;
      ubL = arith::ConstantIndexOp::create(b, loc, candidate.contractK);
      stepL = cContractNativeK;
    } else {
      stepK = cContractNativeK;
    }
  }

  candidate.slicedAccLoop = scf::ForOp::create(
      b, loc, lbK, ubK, stepK, accInitSliced,
      [&](OpBuilder &b, Location loc, Value ivK, ValueRange iterArgsK) {
        if (!needLLoop) {
          SmallVector<Value> newIterArgs = buildKLLoopBody(
              candidate, b, loc, ivM, ivN, ivK, /*ivL=*/Value{}, iterArgsK);
          scf::YieldOp::create(b, loc, newIterArgs);
          return;
        }

        candidate.slicedInnerAccLoop = scf::ForOp::create(
            b, loc, lbL, ubL, stepL, iterArgsK,
            [&](OpBuilder &b, Location loc, Value ivL, ValueRange iterArgsL) {
              SmallVector<Value> newIterArgs = buildKLLoopBody(
                  candidate, b, loc, ivM, ivN, ivK, ivL, iterArgsL);
              scf::YieldOp::create(b, loc, newIterArgs);
            });
        scf::YieldOp::create(b, loc, candidate.slicedInnerAccLoop.getResults());
      });

  Value accSpliced = splice(b, loc, candidate.slicedAccLoop.getResults(),
                            candidate.accRegTileType);
  Value accViewOut =
      memref::SubViewOp::create(b, loc, candidate.accMemOut, accViewOffsets,
                                accViewSizes, accViewStrides);

  if (candidate.epilogueOps.empty()) {
    auto accWrite = vector::TransferWriteOp::create(
        b, loc, accSpliced, accViewOut, ValueRange{c0, c0});

    setNativeShapeAttr(accWrite, candidate.accNativeType);
    return;
  }

  // Create native-shape clones of the epilogue operations here manually to
  // control their order: We prefer independent chains of operations and
  // write-back to reduce lifetimes of (potentially large) vector values.
  auto accNativeShape = candidate.accNativeType.getShape();
  for (int64_t m = 0; m < accRegTileShape[0]; m += accNativeShape[0]) {
    for (int64_t n = 0; n < accRegTileShape[1]; n += accNativeShape[1]) {
      Value slice = vector::ExtractStridedSliceOp::create(
          b, loc, accSpliced, ArrayRef<int64_t>{m, n},
          ArrayRef<int64_t>{accNativeShape[0], accNativeShape[1]},
          ArrayRef<int64_t>{1, 1});

      IRMapping mapping;
      mapping.map(candidate.accLoop->getResult(0), slice);
      for (Operation *epiOp : candidate.epilogueOps) {
        assert(isFusable(epiOp) && "Cannot shrink a non-fusable op");
        auto epiType = cast<VectorType>(epiOp->getResult(0).getType());
        Type newType =
            VectorType::get(accNativeShape, epiType.getElementType());
        Operation::CloneOptions opts;
        opts.cloneOperands().withResultTypes(SmallVector<Type>{newType});
        Operation *clonedOp = b.insert(epiOp->clone(mapping, opts));
        mapping.map(epiOp->getResult(0), clonedOp->getResult(0));
      }

      SmallVector<Value> writeIndices{
          arith::ConstantIndexOp::create(b, loc, m),
          arith::ConstantIndexOp::create(b, loc, n)};
      Value epiResult =
          mapping.lookup(candidate.epilogueOps.back()->getResult(0));
      vector::TransferWriteOp::create(b, loc, epiResult, accViewOut,
                                      writeIndices);
    }
  }
}

// Rebuild the accumulation loop with [lhs|rhs]RegTileType-shaped operations,
// replacing the induction variable and taking the offsets from the
// M-N-(L)-loop nest into account. The accumulator iter_args are spliced into a
// accRegTileType-shaped value, and the contraction result is split into
// accNativeType-shaped yield operands. Again, the operations are annotated with
// an attribute for unrolling, after which the splice/split logic will fold away
// completely.
static SmallVector<Value> buildKLLoopBody(MLUCandidate &candidate, OpBuilder &b,
                                          Location loc, Value ivM, Value ivN,
                                          Value ivK, Value ivL,
                                          ValueRange iterArgs) {
  Value accSpliced = splice(b, loc, iterArgs, candidate.accRegTileType);

  SmallVector<Value, 4> lhsIndices = candidate.lhsRead.getIndices();
  SmallVector<Value, 4> rhsIndices = candidate.rhsRead.getIndices();

  Value accLoopIV = candidate.accLoop.getInductionVar();
  replace(lhsIndices, accLoopIV, ivK);
  replace(rhsIndices, accLoopIV, ivK);

  unsigned mPos = lhsIndices.size() - 2 - candidate.isInVnniLayout;
  unsigned nPos = rhsIndices.size() - 1 - candidate.isInVnniLayout;
  lhsIndices[mPos] = arith::AddIOp::create(b, loc, lhsIndices[mPos], ivM);
  rhsIndices[nPos] = arith::AddIOp::create(b, loc, rhsIndices[nPos], ivN);

  if (ivL) {
    unsigned lPosL = lhsIndices.size() - 1 - candidate.isInVnniLayout;
    unsigned lPosR = rhsIndices.size() - 2 - candidate.isInVnniLayout;
    // Checked in matchAccumulationLoop.
    assert(isZeroInteger(lhsIndices[lPosL]) &&
           isZeroInteger(rhsIndices[lPosR]) &&
           "Expected zero offsets for L dimension");
    lhsIndices[lPosL] = ivL;
    rhsIndices[lPosR] = ivL;
  }

  Value lhsView = makeRankReducingSubview(b, loc, candidate.lhsRead.getBase(),
                                          lhsIndices, candidate.lhsRegTileType);
  Value rhsView = makeRankReducingSubview(b, loc, candidate.rhsRead.getBase(),
                                          rhsIndices, candidate.rhsRegTileType);

  SmallVector<Value, 3> zeroIndices(2 + candidate.isInVnniLayout,
                                    arith::ConstantIndexOp::create(b, loc, 0));
  auto lhsRead = vector::TransferReadOp::create(
      b, candidate.lhsRead.getLoc(), candidate.lhsRegTileType, lhsView,
      zeroIndices, /*padding=*/std::nullopt);
  auto rhsRead = vector::TransferReadOp::create(
      b, candidate.rhsRead.getLoc(), candidate.rhsRegTileType, rhsView,
      zeroIndices, /*padding=*/std::nullopt);
  auto contract = vector::ContractionOp::create(
      b, candidate.contract.getLoc(), lhsRead, rhsRead, accSpliced,
      candidate.contract.getIndexingMaps(),
      candidate.contract.getIteratorTypes());

  setNativeShapeAttr(lhsRead, candidate.lhsNativeType);
  setNativeShapeAttr(rhsRead, candidate.rhsNativeType);
  contract->setAttr(nativeShapeAttrName,
                    b.getDenseI64ArrayAttr(candidate.contractNativeShape));

  SmallVector<Value> accSliced =
      slice(b, loc, contract, candidate.accNativeType);
  return accSliced;
}

//----------------------------------------------------------------------------//
// Pattern implementation                                                     //
//----------------------------------------------------------------------------//

namespace {
// Prepares a contraction inside an accumulation loop for the nanokernel
// lowerings.
//
// The pattern determines a register-tile shape for the contraction that can be
// fully unrolled to a target-specific native shape without exceeding the
// target's vector registers or AMX tile registers. It then introduces a loop
// nest to iterate over such register tiles, and applies the vector dialect's
// unroll patterns to produce native-shaped operations that the nanokernel
// patterns can match.
//
// Currently, the match is deliberately strict (see the helpers above):
// The contraction must be a canonical matrix multiplication, have
// target-compatible types and shapes that can be tiled and unrolled cleanly,
// and be embedded in an accumulation loop containing only the operand reads and
// itself. This lets the rewrite regenerate the loop from scratch instead of
// transforming it in place.
struct VectorContractMultiLevelUnroll
    : public OpRewritePattern<vector::ContractionOp> {
  VectorContractMultiLevelUnroll(
      MLIRContext *context,
      const MatchTypesAndShapeFn &matchTypesAndShapeForTarget,
      PatternBenefit benefit = 1)
      : OpRewritePattern<vector::ContractionOp>(context, benefit),
        matchTypesAndShapeForTarget(matchTypesAndShapeForTarget) {}

  LogicalResult matchAndRewrite(vector::ContractionOp contract,
                                PatternRewriter &rewriter) const override {
    // Bail out early if this op is the result of a previous application of the
    // pattern.
    if (contract->hasAttr(nativeShapeAttrName))
      return failure();

    MLUCandidate candidate;
    candidate.contract = contract;
    if (failed(matchCanonicalMatmul(candidate, rewriter)) ||
        failed(matchTypesAndShape(candidate, matchTypesAndShapeForTarget,
                                  rewriter)) ||
        failed(matchAccumulationLoop(candidate, rewriter)))
      return failure();

    discoverEpilogue(candidate);
    makeAccInitializationBackedByMemory(candidate, rewriter);
    makeAccResultBackedByMemory(candidate, rewriter);
    buildLoopNestForCandidate(candidate, rewriter);
    if (candidate.slicedInnerAccLoop)
      moveLoopInvariantCode(candidate.slicedInnerAccLoop);
    moveLoopInvariantCode(candidate.slicedAccLoop);

    // Clean-up replaced ops in reverse order.
    if (candidate.accWrite)
      rewriter.eraseOp(candidate.accWrite);
    for (auto *op : reverse(candidate.epilogueOps))
      rewriter.eraseOp(op);
    rewriter.eraseOp(candidate.accLoop);

    return success();
  }

private:
  MatchTypesAndShapeFn matchTypesAndShapeForTarget;
};
} // namespace

//----------------------------------------------------------------------------//
// Target-specific matchers                                                   //
//----------------------------------------------------------------------------//

// Tiling strategy for AMX tile dot-product: The preferred native layout is
// to keep the accumulator on a 2x2 grid of tile registers, though 1x2 and
// VNNI-prepacked 1x1 and 2x1 configurations are also supported (NB: online
// packing requires two neighboring tiles in the N-dimension).
static LogicalResult
matchTypesAndShapeForAMX(Type inputElemType, Type accumulatorElemType,
                         bool isInVnniLayout, ArrayRef<int64_t> contractShape,
                         SmallVectorImpl<int64_t> &contractRegTileShape,
                         SmallVectorImpl<int64_t> &contractNativeShape) {

  if (!((inputElemType.isBF16() && accumulatorElemType.isF32()) ||
        (inputElemType.isInteger(8) && accumulatorElemType.isInteger(32))))
    return failure();

  int64_t origM = contractShape[0];
  int64_t origN = contractShape[1];

  int64_t regTileM, regTileN, regTileK;
  int64_t nativeM, nativeN, nativeK, vnni;

  vnni = 32 / inputElemType.getIntOrFloatBitWidth();
  nativeM = nativeN = 16;
  nativeK = isInVnniLayout ? 16 : 16 * vnni;

  // Prefer 2x2 tiling if shapes allow. Online packing requires a contract pair
  // in the N-dimension.
  regTileM = origM % (2 * nativeM) == 0 ? 2 * nativeM : nativeM;
  regTileN =
      origN % (2 * nativeN) == 0 || !isInVnniLayout ? 2 * nativeN : nativeN;
  regTileK = nativeK;

  contractRegTileShape.append({regTileM, regTileN, regTileK});
  contractNativeShape.append({nativeM, nativeN, nativeK});
  if (isInVnniLayout) {
    contractRegTileShape.push_back(vnni);
    contractNativeShape.push_back(vnni);
  }

  return success();
}

//----------------------------------------------------------------------------//
// Public interface                                                           //
//----------------------------------------------------------------------------//

void x86::populateVectorContractMultiLevelUnrollForAMXPatterns(
    RewritePatternSet &patterns) {
  patterns.add<VectorContractMultiLevelUnroll>(patterns.getContext(),
                                               matchTypesAndShapeForAMX);
  vector::UnrollVectorOptions nativeUnrollOptions;
  nativeUnrollOptions.setNativeShapeFn(getFromNativeShapeAttr);
  vector::populateVectorUnrollPatterns(patterns, nativeUnrollOptions);
}
