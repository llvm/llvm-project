//===- X86Utils.h - X86 Utilities -------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_X86_UTILS_X86UTILS_H_
#define MLIR_DIALECT_X86_UTILS_X86UTILS_H_

#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include <cstdint>
#include <optional>
#include <string>

namespace mlir {
class AffineMap;
class Operation;

namespace scf {
class ForOp;
} // namespace scf

namespace x86 {
// Return true if the operation is in VNNI layout.
// Optionally, the check can be constrained to a specific VNNI blocking factor.
bool isInVnniLayout(Operation *op, llvm::ArrayRef<AffineMap> indexingMaps,
                    std::optional<unsigned> blockingFactor = std::nullopt);

// Recursively follows single-use values through scf.yield operations
// and returns the first non-yield user result in the contraction chain.
Value contractionUsersAfterYield(Value v);

// Returns true if the operation is a zero splat vector constant.
bool isZeroVectorConstant(Operation *op);

// Return true if any of the values is a masked or out-of-bounds transfer_read,
// which can't be replaced by a load.
bool hasMaskedOrOutOfBoundsRead(ArrayRef<Value> values);

// Returns the position of `loop`'s induction variable among the offsets of
// the subview read by `operand` (a vector.transfer_read or vector.load), or
// std::nullopt if the read is not from a subview or the IV is not an offset.
std::optional<unsigned> getIndexPosition(Value operand, scf::ForOp loop);

// Returns the dims of `type` that are neither unit nor the 16-wide tile size.
SmallVector<int64_t> getNonTileNonUnitDims(VectorType type);

// Checks that the contraction result has a single-use chain and that the
// contraction operates on 16x16 tiles whose only other non-unit operand dim is
// `kDim` (none if `kDim` is 16).
LogicalResult validateContractTiles(vector::ContractionOp contractOp,
                                    int64_t kDim);

// Collects the scf.for loops enclosing `contractOp` into `loops`, innermost
// first, up to the one in `resultBlock` or the outermost one. Fails if there is
// no such loop.
LogicalResult getReductionLoops(Operation *contractOp, Block *resultBlock,
                                SmallVectorImpl<scf::ForOp> &loops);

// Returns the memref and indices of an unmasked, in-bounds 16x16 tile access
// (transfer_read/write, load or store) with unit-stride rows, or std::nullopt.
std::optional<std::pair<Value, SmallVector<Value>>>
getTileAccess(Operation *op);

// Returns the memref read by a vector.transfer_read/vector.load operand, or
// null.
Value getReadSourceMemref(Value operand);

// Clones `srcOp`, the source of the memref read by `operand`, mapping its
// offsets on the loop IVs to `ivOuterLoop` and `ivInnerLoop`. Returns its
// result as is if it has no operands, e.g., memref.get_global.
Value cloneOperandSource(OpBuilder &builder, Operation *srcOp, Value operand,
                         scf::ForOp outerLoop, Value ivOuterLoop,
                         scf::ForOp innerLoop, Value ivInnerLoop);

// Creates `size` zero 16x16 AMX tiles of `opType` before `loop`.
SmallVector<Value> createTileZeros(OpBuilder &builder, Location loc,
                                   Type opType, scf::ForOp loop, int64_t size);

// Replaces the end of the result chain of `contractOp` with `value`, reshaped
// to its vector type.
void replaceContractResult(RewriterBase &rewriter, Location loc,
                           vector::ContractionOp contractOp, Value value);

// Replaces `resultChainEnd`, the end of a contraction result chain, with
// `value`, reshaped to its vector type.
void replaceContractResult(RewriterBase &rewriter, Location loc,
                           Value resultChainEnd, Value value);

// Returns true if two contraction ops form a valid pair for VNNI packing.
// It verifies that both contractions share the appropriate operand, read from
// the same source buffer, and use constant indices that differ by 8 or 16.
bool validatePairVectorContract(vector::ContractionOp contractOp,
                                vector::ContractionOp pairContOp,
                                bool rhsHasMultipleNonUnitDims,
                                int64_t nonUnitDimValue);

// Walks backward from a value to find its originating vector read-like op
// (vector.transfer_read or vector.load), following scf.for iter-args but
// stopping at layout-transforming ops; returns the read op or nullptr.
Operation *traceToVectorReadLikeParentOperation(Value v);

// Recursively traces a value to find a downstream vector write-like op
// (vector.transfer_write or vector.store), crossing scf.for/yield but
// stopping at layout-altering ops. Returns nullptr if no vector writer/store
// ops or there are multiple users.
Operation *traceToVectorWriteLikeUserOperation(Value v);

// Packs the accumulators of two flat BF16 vector.contraction ops into a
// VNNI-packed layout and replaces the original accumulators to enable post-read
// packing transformations.
LogicalResult shuffleAfterReadLikeOp(PatternRewriter &rewriter, Operation *opA,
                                     Operation *opB,
                                     vector::ContractionOp contractA,
                                     vector::ContractionOp contractB,
                                     int64_t nonUnitDimAcc, VectorType accTy);

// Shuffles vectors produced by vector.contraction ops into a flat layout
// before they are written to memory.
LogicalResult shuffleBeforeWriteLikeOp(PatternRewriter &rewriter,
                                       Value contractARes, Value contractBRes,
                                       int64_t nonUnitDimAcc, VectorType accTy);
} // namespace x86
} // namespace mlir

#endif // MLIR_DIALECT_X86_UTILS_X86UTILS_H_
