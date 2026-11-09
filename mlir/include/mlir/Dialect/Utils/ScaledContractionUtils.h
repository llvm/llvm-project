//===- ScaledContractionUtils.h - Scaled contraction utilities --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_UTILS_SCALEDCONTRACTIONUTILS_H
#define MLIR_DIALECT_UTILS_SCALEDCONTRACTIONUTILS_H

#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/Interfaces/IndexingMapOpInterface.h"
#include "mlir/Support/LLVM.h"

namespace mlir {

/// Returns the iteration dim and the block size of a scale indexing map result
/// `d` or `d floordiv B` with a positive constant `B`. Dimension scaling `d`
/// has block size 1. Returns std::nullopt for other expressions.
std::optional<std::pair<unsigned, int64_t>>
getScaleDimAndBlockSize(AffineExpr expr);

/// Iteration space of a scaled contraction where block scaled dims are
/// expanded at scaling block boundaries, e.g., `k` with scale map
/// `k floordiv 32` is expanded into `(ko, kb)`. This removes semi-affine scale
/// maps where possible and allows contracting within scaling blocks.
struct ScaledContractionExpansion {
  /// Expanded shape of each original dim. Empty if the dim is not expanded.
  SmallVector<SmallVector<int64_t>> expandedShapes;
  /// Original dim of each new dim.
  SmallVector<unsigned> originalDims;
  /// Indexing maps of the operands in the new iteration space. A uniform scale
  /// is indexed by a constant 0. A block scaled dim which is not expanded keeps
  /// its `floordiv` scale map result.
  SmallVector<AffineMap> maps;
  /// Reassociations reshaping each operand into the new iteration space.
  SmallVector<SmallVector<ReassociationIndices>> reassociations;
  /// Indexing map of the partial results of the contraction within scaling
  /// blocks, i.e., the accumulator dims followed by the reduction dims which
  /// are not contracted. The remaining dims are contracted.
  AffineMap partialResultsMap;
};

/// Computes the iteration space of the scaled contraction `op` with block
/// scaled dims expanded at scaling block boundaries. `scales` are the scale
/// operands of `op` and `acc` is its accumulator, which defines the parallel
/// dims. Dims indexing a dynamically sized operand dim are not expanded.
///
/// Fails if a block scaled reduction dim cannot be expanded or there is no
/// reduction dim left to contract.
FailureOr<ScaledContractionExpansion>
expandScaledContraction(IndexingMapOpInterface op, ArrayRef<OpOperand *> scales,
                        OpOperand *acc);

/// Returns the floating-point type in which a decomposed scaled contraction
/// computes intermediate values. It is at least f32 such that narrow outputs
/// are rounded only once.
FloatType getScaledContractionComputeType(FloatType outType);

} // namespace mlir

#endif // MLIR_DIALECT_UTILS_SCALEDCONTRACTIONUTILS_H
