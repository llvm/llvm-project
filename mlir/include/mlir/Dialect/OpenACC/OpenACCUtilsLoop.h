//===- OpenACCUtilsLoop.h - OpenACC Loop Utilities --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for converting OpenACC loop operations, and for lifting the CFGs
// of scf.execute_region operations.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_OPENACCUTILSLOOP_H_
#define MLIR_DIALECT_OPENACC_OPENACCUTILSLOOP_H_

#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"

namespace mlir {
class CFGToSCFInterface;

namespace acc {

/// Clone an ACC region into a destination block at the given insertion point.
/// Requires a single-block source region. Maps block arguments and optional
/// result replacement: values in resultsToReplace are replaced with the
/// leading operands of the cloned region's acc.yield (1:1). Erases
/// acc.yield/terminator and merges blocks. Returns all yielded values,
/// including any values not used as replacements, and the insertion point after
/// the clone.
std::pair<llvm::SmallVector<Value>, Block::iterator>
cloneACCRegionInto(Region *src, Block *dest, Block::iterator inlinePoint,
                   IRMapping &mapping, ValueRange resultsToReplace);

/// Wrap a multi-block region in an scf.execute_region.
/// Clones the given region into a new scf.execute_region. Terminators with no
/// successors (i.e., region exit points) are replaced with scf.yield. Use this
/// to convert unstructured control flow (e.g. multiple blocks with branches)
/// into a single SCF region.
/// @param region The region to wrap (cloned into the execute_region; not
/// modified).
/// @param mapping IR mapping for the clone; updated with block and value
/// mappings.
/// @param loc Location for the created execute_region op.
/// @param rewriter RewriterBase for creating and erasing operations.
/// @return The created scf.execute_region operation.
scf::ExecuteRegionOp
wrapMultiBlockRegionWithSCFExecuteRegion(Region &region, IRMapping &mapping,
                                         Location loc, RewriterBase &rewriter);

/// Convert a structured acc.loop to scf.for.
/// The loop arguments are converted to index type. If enableCollapse is true,
/// nested loops are collapsed into a single loop. A multi-block body is wrapped
/// in scf.execute_region, since scf.for has a single-block region.
/// @param loopOp The acc.loop operation to convert (must not be unstructured)
/// @param rewriter RewriterBase for creating operations
/// @param enableCollapse Whether to collapse nested loops into one
/// @return The created scf.for operation or nullptr on creation error.
///         An InFlightDiagnostic is emitted on creation error.
scf::ForOp convertACCLoopToSCFFor(LoopOp loopOp, RewriterBase &rewriter,
                                  bool enableCollapse);

/// Convert acc.loop to scf.parallel.
/// The loop induction variables are converted to index types.
/// @param loopOp The acc.loop operation to convert
/// @param rewriter RewriterBase for creating and erasing operations
/// @return The created scf.parallel operation or nullptr on creation error.
///         An InFlightDiagnostic is emitted on creation error.
scf::ParallelOp convertACCLoopToSCFParallel(LoopOp loopOp,
                                            RewriterBase &rewriter);

/// Convert an unstructured acc.loop to scf.execute_region.
/// @param loopOp The acc.loop operation to convert (must be unstructured)
/// @param rewriter RewriterBase for creating and erasing operations
/// @return The created scf.execute_region operation or nullptr on creation
///         error. An InFlightDiagnostic is emitted on creation error.
scf::ExecuteRegionOp
convertUnstructuredACCLoopToSCFExecuteRegion(LoopOp loopOp,
                                             RewriterBase &rewriter);

/// Lift the CFG of each scf.execute_region nested in an operation to SCF
/// operations, and inline each region that then has a single block into its
/// parent. A region marked no_inline keeps its CFG, but the regions in it are
/// lifted. A region whose CFG transformCFGToSCF does not lift completely keeps
/// its blocks, and a region whose control flow never reaches its end, such as
/// an infinite loop, is lifted but not inlined.
/// @param root The operation whose nested scf.execute_region ops are lifted
/// @param interface The interface that creates the SCF operations, such as
///        ControlFlowToSCFTransformation for a CFG of cf operations. It must
///        not fail, since transformCFGToSCF leaves the IR in an unspecified
///        state when it does.
void liftExecuteRegionCFGs(Operation *root, CFGToSCFInterface &interface);

/// Calculate trip count for a loop: (ub - lb + step) / step.
/// If \p inclusiveUpperbound is false, subtracts 1 from \p ub first.
/// Operands are cast to index type.
Value calculateTripCount(OpBuilder &b, Location loc, Value lb, Value ub,
                         Value step, bool inclusiveUpperbound);

/// Normalize IV uses after converting to normalized loop form (lb=0, step=1).
/// Replaces uses of \p iv with `iv * origStep + origLB`.
void normalizeIVUses(OpBuilder &b, Location loc, Value iv, Value origLB,
                     Value origStep);

/// Record on a collapsed loop how many original loops were folded into it.
void setCollapseCountAttr(Operation *op, uint64_t count);

/// Number of original loops collapsed into op, or 1 when op carries no
/// collapse_count attribute.
uint64_t getCollapseCount(Operation *op);

} // namespace acc
} // namespace mlir

#endif // MLIR_DIALECT_OPENACC_OPENACCUTILSLOOP_H_
