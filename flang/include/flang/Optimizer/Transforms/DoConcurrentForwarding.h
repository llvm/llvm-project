//===-- DoConcurrentForwarding.h -- forward values within an iteration ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_OPTIMIZER_TRANSFORMS_DOCONCURRENTFORWARDING_H
#define FORTRAN_OPTIMIZER_TRANSFORMS_DOCONCURRENTFORWARDING_H

namespace mlir {
class RewriterBase;
} // namespace mlir

namespace fir {
class DoConcurrentOp;

/// Replaces each load in the body of `doConcurrent` whose value is known from
/// earlier in the same iteration with that value.
///
/// In a `do concurrent` loop, a variable with unspecified locality may be
/// defined by several iterations, as long as an iteration that references it
/// has defined it earlier in the same iteration (F2023 11.1.7.5 para 7).
/// When the loop is turned into a parallel loop in which such a variable is
/// shared, e.g. an independent `acc.loop` or an OpenMP worksharing loop, a
/// load in one iteration may see another iteration's store, while the Fortran
/// program can only see its own. Call this before such a conversion so that no
/// iteration reads back a value it stored itself.
void forwardStoredValuesInDoConcurrent(DoConcurrentOp doConcurrent,
                                       mlir::RewriterBase &rewriter);
} // namespace fir

#endif // FORTRAN_OPTIMIZER_TRANSFORMS_DOCONCURRENTFORWARDING_H
