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
class Region;
class RewriterBase;
} // namespace mlir

namespace fir {

/// Replaces each load in `body` whose value is known from earlier in the same
/// iteration with that value. `body` is either:
///   * the region of a `fir.do_concurrent.loop`, or
///   * the body of a loop nest that a `do concurrent` loop has been converted
///     to, e.g. the region of an `omp.loop_nest`.
/// Each execution of `body` is taken to be one iteration of the `do
/// concurrent` loop. The function cannot check where `body` comes from: it is
/// the caller's responsibility to pass only such a region and, for a converted
/// loop nest, one whose executions are exactly the iterations of the original
/// loop.
///
/// In a `do concurrent` loop, a variable with unspecified locality may be
/// defined by several iterations, as long as an iteration that references it
/// has defined it earlier in the same iteration (F2023 11.1.7.5 para 7).
/// When the loop is turned into a parallel loop in which such a variable is
/// shared, e.g. an independent `acc.loop` or an OpenMP worksharing loop, a
/// load in one iteration may see another iteration's store, while the Fortran
/// program can only see its own. Call this before or after such a conversion
/// so that an iteration does not read back a value it stored itself.
///
/// The forwarding is best effort: it removes only the loads whose value it can
/// show was stored or loaded earlier in the same iteration. A load is kept,
/// for example, when an op in between may write the same location, or when
/// the earlier store is in a nested region such as a branch of a `fir.if`.
/// The stores are kept, so iterations may still write such a variable at the
/// same time. That does not change the result of a conforming program: a
/// variable defined by more than one iteration becomes undefined when the
/// loop terminates.
void forwardStoredValuesInDoConcurrent(mlir::Region &body,
                                       mlir::RewriterBase &rewriter);
} // namespace fir

#endif // FORTRAN_OPTIMIZER_TRANSFORMS_DOCONCURRENTFORWARDING_H
