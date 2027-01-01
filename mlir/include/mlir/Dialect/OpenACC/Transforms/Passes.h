//===- Passes.h - OpenACC Passes Construction and Registration ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_TRANSFORMS_PASSES_H
#define MLIR_DIALECT_OPENACC_TRANSFORMS_PASSES_H

#include "mlir/Dialect/Affine/IR/AffineDialect.h"
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCLaunchPlan.h"
#include "mlir/Dialect/OpenACC/OpenACCParallelPlan.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SetVector.h"

namespace mlir {

namespace func {
class FuncOp;
} // namespace func

namespace acc {

class OpenACCSupport;
} // namespace acc
} // namespace mlir

#define GEN_PASS_DECL
#include "mlir/Dialect/OpenACC/Transforms/Passes.h.inc"

namespace mlir {
namespace acc {
/// Holds information for which integers represent a device type in the runtime.
using TypesForDevice = llvm::SmallSetVector<int64_t, 3>;

//===----------------------------------------------------------------------===//
// ACCSpecializeForDevice patterns
//===----------------------------------------------------------------------===//

/// Populates all patterns for device specialization.
/// In specialized device code (such as specialized acc routine), many ACC
/// operations do not make sense because they are host-side constructs. This
/// function adds patterns to remove or transform them.
/// `theDeviceTypes` hold the device types for which `acc_on_device` should
/// return true.
void populateACCSpecializeForDevicePatterns(
    RewritePatternSet &patterns, const TypesForDevice &theDeviceTypes);

//===----------------------------------------------------------------------===//
// ACCSpecializeForHost patterns
//===----------------------------------------------------------------------===//

/// Populates patterns for converting orphan ACC operations to host.
/// All patterns check that the operation is NOT inside or associated with a
/// compute region before converting.
/// @param enableLoopConversion Whether to convert orphan acc.loop operations.
void populateACCOrphanToHostPatterns(RewritePatternSet &patterns,
                                     OpenACCSupport &accSupport,
                                     bool enableLoopConversion = true);

/// Populates all patterns for host fallback path (when `if` clause evaluates
/// to false). In this mode, ALL ACC operations should be converted or removed.
/// @param enableLoopConversion Whether to convert orphan acc.loop operations.
void populateACCHostFallbackPatterns(RewritePatternSet &patterns,
                                     OpenACCSupport &accSupport,
                                     bool enableLoopConversion = true);

//===----------------------------------------------------------------------===//
// Parallel Dimension Assignment helpers
//===----------------------------------------------------------------------===//

/// Assigns parallel dimensions (`acc.par_dims`) and launch widths
/// (`acc.par_width`) for a single `acc.compute_region`. Returns failure if the
/// parallel plan fails verification.
LogicalResult
assignParallelDims(ComputeRegionOp region, RewriterBase &rewriter,
                   const ParallelPlanOptions &parallelOptions,
                   const LaunchPlanOptions &launchOptions,
                   OpenACCSupport &accSupport,
                   llvm::ArrayRef<GPUParallelDimAttr> withheldDims = {},
                   HostValueHoistFn hoistHostValues = {},
                   LaunchSeedFn seedWidths = {}, bool verifyNesting = true);
} // namespace acc
} // namespace mlir

/// Generate the code for registering conversion passes.
#define GEN_PASS_REGISTRATION
#include "mlir/Dialect/OpenACC/Transforms/Passes.h.inc"

#endif // MLIR_DIALECT_OPENACC_TRANSFORMS_PASSES_H
