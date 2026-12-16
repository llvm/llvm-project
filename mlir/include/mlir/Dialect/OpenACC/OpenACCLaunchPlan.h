//===- OpenACCLaunchPlan.h - OpenACC launch width planning ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Options and results for sizing the launch widths of an acc.compute_region
// from the acc.par_dims already written on its loops. The default planner
// builds the width values; the caller writes the acc.par_width operands and the
// loop attributes the plan concludes about.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_OPENACCLAUNCHPLAN_H_
#define MLIR_DIALECT_OPENACC_OPENACCLAUNCHPLAN_H_

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <array>
#include <cstdint>
#include <limits>
#include <utility>

namespace mlir {
class RewriterBase;

namespace acc {
/// A value per GPU dimension. Thread dimensions size blockDim, block dimensions
/// size gridDim.
struct GPUDimWidths {
  std::array<int64_t, 3> widths;

  int64_t operator[](gpu::Dimension dim) const {
    return widths[static_cast<unsigned>(dim)];
  }
};

/// Properties of the GPU the launch runs on. The defaults stay within the
/// limits of every target the planner launches on. A tighter target replaces
/// them.
struct LaunchTargetLimits {
  /// Threads that execute in lockstep.
  int64_t subgroupSize = 32;
  /// Cap on each block width (gridDim).
  GPUDimWidths maxBlockWidths = {
      {std::numeric_limits<int32_t>::max(), 65535, 65535}};
  /// Cap on each thread width (blockDim).
  GPUDimWidths maxThreadWidths = {{1024, 1024, 64}};
  /// Shared memory budget per thread block in bytes.
  int64_t maxSharedMemoryBytes = 48 * 1024;
  /// Maximum per-thread local/stack allocation size in bytes before static
  /// private allocations fall back to global memory.
  int64_t maxPrivateLocalBytes = 16 * 1024;
};

/// Options for the default launch planner.
struct LaunchPlanOptions {
  /// Set the width of every dimension that has no given width to 1.
  bool serializeUnsizedDims = false;

  /// Replace a given thread-x width with the default two-dimension width for a
  /// non-seq routine call. When false, a given width stands.
  bool overrideRoutineThreadX = true;

  /// Grid width of a loop whose trip count is not known and that has no other
  /// size: a positive width, a negative value to leave the grid size to the
  /// runtime, or zero for defaultBlockWidth. Regions inside
  /// `acc.kernel_environment` use any nonzero value; other regions use only a
  /// positive value.
  int64_t fallbackGridDim = -1;

  /// Thread count a block is sized to when one thread width is given and
  /// another is filled in, and when widths are rounded to a subgroup multiple.
  int64_t preferredThreadsPerBlock = 128;
  /// Thread count a block is cut down to when its thread widths multiply past
  /// it.
  int64_t maxThreadsPerBlock = 1024;

  /// Thread widths (blockDim) used for a width the source does not give,
  /// indexed by how many thread dimensions the block uses.
  std::array<GPUDimWidths, 3> defaultThreadWidths = {{
      /*ThreadX*/ {{128, 1, 1}},
      /*ThreadX, ThreadY*/ {{32, 4, 1}},
      /*ThreadX, ThreadY, ThreadZ*/ {{64, 2, 4}},
  }};

  /// Block width used when the trip count is not known and fallbackGridDim
  /// does not apply, and for a gang routine call.
  int64_t defaultBlockWidth = 1000;

  /// Largest gridDim.x the planner sizes from a trip count for lightweight
  /// loops, block reductions, and regions with potentially grid-scaled private
  /// allocations. The hardware allows far more, but blocks past this number
  /// are only queued and each pays block scheduling, so the grid-stride loop
  /// covers the rest instead. Heavy non-reduction loops without potentially
  /// grid-scaled private allocations bypass this cap and use the hardware
  /// gridDim.x limit. Zero or less leaves the hardware limit for all loops.
  int64_t preferredMaxBlocksX = 65535;

  /// Minimum unique-array streaming bytes per block in one pass for a flat
  /// loop without inner sequential loops or calls to be classified as heavy.
  static constexpr uint64_t heavyLoopMinBytesPerBlock = 8192;

  /// Properties of the target the launch runs on.
  LaunchTargetLimits targetLimits;
};

/// Launch widths for one compute region. Null entries are unused dimensions.
/// planDefaultLaunch builds the width values. Everything it concludes about the
/// loops themselves is reported here for the caller to write.
struct LaunchPlan {
  /// Threads per block, indexed by gpu::Dimension. Sizes blockDim.
  llvm::SmallVector<Value> threadWidths;
  /// Blocks per grid, indexed by gpu::Dimension. Sizes gridDim.
  llvm::SmallVector<Value> blockWidths;
  /// Every dimension a loop or a routine call in the region uses.
  llvm::SmallVector<GPUParallelDimAttr> collectedParDims;
  /// Dimensions in use that the region has no launch operand for yet. The
  /// caller adds one acc.par_width for each, using the width sized here.
  llvm::SmallVector<GPUParallelDimAttr> extraParDims;
  /// Loops whose own trip count sized their grid dimension, so the grid-stride
  /// step covers it and each lane runs at most one iteration. A caller that
  /// replaces this planner owes its consumers the same conclusion.
  llvm::SmallVector<scf::ParallelOp> gridCoversTripCountLoops;
  /// Launch dimensions no loop or routine uses, paired with the width they
  /// came in with. The planner sets each of these to 1: every such dimension
  /// under a descriptive mapping, and otherwise only a withheld one.
  llvm::SmallVector<std::pair<GPUParallelDimAttr, Value>> unusedLaunchDims;
  /// Thread widths the planner replaced, as (dimension, (chosenWidth,
  /// replacedValue)) in the order they were chosen.
  llvm::SmallVector<std::pair<GPUParallelDimAttr, std::pair<int64_t, Value>>>
      adjustedThreadWidths;
};

/// Seeds widths that come from outside the region, called once the dimensions
/// in use are known and before any width is sized. The sizing treats a seeded
/// width as given and sizes the rest around it.
using LaunchSeedFn = llvm::function_ref<void(LaunchPlan &)>;

/// Hoists host copies of the in-region values that \p bound reads, so the host
/// can compute the trip count of a loop before the region runs. Each kernel
/// value that has a host copy is recorded in \p hostValues. An empty function
/// hoists nothing; the trip count then sizes the grid only from values that
/// need no memory read.
using HostValueHoistFn = llvm::function_ref<void(
    RewriterBase &rewriter, ComputeRegionOp region, Value bound,
    llvm::DenseMap<Value, Value> &hostValues)>;

/// Size the launch for \p region and build its width values. The loops must
/// already carry their final acc.par_dims, which is what the widths are chosen
/// from. \p withheldDims lists the dimensions the level planner withheld in the
/// nest; the launch planner pins them to a width of one whatever the mapping.
LaunchPlan planDefaultLaunch(ComputeRegionOp region, RewriterBase &rewriter,
                             const LaunchPlanOptions &options,
                             llvm::ArrayRef<GPUParallelDimAttr> withheldDims,
                             HostValueHoistFn hoistHostValues = {},
                             LaunchSeedFn seedWidths = {});
} // namespace acc
} // namespace mlir

#endif // MLIR_DIALECT_OPENACC_OPENACCLAUNCHPLAN_H_
