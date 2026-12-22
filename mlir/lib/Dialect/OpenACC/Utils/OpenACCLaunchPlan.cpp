//===- OpenACCLaunchPlan.cpp - OpenACC launch width planning --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/OpenACCLaunchPlan.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/OpenACC/OpenACCParMapping.h"
#include "mlir/Dialect/OpenACC/OpenACCUtils.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsType.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <optional>

#define DEBUG_TYPE "acc-launch-plan"

using namespace mlir;

namespace mlir {
namespace acc {
namespace {
/// State shared by the sizing steps of one compute region.
struct PlanningContext {
  RewriterBase &rewriter;
  ComputeRegionOp region;
  const LaunchPlanOptions &options;
  HostValueHoistFn hoistHostValues;
  LaunchPlan &launch;
};

/// Returns true if \p region is launched through the OpenACC runtime
/// (enclosed in an acc.kernel_environment).
bool hasACCRuntimeLaunch(ComputeRegionOp region) {
  return static_cast<bool>(region->getParentOfType<KernelEnvironmentOp>());
}

/// Returns true if \p op has no effects on addressable memory resources
/// (non-addressable resources do not access pointer-based memory and do not
/// block host cloning).
bool isEffectivelyMemoryFree(Operation *op) {
  if (isMemoryEffectFree(op))
    return true;
  std::optional<SmallVector<MemoryEffects::EffectInstance>> effects =
      getEffectsRecursively(op);
  if (!effects)
    return false;
  return llvm::all_of(*effects, [](const MemoryEffects::EffectInstance &e) {
    SideEffects::Resource *res = e.getResource();
    return res && !res->isAddressable();
  });
}

/// Returns true if \p value may hold a device-only address that cannot be
/// dereferenced on the host.
bool isDeviceOnlyValue(Value value) {
  return isInDeviceMemoryValue(value) ||
         isa_and_nonnull<NoCreateOp>(value.getDefiningOp());
}

/// Width of thread dimension \p dim for a block that uses \p numThreadDims
/// thread dimensions.
Value getDefaultThreadWidth(Location loc, RewriterBase &rewriter,
                            const LaunchPlanOptions &options,
                            unsigned numThreadDims, gpu::Dimension dim) {
  return arith::ConstantIndexOp::create(
      rewriter, loc, options.defaultThreadWidths[numThreadDims - 1][dim]);
}

Value getMinSizeOfParDim(Location loc, RewriterBase &rewriter) {
  return arith::ConstantIndexOp::create(rewriter, loc, 1);
}

Value getMaxBlockSize(Location loc, RewriterBase &rewriter,
                      const LaunchPlanOptions &options) {
  return arith::ConstantIndexOp::create(rewriter, loc,
                                        options.maxThreadsPerBlock);
}

Value getTargetBlockSize(Location loc, RewriterBase &rewriter,
                         const LaunchPlanOptions &options) {
  return arith::ConstantIndexOp::create(rewriter, loc,
                                        options.preferredThreadsPerBlock);
}

Value getDefaultSizeGrid(Location loc, RewriterBase &rewriter,
                         const LaunchPlanOptions &options) {
  return arith::ConstantIndexOp::create(rewriter, loc,
                                        options.defaultBlockWidth);
}

// Helper function to assign dimension values.
Value *getDimLoc(const GPUParallelDimAttr &parDim,
                 SmallVector<Value> &threadWidths,
                 SmallVector<Value> &blockWidths) {
  if (parDim.isThreadX())
    return &threadWidths[0];
  if (parDim.isThreadY())
    return &threadWidths[1];
  if (parDim.isThreadZ())
    return &threadWidths[2];
  if (parDim.isBlockX())
    return &blockWidths[0];
  if (parDim.isBlockY())
    return &blockWidths[1];
  if (parDim.isBlockZ())
    return &blockWidths[2];
  llvm_unreachable("Invalid parallel dimension attribute");
}

void arrayConfigFromKernelLaunch(ArrayRef<Value> launchArgs,
                                 SmallVector<Value> &threadWidths,
                                 SmallVector<Value> &blockWidths,
                                 RewriterBase &rewriter) {
  Value zeroConst = arith::ConstantIndexOp::create(
      rewriter, rewriter.getInsertionPoint()->getLoc(), 0);
  for (Value launchArg : launchArgs) {
    auto setDimFromParWidth = [&](GPUParallelDimAttr parDim, Value dimValue) {
      if (parDim.isSeq())
        return;
      Value *dimLoc = getDimLoc(parDim, threadWidths, blockWidths);
      // Happens when the par width is null.
      if (dimValue)
        *dimLoc = dimValue;
      else
        *dimLoc = zeroConst;
    };
    if (auto parWidthOp = launchArg.getDefiningOp<ParWidthOp>())
      setDimFromParWidth(parWidthOp.getParDim(), parWidthOp.getLaunchArg());
  }
}

void arrayConfigFromExtraDims(ArrayRef<GPUParallelDimAttr> parDims,
                              SmallVector<Value> &threadWidths,
                              SmallVector<Value> &blockWidths,
                              RewriterBase &rewriter) {
  Value zeroConst = arith::ConstantIndexOp::create(
      rewriter, rewriter.getInsertionPoint()->getLoc(), 0);
  for (GPUParallelDimAttr parDim : parDims) {
    if (parDim.isSeq())
      continue;
    Value *dimLoc = getDimLoc(parDim, threadWidths, blockWidths);
    *dimLoc = zeroConst;
  }
}

bool dimSizeIsZero(Value dim) {
  assert(dim && "value should exist");
  // The dimension has a value, but it is not a constant, which means that
  // the size of that dimension is dynamically assigned.
  auto constSize = dim.getDefiningOp<arith::ConstantIndexOp>();
  return constSize && constSize.value() == 0;
}

// Clone the computation of \p value in \p computeRegion at the insertion point
// of \p rewriter, outside the kernel. \p mapping holds the host values of the
// in-kernel values already hoisted, and a compute region argument stands for
// its operand. Returns null when the computation reads memory, or depends on a
// value only the kernel has, such as an induction variable.
Value cloneOnHost(RewriterBase &rewriter, Value value,
                  ComputeRegionOp computeRegion, IRMapping &mapping) {
  if (Value mapped = mapping.lookupOrNull(value))
    return mapped;
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    Value operand;
    if (blockArg.getOwner()->getParentOp() == computeRegion)
      operand = computeRegion.getOperand(blockArg);
    // The launch geometry is computed on the host, so it cannot be derived
    // from an address that is only valid on the device.
    if (!operand || isDeviceOnlyValue(operand))
      return Value();
    mapping.map(value, operand);
    return operand;
  }
  Operation *def = value.getDefiningOp();
  if (!computeRegion->isAncestor(def))
    return value;
  if (def->getNumRegions() != 0 || !isEffectivelyMemoryFree(def))
    return Value();
  for (Value operand : def->getOperands()) {
    if (!cloneOnHost(rewriter, operand, computeRegion, mapping))
      return Value();
  }
  Operation *clone = rewriter.clone(*def, mapping);
  return clone->getResult(cast<OpResult>(value).getResultNumber());
}

// Helper function to prepare loop and get trip count.
Value prepareLoopAndGetTripCount(PlanningContext &ctx, scf::ParallelOp loop) {
  assert(loop.getUpperBound().size() == 1 && "uncollapsed loop");
  Value ub = loop.getUpperBound()[0];

  LLVM_DEBUG(llvm::dbgs() << "prepareLoopAndGetTripCount: " << loop.getLoc()
                          << "\n");
  LLVM_DEBUG(llvm::dbgs() << "ub: " << ub << "\n");

  // The trip count only sizes the launch, so the host may compute it from
  // values that differ from the ones the kernel reads.
  DenseMap<Value, Value> hostValues;
  if (ctx.hoistHostValues)
    ctx.hoistHostValues(ctx.rewriter, ctx.region, ub, hostValues);
  IRMapping mapping;
  for (auto [kernelValue, hostValue] : hostValues)
    mapping.map(kernelValue, hostValue);

  // Returning null value in case the trip count cannot be calculated before
  // the kernel.
  ub = cloneOnHost(ctx.rewriter, ub, ctx.region, mapping);
  if (!ub)
    return Value{};

  // Note you cannot simply use the UB because if the loop is normalized
  // because if UB < 0, then the trip count is 0.
  RewriterBase &rewriter = ctx.rewriter;
  Value zero = arith::ConstantIndexOp::create(rewriter, loop->getLoc(), 0);
  Value ubLessThanZero = rewriter.createOrFold<arith::CmpIOp>(
      loop->getLoc(), arith::CmpIPredicate::slt, ub, zero);
  Value tripCount = rewriter.createOrFold<arith::SelectOp>(
      loop->getLoc(), ubLessThanZero, zero, ub);
  return tripCount;
}

void setNotGivenDimsToOne(Location loc, RewriterBase &rewriter,
                          SmallVector<Value> &blockWidths,
                          SmallVector<Value> &threadWidths) {
  auto replaceZeroWithOne = [&](Value &dim) {
    if (dim) {
      if (auto constOp = dim.getDefiningOp<arith::ConstantIndexOp>()) {
        if (constOp.value() == 0)
          dim = getMinSizeOfParDim(loc, rewriter);
      }
    }
  };
  for (int i = 0; i < 3; i++) {
    replaceZeroWithOne(threadWidths[i]);
    replaceZeroWithOne(blockWidths[i]);
  }
}

// Records the width \p chosenWidth the planner gave thread dimension \p dim
// when it replaces the width \p replaced that the region already carried.
void recordAdjustedThreadWidth(PlanningContext &ctx, GPUParallelDimAttr dim,
                               int64_t chosenWidth, Value replaced) {
  if (!replaced)
    return;
  if (auto constOp = replaced.getDefiningOp<arith::ConstantIndexOp>())
    if (constOp.value() == chosenWidth)
      return;
  ctx.launch.adjustedThreadWidths.emplace_back(
      dim, std::make_pair(chosenWidth, replaced));
}

/// Returns the routine that a function with an acc routine attribute stands
/// for, or null when no routine is recorded.
RoutineOp getRoutineOpForAccRoutineFunction(FunctionOpInterface funcOp,
                                            const SymbolTable &symTab) {
  if (isSpecializedAccRoutine(funcOp)) {
    SpecializedRoutineAttr attr =
        funcOp->getDiscardableAttrOfType<SpecializedRoutineAttr>(
            getSpecializedRoutineAttrName());
    return symTab.lookup<RoutineOp>(attr.getRoutine().getLeafReference());
  }
  RoutineInfoAttr routineInfo =
      funcOp->getDiscardableAttrOfType<RoutineInfoAttr>(
          getRoutineInfoAttrName());
  if (!routineInfo || routineInfo.getAccRoutines().empty())
    return nullptr;
  return symTab.lookup<RoutineOp>(
      routineInfo.getAccRoutines().front().getLeafReference());
}

/// Returns the acc routine that \p callOp calls, or null when the callee is not
/// an acc routine.
RoutineOp getACCRoutineFromCall(CallOpInterface callOp) {
  std::optional<CallInterfaceCallable> callee = callOp.getCallableForCallee();
  if (!callee)
    return nullptr;
  SymbolRefAttr calleeSymbolRef = dyn_cast<SymbolRefAttr>(*callee);
  if (!calleeSymbolRef)
    return nullptr;
  ModuleOp moduleOp = callOp->getParentOfType<ModuleOp>();
  if (!moduleOp)
    return nullptr;
  SymbolTable symTab(moduleOp);
  auto funcOp =
      symTab.lookup<FunctionOpInterface>(calleeSymbolRef.getLeafReference());
  if (!funcOp)
    return nullptr;
  if (!isAccRoutine(funcOp) && !isSpecializedAccRoutine(funcOp))
    return nullptr;
  return getRoutineOpForAccRoutineFunction(funcOp, symTab);
}

void parDimConfigForRoutine(PlanningContext &ctx, Location loc,
                            RoutineOp routine, SmallVector<Value> &blockWidths,
                            SmallVector<Value> &threadWidths) {
  RewriterBase &rewriter = ctx.rewriter;
  const LaunchPlanOptions &options = ctx.options;
  auto *mctx = rewriter.getContext();
  static DefaultACCToGPUMappingPolicy policy;
  GPUParallelDimAttr dim = getAccRoutineParDim(routine, mctx, policy);
  // No change is needed if routine is seq.
  if (dim.isSeq())
    return;
  // If not sequential, set threadX to the default two-dimension width when
  // overriding is enabled (default), or when no usable existing width is set.
  if (options.overrideRoutineThread || !threadWidths[0] ||
      dimSizeIsZero(threadWidths[0])) {
    Value replacedThreadX;
    if (threadWidths[0] && !dimSizeIsZero(threadWidths[0]))
      replacedThreadX = threadWidths[0];
    threadWidths[0] =
        getDefaultThreadWidth(loc, rewriter, options,
                              /*numThreadDims=*/2, gpu::Dimension::x);
    recordAdjustedThreadWidth(ctx, GPUParallelDimAttr::threadXDim(mctx),
                              options.defaultThreadWidths[1][gpu::Dimension::x],
                              replacedThreadX);
  }

  if (dim.isThreadY() && (options.overrideRoutineThread || !threadWidths[1] ||
                          dimSizeIsZero(threadWidths[1]))) {
    // If it is threadY, set threadY to the default two-dimension width.
    Value replacedThreadY;
    if (threadWidths[1] && !dimSizeIsZero(threadWidths[1]))
      replacedThreadY = threadWidths[1];
    threadWidths[1] =
        getDefaultThreadWidth(loc, rewriter, options,
                              /*numThreadDims=*/2, gpu::Dimension::y);
    recordAdjustedThreadWidth(ctx, GPUParallelDimAttr::threadYDim(mctx),
                              options.defaultThreadWidths[1][gpu::Dimension::y],
                              replacedThreadY);
  } else if (dim.isBlockX()) {
    // If it is block level, also set threadY and blockX to their defaults if
    // they do not have values already.
    if (!threadWidths[1] || dimSizeIsZero(threadWidths[1])) {
      threadWidths[1] =
          getDefaultThreadWidth(loc, rewriter, options,
                                /*numThreadDims=*/2, gpu::Dimension::y);
    }
    if (!blockWidths[0] || dimSizeIsZero(blockWidths[0]))
      blockWidths[0] = getDefaultSizeGrid(loc, rewriter, options);
  }
}

void handleACCRoutine(PlanningContext &ctx, Location loc,
                      SmallVector<Value> &blockWidths,
                      SmallVector<Value> &threadWidths) {
  SmallVector<RoutineOp> routinesInKernel;
  ctx.region.walk([&routinesInKernel](CallOpInterface callOp) {
    if (RoutineOp routine = getACCRoutineFromCall(callOp))
      routinesInKernel.push_back(routine);
  });
  for (RoutineOp routine : routinesInKernel) {
    parDimConfigForRoutine(ctx, loc, routine, blockWidths, threadWidths);
  }
}

void adjustBlockSize(PlanningContext &ctx, Location loc,
                     SmallVector<Value> &threadWidths) {
  RewriterBase &rewriter = ctx.rewriter;
  MLIRContext *mctx = rewriter.getContext();
  const LaunchPlanOptions &options = ctx.options;
  int threadXSize = 1;
  int threadYSize = 1;
  Value givenThreadX = threadWidths[0];
  Value givenThreadY = threadWidths[1];

  // Extract constant values from threadWidths if available.
  if (threadWidths[0]) {
    std::optional<int64_t> constVal = getConstantIntValue(threadWidths[0]);
    if (!constVal)
      return;
    threadXSize = *constVal;
  }
  if (threadWidths[1]) {
    std::optional<int64_t> constVal = getConstantIntValue(threadWidths[1]);
    if (!constVal)
      return;
    threadYSize = *constVal;
  }

  // At this point, block size is a known, static int.
  int blockSize = threadXSize * threadYSize;
  int maxBlockSize =
      *getConstantIntValue(getMaxBlockSize(loc, rewriter, options));
  int targetBlockSize = options.preferredThreadsPerBlock;
  int warpSize = options.targetLimits.subgroupSize;

  // Early return if block size is already valid (within limits and multiple of
  // 32) or is 1.
  if ((blockSize <= maxBlockSize && blockSize % warpSize == 0) ||
      blockSize == 1)
    return;

  // Set threadX length to maxBlockSize if block size exceeds limit.
  if (blockSize > maxBlockSize) {
    threadWidths[0] = getMaxBlockSize(loc, rewriter, options);
    threadWidths[1] = getMinSizeOfParDim(loc, rewriter);
    recordAdjustedThreadWidth(ctx, GPUParallelDimAttr::threadXDim(mctx),
                              maxBlockSize, givenThreadX);
    recordAdjustedThreadWidth(ctx, GPUParallelDimAttr::threadYDim(mctx), 1,
                              givenThreadY);
    return;
  }

  // Set to default 2D block dim X if block size is too small.
  if (blockSize < warpSize) {
    // A worker-only block already fits in one subgroup with the workers as its
    // lanes. Widening ThreadX would only add lanes that redo the same work.
    if (threadXSize == 1 && threadYSize > 1)
      return;
    threadWidths[0] =
        getDefaultThreadWidth(loc, rewriter, options,
                              /*numThreadDims=*/2, gpu::Dimension::x);
    recordAdjustedThreadWidth(ctx, GPUParallelDimAttr::threadXDim(mctx),
                              options.defaultThreadWidths[1][gpu::Dimension::x],
                              givenThreadX);
    return;
  }

  // Adjust dimensions to be multiples of the subgroup size. Round up the
  // larger dimension to the next multiple, then adjust the other to maintain
  // the target thread count, unless the smaller one is 1.
  if (threadXSize > threadYSize) {
    threadXSize = ((threadXSize + (warpSize - 1)) / warpSize) * warpSize;
    threadYSize = threadYSize == 1 ? 1 : targetBlockSize / threadXSize;
  } else {
    threadYSize = ((threadYSize + (warpSize - 1)) / warpSize) * warpSize;
    threadXSize = threadXSize == 1 ? 1 : targetBlockSize / threadYSize;
  }

  threadWidths[0] = arith::ConstantIndexOp::create(rewriter, loc, threadXSize);
  threadWidths[1] = arith::ConstantIndexOp::create(rewriter, loc, threadYSize);
  recordAdjustedThreadWidth(ctx, GPUParallelDimAttr::threadXDim(mctx),
                            threadXSize, givenThreadX);
  recordAdjustedThreadWidth(ctx, GPUParallelDimAttr::threadYDim(mctx),
                            threadYSize, givenThreadY);
}

// Calculating block dimension sizes when there is parallelization in block Z.
// Heuristic for setting block dimensions in the 3D case: if any of blockX,
// blockY, and blockZ are not specified, use default values: 64, 2, 4.
// 1. blockX = min(1024, blockX).
// 2. blockY = min(ceil(1024/blockX), blockY).
// 3. blockZ = min(ceil(1024/(blockX*blockY)), blockZ).
void get3DBlockConfig(Location loc, RewriterBase &rewriter,
                      SmallVector<Value> &threadWidths,
                      const LaunchPlanOptions &options) {
  Value maxBlockSize = getMaxBlockSize(loc, rewriter, options);

  if (threadWidths[0]) {                  // parallelization at block x
    if (dimSizeIsZero(threadWidths[0])) { // size of block x not given
      threadWidths[0] =
          getDefaultThreadWidth(loc, rewriter, options,
                                /*numThreadDims=*/3, gpu::Dimension::x);
    }
    threadWidths[0] = rewriter.createOrFold<arith::MinUIOp>(
        loc, threadWidths[0], maxBlockSize);
  } else { // no parallelization on block x
    threadWidths[0] = getMinSizeOfParDim(loc, rewriter);
  }

  if (threadWidths[1]) {                  // parallelization at block y
    if (dimSizeIsZero(threadWidths[1])) { // size of block y not given
      threadWidths[1] =
          getDefaultThreadWidth(loc, rewriter, options,
                                /*numThreadDims=*/3, gpu::Dimension::y);
    }
    Value maxBlockY = rewriter.createOrFold<arith::CeilDivSIOp>(
        loc, maxBlockSize, threadWidths[0]);
    threadWidths[1] =
        rewriter.createOrFold<arith::MinUIOp>(loc, threadWidths[1], maxBlockY);
  } else { // no parallelization on block y
    threadWidths[1] = getMinSizeOfParDim(loc, rewriter);
  }

  if (threadWidths[2]) {                  // parallelization at block z
    if (dimSizeIsZero(threadWidths[2])) { // size block z not given
      threadWidths[2] =
          getDefaultThreadWidth(loc, rewriter, options,
                                /*numThreadDims=*/3, gpu::Dimension::z);
    }
    Value blockProductXY = rewriter.createOrFold<arith::MulIOp>(
        loc, threadWidths[0], threadWidths[1]);
    Value maxBlockZ = rewriter.createOrFold<arith::CeilDivSIOp>(
        loc, maxBlockSize, blockProductXY);
    threadWidths[2] =
        rewriter.createOrFold<arith::MinUIOp>(loc, threadWidths[2], maxBlockZ);
  } else {
    threadWidths[2] = getMinSizeOfParDim(loc, rewriter);
  }
}

void get1D2DBlockConfig(Location loc, RewriterBase &rewriter,
                        SmallVector<Value> &threadWidths,
                        const LaunchPlanOptions &options) {
  // If we have threadX parallelism.
  if (threadWidths[0]) {
    if (dimSizeIsZero(threadWidths[0])) { // if threadX size is not given
      if (!threadWidths[1]) {             // no threadY parallelism
        threadWidths[0] =
            getDefaultThreadWidth(loc, rewriter, options,
                                  /*numThreadDims=*/1, gpu::Dimension::x);
      } else if (dimSizeIsZero(threadWidths[1])) { // threadY parallelism, but
                                                   // no threadY size
        threadWidths[0] =
            getDefaultThreadWidth(loc, rewriter, options,
                                  /*numThreadDims=*/2, gpu::Dimension::x);
        threadWidths[1] =
            getDefaultThreadWidth(loc, rewriter, options,
                                  /*numThreadDims=*/2, gpu::Dimension::y);
      } else { // threadY parallelism and threadY has a size.
        Value blockSizeVal = getTargetBlockSize(loc, rewriter, options);
        // Can be computed at compile time.
        if (auto constVal =
                threadWidths[1].getDefiningOp<arith::ConstantIndexOp>()) {
          int threadYInt = constVal.value();
          int max1DblockInt =
              blockSizeVal.getDefiningOp<arith::ConstantIndexOp>().value();
          int threadXInt = max1DblockInt / threadYInt;
          threadXInt = threadXInt == 0 ? 1 : threadXInt;
          threadWidths[0] =
              arith::ConstantIndexOp::create(rewriter, loc, threadXInt);
        } else {
          threadWidths[0] = rewriter.createOrFold<arith::CeilDivUIOp>(
              loc, blockSizeVal, threadWidths[1]);
        }
      }
    } else { // threadX size is given.
      if (threadWidths[1] && dimSizeIsZero(threadWidths[1])) {
        Value blockSizeVal = getTargetBlockSize(loc, rewriter, options);
        // Can be computed at compile time.
        if (auto constVal =
                threadWidths[0].getDefiningOp<arith::ConstantIndexOp>()) {
          int threadXInt = constVal.value();
          int max1DblockInt =
              blockSizeVal.getDefiningOp<arith::ConstantIndexOp>().value();
          int threadYInt = max1DblockInt / threadXInt;
          threadYInt = threadYInt == 0 ? 1 : threadYInt;
          threadWidths[1] =
              arith::ConstantIndexOp::create(rewriter, loc, threadYInt);
        } else {
          threadWidths[1] = rewriter.createOrFold<arith::CeilDivUIOp>(
              loc, blockSizeVal, threadWidths[0]);
        }
      }
    }
  } else { // no threadX parallelism
    if (threadWidths[1] &&
        dimSizeIsZero(threadWidths[1])) { // threadY does not have a size
      threadWidths[1] =
          getDefaultThreadWidth(loc, rewriter, options,
                                /*numThreadDims=*/2, gpu::Dimension::y);
    }
  }
}

void getBlockConfig(PlanningContext &ctx, Location loc,
                    SmallVector<Value> &threadWidths) {
  if (!threadWidths[2]) {
    get1D2DBlockConfig(loc, ctx.rewriter, threadWidths, ctx.options);
    adjustBlockSize(ctx, loc, threadWidths);
  } else {
    get3DBlockConfig(loc, ctx.rewriter, threadWidths, ctx.options);
  }
}

// For block reductions with a dedicated inner thread_x loop, shrink thread_x to
// that loop's trip count when it is below the default 128-wide block. Round
// compile-time widths up to the next power of two for shuffle. Do not apply to
// multi-dim loops (e.g. collapsed block_x+thread_y+thread_x) — those keep the
// normal 2D block defaults.
int64_t clampThreadXForReduction(int64_t trip, int64_t maxBlock) {
  int64_t width = std::max<int64_t>(trip, 1);
  width = std::min(width, maxBlock);
  width =
      static_cast<int64_t>(llvm::PowerOf2Ceil(static_cast<uint64_t>(width)));
  return std::min(width, maxBlock);
}

bool parallelHasBlockX(scf::ParallelOp op) {
  GPUParallelDimsAttr parDims = getParDimsAttr(op);
  return parDims && llvm::any_of(parDims.getArray(), [](GPUParallelDimAttr d) {
           return d.isBlockX();
         });
}

bool isPureThreadXLoop(scf::ParallelOp op) {
  GPUParallelDimsAttr parDims = getParDimsAttr(op);
  return parDims && op.getNumLoops() == 1 && parDims.getArray().size() == 1 &&
         parDims.getArray()[0].isThreadX();
}

// Infer thread_x from a pure vector loop nested under a block_x parent.
// Walk the compute region so an unrelated top-level thread_x sibling cannot
// win over the reduction-carrying nest, and so inference still works when the
// parallelLoop handle passed to parDimConfig is the innermost parallel.
Value getThreadXFromTripCount(PlanningContext &ctx, Location loc,
                              SmallVector<Value> &threadWidths) {
  RewriterBase &rewriter = ctx.rewriter;
  Value inferredWidth;
  if (threadWidths[0] && !dimSizeIsZero(threadWidths[0]))
    return inferredWidth;
  Value maxBlock =
      getDefaultThreadWidth(loc, rewriter, ctx.options,
                            /*numThreadDims=*/1, gpu::Dimension::x);
  std::optional<int64_t> maxConst = getConstantIntValue(maxBlock);

  auto inferFromThreadX = [&](scf::ParallelOp nestedLoop) {
    // Prefer a folded constant from normalized loop bounds so we can round up
    // to a power of two for shuffle. prepareLoopAndGetTripCount returns a
    // select, which getConstantIntValue cannot fold.
    std::optional<int64_t> lbConst =
        getConstantIntValue(nestedLoop.getLowerBound()[0]);
    std::optional<int64_t> ubConst =
        getConstantIntValue(nestedLoop.getUpperBound()[0]);
    std::optional<int64_t> stepConst =
        getConstantIntValue(nestedLoop.getStep()[0]);
    if (maxConst && lbConst && ubConst && stepConst && *lbConst == 0 &&
        *stepConst == 1) {
      inferredWidth = arith::ConstantIndexOp::create(
          rewriter, loc,
          clampThreadXForReduction(std::max<int64_t>(*ubConst, 0), *maxConst));
      return;
    }

    Value tripCount = prepareLoopAndGetTripCount(ctx, nestedLoop);
    if (!tripCount)
      return;
    Value clampedTripCount = rewriter.createOrFold<arith::MaxUIOp>(
        loc, tripCount, getMinSizeOfParDim(loc, rewriter));
    inferredWidth =
        rewriter.createOrFold<arith::MinUIOp>(loc, clampedTripCount, maxBlock);
  };

  ctx.region.walk([&](scf::ParallelOp blockLoop) {
    if (inferredWidth || !parallelHasBlockX(blockLoop))
      return;
    blockLoop.walk([&](scf::ParallelOp nestedLoop) {
      if (inferredWidth || nestedLoop == blockLoop ||
          !isPureThreadXLoop(nestedLoop))
        return;
      // Require a block_x ancestor so sibling vector loops outside the block
      // nest cannot supply the trip count.
      auto parent = nestedLoop->getParentOfType<scf::ParallelOp>();
      if (!parent || !parallelHasBlockX(parent))
        return;
      inferFromThreadX(nestedLoop);
    });
  });
  return inferredWidth;
}

// Returns true when an scf.parallel mapped to a block dimension carries a
// reduction result. Implicit scalar reductions (such as an accumulator updated
// inside a parallel loop) are mapped this way. Any block dimension counts: the
// partials are per block on whichever grid dimension the loop uses.
bool hasBlockParallelReduction(ComputeRegionOp computeRegion) {
  return computeRegion
      .walk([&](scf::ParallelOp op) {
        if (op.getNumReductions() == 0)
          return WalkResult::advance();
        GPUParallelDimsAttr parDims = getParDimsAttr(op);
        if (parDims &&
            llvm::any_of(parDims.getArray(), [](GPUParallelDimAttr dim) {
              return dim.isAnyBlock();
            })) {
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      })
      .wasInterrupted();
}

// Returns true when the compute region accumulates a reduction across blocks.
// Array reductions have no scf.parallel reduction result, so both checks apply.
bool hasBlockReduction(ComputeRegionOp computeRegion) {
  auto isReductionCopyin = [](Value operand) {
    auto copyInOp = operand.getDefiningOp<CopyinOp>();
    if (!copyInOp)
      return false;
    std::optional<DataClause> dataClause = getDataClause(copyInOp);
    return dataClause && *dataClause == DataClause::acc_reduction;
  };
  if (llvm::any_of(computeRegion.getInputArgs(), isReductionCopyin))
    return true;
  if (auto kernelEnv = computeRegion->getParentOfType<KernelEnvironmentOp>()) {
    if (llvm::any_of(kernelEnv.getDataClauseOperands(), isReductionCopyin))
      return true;
  }
  if (auto dataOp = computeRegion->getParentOfType<DataOp>()) {
    if (llvm::any_of(dataOp.getDataClauseOperands(), isReductionCopyin))
      return true;
  }
  return hasBlockParallelReduction(computeRegion);
}

bool isAddressableEffect(const MemoryEffects::EffectInstance &effect) {
  SideEffects::Resource *res = effect.getResource();
  return !res || res->isAddressable();
}

bool parallelHasThreadX(scf::ParallelOp op) {
  GPUParallelDimsAttr parDims = getParDimsAttr(op);
  return parDims && llvm::any_of(parDims.getArray(), [](GPUParallelDimAttr d) {
           return d.isThreadX();
         });
}

bool isInThreadXLoop(Operation *op, ComputeRegionOp computeRegion) {
  for (auto loop = op->getParentOfType<scf::ParallelOp>();
       loop && computeRegion->isProperAncestor(loop);
       loop = loop->getParentOfType<scf::ParallelOp>()) {
    if (parallelHasThreadX(loop))
      return true;
  }
  return false;
}

// Return true if \p op allocates stack/automatic storage (e.g. memref.alloca,
// llvm.alloca) via MemoryEffectOpInterface.
bool isAutomaticAllocation(Operation *op) {
  auto memEffectOp = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffectOp)
    return false;
  SmallVector<MemoryEffects::EffectInstance> effects;
  memEffectOp.getEffects(effects);
  return llvm::any_of(effects, [](const MemoryEffects::EffectInstance &effect) {
    return isa<MemoryEffects::Allocate>(effect.getEffect()) &&
           isAddressableEffect(effect) && effect.getValue() &&
           isa_and_nonnull<SideEffects::AutomaticAllocationScopeResource>(
               effect.getResource());
  });
}

// Return true if \p computeRegion contains an allocation that may be lowered
// to grid-scaled global private memory (gang/worker/vector private). Small
// static thread_x allocas (< maxPrivateLocalBytes) lower to per-thread stack,
// and small gang/worker allocas (< maxSharedMemoryBytes total) fit in shared
// memory.
bool hasPotentiallyGlobalPrivateAlloc(ComputeRegionOp computeRegion,
                                      const LaunchTargetLimits &targetLimits) {
  if (llvm::any_of(computeRegion.getInputArgs(),
                   [](Value v) { return isa<PrivateType>(v.getType()); }))
    return true;

  ModuleOp module = computeRegion->getParentOfType<ModuleOp>();
  std::optional<DataLayout> dl = module ? getDataLayout(module) : std::nullopt;
  uint64_t nonThreadXStaticBytes = 0;
  bool foundGlobalPrivate = false;

  computeRegion.walk([&](Operation *op) -> WalkResult {
    if (isa<PrivatizeOp>(op)) {
      foundGlobalPrivate = true;
      return WalkResult::interrupt();
    }

    auto memEffectOp = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memEffectOp)
      return WalkResult::advance();

    SmallVector<MemoryEffects::EffectInstance> effects;
    memEffectOp.getEffects(effects);
    for (const auto &effect : effects) {
      if (!isa<MemoryEffects::Allocate>(effect.getEffect()) ||
          !isAddressableEffect(effect))
        continue;
      Value allocVal = effect.getValue();
      if (!allocVal)
        continue;
      // Non-automatic allocations (e.g. memref.alloc, acc.alloc) may allocate
      // grid-scaled global memory.
      if (!isa_and_nonnull<SideEffects::AutomaticAllocationScopeResource>(
              effect.getResource())) {
        foundGlobalPrivate = true;
        return WalkResult::interrupt();
      }

      Type allocType = allocVal.getType();
      if (!module || !dl || !isa<ShapedType, MappableType>(allocType)) {
        foundGlobalPrivate = true;
        return WalkResult::interrupt();
      }
      std::optional<TypeSizeAndAlignment> sizeAndAlign =
          getTypeSizeAndAlignment(allocType, module, *dl, /*support=*/nullptr,
                                  allocVal);
      if (!sizeAndAlign || sizeAndAlign->first.isScalable()) {
        foundGlobalPrivate = true;
        return WalkResult::interrupt();
      }
      uint64_t bytes = sizeAndAlign->first.getFixedValue();
      if (isInThreadXLoop(op, computeRegion)) {
        if (targetLimits.maxPrivateLocalBytes <= 0 ||
            bytes >= static_cast<uint64_t>(targetLimits.maxPrivateLocalBytes)) {
          foundGlobalPrivate = true;
          return WalkResult::interrupt();
        }
      } else {
        if (targetLimits.maxSharedMemoryBytes <= 0) {
          foundGlobalPrivate = true;
          return WalkResult::interrupt();
        }
        uint64_t maxShared =
            static_cast<uint64_t>(targetLimits.maxSharedMemoryBytes);
        if (bytes >= maxShared || nonThreadXStaticBytes >= maxShared - bytes) {
          foundGlobalPrivate = true;
          return WalkResult::interrupt();
        }
        nonThreadXStaticBytes += bytes;
      }
    }
    return WalkResult::advance();
  });

  return foundGlobalPrivate;
}

Value stripMemoryBase(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    Value next;
    if (auto entity = dyn_cast<PartialEntityAccessOpInterface>(def))
      next = entity.getBaseEntity();
    else if (auto view = dyn_cast<ViewLikeOpInterface>(def))
      next = view.getViewSource();
    if (!next || next == v)
      break;
    v = next;
  }
  return v;
}

// Estimate unique-array streaming bytes per iteration of \p loop across
// distinct non-alloca base addresses (counted at most once for loads and once
// for stores). Returns std::nullopt when \p loop contains a sequential inner
// loop or call, signalling that one pass per block already carries enough work
// not to be CTA-launch-rate bound.
std::optional<uint64_t> estimateLoopStreamBytes(scf::ParallelOp loop,
                                                ComputeRegionOp computeRegion) {
  ModuleOp module = computeRegion->getParentOfType<ModuleOp>();
  std::optional<DataLayout> dl = module ? getDataLayout(module) : std::nullopt;
  SmallPtrSet<Value, 16> loadedBases;
  SmallPtrSet<Value, 16> storedBases;
  uint64_t uniqueStreamBytes = 0;
  bool isHeavy = false;

  auto recordMemAccess = [&](Value mem, Type elemType, bool isStore) {
    if (!module || !dl)
      return;
    Value base = stripMemoryBase(mem);
    if (Operation *def = base.getDefiningOp()) {
      if (isAutomaticAllocation(def))
        return;
    }
    auto &seen = isStore ? storedBases : loadedBases;
    if (!seen.insert(base).second)
      return;
    std::optional<TypeSizeAndAlignment> sizeAndAlign;
    if (elemType)
      sizeAndAlign = getTypeSizeAndAlignment(elemType, module, *dl);
    if (!sizeAndAlign && isa<MappableType>(mem.getType()) &&
        !isa<ShapedType>(mem.getType())) {
      sizeAndAlign = getTypeSizeAndAlignment(mem.getType(), module, *dl,
                                             /*support=*/nullptr, mem);
    }
    if (sizeAndAlign && !sizeAndAlign->first.isScalable())
      uniqueStreamBytes += sizeAndAlign->first.getFixedValue();
  };

  loop.getBody()->walk([&](Operation *op) -> WalkResult {
    if (isa<scf::ForOp, scf::WhileOp, CallOpInterface>(op)) {
      isHeavy = true;
      return WalkResult::interrupt();
    }
    if (auto nestedPar = dyn_cast<scf::ParallelOp>(op)) {
      GPUParallelDimsAttr parDims = getParDimsAttr(nestedPar);
      if (!parDims || hasSeqParDims(nestedPar)) {
        isHeavy = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }
    auto memEffectOp = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memEffectOp)
      return WalkResult::advance();
    SmallVector<MemoryEffects::EffectInstance> effects;
    memEffectOp.getEffects(effects);
    for (const auto &effect : effects) {
      if (!isAddressableEffect(effect))
        continue;
      bool isRead = isa<MemoryEffects::Read>(effect.getEffect());
      bool isWrite = isa<MemoryEffects::Write>(effect.getEffect());
      if (!isRead && !isWrite)
        continue;
      Value mem = effect.getValue();
      if (!mem)
        continue;
      Type elemType;
      if (auto ptrLike = dyn_cast<PointerLikeType>(mem.getType()))
        elemType = ptrLike.getElementType();
      else if (auto shaped = dyn_cast<ShapedType>(mem.getType()))
        elemType = shaped.getElementType();
      if (!elemType && isRead && op->getNumResults() == 1)
        elemType = op->getResult(0).getType();
      recordMemAccess(mem, elemType, /*isStore=*/isWrite);
    }
    return WalkResult::advance();
  });

  if (isHeavy)
    return std::nullopt;
  return std::max<uint64_t>(uniqueStreamBytes, 4);
}

std::optional<int64_t>
getConstantTotalBlockThreads(ArrayRef<Value> threadWidths) {
  int64_t total = 1;
  for (unsigned i = 0; i < 3 && i < threadWidths.size(); ++i) {
    if (!threadWidths[i])
      continue;
    std::optional<int64_t> val = getConstantIntValue(threadWidths[i]);
    if (!val || *val <= 0)
      return std::nullopt;
    total *= *val;
  }
  return total;
}

// Return true when one pass per block of \p loop carries enough work not to be
// CTA-launch-rate bound: either it contains an inner sequential loop or call,
// or its single-pass unique-array streaming volume is at least
// heavyLoopMinBytesPerBlock.
bool isHeavyBlockXLoop(scf::ParallelOp loop, ArrayRef<Value> threadWidths,
                       ComputeRegionOp computeRegion) {
  std::optional<uint64_t> streamBytes =
      estimateLoopStreamBytes(loop, computeRegion);
  if (!streamBytes)
    return true;
  std::optional<int64_t> constTotalThreads =
      getConstantTotalBlockThreads(threadWidths);
  if (!constTotalThreads)
    return false;
  return *streamBytes >=
         llvm::divideCeil(LaunchPlanOptions::heavyLoopMinBytesPerBlock,
                          static_cast<uint64_t>(*constTotalThreads));
}

int64_t getMaxGridDimSizeValue(GPUParallelDimAttr parDim, scf::ParallelOp loop,
                               ArrayRef<Value> threadWidths,
                               ComputeRegionOp computeRegion,
                               const LaunchPlanOptions &options) {
  if (parDim.isBlockX()) {
    // A block reduction accumulates across the grid, so BlockX is clamped to
    // the smaller BlockY cap instead of its own. Heavy non-reduction loops
    // without potentially grid-scaled private allocations bypass
    // preferredMaxBlocksX and use the hardware gridDim.x limit.
    bool isReduction = hasBlockReduction(computeRegion);
    int64_t maxBlockX =
        isReduction ? options.targetLimits.maxBlockWidths[gpu::Dimension::y]
                    : options.targetLimits.maxBlockWidths[gpu::Dimension::x];
    if (options.preferredMaxBlocksX > 0) {
      bool uncapHeavyLoop =
          !isReduction &&
          !hasPotentiallyGlobalPrivateAlloc(computeRegion,
                                            options.targetLimits) &&
          isHeavyBlockXLoop(loop, threadWidths, computeRegion);
      if (!uncapHeavyLoop)
        maxBlockX = std::min(maxBlockX, options.preferredMaxBlocksX);
    }
    LLVM_DEBUG(llvm::dbgs() << "max block x: " << maxBlockX << "\n");
    return maxBlockX;
  }
  if (parDim.isBlockY())
    return options.targetLimits.maxBlockWidths[gpu::Dimension::y];
  if (parDim.isBlockZ())
    return options.targetLimits.maxBlockWidths[gpu::Dimension::z];
  llvm_unreachable("expected grid parallel dimension");
}

// Only BlockX without a block reduction qualifies, and only when the launched
// grid is not statically known to be smaller than the uncapped grid (leaving
// several iterations per lane). A runtime grid size is assumed to cover the
// trip count so runtime unrolling stays disabled on the grid-stride loop.
// Callers record a true result on the loop.
bool gridCoversTripCount(GPUParallelDimsAttr pDimsAttr,
                         GPUParallelDimAttr parDim,
                         ComputeRegionOp computeRegion,
                         Value uncappedGridDimSize, Value launchedGridDimSize) {
  if (!parDim.isBlockX() || hasBlockReduction(computeRegion))
    return false;
  auto uncapped = getConstantIntValue(uncappedGridDimSize);
  auto launched = getConstantIntValue(launchedGridDimSize);
  if (uncapped && launched && *launched < *uncapped)
    return false;
  // A loop spread over several grid dimensions gets each of them sized to its
  // full trip count, so the argument above does not carry over.
  auto isGridDim = [](GPUParallelDimAttr dim) {
    return dim.isBlockX() || dim.isBlockY() || dim.isBlockZ();
  };
  return llvm::count_if(pDimsAttr.getArray(), isGridDim) == 1;
}

/// The product of the thread widths used by the thread dimensions of \p
/// parallelDim: the number of threads one block runs for that loop nest.
Value getBlockUsedDimSize(Location loc, RewriterBase &rewriter,
                          GPUParallelDimsAttr parallelDim,
                          SmallVector<Value> &threadWidths,
                          SmallVector<Value> &blockWidths) {
  Value size = arith::ConstantIndexOp::create(rewriter, loc, 1);
  for (GPUParallelDimAttr pardim : parallelDim.getArray()) {
    if (pardim.isThreadX() || pardim.isThreadY() || pardim.isThreadZ()) {
      Value *dimValue = getDimLoc(pardim, threadWidths, blockWidths);
      size = rewriter.createOrFold<arith::MulIOp>(loc, size, *dimValue);
    }
  }
  return size;
}

// Compute the grid configuration for the given compute region.
//
// The `loop` parameter is the outermost parallel loop in the nest. This
// function traverses all nested loops and, for each loop parallelized at a grid
// level, determines the grid dimension size by dividing the trip count by the
// corresponding block dimension size that are used for parallelizing the loop
// (trip_count / block_dim). Note that different loops in the nest can be
// parallelized in different block levels.
void getGridConfig(PlanningContext &ctx, Location loc,
                   SmallVector<Value> &blockWidths,
                   SmallVector<Value> &threadWidths, scf::ParallelOp loop,
                   SmallVector<scf::ParallelOp> &gridCoversTripCountLoops) {
  RewriterBase &rewriter = ctx.rewriter;
  const LaunchPlanOptions &options = ctx.options;
  loop.walk([&](scf::ParallelOp op) {
    GPUParallelDimsAttr pDimsAttr = getParDimsAttr(op);
    if (!pDimsAttr)
      return;
    for (GPUParallelDimAttr pardim : pDimsAttr.getArray()) {
      // Not a block level.
      if (!pardim.isBlockX() && !pardim.isBlockY() && !pardim.isBlockZ())
        continue;
      Value *gridDimLoc = getDimLoc(pardim, threadWidths, blockWidths);
      // Block size is given.
      if (!dimSizeIsZero(*gridDimLoc))
        continue;
      Value tripCount = prepareLoopAndGetTripCount(ctx, op);
      if (!tripCount) {
        LLVM_DEBUG(llvm::dbgs()
                   << "grid size (" << pardim << ") at " << ctx.region.getLoc()
                   << ": unknown trip count\n");
        // Only the OpenACC runtime can size the grid at launch.
        bool useFallback =
            (hasACCRuntimeLaunch(ctx.region) && options.fallbackGridDim != 0) ||
            options.fallbackGridDim > 0;
        if (useFallback) {
          if (options.fallbackGridDim < 0) {
            LLVM_DEBUG(llvm::dbgs()
                       << "trip count cannot be computed, grid size is left "
                          "to the runtime\n");
          } else {
            LLVM_DEBUG(llvm::dbgs()
                       << "trip count cannot be computed, using the "
                          "fallback grid size\n");
          }
          (*gridDimLoc) = arith::ConstantIndexOp::create(
              rewriter, loc, options.fallbackGridDim);
        } else {
          LLVM_DEBUG(llvm::dbgs() << "trip count cannot be computed, using "
                                     "default grid size\n");
          (*gridDimLoc) = getDefaultSizeGrid(loc, rewriter, options);
        }
        continue;
      }
      std::optional<int64_t> chunkSize = getChunkSize(op);
      Value blockSize = getBlockUsedDimSize(loc, rewriter, pDimsAttr,
                                            threadWidths, blockWidths);
      Value divisor = blockSize;
      if (chunkSize) {
        int64_t chunk = *chunkSize;
        if (chunk <= 0)
          chunk = 1;
        Value chunkSizeVal =
            arith::ConstantIndexOp::create(rewriter, loc, chunk);
        divisor =
            rewriter.createOrFold<arith::MulIOp>(loc, blockSize, chunkSizeVal);
      }
      Value gridDimSize =
          rewriter.createOrFold<arith::CeilDivUIOp>(loc, tripCount, divisor);
      gridDimSize = rewriter.createOrFold<arith::MaxUIOp>(
          loc, gridDimSize, getMinSizeOfParDim(loc, rewriter));
      Value maxGridDimSize = arith::ConstantIndexOp::create(
          rewriter, loc,
          getMaxGridDimSizeValue(pardim, op, threadWidths, ctx.region,
                                 options));
      Value cappedGridDimSize = rewriter.createOrFold<arith::MinUIOp>(
          loc, gridDimSize, maxGridDimSize);
      (*gridDimLoc) = cappedGridDimSize;
      LLVM_DEBUG({
        llvm::dbgs() << "grid size (" << pardim << ") at "
                     << ctx.region.getLoc() << ": ";
        if (auto cst = getConstantIntValue(cappedGridDimSize))
          llvm::dbgs() << *cst << "\n";
        else
          llvm::dbgs() << "runtime\n";
      });
      if (gridCoversTripCount(pDimsAttr, pardim, ctx.region, gridDimSize,
                              cappedGridDimSize))
        gridCoversTripCountLoops.push_back(op);
    }
  });
}

Value applyThreadWidthCap(Location loc, RewriterBase &rewriter, Value width,
                          gpu::Dimension dim,
                          const LaunchPlanOptions &options) {
  int64_t axisCap = options.targetLimits.maxThreadWidths[dim];
  if (axisCap >= options.maxThreadsPerBlock)
    return width;
  Value cap = arith::ConstantIndexOp::create(rewriter, loc, axisCap);
  return rewriter.createOrFold<arith::MinUIOp>(loc, width, cap);
}

void getParallelDimConfig(
    PlanningContext &ctx, Location loc, SmallVector<Value> &blockWidths,
    SmallVector<Value> &threadWidths, scf::ParallelOp loop,
    SmallVector<scf::ParallelOp> &gridCoversTripCountLoops) {
  RewriterBase &rewriter = ctx.rewriter;
  const LaunchPlanOptions &options = ctx.options;
  Value inferredThreadX;
  if (hasBlockReduction(ctx.region))
    inferredThreadX = getThreadXFromTripCount(ctx, loc, threadWidths);
  getBlockConfig(ctx, loc, threadWidths);
  if (inferredThreadX)
    threadWidths[0] = inferredThreadX;
  for (unsigned i = 0; i < threadWidths.size(); ++i) {
    if (!threadWidths[i])
      continue;
    threadWidths[i] =
        applyThreadWidthCap(loc, rewriter, threadWidths[i],
                            static_cast<gpu::Dimension>(i), options);
  }
  getGridConfig(ctx, loc, blockWidths, threadWidths, loop,
                gridCoversTripCountLoops);
}

// Sizes the widths \p launch leaves unset and records what it concludes about
// the loops. Does not write those conclusions to the IR.
void parDimConfig(PlanningContext &ctx, scf::ParallelOp parallelLoop,
                  LaunchPlan &launch) {
  RewriterBase &rewriter = ctx.rewriter;
  const LaunchPlanOptions &options = ctx.options;
  Location loc = ctx.region->getLoc();
  SmallVector<Value> &blockWidths = launch.blockWidths;
  SmallVector<Value> &threadWidths = launch.threadWidths;

  if (options.serializeUnsizedDims) {
    LLVM_DEBUG(llvm::dbgs()
               << "unsized dims are serialized because of the flag\n");
    setNotGivenDimsToOne(loc, rewriter, blockWidths, threadWidths);
    return;
  }
  // Kernels with routine semantic do not need size assignment.
  if (isInsideACCSpecializedRoutine(ctx.region)) {
    setNotGivenDimsToOne(loc, rewriter, blockWidths, threadWidths);
    return;
  }
  if (ctx.region.getParMapping() == ParMapping::descriptive)
    LLVM_DEBUG(llvm::dbgs()
               << "Parallel loop inside acc kernels are parallelized\n");

  handleACCRoutine(ctx, loc, blockWidths, threadWidths);

  if (parallelLoop) {
    getParallelDimConfig(ctx, loc, blockWidths, threadWidths, parallelLoop,
                         launch.gridCoversTripCountLoops);
  }
  setNotGivenDimsToOne(loc, rewriter, blockWidths, threadWidths);
}

/// Check whether \p parDim may be pinned to a width of one rather than
/// partitioned. A descriptive mapping pins every launch dim that is not used by
/// any loop or routine. Elsewhere the stated sizes stand, except for a withheld
/// level.
bool pinsUnusedLaunchDim(ParMapping parMapping, GPUParallelDimAttr parDim,
                         ArrayRef<GPUParallelDimAttr> withheldDims) {
  return parMapping == ParMapping::descriptive ||
         llvm::is_contained(withheldDims, parDim);
}
} // namespace

LaunchPlan planDefaultLaunch(ComputeRegionOp region, RewriterBase &rewriter,
                             const LaunchPlanOptions &options,
                             ArrayRef<GPUParallelDimAttr> withheldDims,
                             HostValueHoistFn hoistHostValues,
                             LaunchSeedFn seedWidths) {
  assert(options.targetLimits.subgroupSize > 0 &&
         llvm::all_of(options.targetLimits.maxBlockWidths.widths,
                      [](int64_t width) { return width > 0; }) &&
         llvm::all_of(options.targetLimits.maxThreadWidths.widths,
                      [](int64_t width) { return width > 0; }) &&
         "target limits must be set");
  LaunchPlan launch;
  PlanningContext ctx{rewriter, region, options, hoistHostValues, launch};
  rewriter.setInsertionPoint(region);
  Location loc = region.getLoc();

  // Kernel config arrays.
  launch.threadWidths = {Value{}, Value{}, Value{}};
  launch.blockWidths = {Value{}, Value{}, Value{}};
  SmallVector<Value> launchArgs = llvm::to_vector(region.getLaunchArgs());
  arrayConfigFromKernelLaunch(launchArgs, launch.threadWidths,
                              launch.blockWidths, rewriter);

  // TODO: change it to be a vector of loops.
  scf::ParallelOp parallelLoop;

  region.walk([&](scf::ParallelOp op) {
    GPUParallelDimsAttr pDimsAttr = getParDimsAttr(op);
    if (!pDimsAttr)
      return;
    for (GPUParallelDimAttr parDim : pDimsAttr.getArray()) {
      insertParDim(launch.collectedParDims, parDim);
      parallelLoop = op;
    }
  });

  static DefaultACCToGPUMappingPolicy policy;
  region.walk([&](CallOpInterface callOp) {
    GPUParallelDimAttr parDim = getAccRoutineCallParDim(callOp, policy);
    if (parDim) {
      insertParDim(launch.collectedParDims, parDim);
      if (policy.isGang(parDim))
        insertParDim(launch.collectedParDims,
                     policy.vectorDim(region.getContext()));
    }
  });

  // The parDims which are not already launch operands are the ones to add.
  for (GPUParallelDimAttr parDim : launch.collectedParDims) {
    if (!region.getLaunchArg(parDim))
      launch.extraParDims.push_back(parDim);
  }

  rewriter.setInsertionPoint(region);
  arrayConfigFromExtraDims(launch.extraParDims, launch.threadWidths,
                           launch.blockWidths, rewriter);
  if (seedWidths)
    seedWidths(launch);
  parDimConfig(ctx, parallelLoop, launch);

  // A launch dim no parallel loop or routine uses is set to 1: every one under
  // a descriptive mapping, otherwise only a withheld one.
  ParMapping parMapping = region.getParMapping();
  bool pinAllUnused = parMapping == ParMapping::descriptive;
  if (pinAllUnused || !withheldDims.empty()) {
    Value one;
    if (pinAllUnused)
      one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    for (Value launchArg : region.getLaunchArgs()) {
      auto parWidthOp = launchArg.getDefiningOp<ParWidthOp>();
      if (!parWidthOp)
        continue;
      GPUParallelDimAttr parDim = parWidthOp.getParDim();
      if (parDim.isSeq() || llvm::is_contained(launch.collectedParDims, parDim))
        continue;
      if (!pinsUnusedLaunchDim(parMapping, parDim, withheldDims))
        continue;
      Value *dimLoc =
          getDimLoc(parDim, launch.threadWidths, launch.blockWidths);
      if (*dimLoc) {
        if (!one)
          one = arith::ConstantIndexOp::create(rewriter, loc, 1);
        *dimLoc = one;
        launch.unusedLaunchDims.emplace_back(parDim, parWidthOp.getLaunchArg());
      }
    }
  }
  LLVM_DEBUG({
    auto printWidths = [](StringRef label, ArrayRef<Value> widths) {
      llvm::dbgs() << "  " << label << ": [";
      for (size_t i = 0; i < widths.size(); ++i) {
        if (i)
          llvm::dbgs() << ", ";
        if (!widths[i])
          llvm::dbgs() << "unused";
        else if (auto cst = getConstantIntValue(widths[i]))
          llvm::dbgs() << *cst;
        else
          llvm::dbgs() << "runtime";
      }
      llvm::dbgs() << "]\n";
    };
    llvm::dbgs() << "launch plan at " << region.getLoc() << ":\n";
    printWidths("block", launch.blockWidths);
    printWidths("thread", launch.threadWidths);
  });
  return launch;
}
} // namespace acc
} // namespace mlir
