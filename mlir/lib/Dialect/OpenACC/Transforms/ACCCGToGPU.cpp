//===- ACCCGToGPU.cpp - Lower acc.compute_region to gpu.launch ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass lowers `acc.compute_region` to the GPU dialect. For host-side
// kernels it wraps the region in `gpu.launch`; for specialized acc routines
// already inside a `gpu.func`, the body is lowered in place without emitting
// a launch.
//
// Overview:
// ---------
// `acc.compute_region` is the compute-body representation produced after
// OpenACC compute constructs are decomposed and parallelism has been assigned.
// This pass is the final ACC-to-GPU lowering step for that body: it converts
// nested `scf.parallel` / `scf.for` loops marked with `acc.par_dims` into GPU
// block and thread parallelism, materializes privatization and reductions for
// the device, inserts synchronization where shared state is observed across
// threads, and erases the ACC scaffolding (`acc.compute_region`,
// `acc.par_width`).
//
// Transformations:
// ----------------
// 1. Launch creation: outside a `gpu.func`, each `acc.compute_region` becomes a
//    `gpu.launch` whose grid and block sizes come from `acc.par_width` launch
//    operands (defaulting to 1). Kernel/module name attributes are preserved.
//    Inside a `gpu.func` (specialized acc routine), no launch is emitted.
//
// 2. Parallel loops: `scf.parallel` with a single `acc.par_dims` entry is
//    mapped to the corresponding GPU dimension (`block_*` or `thread_*`).
//    Sequential dimensions remain as `scf.parallel`/`scf.for` loops in the
//    generated kernel body.
//
// 3. Privatization: `acc.privatize` / `acc.private_local` storage is
//    materialized as one of: a per-thread `memref.alloca` (thread-private
//    arrays within the stack budget), an `acc.gpu_shared_memory` buffer
//    (gang-/worker-private arrays that fit the shared-memory budget), or a
//    `memref.alloc` whose pointer is broadcast to the block through a small
//    shared-memory slot (the data lives in global memory; shared memory only
//    holds the broadcast pointer).
//
// 4. Predication: `acc.predicate_region` becomes `scf.if` guarded by active
//    thread/block indices derived from `acc.par_dims` and launch dimensions.
//
// 5. Reductions: `acc.reduction_*` ops are lowered to GPU reduction and
//    synchronization primitives according to each reduction's parallel
//    dimensions and accumulator storage class.
//
// Example:
// --------
// Before:
//   %c128 = arith.constant 128 : index
//   %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
//   acc.compute_region launch(%arg0 = %tx) {
//     %c0 = arith.constant 0 : index
//     %c1 = arith.constant 1 : index
//     scf.parallel (%iv) = (%c0) to (%c128) step (%c1) {
//       ...
//       scf.reduce
//     } {acc.par_dims = #acc<par_dims[thread_x]>}
//     acc.yield
//   } <{origin = "acc.parallel"}>
//
// After:
//   gpu.launch blocks(%bidx, %bidy, %bidz) in (%gdimx = %c1, ...)
//                threads(%tidx, %tidy, %tidz) in (%bdimx = %c128, ...) {
//     ...
//   }
//
// Requirements:
// -------------
// - Must run on a GPU device type (`device-type` option); host and multicore
//   targets are rejected.
// - Input must already be in the `acc.compute_region` form: nested SCF loops
//   carry `acc.par_dims`, privatization is expressed via `acc.privatize` /
//   `acc.private_local`, and reductions use the `acc.reduction_*` ops.
// - Each `scf.parallel` processed by this pass is expected to have exactly
//   one parallel dimension and one induction variable.
// - For acc routines, the `acc.compute_region` must live inside a `gpu.func`
//   in the GPU module.
// - Uses `acc::OpenACCSupport` for NYI reporting and compiler remarks.
// - Pass options: `max-workgroup-shared-memory`, `max-thread-private-stack`,
//   and `subgroup-size` (used for reductions and block-dimension alignment).
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/Extensions/AllExtensions.h"
#include "mlir/Dialect/OpenACC/Transforms/Passes.h"

#include "mlir/Analysis/CallGraph.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Utils/GPUUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/Dialect/LLVMIR/NVVMSyncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/Analysis/OpenACCSupport.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCParMapping.h"
#include "mlir/Dialect/OpenACC/OpenACCUtils.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsGPU.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsReduction.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsType.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionGraphTraits.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
#include <optional>
#include <utility>

#define GEN_PASS_DEF_ACCCGTOGPU
#define GEN_PASS_DEF_ACCROUTINESLOTANALYSIS
#include "mlir/Dialect/OpenACC/Transforms/Passes.h.inc"

#define DEBUG_TYPE "acc-cg-to-gpu"

namespace {
using namespace mlir;
using namespace mlir::acc;

enum class PrivateMemScope { Thread, Worker, Gang, None };

/// Device label used in compiler remarks (e.g. "NVIDIA GPU").
static std::string getDeviceRemarkQualifier(DeviceType deviceType) {
  switch (deviceType) {
  case DeviceType::None:
  case DeviceType::Star:
  case DeviceType::Default:
    return "GPU";
  default: {
    std::string name;
    llvm::StringRef deviceName = stringifyDeviceType(deviceType);
    name.reserve(deviceName.size());
    for (char c : deviceName)
      name.push_back(llvm::toUpper(c));
    return name + " GPU";
  }
  }
}

/// Collects parallel dimensions from enclosing loops and the compute region.
static SmallVector<GPUParallelDimAttr> getAncestorParDims(Operation *op) {
  SmallVector<GPUParallelDimAttr> parDimsArray;
  ComputeRegionOp computeRegion = op->getParentOfType<ComputeRegionOp>();
  assert(computeRegion && "missing enclosing acc.compute_region");
  scf::ParallelOp parentLoop = op->getParentOfType<scf::ParallelOp>();
  // True while parentLoop is the innermost parallel ancestor of op.
  bool isInnermostParallelParent = true;
  while (parentLoop) {
    bool hasNonSeqParDim = false;
    if (GPUParallelDimsAttr parDimsAttr = getParDimsAttr(parentLoop)) {
      for (GPUParallelDimAttr parDim : parDimsAttr.getArray()) {
        insertParDim(parDimsArray, parDim);
        if (!parDim.isSeq())
          hasNonSeqParDim = true;
      }
    }
    // Include launch dims for a block-redundant ancestor when:
    // - it is itself worksharing (e.g. vector + gpu_block_redundant), or
    // - it is the innermost parallel parent (sequential remnant after
    //   partition-kernel-loops), so the body is not predicated on blockIdx.
    // Do not include them for an outer sequential block-redundant wrapper
    // around nested gang/worker/vector worksharing: that widens gang-private
    // storage to per-thread.
    if (hasGPUBlockRedundantAttr(parentLoop) &&
        (hasNonSeqParDim || isInnermostParallelParent))
      for (GPUParallelDimAttr parDim : computeRegion.getLaunchParDims())
        insertParDim(parDimsArray, parDim);
    isInnermostParallelParent = false;
    parentLoop = parentLoop->getParentOfType<scf::ParallelOp>();
  }

  if (GPUParallelDimsAttr parDimsAttr = getParDimsAttr(computeRegion))
    for (GPUParallelDimAttr parDim : parDimsAttr.getArray())
      insertParDim(parDimsArray, parDim);
  return parDimsArray;
}

/// Continues tracking a memref through view-like and partial-access ops.
static bool getPassThroughResults(Operation *userOp, Value trackedOperand,
                                  SmallVectorImpl<Value> &passThroughResults) {
  if (ViewLikeOpInterface viewLikeOp = dyn_cast<ViewLikeOpInterface>(userOp)) {
    if (viewLikeOp.getViewSource() == trackedOperand) {
      passThroughResults.push_back(viewLikeOp.getViewDest());
      return true;
    }
    return false;
  }

  // Partial-entity accesses (e.g. array element or field access) forward the
  // base entity through to their results, so treat them as pass-through when
  // the base entity is the value being tracked.
  if (acc::PartialEntityAccessOpInterface partialAccess =
          dyn_cast<acc::PartialEntityAccessOpInterface>(userOp)) {
    if (partialAccess.getBaseEntity() == trackedOperand) {
      passThroughResults.append(userOp->result_begin(), userOp->result_end());
      return true;
    }
    return false;
  }
  return false;
}

/// Skips memref view/cast chains to reach the underlying buffer.
static Value unwrapMemRefConversion(Value v) {
  while (Operation *op = v.getDefiningOp()) {
    if (ViewLikeOpInterface viewLike = dyn_cast<ViewLikeOpInterface>(op)) {
      if (isa<MemRefType>(viewLike.getViewSource().getType()) ||
          isa<MemRefType>(viewLike.getViewDest().getType())) {
        v = viewLike.getViewSource();
        continue;
      }
    }
    break;
  }
  return v;
}

/// Appends to \p sources the operands of \p def that the storage a result of
/// \p def refers to is derived from. Scalar operands (extents, strides,
/// offsets, indices) only describe the shape of the access, never where the
/// storage lives, so they are not followed: an extent loaded from one private
/// descriptor must not make a view of another private buffer look like it is
/// backed by that descriptor.
static void getStorageSourceOperands(Operation *def,
                                     SmallVectorImpl<Value> &sources) {
  if (ViewLikeOpInterface viewLike = dyn_cast<ViewLikeOpInterface>(def)) {
    sources.push_back(viewLike.getViewSource());
    return;
  }
  if (acc::PartialEntityAccessOpInterface partialAccess =
          dyn_cast<acc::PartialEntityAccessOpInterface>(def)) {
    if (Value base = partialAccess.getBaseEntity())
      sources.push_back(base);
    return;
  }
  for (Value operand : def->getOperands())
    if (!isa<IntegerType, IndexType, FloatType, ComplexType>(operand.getType()))
      sources.push_back(operand);
}

/// Walks back from a memref use to its defining `acc.private_local`, if any,
/// looking through view/cast ops.
static acc::PrivateLocalOp getPrivateLocalForMemref(Value memref);

/// Returns the dimensions that own \p privateLocal.
static GPUParallelDimsAttr
getPrivateParDims(acc::PrivateLocalOp privateLocal,
                  acc::ComputeRegionOp computeRegion);

/// True when the storage backing \p privateLocal is thread_x-private. An
/// unknown scope conservatively counts as per-thread.
static bool storageHasThreadX(acc::PrivateLocalOp privateLocal,
                              acc::ComputeRegionOp computeRegion) {
  GPUParallelDimsAttr dims = getPrivateParDims(privateLocal, computeRegion);
  return !dims || llvm::any_of(dims.getArray(), [](GPUParallelDimAttr d) {
    return d.isThreadX();
  });
}

/// Returns the sole user of \p v, or null if it has zero or multiple uses.
static Operation *getOnlyUser(Value v) {
  if (!v.hasOneUse())
    return nullptr;
  return *v.user_begin();
}

/// True when \p privatize is privatized at thread_x parallelism.
static bool isThreadXPrivatize(PrivatizeOp privatize) {
  if (GPUParallelDimsAttr parDimsAttr = privatize.getParDimsAttr())
    return llvm::any_of(parDimsAttr.getArray(),
                        [](GPUParallelDimAttr d) { return d.isThreadX(); });
  return false;
}

/// True when \p block is nested in a region that only part of the workgroup
/// enters.
static bool isInsideConditional(Block *block) {
  if (!block)
    return false;
  for (Operation *parent = block->getParentOp();
       parent && !isa<gpu::LaunchOp, FunctionOpInterface>(parent);
       parent = parent->getParentOp())
    if (isa<RegionBranchOpInterface>(parent) &&
        !isa<LoopLikeOpInterface, scf::ExecuteRegionOp>(parent))
      return true;
  return false;
}

/// Emits a workgroup-wide GPU barrier.
static void emitGPUBarrierWorkgroup(OpBuilder &builder, Location loc) {
  gpu::BarrierOp::create(builder, loc);
}

/// Emits a subgroup-scoped GPU barrier.
static void emitGPUBarrierSubgroup(OpBuilder &builder, Location loc) {
  gpu::BarrierOp::create(builder, loc, /*address_spaces=*/ArrayAttr{},
                         /*named_barrier=*/Value{},
                         gpu::BarrierScope::Subgroup);
}

/// Emits a barrier over the lanes of this thread's ThreadY row. \p rowWidth
/// (blockDim.x) must divide \p subgroupSize so the rows tile a subgroup. A
/// subgroup-wide barrier would also tie together the other rows sharing it.
static void emitGPUBarrierRow(OpBuilder &builder, Location loc,
                              int64_t rowWidth, int64_t subgroupSize) {
  assert(rowWidth > 0 && subgroupSize % rowWidth == 0 &&
         "row must tile the subgroup");
  Type i32Ty = builder.getI32Type();
  int64_t rowsPerSubgroup = subgroupSize / rowWidth;

  // laneBase = (tid.y % rowsPerSubgroup) * rowWidth. Both operands are powers
  // of two here, since rowWidth divides the subgroup size.
  Value threadY = gpu::ThreadIdOp::create(builder, loc, builder.getIndexType(),
                                          gpu::Dimension::y);
  Value threadY32 = arith::IndexCastOp::create(builder, loc, i32Ty, threadY);
  Value rowMask =
      arith::ConstantIntOp::create(builder, loc, i32Ty, rowsPerSubgroup - 1);
  Value rowIndex = arith::AndIOp::create(builder, loc, threadY32, rowMask);
  Value width = arith::ConstantIntOp::create(builder, loc, i32Ty, rowWidth);
  Value laneBase = arith::MulIOp::create(builder, loc, rowIndex, width);

  Value laneBits = arith::ConstantIntOp::create(builder, loc, i32Ty,
                                                (int64_t{1} << rowWidth) - 1);
  Value mask = arith::ShLIOp::create(builder, loc, laneBits, laneBase);
  NVVM::SyncWarpOp::create(builder, loc, mask);
}

/// The storage that a set of memory accesses refers to, identified by the value
/// that names it (see getStorageRoot). \c unknown is set when an access refers
/// to storage that could not be identified, which then may alias anything.
struct SharedStorage {
  llvm::SmallPtrSet<Value, 8> roots;
  bool unknown = false;

  bool empty() const { return roots.empty() && !unknown; }
  void insert(const SharedStorage &other) {
    roots.insert(other.roots.begin(), other.roots.end());
    unknown |= other.unknown;
  }
};

/// What ACCCGToGPU needs to know about the routines of a module. ACCCGToGPU
/// lowers one function at a time, while the others may be lowered on other
/// threads, so it may not look into them itself.
class RoutineSlotInfo {
public:
  RoutineSlotInfo(Operation *op, AnalysisManager &am);

  /// True if a call made by \p routine may lead back into it, or if the
  /// routine was not analyzed.
  bool mayBeCalledBack(gpu::GPUFuncOp routine) const {
    return !cannotBeCalledBack.contains(routine);
  }

  /// Slot bytes of the distinct routines that calls in \p region reach;
  /// nullopt if one of the calls was not analyzed.
  std::optional<int64_t> getSlotBytes(acc::ComputeRegionOp region) const;

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RoutineSlotInfo)

private:
  /// A callee, by the symbol table its call is in and its name.
  using CallKey = std::pair<Operation *, SymbolRefAttr>;
  struct Callee {
    int64_t slotBytes = 0;
    /// Null for a function defined in another file. Only a key of `calls`:
    /// the function may be lowered while this is read.
    Operation *definition = nullptr;
  };
  DenseMap<CallKey, Callee> callees;
  /// The callees of each function.
  DenseMap<Operation *, SmallVector<CallKey>> calls;
  DenseSet<Operation *> cannotBeCalledBack;
};

/// Lowers a single `acc.compute_region` to GPU dialect IR.
class ACCCGToGPULowering {
public:
  explicit ACCCGToGPULowering(acc::ComputeRegionOp computeRegion,
                              RewriterBase &rewriter,
                              acc::OpenACCSupport &accSupport,
                              const ACCCGToGPUOptions &options,
                              const RoutineSlotInfo *routineSlotInfo)
      : rewriter(rewriter), computeRegion(computeRegion),
        accSupport(accSupport), options(options),
        routineSlotInfo(routineSlotInfo),
        sharedMemBudget(
            options.maxWorkgroupSharedMemory,
            sumExistingSharedMemoryBytes(computeRegion.getRegion())) {
    reserveRoutineSlots();
  }

  /// Main entry point: emit launch (if needed) and lower the region body.
  LogicalResult rewrite();

  gpu::LaunchOp getLaunch() const { return launch; }

  /// Slot size and alignment of a routine private, if it can have a slot.
  static std::optional<std::pair<int64_t, int64_t>>
  getRoutineSlotSizeAndAlignment(MemRefType baseTy,
                                 GPUParallelDimAttr routineDim,
                                 acc::OpenACCSupport &accSupport,
                                 ModuleOp module);
  /// Bytes of a routine's workgroup attributions, pointer slots aside.
  static std::optional<int64_t>
  getWorkgroupAttributionBytes(gpu::GPUFuncOp gpuFuncOp,
                               acc::OpenACCSupport &accSupport,
                               ModuleOp module);
  /// The most slot bytes a routine of this parallelism may take.
  static int64_t getRoutineSlotCapBytes(GPUParallelDimAttr routineDim) {
    if (!routineDim)
      return 0;
    if (routineDim.isThreadX())
      return kMaxRoutineRowSlotBytes * kMaxThreadYRows;
    if (routineDim.isAnyBlock() || routineDim.isThreadY())
      return kMaxRoutineSharedSlotBytes;
    return 0;
  }

  bool hasFailed = false;
  bool insideAccumulateGridStride = false;
  Value reductionSharedBuf;
  // Reduction-accumulator slot (memref) -> the block-reduced value stored into
  // it; lets a block combine use the register instead of reloading.
  llvm::DenseMap<Value, Value> reductionAccumValue;
  // Combine reloads recorded before accumulates are lowered, patched up after.
  llvm::SmallVector<std::pair<Value, memref::LoadOp>> pendingCombineReloads;

private:
  /// Lower a parallel loop to the GPU dimension given by its `acc.par_dims`.
  void processParallelOp(scf::ParallelOp parallelOp);
  /// Lower a sequential loop, including any required post-loop barriers.
  template <typename LoopOp>
  void processSeqLoop(LoopOp loopOp);
  /// Lower an `acc.predicate_region` to a predicated `scf.if`.
  void processPredicateRegion(acc::PredicateRegionOp interOp);
  /// Materialize storage for an `acc.private_local`.
  void
  processPrivateLocal(acc::PrivateLocalOp privateLocal,
                      std::optional<int64_t> sharedMemCopies = std::nullopt);
  /// Lower an `acc.privatize` to device storage.
  Value processPrivatize(acc::PrivatizeOp privatize);
  /// Heap-allocate privatize storage and insert a matching dealloc.
  Value allocatePrivatizeHeapStorage(acc::PrivatizeOp privatize,
                                     MemRefType baseTy,
                                     ValueRange mappedDynamicSizes);
  /// Reserve the slot bytes of every distinct routine the region calls.
  void reserveRoutineSlots();

  /// Place static privatize storage of a routine in a workgroup attribution
  /// of its own, one copy per ThreadY row for a ThreadX routine; returns null
  /// if over the routine slot budget.
  Value allocateRoutineSharedSlot(acc::PrivatizeOp privatize, MemRefType baseTy,
                                  gpu::GPUFuncOp gpuFuncOp,
                                  GPUParallelDimAttr routineDim);
  /// Clone and lower an `scf.execute_region`.
  void processExecuteRegion(scf::ExecuteRegionOp op);
  /// Lower `acc.reduction_accumulate`.
  void processAccumulateOp(acc::ReductionAccumulateOp op);
  /// Lower `acc.reduction_accumulate_array`.
  void processAccumulateArrayOp(acc::ReductionAccumulateArrayOp op);
  /// Lower `acc.reduction_init`.
  void processReductionOp(acc::ReductionInitOp op);
  /// Lower `acc.reduction_combine`.
  void processReductionCombineOp(acc::ReductionCombineOp op);
  /// Lower `acc.reduction_combine_region`.
  void processCombineRegionOp(acc::ReductionCombineRegionOp op);
  /// Lower `acc.reduction_destroy`.
  void processReductionDestroyOp(acc::ReductionDestroyOp op);
  /// Clone a leaf operation into the lowered region.
  void processGenericOp(Operation *op);
  /// Clone and recursively lower an operation with nested regions.
  void processGenericOpWithRegions(Operation *op);
  /// Dispatch lowering for one operation in the compute-region body.
  void processOp(Operation *op);

  /// Emit an atomic reduction update to \p memref.
  void constructAtomicAccumulation(Location loc, Value memref,
                                   ValueRange indices, Value input,
                                   acc::ReductionOperator redOp);

  /// Map an ACC reduction operator to an atomic RMW kind.
  FailureOr<arith::AtomicRMWKind> getReductionKind(acc::ReductionOperator redOp,
                                                   Type type, Location loc);

  /// Verify that \p redOp is supported for reductions on \p type, emitting an
  /// NYI diagnostic on failure.
  LogicalResult checkReductionOperatorSupported(acc::ReductionOperator redOp,
                                                Type type, Location loc);

  /// Split launch dimensions into those that execute \p op and those that do
  /// not, for predication and barrier placement.
  std::pair<SmallVector<mlir::acc::GPUParallelDimAttr>,
            SmallVector<mlir::acc::GPUParallelDimAttr>>
  computeActiveAndInactiveParDims(Operation *op, Block *block);

  /// Build a predicate that is true only on inactive parallel dimensions.
  Value
  emitPredicate(Location loc,
                SmallVector<mlir::acc::GPUParallelDimAttr> &inactiveParDims);

  /// True when \p privateLocal may be placed in shared memory; returns the
  /// number of copies needed, or nullopt if ineligible.
  std::optional<int64_t>
  isEligibleForSharedMemory(acc::PrivateLocalOp privateLocal,
                            MemRefType baseTy);

  /// Reserve \p bytes from the shared-memory budget.
  bool tryAllocateSharedMemory(int64_t bytes);

  /// Record \p privateLocal as given per-thread storage, for the closing
  /// remark. Whether that storage lands in registers or in local memory is
  /// decided later, so the remark reports the allocation, not the placement.
  /// Privates with no recoverable name or compiler temps are skipped.
  void recordThreadPrivate(acc::PrivateLocalOp privateLocal);

  /// Record \p privatizeOp as global memory storage, for the closing remark.
  void recordGlobalMemory(acc::PrivatizeOp privatizeOp);

  /// Element size in bytes for \p elementType .
  int64_t getElementSizeInBytes(Location loc, Type elementType) const;

  /// True when a static privatization fits in the per-thread stack budget.
  bool canUseStackAlloca(MemRefType baseTy, Location loc,
                         int64_t maxThreadPrivateStack) const;

  /// Emit a barrier scoped to the parallel dimensions in \p parDimsAttr.
  void createBarrier(Location loc, mlir::acc::GPUParallelDimsAttr parDimsAttr);

  /// Emit a per-row (per-worker) barrier.
  /// Runtime branch on blockDim.y == 1 (workgroup-wide); compile-time choice
  /// between gpu.barrier scope<subgroup> (staticBlockDimX <= subgroupSize)
  /// and a named gpu.barrier (staticBlockDimX > subgroupSize) with tid.y+1.
  void createPerRowBarrier(Location loc);

  /// Insert barriers after a sequential loop when shared private state must be
  /// visible to later loops.
  void createBarrierAfterSeqLoop(Operation *loopOp);

  /// Flush any deferred post-loop barriers that precede \p beforeOp.
  void flushDeferredBarriersBefore(Operation *beforeOp);

  /// True when \p loopOp may write shared memory read by a later sibling loop.
  bool mayWriteSharedMemory(Operation *loopOp);

  /// True when the thread-partitioned loop \p loop runs inside a sequential
  /// loop nest, writes memory that more than one thread of its row or block
  /// can see, and is followed (in the same or a later iteration of the nest)
  /// by code that may read that memory. The sequential nest is executed by
  /// every thread, so those readers can run before the threads that execute
  /// the loop iterations have stored their results unless the loop is followed
  /// by a barrier.
  bool needsBarrierAfterThreadLoop(scf::ParallelOp loop);

  /// True when \p root may read (\p reads) or write (\p writes) memory that is
  /// not private to a single thread. Storage allocated inside \p localScope is
  /// private to it. With \p workerLevel, worker-private storage also counts as
  /// private, because the lanes of a worker-partitioned loop do not share it
  /// with other workers. Operations inside \p ignore are skipped. When
  /// \p collect is given, the walk does not stop at the first access and
  /// records the storage of every shared access in it. When \p filter is given,
  /// accesses to storage known to differ from the storage in \p filter are
  /// ignored.
  bool mayAccessSharedMemory(Operation *root, bool reads, bool writes,
                             bool workerLevel, Operation *localScope,
                             Operation *ignore = nullptr,
                             SharedStorage *collect = nullptr,
                             const SharedStorage *filter = nullptr);

  /// Parallelism scope (thread, worker, or gang) of a privatized variable.
  PrivateMemScope getPrivateMemScope(acc::PrivatizeOp privatizeOp);

  /// Parallelism scope of the private buffer backing \p memref.
  PrivateMemScope getPrivateScopeForMemref(Value memref);

  /// `acc.privatize` that materialized the private buffer for \p memref.
  acc::PrivatizeOp getPrivatizeForMemref(Value memref);

  /// Collect privatize ops of the shared private buffers stored to under \p
  /// root, keeping the gang- and worker-private ones apart: the two scopes need
  /// different barriers, so a store at one scope must not stand in for the
  /// other.
  void collectSharedPrivateStores(
      Operation *root, llvm::SmallPtrSetImpl<Operation *> &gangPrivatizes,
      llvm::SmallPtrSetImpl<Operation *> &workerPrivatizes);

  /// True when \p memref is backed by one of \p storePrivatizes at \p
  /// storeScope.
  bool isMatchingPrivateMemref(
      Value memref, PrivateMemScope storeScope,
      const llvm::SmallPtrSetImpl<Operation *> &storePrivatizes);

  /// True when a parallel region under \p seqLoopOp, outside \p skipOp, uses a
  /// private buffer at \p storeScope backed by one of \p storePrivatizes.
  bool hasParallelPrivateReuse(
      LoopLikeOpInterface seqLoopOp, Operation *skipOp,
      PrivateMemScope storeScope,
      const llvm::SmallPtrSetImpl<Operation *> &storePrivatizes);

  /// Whether a predicate region needs a barrier before stores that will be read
  /// by a later parallel loop over the same private memory.
  PrivateMemScope needsPreStoreReuseBarrier(acc::PredicateRegionOp interOp);

  /// Whether \p loopOp needs a barrier at the top of its body because a
  /// gang-private slot it writes is reused by the next iteration.
  bool needsInLoopReuseBarrier(Operation *loopOp);

  /// Emit `gpu.all_reduce` for a reduction partial.
  void createGPUAllReduceOp(Location loc, Value input, Value memref,
                            acc::ReductionOperator redOp,
                            mlir::acc::GPUParallelDimsAttr parDimsAttr,
                            ValueRange indices = {},
                            bool isPerThreadPrivateTarget = false);

  /// Finish lowering a deferred `acc.reduction_accumulate`.
  void postprocessAccumulateOp(acc::ReductionAccumulateOp op);

  /// Finish lowering reductions attached to a parallel loop.
  void postprocessLoopReduction(scf::ParallelOp parLoop);

  /// Populate block/thread id and grid/block dimension maps for device
  /// routines.
  static void
  createForAllDimensions(RewriterBase &rewriter, Location loc,
                         llvm::DenseMap<gpu::Processor, Value> &ids,
                         llvm::DenseMap<gpu::Processor, Value> &dims) {
    ids[gpu::Processor::BlockX] = gpu::BlockIdOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::x);
    ids[gpu::Processor::BlockY] = gpu::BlockIdOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::y);
    ids[gpu::Processor::BlockZ] = gpu::BlockIdOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::z);
    ids[gpu::Processor::ThreadX] = gpu::ThreadIdOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::x);
    ids[gpu::Processor::ThreadY] = gpu::ThreadIdOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::y);
    ids[gpu::Processor::ThreadZ] = gpu::ThreadIdOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::z);
    dims[gpu::Processor::BlockX] = gpu::GridDimOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::x);
    dims[gpu::Processor::BlockY] = gpu::GridDimOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::y);
    dims[gpu::Processor::BlockZ] = gpu::GridDimOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::z);
    dims[gpu::Processor::ThreadX] = gpu::BlockDimOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::x);
    dims[gpu::Processor::ThreadY] = gpu::BlockDimOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::y);
    dims[gpu::Processor::ThreadZ] = gpu::BlockDimOp::create(
        rewriter, loc, rewriter.getIndexType(), gpu::Dimension::z);
  }

  /// Return the compute-region block argument for \p outside, adding an `ins`
  /// operand when needed.
  BlockArgument getOrAppendInsBlockArg(Value outside) {
    if (std::optional<BlockArgument> blockArg =
            computeRegion.getBlockArg(outside)) {
      return *blockArg;
    }
    return computeRegion.appendInputArg(outside);
  }

  /// Wire dynamic privatization extents into the compute region as `ins` args.
  void preparePrivatizeExtentInsOperands() {
    computeRegion.walk([&](acc::PrivateLocalOp privateLocal) {
      acc::PrivatizeOp privatizeOp =
          getPrivatizeOp(privateLocal, computeRegion);
      if (privatizeOp->getParentOfType<acc::ComputeRegionOp>() == computeRegion)
        return;
      for (Value extent : privatizeOp.getDynamicSizes())
        getOrAppendInsBlockArg(extent);
    });
  }

  /// Resolve dynamic size operands for a privatized array.
  SmallVector<Value>
  resolvePrivateLocalDynamicExtents(acc::PrivateLocalOp privateLocal) {
    acc::PrivatizeOp privatizeOp = getPrivatizeOp(privateLocal, computeRegion);
    SmallVector<Value> extents;
    for (Value extent : privatizeOp.getDynamicSizes()) {
      if (std::optional<BlockArgument> blockArg =
              computeRegion.getBlockArg(extent)) {
        extents.push_back(mapping.lookupOrDefault(*blockArg));
        continue;
      }
      extents.push_back(mapping.lookupOrDefault(extent));
    }
    return extents;
  }

  RewriterBase &rewriter;
  acc::ComputeRegionOp computeRegion;

  acc::OpenACCSupport &accSupport;
  const ACCCGToGPUOptions &options;
  // Null when the module was not analyzed.
  const RoutineSlotInfo *routineSlotInfo;
  gpu::LaunchOp launch;
  IRMapping mapping;
  llvm::SmallVector<scf::ParallelOp> loopReductions;
  llvm::DenseMap<gpu::Processor, Value> threadIdMap;
  llvm::DenseMap<gpu::Processor, Value> dimensionMap;
  // True if ThreadY reduction exists, which triggers subgroup alignment
  bool hasThreadYReduction = false;
  // True if a ThreadX reduction exists, whose shuffles stay inside a row
  bool hasThreadXReduction = false;
  // True if an array reduction spans any thread dimension
  bool hasThreadLevelArrayReduction = false;
  // The acc.private_local backing each array reduction whose partials are
  // combined across a thread dimension, mapped to its accumulate.
  llvm::DenseMap<Operation *, acc::ReductionAccumulateArrayOp>
      threadArrayAccumulators;
  // True if any ThreadX routine call exists in the kernel
  bool hasThreadLevelRoutineCall = false;
  // True when a per-row ThreadY barrier is emitted
  bool hasThreadYBarrier = false;

  // Reusable privatize broadcast slots per type; disabled for kernels.
  llvm::DenseMap<Type, Value> privatizeBroadcastCache;

  // Each gang or worker routine adds up to this many bytes of private data
  // slots, and each vector routine as many per ThreadY row. Callers reserve
  // the cap for a routine defined in another file; the routines that one
  // calls are not counted.
  static constexpr int64_t kMaxRoutineSharedSlotBytes = 256;
  static constexpr int64_t kMaxRoutineRowSlotBytes = 64;
  // A launch that reaches a vector routine has rows of a whole number of
  // 32-thread subgroups, so a block of at most 1024 threads has 32 rows.
  static constexpr int64_t kMaxThreadYRows = 32;
  std::optional<bool> routineCallsItself;
  Block *routineSlotBarrierBlock = nullptr;

  int64_t staticBlockDimX = 1024;
  int64_t staticBlockDimY = 1024;
  int64_t staticBlockDimZ = 1024;

  /// True when the launch is (1, N, 1) with 1 < N <= subgroupSize, so every
  /// worker owns one thread. N is capped by the worker-indexed shared buffers,
  /// which hold subgroupSize entries.
  bool isSingleThreadWorkerLaunch() const {
    return staticBlockDimX == 1 && staticBlockDimZ == 1 &&
           staticBlockDimY > 1 && staticBlockDimY <= options.subgroupSize;
  }

  /// True when only worker reductions would need the rows aligned. They combine
  /// their partials in the lowest N threads of the block, not within a row, so
  /// a row may sit anywhere in a subgroup. Array accumulates use atomics
  /// instead and still need alignment.
  bool isWorkerOnlyShuffleLaunch() const {
    return hasThreadYReduction && !hasThreadXReduction &&
           !hasThreadLevelArrayReduction && staticBlockDimZ == 1 &&
           staticBlockDimY > 1 && staticBlockDimY <= options.subgroupSize &&
           options.subgroupSize % staticBlockDimX == 0;
  }

  acc::DefaultACCToGPUMappingPolicy defaultPolicy;
  SharedMemoryBudget sharedMemBudget;
  SmallVector<std::string> sharedMemPrivateVarNames;
  SmallVector<std::string> threadPrivateVarNames;
  SmallVector<std::string> globalMemVarNames;
  llvm::SmallVector<Operation *, 4> deferredBarrierSeqLoops;

  Value getThreadId(Location loc, gpu::Dimension dim) {
    return gpu::ThreadIdOp::create(rewriter, loc, rewriter.getIndexType(), dim);
  }

  Value getBlockDim(Location loc, gpu::Dimension dim) {
    return gpu::BlockDimOp::create(rewriter, loc, rewriter.getIndexType(), dim);
  }

  /// Thread id for \p proc, from the launch op or the routine context map.
  Value getGPUThreadIdFor(gpu::Processor proc) {
    return getGPUThreadId(proc, getLaunch(), threadIdMap);
  }

  /// Grid/block dimension for \p proc, from the launch op or routine map.
  Value getGPUSizeFor(gpu::Processor proc) {
    return getGPUSize(proc, getLaunch(), dimensionMap);
  }
};

int64_t ACCCGToGPULowering::getElementSizeInBytes(Location loc,
                                                  Type elementType) const {
  ModuleOp module = computeRegion->getParentOfType<ModuleOp>();
  if (std::optional<acc::TypeSizeAndAlignment> sizeAndAlignment =
          accSupport.getTypeSizeAndAlignment(elementType, module)) {
    return sizeAndAlignment->first.getFixedValue();
  }
  std::string msg;
  llvm::raw_string_ostream os(msg);
  os << "element size computation for unsupported type: " << elementType;
  (void)accSupport.emitNYI(loc, os.str());
  return 0;
}

bool ACCCGToGPULowering::canUseStackAlloca(
    MemRefType baseTy, Location loc, int64_t maxThreadPrivateStack) const {
  for (int64_t dim : baseTy.getShape())
    if (dim == ShapedType::kDynamic)
      return false;
  int64_t elementSize = getElementSizeInBytes(loc, baseTy.getElementType());
  int64_t numElements = 1;
  for (int64_t dim : baseTy.getShape()) {
    if (numElements > maxThreadPrivateStack / std::max<int64_t>(dim, 1))
      return false;
    numElements *= dim;
  }
  return elementSize * numElements < maxThreadPrivateStack;
}

/// True if the accumulate spans a block dim or is nested in a block-mapped
/// loop, i.e. each block owns the elements it reduces across threads. A
/// thread-only accumulate with no block context grid-strides its element loop
/// onto blocks, so per-thread partials would be dropped; such reductions must
/// stay shared.
static bool reductionHasBlockContext(acc::ReductionAccumulateArrayOp accArr) {
  auto hasBlock = [](mlir::acc::GPUParallelDimsAttr parDims) {
    return parDims && llvm::any_of(parDims.getArray(),
                                   [](auto pd) { return pd.isAnyBlock(); });
  };
  if (hasBlock(accArr.getParDimsAttr()))
    return true;
  for (scf::ParallelOp loop = accArr->getParentOfType<scf::ParallelOp>(); loop;
       loop = loop->getParentOfType<scf::ParallelOp>()) {
    if (hasBlock(mlir::acc::getParDimsAttr(loop)))
      return true;
  }
  return false;
}

/// Returns the array reduction accumulate (through cast/view ops) that \p v
/// feeds if it needs per-thread storage: its par_dims include a thread dim
/// and it has block context so the cross-thread all_reduce is well defined.
static acc::ReductionAccumulateArrayOp perThreadArrayReductionAccum(Value v) {
  SmallVector<Value> worklist{v};
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    for (Operation *user : cur.getUsers()) {
      if (acc::ReductionAccumulateArrayOp accArr =
              dyn_cast<acc::ReductionAccumulateArrayOp>(user)) {
        bool hasThread = false;
        for (auto pd : accArr.getParDims().getArray())
          hasThread |= pd.isAnyThread();
        if (hasThread && reductionHasBlockContext(accArr))
          return accArr;
        continue;
      }
      SmallVector<Value> through;
      if (getPassThroughResults(user, cur, through))
        worklist.append(through.begin(), through.end());
      else if (isa<ViewLikeOpInterface>(user))
        worklist.append(user->result_begin(), user->result_end());
    }
  }
  return nullptr;
}

/// Store the reduction identity to every element of a freshly allocated
/// per-thread array accumulator so all lanes start from identity (the original
/// init loop may only run on one lane).
static void initPerThreadArrayAccum(OpBuilder &b, Location loc, Value alloca,
                                    MemRefType baseTy,
                                    acc::ReductionOperator redOp) {
  assert(baseTy.getRank() > 0 && baseTy.hasStaticShape() &&
         "per-thread array reduction accumulator must be static ranked");
  Value ident = createIdentityValue(b, loc, baseTy.getElementType(), redOp,
                                    /*useOnlyFiniteValue=*/true);
  Value lb = arith::ConstantIndexOp::create(b, loc, 0);
  Value step = arith::ConstantIndexOp::create(b, loc, 1);
  SmallVector<Value> indices;
  auto buildLoopNest = [&](auto &&self, unsigned dim) -> void {
    if (dim == baseTy.getRank()) {
      memref::StoreOp::create(b, loc, ident, alloca, indices);
      return;
    }

    Value ub = arith::ConstantIndexOp::create(b, loc, baseTy.getShape()[dim]);
    auto forOp = scf::ForOp::create(b, loc, lb, ub, step);
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPoint(forOp.getBody()->getTerminator());
    indices.push_back(forOp.getInductionVar());
    self(self, dim + 1);
    indices.pop_back();
  };
  buildLoopNest(buildLoopNest, 0);
}

/// True when \p writer stores a value other than the reduction identity of
/// \p accArr. The per-thread partials of an array reduction are combined
/// across the accumulate's thread dims, so such a store must run on a single
/// lane of those dims: running it on every lane would add its contribution
/// once per lane. Storing the identity is safe on every lane, and is how every
/// lane's partial gets initialized.
static bool
isArrayReductionPartialUpdate(Operation *writer,
                              acc::ReductionAccumulateArrayOp accArr) {
  memref::StoreOp store = dyn_cast<memref::StoreOp>(writer);
  if (!store)
    return false;
  Value value = store.getValueToStore();
  Type type = value.getType();
  if (!type.isIntOrFloat())
    return false;
  std::optional<arith::AtomicRMWKind> kind =
      translateACCReductionOperator(accArr.getReductionOperator(), type);
  if (!kind)
    return false;
  bool isFloatKind = llvm::is_contained(
      {arith::AtomicRMWKind::addf, arith::AtomicRMWKind::mulf,
       arith::AtomicRMWKind::maximumf, arith::AtomicRMWKind::maxnumf,
       arith::AtomicRMWKind::minimumf, arith::AtomicRMWKind::minnumf},
      *kind);
  if (isFloatKind != isa<FloatType>(type))
    return false;
  Attribute cst;
  if (!matchPattern(value, m_Constant(&cst)))
    return true;
  OpBuilder b(writer->getContext());
  for (bool useOnlyFiniteValue : {true, false}) {
    TypedAttr ident = arith::getIdentityValueAttr(
        *kind, type, b, writer->getLoc(), useOnlyFiniteValue);
    if (cst == ident)
      return false;
    FloatAttr cstFloat = dyn_cast<FloatAttr>(cst);
    FloatAttr identFloat = dyn_cast_if_present<FloatAttr>(ident);
    if (cstFloat && identFloat &&
        cstFloat.getValue().compare(identFloat.getValue()) ==
            llvm::APFloat::cmpEqual)
      return false;
  }
  return true;
}

std::optional<int64_t>
ACCCGToGPULowering::isEligibleForSharedMemory(acc::PrivateLocalOp privateLocal,
                                              MemRefType baseTy) {
  // Cross-thread array reduction accumulators must stay per-thread when their
  // storage scope includes thread_x. Gang-/worker-scoped array temps remain
  // eligible for shared memory.
  if (perThreadArrayReductionAccum(privateLocal.getResult()) &&
      storageHasThreadX(privateLocal, computeRegion))
    return std::nullopt;
  ModuleOp module = computeRegion->getParentOfType<ModuleOp>();
  FailureOr<bool> isCandidate = isPrivateLocalSharedMemoryCandidate(
      privateLocal, computeRegion, module, defaultPolicy, &accSupport);
  if (failed(isCandidate)) {
    hasFailed = true;
    return std::nullopt;
  }
  if (!isCandidate.value())
    return std::nullopt;
  std::optional<int64_t> upperBound =
      getPrivateLocalSharedMemoryUpperBoundBytes(
          privateLocal, computeRegion, module, defaultPolicy, &accSupport);
  assert(upperBound && "candidate private_local must have an upper bound");
  int64_t elementSize =
      getElementSizeInBytes(privateLocal.getLoc(), baseTy.getElementType());
  int64_t numElements = 1;
  for (int64_t dim : baseTy.getShape())
    numElements *= dim;
  return *upperBound / (elementSize * numElements);
}

bool ACCCGToGPULowering::tryAllocateSharedMemory(int64_t bytes) {
  return sharedMemBudget.tryAllocate(bytes);
}

void ACCCGToGPULowering::recordThreadPrivate(acc::PrivateLocalOp privateLocal) {
  std::string varName = accSupport.getVariableName(privateLocal.getResult());
  // A name that could not be recovered, or a compiler temp are skipped.
  if (varName.empty())
    return;
  // The same variable reaches this point once per acc.private_local it has.
  if (!llvm::is_contained(threadPrivateVarNames, varName))
    threadPrivateVarNames.push_back(varName);
}

void ACCCGToGPULowering::recordGlobalMemory(acc::PrivatizeOp privatizeOp) {
  std::string varName = accSupport.getVariableName(privatizeOp.getResult());
  // A name that could not be recovered, or a compiler temp are skipped.
  if (varName.empty())
    return;
  // The same variable reaches this point once per acc.privatize it has.
  if (!llvm::is_contained(globalMemVarNames, varName))
    globalMemVarNames.push_back(varName);
}

FailureOr<arith::AtomicRMWKind>
ACCCGToGPULowering::getReductionKind(acc::ReductionOperator redOp, Type type,
                                     Location loc) {
  if (std::optional<arith::AtomicRMWKind> kind =
          translateACCReductionOperator(redOp, type))
    return *kind;

  std::string msg;
  llvm::raw_string_ostream os(msg);
  os << "reduction operator (" << redOp << ") for type " << type;
  (void)accSupport.emitNYI(loc, os.str());
  return failure();
}

LogicalResult ACCCGToGPULowering::checkReductionOperatorSupported(
    acc::ReductionOperator redOp, Type type, Location loc) {
  if (auto reducible = dyn_cast<acc::ReducibleType>(type)) {
    if (reducible.supportsReductionOperator(redOp))
      return success();
  } else if (translateACCReductionOperator(redOp, type)) {
    return success();
  }

  std::string msg;
  llvm::raw_string_ostream os(msg);
  os << "reduction operator (" << redOp << ") for type " << type;
  (void)accSupport.emitNYI(loc, os.str());
  return failure();
}

LogicalResult ACCCGToGPULowering::rewrite() {

  // Pre-compute if thread-level reductions exist. ThreadY reduction generates
  // shuffles which require subgroup alignment (blockDim.x = subgroupSize),
  // meaning ThreadX lanes exist even without explicit ThreadX parallelism.
  // ThreadX is tracked too, to tell worker-only reductions from row shuffles.
  computeRegion->walk([&](acc::ReductionAccumulateOp op) {
    for (auto parDim : op.getParDimsAttr().getArray()) {
      hasThreadXReduction |= parDim.isThreadX();
      hasThreadYReduction |= parDim.isThreadY();
    }
  });
  computeRegion->walk([&](acc::ReductionAccumulateArrayOp op) {
    bool hasThread = false;
    for (auto parDim : op.getParDimsAttr().getArray()) {
      if (!parDim.isAnyBlock())
        hasThreadLevelArrayReduction = true;
      hasThread |= parDim.isAnyThread();
    }
    if (hasThread)
      if (acc::PrivateLocalOp privateLocal =
              getPrivateLocalForMemref(op.getMemref()))
        threadArrayAccumulators.try_emplace(privateLocal, op);
  });

  // Pre-compute if any thread-level (vector or worker) routine call exists.
  // Such routines partition work across ThreadX/ThreadY and emit workgroup-wide
  // barriers internally (e.g. for shared memory alloca synchronization), so all
  // workgroup threads must reach the call site for those barriers to converge.
  computeRegion->walk([&](CallOpInterface callOp) -> WalkResult {
    if (mlir::acc::GPUParallelDimAttr parDim =
            getAccRoutineCallParDim(callOp, defaultPolicy)) {
      if (parDim.isThreadX() || parDim.isThreadY()) {
        hasThreadLevelRoutineCall = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });

  Location loc = computeRegion->getLoc();
  Value constantOne = arith::ConstantIndexOp::create(rewriter, loc, 1);

  auto launchArgument = [&](gpu::Processor processor) -> Value {
    mlir::acc::GPUParallelDimAttr parDim = mlir::acc::GPUParallelDimAttr::get(
        computeRegion->getContext(), processor);
    std::optional<Value> maybeLaunchArg =
        computeRegion.getKnownLaunchArg(parDim);
    LLVM_DEBUG(llvm::dbgs() << "ACCCGToGPU: launch-arg: "
                            << " parDim: " << parDim << " gpu: " << processor
                            << " widthValue: "
                            << maybeLaunchArg.value_or(constantOne) << "\n");

    return getValueOrCreateCastToIndexLike(
        rewriter, loc, rewriter.getIndexType(),
        maybeLaunchArg.value_or(constantOne));
  };
  LLVM_DEBUG(llvm::dbgs() << "ACCCGToGPU: creating gpu launch op: \n");

  // acc.compute_region keeps launch argument as block argument, for rewriting
  // we now replace these with gpu.launch dimensions.
  auto mapLaunchArguments = [&](gpu::Processor processor, Value launchArg) {
    mlir::acc::GPUParallelDimAttr parDim = mlir::acc::GPUParallelDimAttr::get(
        computeRegion->getContext(), processor);
    std::optional<Value> kernelArg = computeRegion.getLaunchArg(parDim);
    if (kernelArg)
      mapping.map(computeRegion.gpuParWidth(processor), launchArg);
  };

  llvm::StringRef blockDimXName = "blockDim.x";
  llvm::StringRef blockDimYName = "blockDim.y";
  std::string deviceLabel = getDeviceRemarkQualifier(options.deviceType);

  if (!computeRegion->getParentOfType<gpu::GPUFuncOp>()) {
    Value blockDimX = launchArgument(gpu::Processor::ThreadX);
    APInt bdxVal;
    if (matchPattern(blockDimX, m_ConstantInt(&bdxVal)))
      staticBlockDimX = bdxVal.getSExtValue();
    Value blockDimY = launchArgument(gpu::Processor::ThreadY);
    APInt bdyVal;
    if (matchPattern(blockDimY, m_ConstantInt(&bdyVal)))
      staticBlockDimY = bdyVal.getSExtValue();
    Value blockDimZ = launchArgument(gpu::Processor::ThreadZ);
    APInt bdzVal;
    if (matchPattern(blockDimZ, m_ConstantInt(&bdzVal)))
      staticBlockDimZ = bdzVal.getSExtValue();
    Value gridDimX = launchArgument(gpu::Processor::BlockX);
    Value gridDimY = launchArgument(gpu::Processor::BlockY);
    Value gridDimZ = launchArgument(gpu::Processor::BlockZ);

    // The format of the message is:
    // Generating [serial] {deviceLabel} code with gridDim=32x1x1
    // blockDim=256x1x1
    accSupport.emitRemark(computeRegion, [&]() {
      auto getName = [&](Value val) -> std::string {
        // A negative width leaves the size to the launch.
        if (std::optional<int64_t> width = getConstantIntValue(val);
            width && *width < 0)
          return "(*)";
        std::string name = accSupport.getVariableName(val);
        return name.empty() ? "(*)" : name;
      };
      bool isEffectivelySerial =
          isConstantIntValue(stripIndexCasts(blockDimX), 1) &&
          isConstantIntValue(stripIndexCasts(blockDimY), 1) &&
          isConstantIntValue(stripIndexCasts(blockDimZ), 1) &&
          isConstantIntValue(stripIndexCasts(gridDimX), 1) &&
          isConstantIntValue(stripIndexCasts(gridDimY), 1) &&
          isConstantIntValue(stripIndexCasts(gridDimZ), 1);
      return (llvm::Twine("Generating ") +
              llvm::Twine(isEffectivelySerial ? "serial " : "") + deviceLabel +
              " code with gridDim=" + getName(gridDimX) + "x" +
              getName(gridDimY) + "x" + getName(gridDimZ) +
              " blockDim=" + getName(blockDimX) + "x" + getName(blockDimY) +
              "x" + getName(blockDimZ))
          .str();
    });

    // Check if kernel has a stream operand for async execution
    if (mlir::Value streamValue = computeRegion.getStream()) {
      LLVM_DEBUG(llvm::dbgs()
                 << "\nDEBUG: Creating async gpu.launch with stream: "
                 << streamValue << "\n");
      launch = gpu::LaunchOp::create(
          rewriter, loc, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
          blockDimZ,
          /*dynamicSharedMemorySize=*/mlir::Value{},
          /*asyncTokenType=*/
          mlir::gpu::AsyncTokenType::get(rewriter.getContext()));
      // Add the stream as an async dependency
      launch.getAsyncDependenciesMutable().append(streamValue);
    } else {
      LLVM_DEBUG(llvm::dbgs()
                 << "\nDEBUG: No stream, creating sync gpu.launch\n");
      launch = gpu::LaunchOp::create(rewriter, loc, gridDimX, gridDimY,
                                     gridDimZ, blockDimX, blockDimY, blockDimZ);
    }

    // Transfer kernel function name and module name from acc.compute_region to
    // gpu.launch if present
    if (auto kernelFuncName = computeRegion.getKernelFuncNameAttr())
      launch.setFunctionAttr(kernelFuncName);
    if (auto kernelModuleName = computeRegion.getKernelModuleNameAttr())
      launch.setModuleAttr(kernelModuleName);

    rewriter.setInsertionPointToEnd(&launch.getBody().front());
    gpu::TerminatorOp::create(rewriter, loc);
    rewriter.setInsertionPointToStart(&launch.getBody().front());
    mapLaunchArguments(gpu::Processor::BlockX,
                       gpu::GridDimOp::create(rewriter, loc,
                                              rewriter.getIndexType(),
                                              gpu::Dimension::x));
    mapLaunchArguments(gpu::Processor::BlockY,
                       gpu::GridDimOp::create(rewriter, loc,
                                              rewriter.getIndexType(),
                                              gpu::Dimension::y));
    mapLaunchArguments(gpu::Processor::BlockZ,
                       gpu::GridDimOp::create(rewriter, loc,
                                              rewriter.getIndexType(),
                                              gpu::Dimension::z));
    mapLaunchArguments(gpu::Processor::ThreadX,
                       gpu::BlockDimOp::create(rewriter, loc,
                                               rewriter.getIndexType(),
                                               gpu::Dimension::x));
    mapLaunchArguments(gpu::Processor::ThreadY,
                       gpu::BlockDimOp::create(rewriter, loc,
                                               rewriter.getIndexType(),
                                               gpu::Dimension::y));
    mapLaunchArguments(gpu::Processor::ThreadZ,
                       gpu::BlockDimOp::create(rewriter, loc,
                                               rewriter.getIndexType(),
                                               gpu::Dimension::z));
  } else {
    // Do not create gpu.launch for acc routine and map
    // to block/thread index and block/grid size instead
    // of launch arguments, using created maps.
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(computeRegion->getBlock());
    createForAllDimensions(rewriter, loc, threadIdMap, dimensionMap);
    mapLaunchArguments(gpu::Processor::BlockX,
                       dimensionMap[gpu::Processor::BlockX]);
    mapLaunchArguments(gpu::Processor::BlockY,
                       dimensionMap[gpu::Processor::BlockY]);
    mapLaunchArguments(gpu::Processor::BlockZ,
                       dimensionMap[gpu::Processor::BlockZ]);
    mapLaunchArguments(gpu::Processor::ThreadX,
                       dimensionMap[gpu::Processor::ThreadX]);
    mapLaunchArguments(gpu::Processor::ThreadY,
                       dimensionMap[gpu::Processor::ThreadY]);
    mapLaunchArguments(gpu::Processor::ThreadZ,
                       dimensionMap[gpu::Processor::ThreadZ]);
  }

  // Map input arguments for compute region; we go from an IsolatedFromAbove
  // operation to gpu.launch which is not IsolatedFromAbove.
  preparePrivatizeExtentInsOperands();
  Block *body = computeRegion.getBody();
  unsigned numLaunchArgs = computeRegion.getLaunchArgs().size();
  ValueRange inputArgs = computeRegion.getInputArgs();
  for (unsigned i = numLaunchArgs; i < body->getNumArguments(); ++i)
    mapping.map(body->getArgument(i), inputArgs[i - numLaunchArgs]);

  assert(computeRegion.getRegion().hasOneBlock() &&
         "compute region only supports one block region for now");
  // process all operations inside kernel region
  for (auto &op : computeRegion.getRegion().getBlocks().front().getOperations())
    processOp(&op);

  for (auto &parLoop : loopReductions)
    postprocessLoopReduction(parLoop);

  // Replace combine reloads of a reduction slot with the block-reduced value.
  // Only when it dominates the reload; otherwise keep the reload.
  if (!pendingCombineReloads.empty() && launch) {
    DominanceInfo domInfo(launch);
    for (auto &[slot, loadOp] : pendingCombineReloads) {
      llvm::DenseMap<Value, Value>::iterator it =
          reductionAccumValue.find(slot);
      if (it == reductionAccumValue.end())
        continue;
      if (!domInfo.dominates(it->second, loadOp.getOperation()))
        continue;
      rewriter.replaceOp(loadOp, ValueRange{it->second});
    }
  }

  if (launch) {
    const int64_t subgroupSize = options.subgroupSize;
    const int64_t subgroupAlignMask = subgroupSize - 1;

    // Adjust blockDim.x to be a multiple of subgroupSize. This is required
    // because:
    // - Subgroup reductions (gpu.all_reduce) require full subgroups
    // - Per-row workgroup barriers require blockDim.x aligned to subgroupSize
    // Tracked apart because only a ThreadX reduction shuffles within the row,
    // so only it needs the row to start at a subgroup boundary.
    bool needsThreadXAlign = false;
    bool needsThreadYAlign = false;
    bool alignThreadXReduction =
        getConstantIntValue(launch.getBlockSizeY()) != 1 ||
        getConstantIntValue(launch.getBlockSizeZ()) != 1;

    // A reduction over both dimensions counts as a ThreadX one: it still
    // shuffles ThreadX lanes within the row.
    auto classifyAllReduce = [&](gpu::AllReduceOp allReduce) {
      bool hasThreadX = false;
      bool hasThreadY = false;
      for (auto parDim : mlir::acc::getParDimsAttr(allReduce).getArray()) {
        hasThreadX |= parDim.isThreadX();
        hasThreadY |= parDim.isThreadY();
      }
      if (hasThreadX && alignThreadXReduction)
        needsThreadXAlign = true;
      else if (hasThreadY)
        needsThreadYAlign = true;
    };

    launch.walk(classifyAllReduce);
    // Also check if called routines have thread-level reductions.
    launch.walk([&](func::CallOp callOp) {
      if (gpu::GPUFuncOp callee =
              callOp->getParentOfType<ModuleOp>().lookupSymbol<gpu::GPUFuncOp>(
                  callOp.getCallee()))
        callee.walk(classifyAllReduce);
    });

    bool isShuffleEnabled = needsThreadXAlign || needsThreadYAlign;

    std::optional<int64_t> constBlockDimX =
        getConstantIntValue(launch.getBlockSizeX());
    std::optional<int64_t> constBlockDimY =
        getConstantIntValue(launch.getBlockSizeY());
    std::optional<int64_t> constBlockDimZ =
        getConstantIntValue(launch.getBlockSizeZ());

    // Skip subgroup alignment only when the total thread count is already
    // below a subgroup (constant blockDim.x in 2..subgroupSize-1 and
    // constant blockDim.y/z == 1). If blockDim.y/z > 1 or is unknown,
    // padding blockDim.x to a subgroup is still required so subgroups don't
    // cross row boundaries for row-local shuffle/ThreadY-barrier reductions.
    bool skipAlign = constBlockDimX && constBlockDimY && constBlockDimZ &&
                     *constBlockDimX > 1 && *constBlockDimX < subgroupSize &&
                     *constBlockDimY == 1 && *constBlockDimZ == 1;

    // Padding a worker-only launch divides blockDim.y by the same factor and
    // leaves the folded-away workers as ThreadX lanes redoing each other's
    // work, so keep its shape instead.
    if (isSingleThreadWorkerLaunch())
      skipAlign = true;
    if (needsThreadYAlign && !needsThreadXAlign && !hasThreadYBarrier &&
        isWorkerOnlyShuffleLaunch())
      skipAlign = true;

    if ((isShuffleEnabled || hasThreadYBarrier) && !skipAlign) {
      rewriter.setInsertionPoint(launch);

      Value curBlockDimX = launch.getBlockSizeX();
      Value curBlockDimY = launch.getBlockSizeY();
      Value curBlockDimZ = launch.getBlockSizeZ();

      // Emit a report on changing parallelism.
      accSupport.emitRemark(computeRegion, [&]() {
        auto getName = [&](Value val) -> std::string {
          std::string name = accSupport.getVariableName(val);
          return name.empty() ? "(*)" : name;
        };
        std::string blockDimXValStr = getName(curBlockDimX);
        std::string blockDimYValStr = getName(curBlockDimY);
        llvm::StringRef kind =
            isShuffleEnabled ? "Shuffle reduction" : "ThreadY barrier";
        return (llvm::Twine(kind) +
                " is generated while adjusting the number of threads into "
                "groups of " +
                llvm::Twine(subgroupSize) + ".\n\t" + blockDimXName + ": `" +
                blockDimXValStr + "` to `((" + blockDimXValStr + " + " +
                llvm::Twine(subgroupAlignMask) + ") / " +
                llvm::Twine(subgroupSize) + ") * " + llvm::Twine(subgroupSize) +
                "`\n" + "\t" + blockDimYName + ": `" + blockDimYValStr +
                "` to `max(1, (new-" + blockDimXName + " * " + blockDimYValStr +
                ") / new-" + blockDimXName + ")`")
            .str();
      });

      // Update the ThreadX length and the numbers of ThreadY and ThreadZ.
      // When the original block dimensions are compile-time
      // constants, compute the adjusted dimensions as constants directly so
      // that the GpuKernelOutliningPass can set `known_block_size` on the
      // outlined gpu.func.
      Value newBlockDimX, newBlockDimY, newBlockDimZ;
      if (constBlockDimX && constBlockDimY && constBlockDimZ) {
        int64_t bdx = *constBlockDimX;
        int64_t bdy = *constBlockDimY;
        int64_t bdz = *constBlockDimZ;
        int64_t alignedBdx =
            ((bdx + subgroupAlignMask) / subgroupSize) * subgroupSize;
        int64_t numXYThreads = bdx * bdy;
        int64_t numThreads = numXYThreads * bdz;
        int64_t newBdy = std::max<int64_t>(1, numXYThreads / alignedBdx);
        int64_t newBdz =
            std::max<int64_t>(1, numThreads / (alignedBdx * newBdy));
        newBlockDimX =
            arith::ConstantIndexOp::create(rewriter, loc, alignedBdx);
        newBlockDimY = arith::ConstantIndexOp::create(rewriter, loc, newBdy);
        newBlockDimZ = arith::ConstantIndexOp::create(rewriter, loc, newBdz);
      } else {
        // numXYThreads = blockDim.x * blockDim.y
        Value numXYThreads =
            arith::MulIOp::create(rewriter, loc, curBlockDimX, curBlockDimY);
        Value numThreads =
            arith::MulIOp::create(rewriter, loc, numXYThreads, curBlockDimZ);
        // blockDim.x = ((blockDim.x + mask) / subgroupSize) * subgroupSize
        Value cstMask =
            arith::ConstantIndexOp::create(rewriter, loc, subgroupAlignMask);
        Value cstSubgroupSize =
            arith::ConstantIndexOp::create(rewriter, loc, subgroupSize);
        Value padded =
            arith::AddIOp::create(rewriter, loc, curBlockDimX, cstMask);
        Value subgroupsRequired =
            arith::DivUIOp::create(rewriter, loc, padded, cstSubgroupSize);
        newBlockDimX = arith::MulIOp::create(rewriter, loc, subgroupsRequired,
                                             cstSubgroupSize);
        // blockDim.y = max(1, numXYThreads / blockDim.x)
        Value quotient =
            arith::DivUIOp::create(rewriter, loc, numXYThreads, newBlockDimX);
        Value cst1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
        newBlockDimY = arith::MaxUIOp::create(rewriter, loc, cst1, quotient);
        // blockDim.z = max(1, numThreads / (blockDim.x * blockDim.y))
        Value newNumXYThreads =
            arith::MulIOp::create(rewriter, loc, newBlockDimX, newBlockDimY);
        quotient =
            arith::DivUIOp::create(rewriter, loc, numThreads, newNumXYThreads);
        newBlockDimZ = arith::MaxUIOp::create(rewriter, loc, cst1, quotient);
      }

      launch.getBlockSizeXMutable().assign(newBlockDimX);
      launch.getBlockSizeYMutable().assign(newBlockDimY);
      launch.getBlockSizeZMutable().assign(newBlockDimZ);
    }
  }

  if (hasFailed)
    return failure();

  if (!threadPrivateVarNames.empty()) {
    accSupport.emitRemark(computeRegion, [&]() {
      return (llvm::Twine("Local memory or registers used for ") +
              llvm::join(threadPrivateVarNames, ","))
          .str();
    });
  }

  if (!sharedMemPrivateVarNames.empty()) {
    accSupport.emitRemark(computeRegion, [&]() {
      return (llvm::Twine("GPU shared memory used for ") +
              llvm::join(sharedMemPrivateVarNames, ","))
          .str();
    });
  }

  if (!globalMemVarNames.empty()) {
    accSupport.emitRemark(computeRegion, [&]() {
      return (llvm::Twine("GPU global memory used for ") +
              llvm::join(globalMemVarNames, ","))
          .str();
    });
  }

  rewriter.eraseOp(computeRegion);
  return success();
}

/// True when this accumulate is redundant in a nested reduction chain: the
/// value is a load of the destination memref and a sibling
/// acc.reduction_combine with block par_dims has already reduced %M across
/// threads in the block.
///
///   %v = memref.load %M[]
///   acc.reduction_accumulate %v to %M ...
///   acc.reduction_combine %M into %parent ... {block par_dims}
///
/// Lowering the accumulate again would double-count. Detection is structural;
/// nested reductions into per-thread privates do not match because their
/// combines are not block-scoped.
static bool isRedundantChainAccumulate(acc::ReductionAccumulateOp op) {
  Value memref = op.getMemref();
  memref::LoadOp loadOp = op.getValue().getDefiningOp<memref::LoadOp>();
  if (!loadOp || loadOp.getMemRef() != memref)
    return false;
  for (Operation *user : memref.getUsers()) {
    acc::ReductionCombineOp combineOp = dyn_cast<acc::ReductionCombineOp>(user);
    if (!combineOp || combineOp.getDestMemref() != memref)
      continue;
    SmallVector<mlir::acc::GPUParallelDimAttr> parDims =
        getReductionCombineParDims(combineOp);
    if (llvm::any_of(parDims, [](mlir::acc::GPUParallelDimAttr d) {
          return d.isAnyBlock();
        })) {
      return true;
    }
  }
  return false;
}

static GPUParallelDimsAttr
getPrivateParDims(acc::PrivateLocalOp privateLocal,
                  acc::ComputeRegionOp computeRegion) {
  if (GPUParallelDimsAttr parDims = acc::getParDimsAttr(privateLocal))
    return parDims;
  if (acc::PrivatizeOp privatize = getPrivatizeOp(privateLocal, computeRegion))
    return privatize.getParDimsAttr();
  return {};
}

/// True when \p privateLocal has one private slot per ThreadY row.
static bool isThreadYPrivate(acc::PrivateLocalOp privateLocal, bool allowBlock,
                             acc::ComputeRegionOp computeRegion) {
  if (!privateLocal)
    return false;
  GPUParallelDimsAttr parDims = getPrivateParDims(privateLocal, computeRegion);
  if (!parDims)
    return false;
  return llvm::any_of(parDims.getArray(),
                      [](auto dim) { return dim.isThreadY(); }) &&
         llvm::all_of(parDims.getArray(), [=](auto dim) {
           return dim.isThreadY() || (allowBlock && dim.isAnyBlock());
         });
}

struct ThreadYBroadeningInfo {
  bool hasActiveWorkerCombine = false;
  bool hasExplicitInactiveCombine = false;
  bool hasBroadeningConflict = false;
  Operation *diagnosticOp = nullptr;

  void merge(const ThreadYBroadeningInfo &other) {
    hasActiveWorkerCombine |= other.hasActiveWorkerCombine;
    hasExplicitInactiveCombine |= other.hasExplicitInactiveCombine;
    hasBroadeningConflict |= other.hasBroadeningConflict;
    if (!diagnosticOp)
      diagnosticOp = other.diagnosticOp;
  }
};

/// True when executing \p op on additional ThreadY rows may change behavior.
static bool hasUnsafeEffectsWhenBroadening(Operation *op) {
  if (auto effectOp = dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<MemoryEffects::EffectInstance> effects;
    effectOp.getEffects(effects);
    return llvm::any_of(effects, [](const auto &effect) {
      return !isa<MemoryEffects::Read>(effect.getEffect());
    });
  }
  return !op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
}

/// True when \p accumulator is the destination of a separate block-scoped
/// combine, so it holds a distinct per-worker partial rather than a broadcast.
static bool isFedByInnerBlockCombine(acc::PrivateLocalOp accumulator,
                                     Operation *selfCombine) {
  if (!accumulator)
    return false;
  for (Operation *user : accumulator.getResult().getUsers()) {
    if (user == selfCombine)
      continue;
    auto combineOp = dyn_cast<acc::ReductionCombineOp>(user);
    if (!combineOp ||
        unwrapMemRefConversion(combineOp.getDestMemref()).getDefiningOp() !=
            accumulator.getOperation())
      continue;
    SmallVector<mlir::acc::GPUParallelDimAttr> parDims =
        getReductionCombineParDims(combineOp);
    if (llvm::any_of(parDims, [](mlir::acc::GPUParallelDimAttr d) {
          return d.isAnyBlock();
        }))
      return true;
  }
  return false;
}

/// Records whether \p combineOp requires ThreadY to remain active.
static void classifyThreadYCombine(ThreadYBroadeningInfo &info,
                                   Operation *combineOp, Value src, Value dest,
                                   ArrayRef<GPUParallelDimAttr> parDims,
                                   acc::ComputeRegionOp computeRegion) {
  bool hasThreadY = llvm::any_of(
      parDims, [](GPUParallelDimAttr parDim) { return parDim.isThreadY(); });
  bool hasBlock = llvm::any_of(
      parDims, [](GPUParallelDimAttr parDim) { return parDim.isAnyBlock(); });
  acc::PrivateLocalOp srcPrivate =
      unwrapMemRefConversion(src).getDefiningOp<acc::PrivateLocalOp>();
  acc::PrivateLocalOp destPrivate =
      unwrapMemRefConversion(dest).getDefiningOp<acc::PrivateLocalOp>();
  bool hasPrivateDest = isa<acc::ReductionCombineOp>(combineOp) && srcPrivate &&
                        destPrivate &&
                        getPrivatizeOp(srcPrivate, computeRegion) !=
                            getPrivatizeOp(destPrivate, computeRegion);
  if (hasThreadY && hasBlock &&
      isThreadYPrivate(srcPrivate, hasPrivateDest, computeRegion)) {
    info.hasActiveWorkerCombine = true;
    return;
  }

  // A block_y+thread_y accumulator fed by an inner block-scoped combine holds
  // a distinct partial per worker row, so its combine runs on every row; a
  // plain worker accumulate broadcasts via all_reduce and stays row-zero.
  if (hasThreadY && hasBlock &&
      isThreadYPrivate(srcPrivate, /*allowBlock=*/true, computeRegion) &&
      isFedByInnerBlockCombine(srcPrivate, combineOp)) {
    info.hasActiveWorkerCombine = true;
    return;
  }

  info.hasExplicitInactiveCombine = true;
  if (!info.diagnosticOp)
    info.diagnosticOp = combineOp;
}

/// ThreadY must remain active for hierarchical combines over worker rows.
/// Broadening is rejected when siblings require inactive ThreadY or have side
/// effects; nested predicates enforce their own safety.
static ThreadYBroadeningInfo
analyzeThreadYBroadening(Block &predicateBlock,
                         acc::ComputeRegionOp computeRegion) {
  ThreadYBroadeningInfo info;
  for (Operation &nestedOp : predicateBlock) {
    if (acc::PredicateRegionOp nestedPredicate =
            dyn_cast<acc::PredicateRegionOp>(nestedOp)) {
      ThreadYBroadeningInfo nestedInfo = analyzeThreadYBroadening(
          nestedPredicate.getRegion().front(), computeRegion);
      info.hasActiveWorkerCombine |= nestedInfo.hasActiveWorkerCombine;
      continue;
    }
    if (acc::ReductionCombineOp combineOp =
            dyn_cast<acc::ReductionCombineOp>(nestedOp)) {
      classifyThreadYCombine(
          info, combineOp, combineOp.getSrcMemref(), combineOp.getDestMemref(),
          getReductionCombineParDims(combineOp), computeRegion);
      continue;
    }
    if (acc::ReductionCombineRegionOp combineRegionOp =
            dyn_cast<acc::ReductionCombineRegionOp>(nestedOp)) {
      classifyThreadYCombine(info, combineRegionOp, combineRegionOp.getSrcVar(),
                             combineRegionOp.getDestVar(),
                             getReductionCombineParDims(combineRegionOp),
                             computeRegion);
      continue;
    }
    if (nestedOp.getNumRegions() != 0) {
      if (hasUnsafeEffectsWhenBroadening(&nestedOp)) {
        info.hasBroadeningConflict = true;
        if (!info.diagnosticOp)
          info.diagnosticOp = &nestedOp;
      }
      for (Region &region : nestedOp.getRegions())
        for (Block &nestedBlock : region)
          info.merge(analyzeThreadYBroadening(nestedBlock, computeRegion));
      continue;
    }
    if (hasUnsafeEffectsWhenBroadening(&nestedOp)) {
      info.hasBroadeningConflict = true;
      if (!info.diagnosticOp)
        info.diagnosticOp = &nestedOp;
    }
  }
  return info;
}

std::pair<SmallVector<mlir::acc::GPUParallelDimAttr>,
          SmallVector<mlir::acc::GPUParallelDimAttr>>
ACCCGToGPULowering::computeActiveAndInactiveParDims(Operation *op,
                                                    Block *block) {
  MLIRContext *ctx = computeRegion->getContext();

  mlir::acc::GPUParallelDimAttr routineParDim;
  if (isInsideACCSpecializedRoutine(computeRegion)) {
    FunctionOpInterface funcOp =
        computeRegion->getParentOfType<FunctionOpInterface>();
    routineParDim = getSpecializedRoutineDim(funcOp, defaultPolicy);
  }

  // The active set is precomputed separately from the ownership par_dims for
  // privatizations, and a predicate region may likewise state which dims run
  // it unpredicated; prefer that attribute when present. The inactive dims are
  // the launch dims which are not active.
  if (isa<acc::PrivateLocalOp, acc::PrivatizeOp, acc::PredicateRegionOp>(op)) {
    if (mlir::acc::ActiveParDimsAttr precomputedActiveParDims =
            getActiveParDimsAttr(op)) {
      mlir::acc::GPUParallelDimAttr lowestParDim =
          mlir::acc::GPUParallelDimAttr::threadXDim(ctx);

      SmallVector<mlir::acc::GPUParallelDimAttr> launchParDims;
      if (routineParDim) {
        for (mlir::acc::GPUParallelDimAttr parDim = routineParDim;
             parDim.getOrder() >= lowestParDim.getOrder();
             parDim = parDim.getOneLower()) {
          mlir::acc::insertParDim(launchParDims, parDim);
        }
      } else {
        launchParDims = computeRegion.getLaunchParDims();
      }

      SmallVector<mlir::acc::GPUParallelDimAttr> activeParDims(
          precomputedActiveParDims.getArray());
      SmallVector<mlir::acc::GPUParallelDimAttr> inactiveParDims;
      for (mlir::acc::GPUParallelDimAttr launchParDim : launchParDims) {
        if (launchParDim.getOrder() < lowestParDim.getOrder())
          break;
        if (!llvm::is_contained(activeParDims, launchParDim))
          inactiveParDims.push_back(launchParDim);
      }
      return std::pair{activeParDims, inactiveParDims};
    }
  }

  SmallVector<mlir::acc::GPUParallelDimAttr> ancestorParDims =
      getAncestorParDims(op);
  // Preserve whether there were any structural ancestor par-dims before
  // we start augmenting them based on inner uses (e.g. private_local).
  // This is needed for gang redundancy check - stores to worker-indexed
  // private_local should not disable redundant gang execution.
  bool noStructuralAncestorParDims =
      llvm::none_of(ancestorParDims, [](auto pd) { return !pd.isSeq(); });

  if (routineParDim) {
    if (routineParDim.isThreadX()) {
      mlir::acc::insertParDim(ancestorParDims,
                              mlir::acc::GPUParallelDimAttr::threadYDim(ctx));
    }
    mlir::acc::insertParDim(ancestorParDims,
                            mlir::acc::GPUParallelDimAttr::blockXDim(ctx));
  }

  // acc.private_local should use the same par_dims as acc.reduction_accumulate.
  if (acc::PrivateLocalOp privateLocalOp = dyn_cast<acc::PrivateLocalOp>(op)) {
    for (Operation *user : privateLocalOp.getResult().getUsers()) {
      if (acc::ReductionAccumulateOp accumulateOp =
              dyn_cast<acc::ReductionAccumulateOp>(user)) {
        if (accumulateOp.getMemref() == privateLocalOp.getResult()) {
          for (mlir::acc::GPUParallelDimAttr parDim :
               accumulateOp.getParDims().getArray()) {
            mlir::acc::insertParDim(ancestorParDims, parDim);
          }
        }
      }
      // For decomposed complex reductions, the private_local is consumed
      // by an acc.reduction_combine{,_region} (no acc.reduction_accumulate
      // user). Mirror the par_dims so this private_local is treated as the
      // accumulator at the same parallelism level as a scalar reduction
      // would be (per-thread, not block-shared).
      if (acc::ReductionCombineOp combineOp =
              dyn_cast<acc::ReductionCombineOp>(user)) {
        if (combineOp.getSrcMemref() == privateLocalOp.getResult()) {
          for (mlir::acc::GPUParallelDimAttr parDim :
               getReductionCombineParDims(combineOp)) {
            mlir::acc::insertParDim(ancestorParDims, parDim);
          }
        }
      }
      if (auto combineRegionOp =
              dyn_cast<acc::ReductionCombineRegionOp>(user)) {
        if (combineRegionOp.getSrcVar() == privateLocalOp.getResult()) {
          for (mlir::acc::GPUParallelDimAttr parDim :
               getReductionCombineParDims(combineRegionOp)) {
            mlir::acc::insertParDim(ancestorParDims, parDim);
          }
        }
      }
    }
    // A dynamically-shaped privatization is materialized as a strided view
    // whose type does not reveal its parallel scope. Keep its own par_dims
    // active so the view is materialized (and predicated) per owning
    // thread/block. Statically-shaped privatizations are left to the stack-fit
    // decision so only do this for dynamic shapes.
    acc::PrivateType privTy =
        cast<acc::PrivateType>(privateLocalOp.getPrivatized().getType());
    MemRefType baseTy = getPrivateBaseMemRefType(
        privTy.getBaseTy(), computeRegion->getParentOfType<ModuleOp>());
    if (!baseTy.hasStaticShape()) {
      GPUParallelDimsAttr ownParDims =
          getPrivateParDims(privateLocalOp, computeRegion);
      if (ownParDims)
        for (GPUParallelDimAttr parDim : ownParDims.getArray())
          mlir::acc::insertParDim(ancestorParDims, parDim);
    }
  }

  bool hasBlock = false;
  for (mlir::acc::GPUParallelDimAttr parDim : ancestorParDims)
    if (parDim.isAnyBlock())
      hasBlock = true;

  mlir::acc::GPUParallelDimAttr lowestParDim =
      mlir::acc::GPUParallelDimAttr::threadXDim(ctx);
  if (block) {
    ThreadYBroadeningInfo threadYInfo =
        analyzeThreadYBroadening(*block, computeRegion);

    auto applyCombineParDims =
        [&](ArrayRef<mlir::acc::GPUParallelDimAttr> combineParDims) {
          for (mlir::acc::GPUParallelDimAttr parDim : combineParDims)
            mlir::acc::removeParDim(ancestorParDims, parDim);
          return success();
        };
    block->walk([&](Operation *op) -> WalkResult {
      // Writes to acc.private_local must keep the privatization's par_dims
      // active so the write runs on all owning threads instead of being
      // predicated to a single lane. The exception is an update of an array
      // reduction partial, which stays on one lane of the thread dims the
      // partials are combined across.
      auto addPrivateStoreParDims = [&](Value target) {
        if (auto privateLocalOp = getPrivateLocalForMemref(target)) {
          GPUParallelDimsAttr parDimsAttr =
              getPrivateParDims(privateLocalOp, computeRegion);
          if (!parDimsAttr)
            return;
          acc::ReductionAccumulateArrayOp accArr =
              threadArrayAccumulators.lookup(privateLocalOp);
          bool isPartialUpdate =
              accArr && isArrayReductionPartialUpdate(op, accArr);
          for (auto parDim : parDimsAttr.getArray()) {
            if (isPartialUpdate && parDim.isAnyThread() &&
                llvm::is_contained(accArr.getParDims().getArray(), parDim))
              continue;
            mlir::acc::insertParDim(ancestorParDims, parDim);
          }
        }
      };
      if (auto memEffects = dyn_cast<MemoryEffectOpInterface>(op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memEffects.getEffects(effects);
        for (const MemoryEffects::EffectInstance &effect : effects) {
          if (isa<MemoryEffects::Write>(effect.getEffect()) &&
              effect.getValue())
            addPrivateStoreParDims(effect.getValue());
        }
      }
      // Consider ACC routine calls; routine calls should be predicated up to
      // one level above the parallel dimension of the callee.
      if (CallOpInterface callOp = dyn_cast<CallOpInterface>(op)) {
        if (mlir::acc::GPUParallelDimAttr parDim =
                getAccRoutineCallParDim(callOp, defaultPolicy)) {
          if (parDim.isBlockZ())
            lowestParDim = parDim;
          else
            lowestParDim = parDim.getOneHigher();
        }
      }
      // acc.reduction_combine_region should be predicated with the par_dims of
      // acc.reduction_accumulate. This is required when using combine between
      // kernel and loop in combined constructs.
      if (acc::ReductionCombineOp reductionCombineOp =
              dyn_cast<acc::ReductionCombineOp>(op)) {
        if (failed(applyCombineParDims(
                getReductionCombineParDims(reductionCombineOp))))
          return WalkResult::interrupt();
      }
      if (acc::ReductionCombineRegionOp combineRegionOp =
              dyn_cast<acc::ReductionCombineRegionOp>(op)) {
        if (failed(applyCombineParDims(
                getReductionCombineParDims(combineRegionOp))))
          return WalkResult::interrupt();
      }
      // An array accumulate reduces across its par_dims via gpu.all_reduce, so
      // all those threads must execute it - treat them as active (unlike the
      // scalar accumulate, which is active through its enclosing scf.parallel).
      if (acc::ReductionAccumulateArrayOp accArrayOp =
              dyn_cast<acc::ReductionAccumulateArrayOp>(op)) {
        for (mlir::acc::GPUParallelDimAttr parDim :
             accArrayOp.getParDims().getArray()) {
          mlir::acc::insertParDim(ancestorParDims, parDim);
        }
      }
      return WalkResult::advance();
    });
    mlir::acc::GPUParallelDimAttr threadY =
        mlir::acc::GPUParallelDimAttr::threadYDim(ctx);
    bool baselineThreadYActive = llvm::is_contained(ancestorParDims, threadY);
    if (threadYInfo.hasActiveWorkerCombine && !baselineThreadYActive) {
      if (threadYInfo.hasExplicitInactiveCombine ||
          threadYInfo.hasBroadeningConflict) {
        Operation *diagnosticOp =
            threadYInfo.diagnosticOp ? threadYInfo.diagnosticOp : op;
        (void)accSupport.emitNYI(
            diagnosticOp->getLoc(),
            "operations in the same predicate region require incompatible "
            "ThreadY predication");
        hasFailed = true;
        return {};
      }
      mlir::acc::insertParDim(ancestorParDims, threadY);
    }
  }

  // Obtain launch dimensions
  SmallVector<mlir::acc::GPUParallelDimAttr> launchParDims;
  if (routineParDim) {
    for (mlir::acc::GPUParallelDimAttr parDim = routineParDim;
         parDim.getOrder() >= lowestParDim.getOrder();
         parDim = parDim.getOneLower()) {
      mlir::acc::insertParDim(launchParDims, parDim);
    }
  } else {
    launchParDims = computeRegion.getLaunchParDims();
  }

  // Compute dimensions that execute op
  SmallVector<mlir::acc::GPUParallelDimAttr> activeParDims, inactiveParDims;
  for (mlir::acc::GPUParallelDimAttr launchParDim : launchParDims) {
    if (launchParDim.getOrder() < lowestParDim.getOrder())
      break;
    if (llvm::find(ancestorParDims, launchParDim) != ancestorParDims.end() ||
        (launchParDim.isAnyBlock() &&
         (noStructuralAncestorParDims || hasBlock))) {
      activeParDims.push_back(launchParDim);
    } else {
      inactiveParDims.push_back(launchParDim);
    }
  }

  return std::pair{activeParDims, inactiveParDims};
}

Value ACCCGToGPULowering::emitPredicate(
    Location loc, SmallVector<mlir::acc::GPUParallelDimAttr> &inactiveParDims) {
  Value predicate;
  for (mlir::acc::GPUParallelDimAttr inactiveParDim : inactiveParDims) {
    Value threadId = getGPUThreadIdFor(inactiveParDim.getProcessor());
    TypedAttr zeroAttr = rewriter.getZeroAttr(threadId.getType());
    Value zero = arith::ConstantOp::create(rewriter, loc, zeroAttr);
    Value cmp = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                      threadId, zero);
    if (predicate)
      predicate = arith::AndIOp::create(rewriter, loc, cmp, predicate);
    else
      predicate = cmp;
  }
  return predicate;
}

void ACCCGToGPULowering::createBarrier(
    Location loc, mlir::acc::GPUParallelDimsAttr parDimsAttr) {
  bool hasAnyBlock = false, hasThreadY = false, hasThreadX = false;
  for (auto parDim : parDimsAttr.getArray()) {
    if (parDim.isAnyBlock())
      hasAnyBlock = true;
    if (parDim.isThreadY())
      hasThreadY = true;
    if (parDim.isThreadX())
      hasThreadX = true;
  }

  if (hasAnyBlock || hasThreadY)
    emitGPUBarrierWorkgroup(rewriter, loc);
  else if (hasThreadX)
    createPerRowBarrier(loc);
}

void ACCCGToGPULowering::createPerRowBarrier(Location loc) {
  // A row of a (1, N, 1) launch is a single thread; a subgroup barrier would
  // instead synchronize N workers.
  if (isSingleThreadWorkerLaunch())
    return;

  // A worker-only row narrower than a subgroup covers only part of one, so
  // synchronize just its lanes. Both paths leave hasThreadYBarrier unset, so
  // the launch is not padded on account of this barrier.
  if (isWorkerOnlyShuffleLaunch() && staticBlockDimX < options.subgroupSize) {
    emitGPUBarrierRow(rewriter, loc, staticBlockDimX, options.subgroupSize);
    return;
  }

  hasThreadYBarrier = true;

  if (staticBlockDimX <= options.subgroupSize) {
    emitGPUBarrierSubgroup(rewriter, loc);
    return;
  }

  if (options.deviceType != mlir::acc::DeviceType::Nvidia) {
    (void)accSupport.emitNYI(
        loc,
        "per-row barrier to support worker parallelism on non-NVIDIA device");
    return;
  }

  // Per-row barrier with fully runtime branching.
  // Three mutually exclusive paths:
  //   blockDim.y == 1    -> gpu.barrier (workgroup-wide, only one worker)
  //   blockDim.x <= subgroupSize -> gpu.barrier scope<subgroup>
  //   blockDim.x > subgroupSize  -> nvvm.barrier (tid.y + 1), blockDim.x
  //   (named)
  //
  // Per-row barriers use tid.y+1 so IDs start at 1, avoiding clash with
  // barrier 0. When blockDim.y >= 16, worker 15's ID (16) wraps to
  // physical barrier 0; this is safe because named barriers are reusable
  // resources - workgroup-wide and per-row barriers on the same physical
  // barrier execute at different program points and never overlap.
  Value blockDimX = gpu::BlockDimOp::create(
      rewriter, loc, rewriter.getIndexType(), gpu::Dimension::x);
  Value blockDimY = gpu::BlockDimOp::create(
      rewriter, loc, rewriter.getIndexType(), gpu::Dimension::y);
  Value cst1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value isSingleWorker = arith::CmpIOp::create(
      rewriter, loc, arith::CmpIPredicate::eq, blockDimY, cst1);

  auto outerIf = scf::IfOp::create(rewriter, loc, isSingleWorker,
                                   /*withElseRegion=*/true);

  // Then: blockDim.y == 1 -> workgroup-wide barrier (safe, only one worker)
  rewriter.setInsertionPointToStart(&outerIf.getThenRegion().front());
  emitGPUBarrierWorkgroup(rewriter, loc);

  // Else: blockDim.y > 1 - choose between subgroup sync and named barrier
  rewriter.setInsertionPointToStart(&outerIf.getElseRegion().front());
  Value cstSubgroupSize =
      arith::ConstantIndexOp::create(rewriter, loc, options.subgroupSize);
  Value isSubgroupSized = arith::CmpIOp::create(
      rewriter, loc, arith::CmpIPredicate::ule, blockDimX, cstSubgroupSize);

  auto innerIf = scf::IfOp::create(rewriter, loc, isSubgroupSized,
                                   /*withElseRegion=*/true);

  // Then: blockDim.x <= subgroupSize -> subgroup barrier (one worker per
  // subgroup)
  rewriter.setInsertionPointToStart(&innerIf.getThenRegion().front());
  emitGPUBarrierSubgroup(rewriter, loc);

  // Else: blockDim.x > subgroupSize -> per-row named barrier with tid.y + 1.
  // The 1024-thread-per-block hardware limit with subgroup-aligned blockDim.x
  // (>= 64 here) guarantees blockDim.y <= 16, so IDs span at most 16
  // physical barriers (0-15) with no aliasing across workers.
  rewriter.setInsertionPointToStart(&innerIf.getElseRegion().front());
  Value threadYId = gpu::ThreadIdOp::create(
      rewriter, loc, rewriter.getIndexType(), gpu::Dimension::y);
  Value barrierId = arith::AddIOp::create(rewriter, loc, threadYId, cst1);
  Type i32Ty = rewriter.getI32Type();
  Value barrierId32 =
      arith::IndexCastOp::create(rewriter, loc, i32Ty, barrierId);
  Value numberOfThreads32 =
      arith::IndexCastOp::create(rewriter, loc, i32Ty, blockDimX);

  // GPU dialect named barriers do not have a means to create a custom barrier
  // id. Thus use nvvm directly.
  assert(options.deviceType == mlir::acc::DeviceType::Nvidia);
  NVVM::BarrierOp::create(rewriter, loc, barrierId32, numberOfThreads32);

  rewriter.setInsertionPointAfter(outerIf);
}

/// Whether any later sibling of \p loopOp (or a loop nested inside one) is a
/// loop, i.e. whether some subsequent loop in the same region may read what
/// \p loopOp wrote. Used to skip a barrier after the last loop, where nothing
/// reads the data afterward.
static bool hasSubsequentLoopSibling(Operation *loopOp) {
  for (Operation *next = loopOp->getNextNode(); next;
       next = next->getNextNode()) {
    if (isa<scf::ParallelOp, scf::ForOp>(next))
      return true;
    bool nested = false;
    next->walk([&](Operation *op) {
      if (isa<scf::ParallelOp, scf::ForOp>(op)) {
        nested = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (nested)
      return true;
  }
  return false;
}

/// Nearest enclosing sequential loop ancestor of \p op.
static LoopLikeOpInterface findFirstSequentialLoop(Operation *op) {
  auto isAllSequentialParDims = [](scf::ParallelOp par) -> bool {
    mlir::acc::GPUParallelDimsAttr pd = mlir::acc::getParDimsAttr(par);
    if (!pd || pd.getArray().empty())
      return false;
    return llvm::all_of(pd.getArray(), [](mlir::acc::GPUParallelDimAttr d) {
      return d.isSeq();
    });
  };

  for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
    // Do not need to check scf.for op's parents
    if (isa<scf::ForOp>(p))
      return cast<LoopLikeOpInterface>(p);
    if (scf::ParallelOp parOp = dyn_cast<scf::ParallelOp>(p)) {
      if (isAllSequentialParDims(parOp))
        return cast<LoopLikeOpInterface>(p);
    }
  }
  return nullptr;
}

// A sequential loop that uses gang-private shared memory needs a
// workgroup-wide barrier afterward so every thread in the block observes the
// same state. When more work still lies between the loop and the next
// thread-reconvergence point in the same block, that barrier must follow that
// work; not sit immediately after the loop.
//
// The helpers below mark loop-body closure and other reconvergence points
// where any postponed barrier must be inserted.

/// Marks the end of a loop body's iteration in the current block.
static bool isLoopBodyClosureOp(Operation *op) {
  return isa<scf::ReduceOp, scf::YieldOp, acc::YieldOp>(op);
}

/// Thread-reconvergence point where any postponed post-loop barrier for earlier
/// loops in this block must be inserted before proceeding.
static bool isDeferredBarrierFlushPoint(Operation *op) {
  if (isLoopBodyClosureOp(op))
    return true;
  // The next sequential loop may consume shared state produced by the prior
  // one.
  if (isa<scf::ForOp>(op))
    return true;
  if (scf::ParallelOp parallelOp = dyn_cast<scf::ParallelOp>(op)) {
    if (mlir::acc::hasParDimsAttr(parallelOp)) {
      if (mlir::acc::GPUParallelDimsAttr parDims =
              mlir::acc::getParDimsAttr(parallelOp)) {
        if (parDims.getArray().size() == 1 &&
            parDims.getArray().front().isSeq()) {
          return true;
        }
      }
    }
  }
  return false;
}

/// True when a loop is followed by other work in the same block before the
/// loop body closes; the post-loop barrier must wait for that reconvergence
/// point instead of being placed right after the loop.
static bool hasTrailingSideEffectSiblings(Operation *loopOp) {
  for (Operation *next = loopOp->getNextNode(); next;
       next = next->getNextNode()) {
    return !isLoopBodyClosureOp(next);
  }
  return false;
}

// Insert a barrier after a sequential loop when the surrounding parallel
// structure requires it, so that block threads observe the loop's writes to
// gang-/block-private shared memory before a later loop reads them. The barrier
// must land at an enclosing collective (block- or worker-level) point where all
// threads converge, so it cannot deadlock.
//
// The function walks the parent hierarchy of the loop to decide where (if at
// all) to place the barrier:
//   - No enclosing parallel loop (top-level worksharing loop): emit a
//     workgroup barrier when the loop writes shared memory and a later sibling
//     loop may read it.
//   - Nearest scf.parallel parent is itself sequential: a barrier *after* it
//     would be unsafe when threads have varying iteration counts. However, when
//     the loop has thread-level sub-loops collaborating on block-private memory
//     (all threads participate every iteration), walk up to the block-level
//     ancestor and insert the barrier there.
//   - Nearest scf.parallel parent is a non-sequential parallel loop: walk up to
//     the block-level (or worker/thread-y) ancestor and insert the barrier
//     there, handling gang-redundant init loops and grid-stride remainders.
void ACCCGToGPULowering::createBarrierAfterSeqLoop(Operation *loopOp) {
  // Host loops enclosing the compute region are not GPU execution scopes.
  auto getParentParallel = [&](Operation *op) -> scf::ParallelOp {
    scf::ParallelOp parent = op->getParentOfType<scf::ParallelOp>();
    if (parent && computeRegion->isAncestor(parent))
      return parent;
    return {};
  };
  scf::ParallelOp wsLoop = getParentParallel(loopOp);
  if (!wsLoop) {
    // loopOp is a worksharing loop at the kernel-body top level (no enclosing
    // parallel loop). When it writes gang-private shared memory
    // that a later sibling loop reads, a workgroup barrier is needed between
    // them. The point just after a top-level loop is uniform (all threads reach
    // it), so a workgroup-wide barrier here cannot deadlock. Loops writing only
    // global/thread-private memory, or with no subsequent reader, get none.
    if (mayWriteSharedMemory(loopOp) && hasSubsequentLoopSibling(loopOp))
      emitGPUBarrierWorkgroup(rewriter, loopOp->getLoc());
    return;
  }

  mlir::acc::GPUParallelDimsAttr wsParDims = mlir::acc::getParDimsAttr(wsLoop);
  bool parentIsSeq =
      wsParDims.getArray().size() == 1 && wsParDims.getArray().front().isSeq();

  if (parentIsSeq) {
    // loopOp is nested inside a sequential parent loop.
    // When the loop contains thread-level sub-loops,
    // multiple threads collaborate on shared (block-private) memory
    // within each iteration.  Insert a block-level barrier.
    bool hasThreadSubLoop = false;
    loopOp->walk([&](scf::ParallelOp innerPar) -> WalkResult {
      if (innerPar.getOperation() == loopOp)
        return WalkResult::advance();
      mlir::acc::GPUParallelDimsAttr dims = mlir::acc::getParDimsAttr(innerPar);
      for (auto d : dims.getArray()) {
        if (d.isThreadX() || d.isThreadY()) {
          hasThreadSubLoop = true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (!hasThreadSubLoop)
      return;
    scf::ParallelOp threadLoop = getParentParallel(wsLoop);
    if (!threadLoop)
      return;
    scf::ParallelOp blockLoop = getParentParallel(threadLoop);
    if (!blockLoop)
      return;
    mlir::acc::GPUParallelDimsAttr parDimsAttr =
        mlir::acc::getParDimsAttr(blockLoop);
    if (parDimsAttr.hasOnlyBlockLevel())
      createBarrier(loopOp->getLoc(), parDimsAttr);
    return;
  }

  // Parent is a non-sequential parallel loop.  Walk up to find the block-level
  // ancestor and insert a barrier there.
  scf::ParallelOp seqLoop = getParentParallel(wsLoop);
  if (!seqLoop) {
    // wsLoop is a worksharing loop directly under the compute region with no
    // gang ancestor: a gang-redundant init loop (e.g. a thread-level loop that
    // every gang runs to fill its own copy of gang-private shared memory). If
    // it writes gang-private (block-only) memory that a later sibling loop
    // reads, insert a workgroup barrier between them. The barrier sits just
    // after the top-level loop where all threads converge, so it cannot
    // deadlock.
    if (mayWriteSharedMemory(loopOp) && hasSubsequentLoopSibling(wsLoop))
      emitGPUBarrierWorkgroup(rewriter, loopOp->getLoc());
    return;
  }
  if (scf::ParallelOp outerParLoop = getParentParallel(seqLoop)) {
    mlir::acc::GPUParallelDimsAttr parDimsAttr =
        mlir::acc::getParDimsAttr(outerParLoop);
    if (parDimsAttr.hasOnlyBlockLevel()) {
      createBarrier(loopOp->getLoc(), parDimsAttr);
    } else if (parDimsAttr.hasOnlyThreadYLevel()) {
      createPerRowBarrier(loopOp->getLoc());
    } else if (parDimsAttr && parDimsAttr.isSeq()) {
      // outerParLoop is a sequential grid-stride remainder of a partitioned
      // gang loop, not the gang. Walk past the remainder(s) to the block-level
      // gang and barrier there.
      for (scf::ParallelOp gangLoop = getParentParallel(outerParLoop); gangLoop;
           gangLoop = getParentParallel(gangLoop)) {
        mlir::acc::GPUParallelDimsAttr gangDims =
            mlir::acc::getParDimsAttr(gangLoop);
        if (gangDims.hasOnlyBlockLevel()) {
          createBarrier(loopOp->getLoc(), gangDims);
          break;
        }
        if (!gangDims.isSeq())
          break;
      }
    }
    return;
  }

  // No block-level ancestor above seqLoop: the gang loop is seqLoop itself, a
  // gang(+vector) loop directly under the compute region. The fixed-depth
  // lookup above misses it (issue: a gang+vector init loop that writes
  // gang-private shared memory must be followed by a barrier before another
  // loop reads it). Only needed when the loop writes such shared memory; loops
  // writing global/thread-private memory (e.g. a plain gang-vector saxpy) do
  // not need one here.
  mlir::acc::GPUParallelDimsAttr parDimsAttr =
      mlir::acc::getParDimsAttr(seqLoop);
  if (parDimsAttr.hasOnlyBlockLevel() && mayWriteSharedMemory(loopOp)) {
    createBarrier(loopOp->getLoc(), parDimsAttr);
  }
}

bool ACCCGToGPULowering::mayWriteSharedMemory(Operation *loopOp) {
  bool found = false;
  loopOp->walk([&](memref::StoreOp storeOp) {
    // Trace the store target back to its backing acc.private_local through
    // view/cast/box ops, then check the privatization is gang-level.
    llvm::SmallVector<Value, 8> worklist{storeOp.getMemref()};
    llvm::SmallPtrSet<Value, 8> seen;
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      Operation *def = v.getDefiningOp();
      if (!def)
        continue;
      if (acc::PrivateLocalOp privateLocal =
              dyn_cast<acc::PrivateLocalOp>(def)) {
        acc::PrivatizeOp privatizeOp =
            getPrivatizeOp(privateLocal, computeRegion);
        // Only gang-level (block, no thread) private memory is a single copy
        // shared across the workgroup's threads, so a write needs a workgroup
        // barrier before another thread reads it. A [block_x, thread_x]
        // privatization is thread-private (one copy per thread); barriering on
        // it would deadlock when threads take different grid-stride iteration
        // counts.
        if (mlir::acc::GPUParallelDimsAttr parDims =
                privatizeOp.getParDimsAttr()) {
          bool hasBlock = false, hasThread = false;
          for (mlir::acc::GPUParallelDimAttr d : parDims.getArray()) {
            if (d.isAnyBlock())
              hasBlock = true;
            if (d.isThreadX() || d.isThreadY())
              hasThread = true;
          }
          if (hasBlock && !hasThread) {
            found = true;
            return WalkResult::interrupt();
          }
        }
        continue;
      }
      worklist.append(def->getOperands().begin(), def->getOperands().end());
    }
    return WalkResult::advance();
  });
  return found;
}

/// True when \p memref is storage allocated inside \p scope, looking through
/// effect-free view and conversion ops. Such storage is created by the thread
/// that runs the code, so no other thread sees it.
static bool isAllocatedInside(Value memref, Operation *scope) {
  Value v = memref;
  while (Operation *def = v.getDefiningOp()) {
    if (!scope->isAncestor(def))
      return false;
    if (auto effectOp = dyn_cast<MemoryEffectOpInterface>(def))
      if (effectOp.getEffectOnValue<MemoryEffects::Allocate>(v))
        return true;
    if (!isMemoryEffectFree(def) || def->getNumOperands() == 0)
      return false;
    if (ViewLikeOpInterface viewLike = dyn_cast<ViewLikeOpInterface>(def))
      v = viewLike.getViewSource();
    else
      v = def->getOperand(0);
  }
  return false;
}

/// True when \p op is a loop whose iterations run one after the other and are
/// repeated by every thread that reaches it.
static bool isRedundantSequentialLoop(Operation *op) {
  if (isa<scf::ForOp, scf::WhileOp>(op))
    return true;
  scf::ParallelOp par = dyn_cast<scf::ParallelOp>(op);
  if (!par)
    return false;
  mlir::acc::GPUParallelDimsAttr dims = mlir::acc::getParDimsAttr(par);
  return dims && !dims.getArray().empty() &&
         llvm::all_of(dims.getArray(), [](mlir::acc::GPUParallelDimAttr d) {
           return d.isSeq();
         });
}

/// The value that names the storage \p memref refers to, found by looking
/// through effect-free view and conversion ops, or null when the storage cannot
/// be identified. Two accesses with different non-null roots refer to
/// different storage. The arguments of a sequential loop are not identified:
/// they can name different storage in different iterations (a buffer swap).
/// An input of the compute region is traced into the value it is passed from,
/// so that inputs that are views of the same storage have the same root.
static Value getStorageRoot(Value memref) {
  // Ops such as fir.declare only have effects on resources that are not
  // memory (e.g. debug info), so they do not hide the storage behind them.
  auto onlyNonMemoryEffects = [](Operation *op) {
    MemoryEffectOpInterface effectOp = dyn_cast<MemoryEffectOpInterface>(op);
    if (!effectOp)
      return false;
    SmallVector<MemoryEffects::EffectInstance> effects;
    effectOp.getEffects(effects);
    return llvm::all_of(effects, [](const MemoryEffects::EffectInstance &e) {
      return e.getResource() != SideEffects::DefaultResource::get();
    });
  };
  Value v = memref;
  while (true) {
    Operation *def = v.getDefiningOp();
    if (!def) {
      Operation *owner = cast<BlockArgument>(v).getOwner()->getParentOp();
      if (isa<scf::ForOp, scf::WhileOp>(owner))
        return Value();
      // The region cannot see where its inputs come from, but the values it is
      // passed may be views of the same storage. Keep the argument as the root
      // when that storage cannot be identified.
      if (auto computeOp = dyn_cast<acc::ComputeRegionOp>(owner))
        if (Value operand = computeOp.getOperand(cast<BlockArgument>(v)))
          if (Value outerRoot = getStorageRoot(operand))
            return outerRoot;
      return v;
    }
    if (auto effectOp = dyn_cast<MemoryEffectOpInterface>(def))
      if (effectOp.getEffectOnValue<MemoryEffects::Allocate>(v))
        return v;
    if ((!isMemoryEffectFree(def) && !onlyNonMemoryEffects(def)) ||
        def->getNumOperands() == 0)
      return Value();
    if (ViewLikeOpInterface viewLike = dyn_cast<ViewLikeOpInterface>(def))
      v = viewLike.getViewSource();
    else
      v = def->getOperand(0);
  }
}

bool ACCCGToGPULowering::mayAccessSharedMemory(Operation *root, bool reads,
                                               bool writes, bool workerLevel,
                                               Operation *localScope,
                                               Operation *ignore,
                                               SharedStorage *collect,
                                               const SharedStorage *filter) {
  bool found = false;
  // Reports a shared access to \p target (null when unknown). Without
  // \p collect the walk stops here; with it the storage is recorded and the
  // walk goes on.
  auto sharedAccess = [&](Value target) {
    Value storage = target ? getStorageRoot(target) : Value();
    if (filter && storage && !filter->unknown &&
        !filter->roots.contains(storage))
      return WalkResult::advance();
    found = true;
    if (!collect)
      return WalkResult::interrupt();
    if (storage)
      collect->roots.insert(storage);
    else
      collect->unknown = true;
    return WalkResult::advance();
  };
  root->walk([&](Operation *op) {
    if (op->hasTrait<OpTrait::IsTerminator>())
      return WalkResult::advance();
    if (ignore && ignore->isAncestor(op))
      return WalkResult::advance();
    // Reductions combine their partial results with their own synchronization.
    if (isa<acc::ReductionAccumulateOp, acc::ReductionCombineOp,
            acc::ReductionCombineRegionOp>(op))
      return WalkResult::advance();
    MemoryEffectOpInterface effectOp = dyn_cast<MemoryEffectOpInterface>(op);
    if (!effectOp) {
      // Ops that only contain other ops are covered by the walk. Anything else
      // with unknown effects (e.g. a call) may access shared memory.
      if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
        return WalkResult::advance();
      return sharedAccess(Value());
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    effectOp.getEffects(effects);
    for (const MemoryEffects::EffectInstance &effect : effects) {
      bool relevant =
          (writes && isa<MemoryEffects::Write>(effect.getEffect())) ||
          (reads && isa<MemoryEffects::Read>(effect.getEffect()));
      if (!relevant)
        continue;
      Value target = effect.getValue();
      if (target) {
        PrivateMemScope scope = getPrivateScopeForMemref(target);
        if (scope == PrivateMemScope::Thread ||
            (workerLevel && scope == PrivateMemScope::Worker))
          continue;
        if (localScope && isAllocatedInside(target, localScope))
          continue;
      }
      if (sharedAccess(target).wasInterrupted())
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

bool ACCCGToGPULowering::needsBarrierAfterThreadLoop(scf::ParallelOp loop) {
  mlir::acc::GPUParallelDimsAttr loopDims = mlir::acc::getParDimsAttr(loop);
  if (!loopDims || loopDims.getArray().size() != 1)
    return false;
  mlir::acc::GPUParallelDimAttr loopDim = loopDims.getArray().front();
  if (!loopDim.isThreadX() && !loopDim.isThreadY())
    return false;
  bool workerLevel = loopDim.isThreadY();

  // Inside a worker loop, createBarrierAfterSeqLoop already adds a per-row
  // barrier after the sequential remainder of each thread loop. Skip, to avoid
  // a repeat.
  for (Operation *parent = loop->getParentOp();
       parent && parent != computeRegion.getOperation();
       parent = parent->getParentOp()) {
    scf::ParallelOp parentLoop = dyn_cast<scf::ParallelOp>(parent);
    if (!parentLoop)
      continue;
    mlir::acc::GPUParallelDimsAttr parentDims =
        mlir::acc::getParDimsAttr(parentLoop);
    if (!parentDims)
      continue;
    for (mlir::acc::GPUParallelDimAttr dim : parentDims.getArray())
      if (dim.isThreadY())
        return false;
  }

  // A loop that works on a shared-memory tile made for it (for instance by the
  // cache directive lowering) fills, uses and writes back that tile with its
  // own synchronization.
  bool hasOwnTile = false;
  loop->walk([&](acc::GPUSharedMemoryOp) {
    hasOwnTile = true;
    return WalkResult::interrupt();
  });
  if (hasOwnTile)
    return false;

  // Outside a sequential nest the loop is reached once, and what follows it is
  // handled by the predication and loop-level barriers.
  bool inSequentialNest = false;
  for (Operation *parent = loop->getParentOp();
       parent && parent != computeRegion.getOperation();
       parent = parent->getParentOp()) {
    if (isa<scf::ForOp, scf::WhileOp>(parent)) {
      inSequentialNest = true;
      break;
    }
  }
  if (!inSequentialNest)
    return false;

  // The iterations are spread over the threads, so a thread cannot rely on
  // what another thread did in the loop. Accesses to thread-private memory
  // never conflict. A later read conflicts with a write in the loop (read
  // after write) and a later write conflicts with a read (write after read) or
  // a write (write after write) in the loop, when both may refer to the same
  // storage.
  SharedStorage written, touched;
  mayAccessSharedMemory(loop, /*reads=*/false, /*writes=*/true, workerLevel,
                        /*localScope=*/loop, /*ignore=*/nullptr, &written);
  mayAccessSharedMemory(loop, /*reads=*/true, /*writes=*/false, workerLevel,
                        /*localScope=*/loop, /*ignore=*/nullptr, &touched);
  touched.insert(written);
  if (touched.empty())
    return false;
  bool loopWrites = !written.empty();

  // True when \p op, executed after the loop, conflicts with it.
  auto conflictsWithLoop = [&](Operation *op, Operation *localScope,
                               Operation *ignore) {
    if (loopWrites && mayAccessSharedMemory(
                          op, /*reads=*/true, /*writes=*/false, workerLevel,
                          localScope, ignore, /*collect=*/nullptr, &written))
      return true;
    return mayAccessSharedMemory(op, /*reads=*/false, /*writes=*/true,
                                 workerLevel, localScope, ignore,
                                 /*collect=*/nullptr, &touched);
  };

  // Look for a conflicting access after the loop: later ops of every enclosing
  // block, and, for each enclosing loop, the ops in its body up to and
  // including the one that contains the loop, which run again in the next
  // iteration.
  for (Operation *cur = loop; cur && cur != computeRegion.getOperation();
       cur = cur->getParentOp()) {
    for (Operation *next = cur->getNextNode(); next; next = next->getNextNode())
      if (conflictsWithLoop(next, /*localScope=*/nullptr, /*ignore=*/nullptr))
        return true;
    Operation *parent = cur->getParentOp();
    if (!parent || parent == computeRegion.getOperation())
      break;
    if (!isRedundantSequentialLoop(parent))
      continue;
    // The condition and the other region of a while loop are not scanned.
    if (isa<scf::WhileOp>(parent))
      return true;
    // Scan the body up to and including cur. Accesses inside cur itself, which
    // contains the loop, also run again in the next iteration. Storage
    // allocated inside cur is private to it.
    for (Operation *prev = &cur->getBlock()->front(); prev;
         prev = prev->getNextNode()) {
      if (prev != cur) {
        if (conflictsWithLoop(prev, /*localScope=*/nullptr, /*ignore=*/nullptr))
          return true;
        continue;
      }
      // The loop reads again in the next iteration what other threads wrote in
      // this one (e.g. a double-buffered stencil whose only body op is the
      // loop). Its own writes are not treated as conflicting with its writes in
      // the next iteration: the loop is assumed to store the same elements from
      // the same threads each time.
      if (loopWrites && mayAccessSharedMemory(
                            loop, /*reads=*/true, /*writes=*/false, workerLevel,
                            /*localScope=*/cur,
                            /*ignore=*/nullptr, /*collect=*/nullptr, &written))
        return true;
      // The other ops in cur run again too.
      if (cur != loop && conflictsWithLoop(cur, /*localScope=*/cur, loop))
        return true;
      break;
    }
  }
  return false;
}

PrivateMemScope
ACCCGToGPULowering::getPrivateMemScope(acc::PrivatizeOp privatizeOp) {
  bool hasBlock = false;
  bool hasThreadX = false;
  bool hasThreadY = false;
  if (mlir::acc::GPUParallelDimsAttr parDims = privatizeOp.getParDimsAttr()) {
    for (mlir::acc::GPUParallelDimAttr d : parDims.getArray()) {
      if (d.isAnyBlock())
        hasBlock = true;
      if (d.isThreadX())
        hasThreadX = true;
      if (d.isThreadY())
        hasThreadY = true;
    }
  } else {
    for (mlir::acc::GPUParallelDimAttr d : computeRegion.getLaunchParDims())
      if (d.isAnyBlock())
        hasBlock = true;
    if (hasBlock)
      return PrivateMemScope::Gang;
    return PrivateMemScope::Thread;
  }
  if (hasThreadX)
    return PrivateMemScope::Thread;
  if (hasBlock && hasThreadY)
    return PrivateMemScope::Worker;
  if (hasBlock)
    return PrivateMemScope::Gang;
  return PrivateMemScope::Thread;
}

/// Walks back from a memref use to its defining `acc.private_local`, if any.
static acc::PrivateLocalOp getPrivateLocalForMemref(Value memref) {
  llvm::SmallVector<Value, 8> worklist{memref};
  llvm::SmallPtrSet<Value, 8> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    Operation *def = v.getDefiningOp();
    if (!def)
      continue;
    if (acc::PrivateLocalOp privateLocal = dyn_cast<acc::PrivateLocalOp>(def))
      return privateLocal;
    getStorageSourceOperands(def, worklist);
  }
  return nullptr;
}

PrivateMemScope ACCCGToGPULowering::getPrivateScopeForMemref(Value memref) {
  if (auto privateLocal = getPrivateLocalForMemref(memref))
    return getPrivateMemScope(getPrivatizeOp(privateLocal, computeRegion));
  return PrivateMemScope::None;
}

acc::PrivatizeOp ACCCGToGPULowering::getPrivatizeForMemref(Value memref) {
  if (auto privateLocal = getPrivateLocalForMemref(memref))
    return getPrivatizeOp(privateLocal, computeRegion);
  return acc::PrivatizeOp();
}

void ACCCGToGPULowering::collectSharedPrivateStores(
    Operation *root, llvm::SmallPtrSetImpl<Operation *> &gangPrivatizes,
    llvm::SmallPtrSetImpl<Operation *> &workerPrivatizes) {
  root->walk([&](memref::StoreOp storeOp) {
    PrivateMemScope scope = getPrivateScopeForMemref(storeOp.getMemref());
    if (scope != PrivateMemScope::Gang && scope != PrivateMemScope::Worker)
      return;
    acc::PrivatizeOp privatize = getPrivatizeForMemref(storeOp.getMemref());
    if (!privatize)
      return;
    if (scope == PrivateMemScope::Gang)
      gangPrivatizes.insert(privatize.getOperation());
    else
      workerPrivatizes.insert(privatize.getOperation());
  });
}

bool ACCCGToGPULowering::isMatchingPrivateMemref(
    Value memref, PrivateMemScope storeScope,
    const llvm::SmallPtrSetImpl<Operation *> &storePrivatizes) {
  if (getPrivateScopeForMemref(memref) != storeScope)
    return false;
  acc::PrivatizeOp usePrivatize = getPrivatizeForMemref(memref);
  return usePrivatize && storePrivatizes.contains(usePrivatize.getOperation());
}

bool ACCCGToGPULowering::hasParallelPrivateReuse(
    LoopLikeOpInterface seqLoopOp, Operation *skipOp,
    PrivateMemScope storeScope,
    const llvm::SmallPtrSetImpl<Operation *> &storePrivatizes) {
  if (storePrivatizes.empty())
    return false;

  bool hasParallelPrivateUse = false;
  seqLoopOp.getOperation()->walk([&](Operation *op) {
    // Ignore loads inside the predicate.
    if (skipOp->isAncestor(op))
      return WalkResult::advance();

    Value memref;
    if (memref::LoadOp loadOp = dyn_cast<memref::LoadOp>(op))
      memref = loadOp.getMemref();
    else if (memref::StoreOp storeOp = dyn_cast<memref::StoreOp>(op))
      memref = storeOp.getMemref();
    else
      return WalkResult::advance();

    if (!isMatchingPrivateMemref(memref, storeScope, storePrivatizes))
      return WalkResult::advance();

    bool insideNestedParallel = false;
    for (Operation *p = op->getParentOp(); p && p != seqLoopOp.getOperation();
         p = p->getParentOp()) {
      if (scf::ParallelOp par = dyn_cast<scf::ParallelOp>(p)) {
        if (mlir::acc::GPUParallelDimsAttr pd =
                mlir::acc::getParDimsAttr(par)) {
          if (llvm::any_of(pd.getArray(), [](mlir::acc::GPUParallelDimAttr d) {
                return !d.isSeq();
              })) {
            insideNestedParallel = true;
            break;
          }
        }
      }
    }
    if (!insideNestedParallel)
      return WalkResult::advance();
    // An inner parallel region uses the same private memory.
    hasParallelPrivateUse = true;
    return WalkResult::interrupt();
  });

  return hasParallelPrivateUse;
}

PrivateMemScope
ACCCGToGPULowering::needsPreStoreReuseBarrier(acc::PredicateRegionOp interOp) {

  // Check if we need a pre-predicate barrier first.
  // Next, check if the barrier should be gang- or worker-level.
  LoopLikeOpInterface seqLoopOp = findFirstSequentialLoop(interOp);
  if (!seqLoopOp)
    return PrivateMemScope::None;

  // Check if any op in the predicate region stores to gang- or worker-private
  // memory. If not, no barrier is needed.
  llvm::SmallPtrSet<Operation *, 4> gangPrivatizes, workerPrivatizes;
  collectSharedPrivateStores(interOp, gangPrivatizes, workerPrivatizes);

  // A reused gang slot needs the workgroup barrier, which also reconverges the
  // worker rows, so look for that hazard first. A gang store whose slot is
  // never read back does not stand in for a worker one: fall through and check
  // the worker slots on their own, otherwise their per-row barrier is lost.
  if (hasParallelPrivateReuse(seqLoopOp, interOp, PrivateMemScope::Gang,
                              gangPrivatizes))
    return PrivateMemScope::Gang;
  if (hasParallelPrivateReuse(seqLoopOp, interOp, PrivateMemScope::Worker,
                              workerPrivatizes))
    return PrivateMemScope::Worker;
  return PrivateMemScope::None;
}

bool ACCCGToGPULowering::needsInLoopReuseBarrier(Operation *loopOp) {
  // A sequential scf.parallel is the remainder of a partitioned gang loop: the
  // gang iterations this workgroup still runs as a grid stride. Its scalar
  // stores stay predicated and already reconverge between iterations, so the
  // reuse hole is the nested scf.for coming from `acc loop seq`.
  if (scf::ParallelOp par = dyn_cast<scf::ParallelOp>(loopOp))
    return false;

  // The hazard needs a worker- or vector-level routine call in the body: every
  // workgroup thread reaches such a call and the callee synchronizes
  // internally, so threads leave it in no particular order and can then be
  // running different iterations of this loop at the same time.
  if (!hasThreadLevelRoutineCall)
    return false;
  bool callsThreadLevelRoutine = false;
  loopOp->walk([&](CallOpInterface callOp) -> WalkResult {
    if (mlir::acc::GPUParallelDimAttr parDim =
            getAccRoutineCallParDim(callOp, defaultPolicy)) {
      if (parDim.isThreadX() || parDim.isThreadY()) {
        callsThreadLevelRoutine = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (!callsThreadLevelRoutine)
    return false;

  // Only gang-level privatizations are a single copy shared by the whole
  // workgroup and reused by every iteration; worker- and thread-private copies
  // cannot be clobbered by another thread.
  llvm::SmallPtrSet<Operation *, 4> storedPrivatizes, workerPrivatizes;
  collectSharedPrivateStores(loopOp, storedPrivatizes, workerPrivatizes);
  if (storedPrivatizes.empty())
    return false;

  // Storing alone is harmless: the next iteration only clobbers a value someone
  // still needs when the slot is read back in the body, either directly or by a
  // callee it is handed to.
  bool reusesGangPrivate = false;
  loopOp->walk([&](Operation *op) -> WalkResult {
    if (memref::LoadOp loadOp = dyn_cast<memref::LoadOp>(op))
      reusesGangPrivate = isMatchingPrivateMemref(
          loadOp.getMemref(), PrivateMemScope::Gang, storedPrivatizes);
    else if (CallOpInterface callOp = dyn_cast<CallOpInterface>(op))
      reusesGangPrivate = llvm::any_of(callOp.getArgOperands(), [&](Value arg) {
        return isMatchingPrivateMemref(arg, PrivateMemScope::Gang,
                                       storedPrivatizes);
      });
    return reusesGangPrivate ? WalkResult::interrupt() : WalkResult::advance();
  });
  if (!reusesGangPrivate)
    return false;

  // A barrier inside the body is only safe when the whole workgroup runs every
  // iteration, so bail out under any thread-level worksharing loop, whose trip
  // count varies per thread.
  for (Operation *p = loopOp->getParentOp();
       p && p != computeRegion.getOperation(); p = p->getParentOp()) {
    scf::ParallelOp par = dyn_cast<scf::ParallelOp>(p);
    if (!par)
      continue;
    if (mlir::acc::GPUParallelDimsAttr parDims = mlir::acc::getParDimsAttr(par))
      for (mlir::acc::GPUParallelDimAttr d : parDims.getArray())
        if (d.isThreadX() || d.isThreadY())
          return false;
  }
  return true;
}

void ACCCGToGPULowering::processPredicateRegion(
    acc::PredicateRegionOp interOp) {
  LLVM_DEBUG(llvm::dbgs() << "processing predicate region: ";
             interOp->print(llvm::dbgs()); llvm::dbgs() << "\n");
  Location loc = interOp->getLoc();

  std::pair<SmallVector<mlir::acc::GPUParallelDimAttr>,
            SmallVector<mlir::acc::GPUParallelDimAttr>>
      parDimsPair = computeActiveAndInactiveParDims(
          interOp, &interOp.getRegion().front());
  if (hasFailed)
    return;

  // If ThreadY reduction exists, subgroup alignment is applied
  // (blockDim.x = subgroupSize), so ThreadX lanes exist even without explicit
  // ThreadX parallelism. Add ThreadX to inactiveParDims if not already present.
  // Exception: if this region contains a thread-level (vector or worker)
  // routine call, all ThreadX threads must reach the call so the routine's
  // workgroup-wide barriers (e.g. shared memory alloca sync) converge.
  // A single-thread worker launch is left unaligned, so it has no such lanes.
  if (hasThreadYReduction && !isSingleThreadWorkerLaunch()) {
    MLIRContext *ctx = computeRegion->getContext();
    mlir::acc::GPUParallelDimAttr threadXParDim =
        mlir::acc::GPUParallelDimAttr::threadXDim(ctx);
    bool hasThreadXInActive =
        llvm::any_of(parDimsPair.first, [](mlir::acc::GPUParallelDimAttr pd) {
          return pd.isThreadX();
        });
    bool hasThreadXInInactive =
        llvm::any_of(parDimsPair.second, [](mlir::acc::GPUParallelDimAttr pd) {
          return pd.isThreadX();
        });

    // Check if THIS predicate region contains a thread-level routine call.
    // We use the pre-computed hasThreadLevelRoutineCall as an early-out
    // optimization.
    bool regionHasThreadLevelRoutineCall = false;
    if (hasThreadLevelRoutineCall) {
      interOp.getRegion().walk([&](CallOpInterface callOp) {
        if (mlir::acc::GPUParallelDimAttr parDim =
                getAccRoutineCallParDim(callOp, defaultPolicy)) {
          if (parDim.isThreadX() || parDim.isThreadY()) {
            regionHasThreadLevelRoutineCall = true;
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      });
    }

    if (!hasThreadXInActive && !hasThreadXInInactive &&
        !regionHasThreadLevelRoutineCall) {
      parDimsPair.second.push_back(threadXParDim);
    }
  }

  Value predicate = emitPredicate(loc, parDimsPair.second);
  // With one thread per block nothing is predicated, but a block-level
  // reduction store below must still become a cross-block atomic.
  if (!predicate && llvm::all_of(computeRegion.getLaunchParDims(),
                                 [](mlir::acc::GPUParallelDimAttr pd) {
                                   return pd.isAnyBlock();
                                 }))
    predicate = arith::ConstantIntOp::create(rewriter, loc, 1, 1);
  if (predicate) {
    LLVM_DEBUG(llvm::dbgs() << "predicate: " << predicate << "\n");
    bool isInsideThreadXLoop = false;
    bool isInsideThreadYLoop = false;
    for (auto parDim : parDimsPair.first) {
      if (parDim.isThreadX())
        isInsideThreadXLoop = true;
      if (parDim.isThreadY())
        isInsideThreadYLoop = true;
    }
    // Emits the reconvergence barrier matching this region's predication level,
    // at the current insertion point. Called for both before and after the
    // predicated store. Below is the pre-predicate barrier; the post-predicate
    // barrier is emitted after the ifOp.
    auto emitReconvergenceBarrier = [&]() {
      if (isInsideThreadXLoop) {
        // Inside ThreadX loop - skip barrier
      } else if (isInsideThreadYLoop) {
        // Inside ThreadY loop
        if (!isInsideACCSpecializedRoutine(computeRegion)) {
          // Add barrier if ThreadX is predicated (lane 0 writes must be
          // visible to all lanes before they read).
          bool predicatesThreadX = llvm::any_of(
              parDimsPair.second,
              [](mlir::acc::GPUParallelDimAttr pd) { return pd.isThreadX(); });
          if (predicatesThreadX)
            createPerRowBarrier(loc);
        }
        // For acc routine ThreadY routines, skip barrier
      } else if (!parDimsPair.first.empty()) {
        // Inside block loop
        createBarrier(loc, mlir::acc::GPUParallelDimsAttr::get(
                               interOp->getContext(), parDimsPair.first));
      } else {
        // Top level
        createBarrier(loc, mlir::acc::GPUParallelDimsAttr::get(
                               interOp->getContext(), parDimsPair.second));
      }
    };

    // A gang-level (block, no thread) shared slot written here and reused on
    // the next iteration of an enclosing sequential loop must not be
    // overwritten before all threads read the current value. Emit the
    // reconvergence barrier before the store too (the post-store barrier below
    // only orders this iteration's store->read). Restricted to the block-level
    // case: such loops are run uniformly by every workgroup thread, so the
    // workgroup barrier cannot deadlock; worker/vector (thread_y/thread_x)
    // loops may have divergent trip counts.
    PrivateMemScope scope = needsPreStoreReuseBarrier(interOp);
    if (scope == PrivateMemScope::Gang)
      emitGPUBarrierWorkgroup(rewriter, loc);
    else if (scope == PrivateMemScope::Worker)
      createPerRowBarrier(loc);

    auto ifOp = scf::IfOp::create(rewriter, loc, predicate,
                                  /*withElseRegion=*/false);
    Region &thenRegion = ifOp.getThenRegion();
    Block &thenBlock = thenRegion.back();
    rewriter.setInsertionPoint(thenBlock.getTerminator());
    // Ops in a predicate region may need to be further processed, recurse
    for (auto &bodyOp : interOp.getRegion().front().getOperations()) {
      // If the store's value loads from a block-level reduction
      // memref, convert to atomic for cross-block correctness.
      // Only at kernel top level (no active thread dims).
      if (memref::StoreOp storeOp = dyn_cast<memref::StoreOp>(&bodyOp)) {
        std::optional<acc::ReductionOperator> blockReduceOp;
        bool failedReductionKind = false;
        Value storeVal = storeOp.getValueToStore();
        if (storeVal.getDefiningOp()) {
          // Walk the epilogue def-chain within the enclosing block to find
          // the block-level accumulate load feeding this store.  Epilogue ops
          // (type conversions, arithmetic, etc.) are traversed transparently.
          // Non-acc loads and values defined outside the block are treated as
          // loop-invariant and return nullopt, bounding the search naturally.
          Block *epilogueBlock = interOp->getBlock();
          auto findBlockAccLoad =
              [&](auto &self,
                  Value val) -> std::optional<acc::ReductionOperator> {
            Operation *def = val.getDefiningOp();
            if (!def || def->getBlock() != epilogueBlock)
              return std::nullopt;
            if (memref::LoadOp loadOp = dyn_cast<memref::LoadOp>(def)) {
              for (auto *user : loadOp.getMemRef().getUsers()) {
                if (acc::ReductionAccumulateOp accOp =
                        dyn_cast<acc::ReductionAccumulateOp>(user)) {
                  if (llvm::any_of(accOp.getParDims().getArray(),
                                   [](mlir::acc::GPUParallelDimAttr pd) {
                                     return pd.isAnyBlock();
                                   })) {
                    if (failed(checkReductionOperatorSupported(
                            accOp.getReductionOperator(),
                            accOp.getValue().getType(), accOp.getLoc()))) {
                      failedReductionKind = true;
                      return std::nullopt;
                    }
                    return accOp.getReductionOperator();
                  }
                }
              }
              return std::nullopt;
            }
            for (Value operand : def->getOperands())
              if (auto redOp = self(self, operand))
                return redOp;
            return std::nullopt;
          };
          blockReduceOp = findBlockAccLoad(findBlockAccLoad, storeVal);
        }
        if (failedReductionKind)
          return;
        // A private destination has a copy per block (or finer), so no other
        // block writes it and the store must stay a plain store.
        if (blockReduceOp && getPrivateScopeForMemref(storeOp.getMemref()) !=
                                 PrivateMemScope::None)
          blockReduceOp.reset();
        if (blockReduceOp) {
          Value input = mapping.lookupOrDefault(storeOp.getValueToStore());
          Value memref = mapping.lookupOrDefault(storeOp.getMemref());
          bool threadIsActive = llvm::any_of(
              parDimsPair.first, [](mlir::acc::GPUParallelDimAttr pd) {
                return !pd.isAnyBlock();
              });
          if (!threadIsActive &&
              !isa_and_nonnull<memref::AllocaOp>(
                  unwrapMemRefConversion(memref).getDefiningOp())) {
            // Initialize the destination to the reduction identity before
            // cross-block atomics so that the final result reflects pure
            // assignment semantics (e.g. r = sum(a)), not accumulation
            // on top of the pre-kernel value.
            if (launch) {
              MemRefType memrefTy = cast<MemRefType>(memref.getType());
              // Map the store indices for ranked memrefs.
              SmallVector<Value> initIndices;
              for (Value idx : storeOp.getIndices())
                initIndices.push_back(mapping.lookupOrDefault(idx));

              OpBuilder::InsertionGuard guard(rewriter);
              Block &launchBody = launch.getBody().front();
              Operation *insertBefore = nullptr;

              launchBody.walk([&](scf::ParallelOp parOp) -> WalkResult {
                for (Operation *parent = parOp->getParentOp(); parent;
                     parent = parent->getParentOp()) {
                  if (parent == launch.getOperation())
                    break;
                  if (isa<scf::ParallelOp>(parent))
                    return WalkResult::advance();
                }
                insertBefore = parOp.getOperation();
                return WalkResult::interrupt();
              });
              // The identity must be ordered before the atomics of every
              // block, so store it from a launch ahead of this one when the
              // address does not depend on the launch.
              std::function<bool(Value)> fromLaunch = [&](Value v) -> bool {
                if (auto arg = dyn_cast<BlockArgument>(v))
                  return launch->isAncestor(arg.getOwner()->getParentOp());
                Operation *def = v.getDefiningOp();
                if (!launch->isAncestor(def) ||
                    def->hasTrait<OpTrait::ConstantLike>())
                  return false;
                // Ids and dims such as gpu.grid_dim take no operands.
                return def->getNumOperands() == 0 ||
                       llvm::any_of(def->getOperands(), fromLaunch);
              };
              if (!fromLaunch(memref) &&
                  llvm::none_of(initIndices, fromLaunch)) {
                rewriter.setInsertionPoint(launch);
                Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
                Value token = launch.getAsyncToken();
                auto initLaunch = gpu::LaunchOp::create(
                    rewriter, loc, one, one, one, one, one, one,
                    /*dynamicSharedMemorySize=*/nullptr,
                    token ? token.getType() : Type(),
                    launch.getAsyncDependencies());
                rewriter.setInsertionPointToStart(
                    &initLaunch.getBody().front());
                rewriter.setInsertionPoint(
                    gpu::TerminatorOp::create(rewriter, loc));
              } else if (insertBefore)
                rewriter.setInsertionPoint(insertBefore);
              else
                rewriter.setInsertionPointToStart(&launchBody);
              // Recursively re-materialize operations whose definitions
              // do not dominate the insertion point.  A single-level clone
              // is insufficient when the value is produced by a chain of
              // operations (e.g. reinterpret_cast depending on box_dims,
              // divsi, convert, etc.) that are all defined after the
              // insertion point.
              DominanceInfo domInfo(launch);
              IRMapping initMapping;
              std::function<Value(Value)> materialize =
                  [&](Value val) -> Value {
                Operation *defOp = val.getDefiningOp();
                if (!defOp)
                  return val;
                if (domInfo.dominates(defOp, &*rewriter.getInsertionPoint()))
                  return val;
                if (auto mapped = initMapping.lookupOrNull(val))
                  return mapped;
                // Recurse on operands; the recursive call seeds
                // initMapping for any operand it clones, which the
                // subsequent rewriter.clone(..., initMapping) picks up.
                for (Value operand : defOp->getOperands())
                  materialize(operand);
                Operation *cloned = rewriter.clone(*defOp, initMapping);
                for (auto [orig, clonedRes] :
                     llvm::zip(defOp->getResults(), cloned->getResults())) {
                  initMapping.map(orig, clonedRes);
                }
                return initMapping.lookup(val);
              };
              Value initMemref = materialize(memref);
              for (auto &idx : initIndices)
                idx = materialize(idx);
              Value identityVal = createIdentityValue(
                  rewriter, loc, memrefTy.getElementType(), *blockReduceOp,
                  /*useOnlyFiniteValue=*/true);
              Value blockId = gpu::BlockIdOp::create(
                  rewriter, loc, rewriter.getIndexType(), gpu::Dimension::x);
              Value threadId = gpu::ThreadIdOp::create(
                  rewriter, loc, rewriter.getIndexType(), gpu::Dimension::x);
              Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
              Value isBlock0 = arith::CmpIOp::create(
                  rewriter, loc, arith::CmpIPredicate::eq, blockId, zero);
              Value isThread0 = arith::CmpIOp::create(
                  rewriter, loc, arith::CmpIPredicate::eq, threadId, zero);
              Value isFirstThread =
                  arith::AndIOp::create(rewriter, loc, isBlock0, isThread0);
              auto initIf = scf::IfOp::create(rewriter, loc, isFirstThread,
                                              /*withElseRegion=*/false);
              rewriter.setInsertionPoint(
                  initIf.getThenRegion().back().getTerminator());
              memref::StoreOp::create(rewriter, loc, identityVal, initMemref,
                                      initIndices);
              rewriter.setInsertionPointAfter(initIf);
              gpu::BarrierOp::create(rewriter, loc);
            }
            SmallVector<Value> atomicIndices;
            for (Value idx : storeOp.getIndices())
              atomicIndices.push_back(mapping.lookupOrDefault(idx));
            constructAtomicAccumulation(loc, memref, atomicIndices, input,
                                        *blockReduceOp);
            continue;
          }
        }
      }
      processOp(&bodyOp);
    }
    rewriter.setInsertionPointAfter(ifOp);
    emitReconvergenceBarrier();
  } else {
    // Ops in a predicate region may need to be further processed, recurse
    for (auto &bodyOp : interOp.getRegion().front().getOperations())
      processOp(&bodyOp);
  }
}

// clang-format off
//
// Allocates private storage and broadcasts its pointer through a shared
// memref-of-memref slot, using the same predication utility as predicate
// regions.
//
//      %0 = arith.cmpi eq, %thread_id_y, %c0 : index
//      %1 = arith.cmpi eq, %thread_id_x, %c0 : index
//      %2 = arith.andi %1, %0 : i1
//      scf.if %2 {
//        %alloc = memref.alloc() : memref<10xi32>
//        memref.store %alloc, %arg1[] : memref<memref<10xi32>, #gpu.address_space<workgroup>>
//      }
//      gpu.barrier scope<subgroup>
//      %4 = memref.load %arg1[] : memref<memref<10xi32>, #gpu.address_space<workgroup>>
//
// clang-format on

Value ACCCGToGPULowering::allocatePrivatizeHeapStorage(
    acc::PrivatizeOp privatize, MemRefType baseTy,
    ValueRange mappedDynamicSizes) {
  Location loc = privatize.getLoc();
  Value mem =
      memref::AllocOp::create(rewriter, loc, baseTy, mappedDynamicSizes);
  recordGlobalMemory(privatize);
  OpBuilder::InsertionGuard guard(rewriter);
  Block *allocBlock = mem.getDefiningOp()->getBlock();
  if (allocBlock->mightHaveTerminator()) {
    rewriter.setInsertionPoint(allocBlock->getTerminator());
    memref::DeallocOp::create(rewriter, loc, mem);
  }
  mapping.map(privatize.getResult(), mem);
  // Ops inside the kernel are rewritten from scratch. If privatize is
  // outside the kernel, it must be replaced with the allocated storage.
  if (!privatize->getParentOfType<acc::ComputeRegionOp>())
    rewriter.replaceOp(privatize, mem);
  return mem;
}

void ACCCGToGPULowering::reserveRoutineSlots() {
  std::optional<int64_t> slotBytes;
  if (routineSlotInfo) {
    slotBytes = routineSlotInfo->getSlotBytes(computeRegion);
  } else if (!computeRegion
                  ->walk([](CallOpInterface call) {
                    return dyn_cast_if_present<SymbolRefAttr>(
                               call.getCallableForCallee())
                               ? WalkResult::interrupt()
                               : WalkResult::advance();
                  })
                  .wasInterrupted()) {
    return;
  }
  // Over budget, or a call that was not analyzed and may reach any number of
  // routines: leave no room for shared memory privates of this region.
  if (!slotBytes ||
      (*slotBytes != 0 && !sharedMemBudget.tryAllocate(*slotBytes)))
    sharedMemBudget.setMaxTotalBytes(sharedMemBudget.bytesUsed());
}

std::optional<std::pair<int64_t, int64_t>>
ACCCGToGPULowering::getRoutineSlotSizeAndAlignment(
    MemRefType baseTy, GPUParallelDimAttr routineDim,
    acc::OpenACCSupport &accSupport, ModuleOp module) {
  Type elemTy = baseTy.getElementType();
  if (!baseTy.hasStaticShape() || !baseTy.getLayout().isIdentity() ||
      baseTy.getMemorySpace() || isa<BaseMemRefType>(elemTy))
    return std::nullopt;
  // Query without a diagnostic: an unsized type keeps the heap path.
  std::optional<acc::TypeSizeAndAlignment> sizeAndAlignment =
      accSupport.getTypeSizeAndAlignment(elemTy, module);
  if (!sizeAndAlignment)
    return std::nullopt;
  int64_t bytes =
      sizeAndAlignment->first.getFixedValue() * baseTy.getNumElements();
  int64_t alignment = sizeAndAlignment->second.getFixedValue();
  if (bytes <= 0 || !llvm::isPowerOf2_64(alignment))
    return std::nullopt;
  // At least 16, as for the broadcast slot: packed 16-byte stores misalign.
  alignment = std::max(alignment, SharedMemoryBudget::kDefaultAlignmentBytes);
  // ThreadY rows call a ThreadX routine independently: one copy per row.
  if (routineDim.isThreadX())
    bytes = llvm::alignTo(bytes, alignment) * kMaxThreadYRows;
  return std::pair(bytes, alignment);
}

std::optional<int64_t> ACCCGToGPULowering::getWorkgroupAttributionBytes(
    gpu::GPUFuncOp gpuFuncOp, acc::OpenACCSupport &accSupport,
    ModuleOp module) {
  SharedMemoryBudget used(std::numeric_limits<int64_t>::max());
  for (BlockArgument attribution : gpuFuncOp.getWorkgroupAttributionBBArgs()) {
    auto attributionTy = cast<MemRefType>(attribution.getType());
    if (isa<BaseMemRefType>(attributionTy.getElementType()))
      continue;
    std::optional<acc::TypeSizeAndAlignment> sizeAndAlignment =
        accSupport.getTypeSizeAndAlignment(attributionTy.getElementType(),
                                           module);
    if (!sizeAndAlignment)
      return std::nullopt;
    used.tryAllocate(
        sizeAndAlignment->first.getFixedValue() *
            attributionTy.getNumElements(),
        std::max<int64_t>(sizeAndAlignment->second.getFixedValue(),
                          SharedMemoryBudget::kDefaultAlignmentBytes));
  }
  return used.bytesUsed();
}

/// Slot bytes of a called routine: what its device copy uses when that is in
/// this module, the cap otherwise.
static int64_t getRoutineSlotBytes(StringAttr callee,
                                   GPUParallelDimAttr routineDim,
                                   ModuleOp module,
                                   acc::OpenACCSupport &accSupport,
                                   const ACCToGPUMappingPolicy &policy) {
  int64_t cap = ACCCGToGPULowering::getRoutineSlotCapBytes(routineDim);
  if (cap == 0)
    return 0;
  gpu::GPUFuncOp routine;
  for (gpu::GPUModuleOp gpuModule : module.getOps<gpu::GPUModuleOp>())
    if ((routine = dyn_cast_if_present<gpu::GPUFuncOp>(
             SymbolTable::lookupSymbolIn(gpuModule, callee))))
      break;
  std::optional<int64_t> used;
  if (!routine || !isSpecializedAccRoutine(routine) ||
      !(used = ACCCGToGPULowering::getWorkgroupAttributionBytes(
            routine, accSupport, module)))
    return cap;
  // Slots it has, and those its privates not lowered yet can take.
  routineDim = getSpecializedRoutineDim(routine, policy);
  SharedMemoryBudget slots(
      ACCCGToGPULowering::getRoutineSlotCapBytes(routineDim), *used);
  routine.walk([&](acc::PrivatizeOp privatize) {
    // A ThreadX private lives on the stack.
    if (GPUParallelDimsAttr parDims = privatize.getParDimsAttr())
      if (llvm::any_of(parDims.getArray(),
                       [](GPUParallelDimAttr dim) { return dim.isThreadX(); }))
        return;
    MemRefType baseTy = getPrivateBaseMemRefType(
        cast<acc::PrivateType>(privatize.getType()).getBaseTy(), module);
    if (auto sizeAndAlignment =
            ACCCGToGPULowering::getRoutineSlotSizeAndAlignment(
                baseTy, routineDim, accSupport, module))
      slots.tryAllocate(sizeAndAlignment->first, sizeAndAlignment->second);
  });
  return slots.bytesUsed();
}

RoutineSlotInfo::RoutineSlotInfo(Operation *op, AnalysisManager &am) {
  auto module = cast<ModuleOp>(op);
  auto &accSupport = am.getAnalysis<acc::OpenACCSupport>();
  acc::DefaultACCToGPUMappingPolicy policy;
  // Functions that call a parallel routine defined in another file.
  DenseSet<Operation *> callsUnknownRoutine;
  module->walk([&](CallOpInterface call) {
    auto func = call->getParentOfType<FunctionOpInterface>();
    auto callee =
        dyn_cast_if_present<SymbolRefAttr>(call.getCallableForCallee());
    if (!func || !callee)
      return;
    StringAttr name = callee.getLeafReference();
    CallKey key{SymbolTable::getNearestSymbolTable(call), callee};
    calls[func].push_back(key);
    auto calleeFunc =
        SymbolTable::lookupNearestSymbolFrom<FunctionOpInterface>(call, callee);
    if (calleeFunc && calleeFunc.isExternal())
      calleeFunc = nullptr;
    GPUParallelDimAttr calleeDim = getAccRoutineCallParDim(call, policy);
    // A seq routine can only call seq routines.
    if (!calleeFunc && calleeDim && !calleeDim.isSeq())
      callsUnknownRoutine.insert(func);
    auto [it, inserted] = callees.try_emplace(key);
    if (inserted)
      it->second = {
          getRoutineSlotBytes(name, calleeDim, module, accSupport, policy),
          calleeFunc ? calleeFunc.getOperation() : nullptr};
  });

  // Callees come first: a routine may be called back when it is in a cycle
  // or reaches a parallel routine defined in another file.
  const CallGraph callGraph(module);
  DenseSet<const CallGraphNode *> reachesUnknownRoutine;
  for (auto scc = llvm::scc_begin(&callGraph); !scc.isAtEnd(); ++scc) {
    bool reaches = false;
    for (const CallGraphNode *node : *scc) {
      if (node->isExternal())
        continue;
      reaches |= callsUnknownRoutine.contains(
          node->getCallableRegion()->getParentOp());
      for (const CallGraphNode::Edge &edge : *node)
        reaches |= reachesUnknownRoutine.contains(edge.getTarget());
    }
    bool mayBeCalledBack = reaches || scc.hasCycle();
    for (const CallGraphNode *node : *scc) {
      if (node->isExternal())
        continue;
      if (reaches)
        reachesUnknownRoutine.insert(node);
      if (!mayBeCalledBack)
        cannotBeCalledBack.insert(node->getCallableRegion()->getParentOp());
    }
  }
}

std::optional<int64_t>
RoutineSlotInfo::getSlotBytes(acc::ComputeRegionOp region) const {
  DenseSet<StringAttr> seen;
  SmallVector<Operation *> worklist;
  int64_t bytes = 0;
  auto visit = [&](const CallKey &key) {
    if (!seen.insert(key.second.getLeafReference()).second)
      return true;
    auto it = callees.find(key);
    if (it == callees.end())
      return false;
    bytes += it->second.slotBytes;
    // Count the slots of routines the callee calls when it is defined here.
    if (it->second.definition)
      worklist.push_back(it->second.definition);
    return true;
  };
  WalkResult result = region->walk([&](CallOpInterface call) {
    auto callee =
        dyn_cast_if_present<SymbolRefAttr>(call.getCallableForCallee());
    if (callee && !visit({SymbolTable::getNearestSymbolTable(call), callee}))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return std::nullopt;
  while (!worklist.empty()) {
    auto it = calls.find(worklist.pop_back_val());
    if (it == calls.end())
      continue;
    for (const CallKey &key : it->second)
      if (!visit(key))
        return std::nullopt;
  }
  return bytes;
}

Value ACCCGToGPULowering::allocateRoutineSharedSlot(
    acc::PrivatizeOp privatize, MemRefType baseTy, gpu::GPUFuncOp gpuFuncOp,
    GPUParallelDimAttr routineDim) {
  Location loc = privatize.getLoc();
  ModuleOp module = computeRegion->getParentOfType<ModuleOp>();
  auto sizeAndAlignment =
      getRoutineSlotSizeAndAlignment(baseTy, routineDim, accSupport, module);
  if (!sizeAndAlignment)
    return {};
  int64_t bytes = sizeAndAlignment->first;
  int64_t alignment = sizeAndAlignment->second;
  bool perRow = routineDim.isThreadX();
  int64_t rowStride = bytes / kMaxThreadYRows;
  // The slot is reused by the next call: every thread must reach the barrier
  // placed before this block's terminator on the way out.
  Block *slotBlock = rewriter.getInsertionBlock();
  if (!slotBlock->mightHaveTerminator() ||
      slotBlock->getTerminator()->getNumSuccessors() != 0 ||
      isInsideConditional(slotBlock))
    return {};
  // Activations of a recursive routine would share the slot.
  if (!routineCallsItself) {
    if (routineSlotInfo) {
      routineCallsItself = routineSlotInfo->mayBeCalledBack(gpuFuncOp);
    } else {
      // Not analyzed: other routines may be lowered concurrently, so any
      // function it calls is taken to call back.
      routineCallsItself = gpuFuncOp
                               .walk([](CallOpInterface call) {
                                 return dyn_cast_if_present<SymbolRefAttr>(
                                            call.getCallableForCallee())
                                            ? WalkResult::interrupt()
                                            : WalkResult::advance();
                               })
                               .wasInterrupted();
    }
  }
  if (*routineCallsItself)
    return {};
  // Count the slots of earlier compute regions of this routine as well.
  std::optional<int64_t> used =
      getWorkgroupAttributionBytes(gpuFuncOp, accSupport, module);
  if (!used)
    return {};
  SharedMemoryBudget slotBudget(getRoutineSlotCapBytes(routineDim), *used);
  if (!slotBudget.tryAllocate(bytes, alignment))
    return {};

  auto workgroupAS = gpu::AddressSpaceAttr::get(
      rewriter.getContext(), gpu::GPUDialect::getWorkgroupAddressSpace());
  MemRefType slotTy =
      MemRefType::get(baseTy.getShape(), baseTy.getElementType(),
                      MemRefLayoutAttrInterface{}, workgroupAS);
  Value slot = gpuFuncOp.addWorkgroupAttribution(
      perRow ? MemRefType::get({bytes}, rewriter.getI8Type(),
                               MemRefLayoutAttrInterface{}, workgroupAS)
             : slotTy,
      loc);
  gpuFuncOp.setWorkgroupAttributionAttr(
      gpuFuncOp.getNumWorkgroupAttributions() - 1,
      LLVM::LLVMDialect::getAlignAttrName(),
      rewriter.getI32IntegerAttr(alignment));
  if (perRow) {
    Value threadY = getThreadId(loc, gpu::Dimension::y);
    Value stride = arith::ConstantIndexOp::create(rewriter, loc, rowStride);
    Value offset = arith::MulIOp::create(rewriter, loc, threadY, stride);
    slot = memref::ViewOp::create(rewriter, loc, slotTy, slot, offset,
                                  ValueRange{});
  }
  Value mem = castPointerLikeTypeIfNeeded(rewriter, loc, slot, baseTy);
  if (routineSlotBarrierBlock != slotBlock) {
    routineSlotBarrierBlock = slotBlock;
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(slotBlock->getTerminator());
    createBarrier(loc, mlir::acc::GPUParallelDimsAttr::get(
                           rewriter.getContext(),
                           {perRow ? mlir::acc::GPUParallelDimAttr::threadXDim(
                                         rewriter.getContext())
                                   : mlir::acc::GPUParallelDimAttr::threadYDim(
                                         rewriter.getContext())}));
  }
  mapping.map(privatize.getResult(), mem);
  if (!privatize->getParentOfType<acc::ComputeRegionOp>())
    rewriter.replaceOp(privatize, mem);
  return mem;
}

Value ACCCGToGPULowering::processPrivatize(acc::PrivatizeOp privatize) {
  LLVM_DEBUG(llvm::dbgs() << "processing privatize: ";
             privatize->print(llvm::dbgs()); llvm::dbgs() << "\n");
  Value tracked = privatize.getResult();
  if (acc::ComputeRegionOp insUser =
          dyn_cast<acc::ComputeRegionOp>(getOnlyUser(tracked))) {
    assert(privatize->hasOneUse() &&
           "expected acc.privatize op to have one use");
    tracked = insUser.getBody()->getArgument(
        privatize->use_begin()->getOperandNumber());
  }
  Operation *privatizeUser = getOnlyUser(tracked);
  assert(privatizeUser && "expected PrivateLocalOp user for privatize");
  acc::PrivateLocalOp privateLocalUser =
      dyn_cast<acc::PrivateLocalOp>(privatizeUser);

  std::pair<SmallVector<mlir::acc::GPUParallelDimAttr>,
            SmallVector<mlir::acc::GPUParallelDimAttr>>
      parDimsPair = computeActiveAndInactiveParDims(privatizeUser, nullptr);
  // Set `par_dims` only when this `acc.privatize` does not already carry it.
  if (!privatize.getParDimsAttr()) {
    privatize.setParDimsAttr(mlir::acc::GPUParallelDimsAttr::get(
        rewriter.getContext(), parDimsPair.first));
  }

  Location loc = privatize->getLoc();
  acc::PrivateType privTy = cast<acc::PrivateType>(privatize.getType());
  ModuleOp module = computeRegion->getParentOfType<ModuleOp>();
  MemRefType baseTy = getPrivateBaseMemRefType(privTy.getBaseTy(), module);

  gpu::GPUFuncOp gpuFuncOp = computeRegion->getParentOfType<gpu::GPUFuncOp>();
  // acc.privatize is outside this compute_region (e.g. passed via ins).
  // Leave the op unchanged here; processPrivateLocal materializes
  // storage when acc.private_local is lowered.
  if (!gpuFuncOp &&
      privatize->getParentOfType<acc::ComputeRegionOp>() != computeRegion) {
    return privatize.getResult();
  }

  bool threadXActive =
      llvm::any_of(parDimsPair.first, [](mlir::acc::GPUParallelDimAttr parDim) {
        return parDim.isThreadX();
      });
  if (threadXActive &&
      canUseStackAlloca(baseTy, loc, options.maxThreadPrivateStack)) {
    auto alloca = memref::AllocaOp::create(rewriter, loc, baseTy);
    recordThreadPrivate(privateLocalUser);
    mapping.map(privatize.getResult(), alloca.getResult());
    return alloca.getResult();
  }

  if (!gpuFuncOp)
    return privatize.getResult();

  // When ThreadY is active, shared memory must be indexed by ThreadY ID to
  // avoid races between ThreadY threads.
  // For ThreadX acc routines, assume ThreadY may be active since the routine
  // can be called from a ThreadY loop at runtime.
  // For ThreadY/block acc routines, do not force ThreadY indexing - variables
  // outside the ThreadY loop should be shared across ThreadY threads.
  bool threadYIsActive =
      llvm::any_of(parDimsPair.first, [](mlir::acc::GPUParallelDimAttr parDim) {
        return parDim.isThreadY();
      });
  // For routines with multiple ThreadY threads, need a workgroup barrier
  // instead of a subgroup barrier.
  // - ThreadX routines: called independently by different ThreadY threads, need
  //   per-ThreadY slots (override threadYIsActive)
  // - ThreadY routines: workgroup barrier, but respect parDimsPair for
  // threadYIsActive
  //   (variables before ThreadY loop are shared, inside are per-ThreadY)
  // - Block routines: single call, ThreadY threads cooperate within the
  // routine, so
  //   variables at routine level are shared across ThreadY threads (single
  //   slot)
  bool needsWorkgroupBarrier = false;
  mlir::acc::GPUParallelDimAttr routineParDim;
  if (isInsideACCSpecializedRoutine(computeRegion)) {
    FunctionOpInterface funcOp =
        computeRegion->getParentOfType<FunctionOpInterface>();
    routineParDim = getSpecializedRoutineDim(funcOp, defaultPolicy);
    if (routineParDim.isThreadX()) {
      // ThreadX routine: always per-ThreadY slots since called from ThreadY
      // loops
      threadYIsActive = true;
    } else if (routineParDim.isThreadY()) {
      // ThreadY routine: workgroup barrier, but keep original threadYIsActive
      // (variables before ThreadY loop shared, inside per-ThreadY)
      needsWorkgroupBarrier = true;
    } else if (routineParDim.isAnyBlock()) {
      needsWorkgroupBarrier = true;
    }
  }

  llvm::SmallVector<Value> mappedDynamicSizes;
  for (auto dynamicSize : privatize.getDynamicSizes()) {
    Value mappedDynamicSize = mapping.lookupOrDefault(dynamicSize);
    mappedDynamicSizes.push_back(mappedDynamicSize);
  }
  if (isInsideACCSpecializedRoutine(computeRegion) &&
      computeRegion.isEffectivelySerial()) {
    if (mappedDynamicSizes.empty()) {
      // Static sizes: use alloca (stack allocation)
      auto alloca =
          memref::AllocaOp::create(rewriter, privatize->getLoc(), baseTy);
      recordThreadPrivate(privateLocalUser);
      mapping.map(privatize.getResult(), alloca.getResult());
      return alloca.getResult();
    }
    // Dynamic sizes: use alloc (heap allocation) with dealloc
    return allocatePrivatizeHeapStorage(privatize, baseTy, mappedDynamicSizes);
  }

  if (threadXActive) {
    // Reached only after canUseStackAlloca failed: either the static size is
    // over the per-thread stack budget, or the shape is dynamic so the size
    // is unknown. Heap-allocate in both cases so a large runtime extent
    // cannot overflow the stack. Each lane still owns its own copy.
    return allocatePrivatizeHeapStorage(privatize, baseTy, mappedDynamicSizes);
  }

  // A small static private shared by a routine's threads can live in a
  // workgroup slot instead of a broadcast heap copy made on every call.
  if (getRoutineSlotCapBytes(routineParDim) &&
      (!threadYIsActive || routineParDim.isThreadX()) &&
      mappedDynamicSizes.empty()) {
    if (Value slot = allocateRoutineSharedSlot(privatize, baseTy, gpuFuncOp,
                                               routineParDim)) {
      std::string varName = accSupport.getVariableName(privatize.getResult());
      if (!varName.empty() &&
          !llvm::is_contained(sharedMemPrivateVarNames, varName))
        sharedMemPrivateVarNames.push_back(varName);
      return slot;
    }
  }

  // Predication - when threadYIsActive, don't predicate on ThreadY dimension
  // since each ThreadY needs to execute the allocation for its own slot
  SmallVector<mlir::acc::GPUParallelDimAttr> predicateDims;
  for (auto parDim : parDimsPair.second) {
    // Skip ThreadY if threadYIsActive - each ThreadY needs to allocate
    if (threadYIsActive && parDim.isThreadY())
      continue;
    predicateDims.push_back(parDim);
  }
  Value predicate = emitPredicate(loc, predicateDims);
  if (!predicate) {
    predicate = arith::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(rewriter.getI1Type(), 1));
  }
  auto ifOp = scf::IfOp::create(rewriter, loc, predicate,
                                /*withElseRegion=*/false);
  Region &thenRegion = ifOp.getThenRegion();
  Block &thenBlock = thenRegion.back();
  rewriter.setInsertionPoint(thenBlock.getTerminator());
  auto mem = memref::AllocOp::create(rewriter, privatize->getLoc(), baseTy,
                                     mappedDynamicSizes);
  recordGlobalMemory(privatize);
  // Shared memory allocation
  gpu::AddressSpaceAttr sharedMemoryAddressSpace = gpu::AddressSpaceAttr::get(
      computeRegion->getContext(), gpu::GPUDialect::getWorkgroupAddressSpace());
  // When ThreadY is active, create a shared memory array indexed by ThreadY ID.
  // Each ThreadY stores to its own slot; ThreadX lanes within a ThreadY share
  // it.
  constexpr int64_t kMaxThreadY = 32;
  MemRefType sharedMemTy =
      threadYIsActive
          ? MemRefType::get({kMaxThreadY}, baseTy, MemRefLayoutAttrInterface{},
                            sharedMemoryAddressSpace)
          : MemRefType::get({}, baseTy, MemRefLayoutAttrInterface{},
                            sharedMemoryAddressSpace);
  // The slot only transiently broadcasts the storage pointer, so reuse one per
  // type across privatizes, barriering (before the predicated store) on reuse.
  bool reuseBroadcast = !gpuFuncOp.isKernel();
  Value alloca;
  llvm::DenseMap<Type, Value>::iterator cachedSlot =
      reuseBroadcast ? privatizeBroadcastCache.find(sharedMemTy)
                     : privatizeBroadcastCache.end();
  if (reuseBroadcast && cachedSlot != privatizeBroadcastCache.end()) {
    alloca = cachedSlot->second;
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(ifOp);
    mlir::acc::GPUParallelDimAttr dim =
        needsWorkgroupBarrier
            ? mlir::acc::GPUParallelDimAttr::threadYDim(rewriter.getContext())
            : mlir::acc::GPUParallelDimAttr::threadXDim(rewriter.getContext());
    createBarrier(
        loc, mlir::acc::GPUParallelDimsAttr::get(rewriter.getContext(), {dim}));
  } else {
    alloca = gpuFuncOp.addWorkgroupAttribution(sharedMemTy,
                                               rewriter.getUnknownLoc());
    // Setting the alignment to 16 because of a bug in the gpu toolchain.
    // The default alignment is 8, but optimizations create a packed store of 16
    // bytes which cause a misalignment error at runtime.
    unsigned index = gpuFuncOp.getNumWorkgroupAttributions() - 1;
    gpuFuncOp.setWorkgroupAttributionAttr(index,
                                          LLVM::LLVMDialect::getAlignAttrName(),
                                          rewriter.getI32IntegerAttr(16));
    if (reuseBroadcast)
      privatizeBroadcastCache[sharedMemTy] = alloca;
  }
  // Store to shared memory, indexed by ThreadY ID when ThreadY is active.
  if (threadYIsActive) {
    Value threadYId = getThreadId(loc, gpu::Dimension::y);
    memref::StoreOp::create(rewriter, privatize->getLoc(), mem, alloca,
                            ValueRange{threadYId});
  } else {
    memref::StoreOp::create(rewriter, privatize->getLoc(), mem, alloca);
  }

  // Sync and load - use workgroup barrier for Block/ThreadY routines,
  // ThreadX barrier for ThreadX-only routines
  rewriter.setInsertionPointAfter(ifOp);
  if (needsWorkgroupBarrier) {
    mlir::acc::GPUParallelDimsAttr threadYDimsAttr =
        mlir::acc::GPUParallelDimsAttr::get(
            rewriter.getContext(),
            {mlir::acc::GPUParallelDimAttr::threadYDim(rewriter.getContext())});
    createBarrier(loc, threadYDimsAttr);
  } else {
    // ThreadX-only: use per-ThreadY barrier
    mlir::acc::GPUParallelDimsAttr threadXDimsAttr =
        mlir::acc::GPUParallelDimsAttr::get(
            rewriter.getContext(),
            {mlir::acc::GPUParallelDimAttr::threadXDim(rewriter.getContext())});
    createBarrier(loc, threadXDimsAttr);
  }
  // Load from shared memory, indexed by ThreadY ID when ThreadY is active.
  Value load;
  if (threadYIsActive) {
    Value threadYId = getThreadId(loc, gpu::Dimension::y);
    load = memref::LoadOp::create(rewriter, privatize->getLoc(), alloca,
                                  ValueRange{threadYId});
  } else {
    load = memref::LoadOp::create(rewriter, privatize->getLoc(), alloca,
                                  ValueRange{});
  }
  rewriter.setInsertionPointAfter(load.getDefiningOp());
  mapping.map(privatize.getResult(), load);

  // Operations inside the kernel are all rewritten from scratch.
  // But if the privatize op is outside the kernel, it needs to be replaced.
  if (!privatize->getParentOfType<acc::ComputeRegionOp>())
    rewriter.replaceOp(privatize, load);
  // Deallocate
  rewriter.setInsertionPoint(ifOp->getBlock()->getTerminator());
  if (needsWorkgroupBarrier) {
    mlir::acc::GPUParallelDimsAttr workerDimsAttr =
        mlir::acc::GPUParallelDimsAttr::get(
            rewriter.getContext(),
            {mlir::acc::GPUParallelDimAttr::threadYDim(rewriter.getContext())});
    createBarrier(loc, workerDimsAttr);
  } else {
    mlir::acc::GPUParallelDimsAttr vectorDimsAttr =
        mlir::acc::GPUParallelDimsAttr::get(
            rewriter.getContext(),
            {mlir::acc::GPUParallelDimAttr::threadXDim(rewriter.getContext())});
    createBarrier(loc, vectorDimsAttr);
  }
  auto ifOp2 = scf::IfOp::create(rewriter, loc, predicate,
                                 /*withElseRegion=*/false);
  Region &thenRegion2 = ifOp2.getThenRegion();
  Block &thenBlock2 = thenRegion2.back();
  rewriter.setInsertionPoint(thenBlock2.getTerminator());
  memref::DeallocOp::create(rewriter, privatize->getLoc(), load);

  // Return the private memory
  rewriter.setInsertionPointAfter(load.getDefiningOp());

  return load;
}

// Materialize acc.private_local storage from acc.privatize: per-thread alloca
// when possible, otherwise a shared broadcast slot or acc.gpu_shared_memory.

void ACCCGToGPULowering::processPrivateLocal(
    acc::PrivateLocalOp privateLocal, std::optional<int64_t> sharedMemCopies) {
  LLVM_DEBUG(llvm::dbgs() << "processing private local: ";
             privateLocal->print(llvm::dbgs()); llvm::dbgs() << "\n");
  Location loc = privateLocal.getLoc();
  acc::PrivateType privTy =
      cast<acc::PrivateType>(privateLocal.getPrivatized().getType());
  ModuleOp module = computeRegion->getParentOfType<ModuleOp>();
  MemRefType baseTy = getPrivateBaseMemRefType(privTy.getBaseTy(), module);
  MemRefType byteMemrefTy =
      MemRefType::get({ShapedType::kDynamic}, rewriter.getI8Type());

  acc::PrivatizeOp privatizeOp = getPrivatizeOp(privateLocal, computeRegion);
  Value inputMem;
  if (privatizeOp->getParentOfType<acc::ComputeRegionOp>() == computeRegion) {
    inputMem = mapping.lookupOrNull(privatizeOp);
    if (inputMem) {
      Value result = castPointerLikeTypeIfNeeded(rewriter, loc, inputMem,
                                                 privateLocal.getType());
      mapping.map(privateLocal.getResult(), result);
      return;
    }
  } else {
    // Hoisted acc.privatize: allocate per-thread stack storage in the launch
    // body. Cross-thread array reduction accumulators are per-thread too, so
    // the accumulate can reduce each element across threads. Skip when storage
    // par_dims lack thread_x (gang-/worker-scoped array temp).
    acc::ReductionAccumulateArrayOp arrayAccum =
        perThreadArrayReductionAccum(privateLocal.getResult());
    if ((isThreadXPrivatize(privatizeOp) ||
         (arrayAccum && storageHasThreadX(privateLocal, computeRegion))) &&
        canUseStackAlloca(baseTy, loc, options.maxThreadPrivateStack)) {
      Value alloca = memref::AllocaOp::create(rewriter, loc, baseTy);
      recordThreadPrivate(privateLocal);
      if (arrayAccum) {
        if (failed(checkReductionOperatorSupported(
                arrayAccum.getReductionOperator(), baseTy.getElementType(),
                loc)))
          return;
        initPerThreadArrayAccum(rewriter, loc, alloca, baseTy,
                                arrayAccum.getReductionOperator());
      }
      Value mem = castPointerLikeTypeIfNeeded(rewriter, loc, alloca,
                                              privateLocal.getType());
      mapping.map(privateLocal.getResult(), mem);
      return;
    }

    // If acc.privatize is outside the kernel, it needs to be converted
    // explicitly.
    std::optional<int64_t> copies =
        sharedMemCopies ? sharedMemCopies
                        : isEligibleForSharedMemory(privateLocal, baseTy);
    if (copies) {
      int64_t numCopies = *copies;
      int64_t elementSize = getElementSizeInBytes(loc, baseTy.getElementType());
      int64_t numElements = 1;
      for (int64_t dim : baseTy.getShape())
        numElements *= dim;
      int64_t upperBound = elementSize * numElements * numCopies;

      if (tryAllocateSharedMemory(upperBound)) {
        std::string varName =
            accSupport.getVariableName(privateLocal.getResult());
        sharedMemPrivateVarNames.push_back(varName.empty() ? "(*)" : varName);

        gpu::AddressSpaceAttr workgroupAS = gpu::AddressSpaceAttr::get(
            computeRegion->getContext(),
            gpu::GPUDialect::getWorkgroupAddressSpace());
        MemRefType sharedMemTy =
            MemRefType::get(baseTy.getShape(), baseTy.getElementType(),
                            MemRefLayoutAttrInterface{}, workgroupAS);
        Value sharedMem = acc::GPUSharedMemoryOp::create(
            rewriter, loc, sharedMemTy, rewriter.getI64IntegerAttr(numCopies),
            rewriter.getI64IntegerAttr(upperBound), ValueRange{}, IntegerAttr{},
            IntegerAttr{});

        Value mem =
            castPointerLikeTypeIfNeeded(rewriter, loc, sharedMem, baseTy);
        Value result = castPointerLikeTypeIfNeeded(rewriter, loc, mem,
                                                   privateLocal.getType());

        mapping.map(privateLocal.getResult(), result);
        return;
      }
    }

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(privatizeOp);
    inputMem = processPrivatize(privatizeOp);
  }

  if (isInsideACCSpecializedRoutine(computeRegion)) {
    assert(inputMem && "expected input mem to be mapped");
    Value result = castPointerLikeTypeIfNeeded(rewriter, loc, inputMem,
                                               privateLocal.getType());
    mapping.map(privateLocal.getResult(), result);
    return;
  }

  // The private element shape augmented with a dimension for each level of
  // parallelism
  SmallVector<int64_t> viewShape;
  // The dynamic sizes of the view (num_gangs, num_workers, vector_length)
  SmallVector<Value> viewDynSizes;
  // The offset of the subview from gpu.block_id/gpu.thread_id dimensions.
  SmallVector<OpFoldResult> subviewOffset;
  // The sizes of the subview where the dimensionality is brought back to the
  // private element. That is size 1 for each active block/thread dimension.
  SmallVector<OpFoldResult> subviewSizes;
  // The strides of the subview
  SmallVector<int64_t> subviewStrides;
  // The shape of the subview
  SmallVector<int64_t> subviewShape;

  std::pair<SmallVector<mlir::acc::GPUParallelDimAttr>,
            SmallVector<mlir::acc::GPUParallelDimAttr>>
      parDimsPair = computeActiveAndInactiveParDims(privateLocal, nullptr);
  acc::ReductionAccumulateArrayOp arrayAccum =
      perThreadArrayReductionAccum(privateLocal.getResult());
  for (mlir::acc::GPUParallelDimAttr parDim : parDimsPair.first) {
    if ((parDim.isThreadX() ||
         (arrayAccum && storageHasThreadX(privateLocal, computeRegion))) &&
        canUseStackAlloca(baseTy, loc, options.maxThreadPrivateStack)) {
      Value alloca = memref::AllocaOp::create(rewriter, loc, baseTy);
      recordThreadPrivate(privateLocal);
      if (arrayAccum) {
        if (failed(checkReductionOperatorSupported(
                arrayAccum.getReductionOperator(), baseTy.getElementType(),
                loc)))
          return;
        initPerThreadArrayAccum(rewriter, loc, alloca, baseTy,
                                arrayAccum.getReductionOperator());
      }
      Value mem = castPointerLikeTypeIfNeeded(rewriter, loc, alloca,
                                              privateLocal.getType());
      mapping.map(privateLocal.getResult(), mem);
      return;
    }
  }
  if (parDimsPair.first.empty()) {
    // No parallelism is found above. It's single block execution.
    mlir::acc::insertParDim(
        parDimsPair.first,
        mlir::acc::GPUParallelDimAttr::blockXDim(privateLocal.getContext()));
  }
  for (mlir::acc::GPUParallelDimAttr parDim : parDimsPair.first) {
    gpu::Processor gpuProc = parDim.getProcessor();
    Value gpuSize = getGPUSizeFor(gpuProc);
    viewDynSizes.push_back(gpuSize);
    viewShape.push_back(ShapedType::kDynamic);
    subviewOffset.push_back(getGPUThreadIdFor(gpuProc));
    subviewSizes.push_back(rewriter.getIndexAttr(1));
  }

  SmallVector<Value> innerDynSizes =
      resolvePrivateLocalDynamicExtents(privateLocal);

  unsigned dynIdx = 0;
  for (auto innerDim : baseTy.getShape()) {
    subviewOffset.push_back(rewriter.getIndexAttr(0));
    viewShape.push_back(innerDim);
    subviewShape.push_back(innerDim);
    if (innerDim == ShapedType::kDynamic) {
      assert(dynIdx < innerDynSizes.size() &&
             "not enough dynamic sizes for inner dimensions");
      viewDynSizes.push_back(innerDynSizes[dynIdx]);
      subviewSizes.push_back(innerDynSizes[dynIdx]);
      ++dynIdx;
    } else {
      subviewSizes.push_back(rewriter.getIndexAttr(innerDim));
    }
  }

  // Do the strides in reverse order.
  int64_t stride = 1;
  for (auto innerDimIt = baseTy.getShape().rbegin();
       innerDimIt != baseTy.getShape().rend(); ++innerDimIt) {
    int64_t innerDim = *innerDimIt;
    subviewStrides.insert(subviewStrides.begin(), stride);
    if (innerDim == ShapedType::kDynamic)
      stride = ShapedType::kDynamic;
    if (stride != ShapedType::kDynamic)
      stride *= innerDim;
  }

  Value memBuffer =
      castPointerLikeTypeIfNeeded(rewriter, loc, inputMem, byteMemrefTy);
  auto c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  MemRefType viewType = MemRefType::get(viewShape, baseTy.getElementType());
  auto view = memref::ViewOp::create(rewriter, loc, viewType, memBuffer,
                                     c0.getResult(), viewDynSizes);

  // memref.subview
  StridedLayoutAttr stridedLayout = StridedLayoutAttr::get(
      computeRegion->getContext(), ShapedType::kDynamic, subviewStrides);
  MemRefType subviewType =
      MemRefType::get(subviewShape, baseTy.getElementType(), stridedLayout);
  SmallVector<OpFoldResult> ones(viewType.getRank(), rewriter.getIndexAttr(1));
  Value subview = memref::SubViewOp::create(rewriter, loc, subviewType, view,
                                            subviewOffset, subviewSizes, ones);

  // Pointer-like casts cannot carry memref offsets. Shift the aligned pointer
  // so later zero-offset views retain this thread's private slice.
  auto metadata =
      memref::ExtractStridedMetadataOp::create(rewriter, loc, subview);
  Value elementBytes = arith::ConstantIndexOp::create(
      rewriter, loc, getElementSizeInBytes(loc, baseTy.getElementType()));
  Value byteOffset =
      arith::MulIOp::create(rewriter, loc, metadata.getOffset(), elementBytes);
  Value privateView = memref::ViewOp::create(rewriter, loc, baseTy, memBuffer,
                                             byteOffset, innerDynSizes);
  Value result = castPointerLikeTypeIfNeeded(rewriter, loc, privateView,
                                             privateLocal.getType());
  mapping.map(privateLocal.getResult(), result);
}

// Could be scf::for or scf::parallel
template <typename LoopOp>
void ACCCGToGPULowering::processSeqLoop(LoopOp loopOp) {
  // Pre-process shared-memory-eligible private_local ops.  Only direct-child
  // ops are considered; nested private_local ops (e.g. inside predicate_region)
  // are handled by recursive body processing.
  LLVM_DEBUG(llvm::dbgs() << "processing seq loop: ";
             loopOp->print(llvm::dbgs()); llvm::dbgs() << "\n");
  llvm::SmallPtrSet<Operation *, 4> preProcessedPrivateLocals;
  ModuleOp module = computeRegion->getParentOfType<ModuleOp>();
  for (auto &bodyOp : loopOp.getBody()->getOperations()) {
    if (acc::PrivateLocalOp privateLocal =
            dyn_cast<acc::PrivateLocalOp>(&bodyOp)) {
      acc::PrivateType privTy =
          cast<acc::PrivateType>(privateLocal.getPrivatized().getType());
      MemRefType baseTy = getPrivateBaseMemRefType(privTy.getBaseTy(), module);
      if (auto copies = isEligibleForSharedMemory(privateLocal, baseTy)) {
        processPrivateLocal(privateLocal, copies);
        preProcessedPrivateLocals.insert(privateLocal.getOperation());
      }
    }
  }

  LoopOp newLoop =
      dyn_cast<LoopOp>(rewriter.cloneWithoutRegions(*loopOp, mapping));
  rewriter.createBlock(
      &newLoop.getRegion(), newLoop.getRegion().begin(),
      loopOp.getBody()->getArgumentTypes(),
      SmallVector<Location>(loopOp.getBody()->getArgumentTypes().size(),
                            loopOp->getLoc()));
  rewriter.setInsertionPointToStart(&newLoop.getRegion().front());

  // Need to clone all block arguments
  Block::BlockArgListType blockArgs = loopOp.getBody()->getArguments();
  assert(blockArgs.size() && "expected block arguments for loop");
  mapping.map(blockArgs, newLoop.getBody()->getArguments());

  // A gang-private slot written here is one copy per workgroup, reused by every
  // iteration, and a thread that has already started the next iteration would
  // overwrite the value another thread has not read yet. Separate the
  // iterations with a barrier at the top of the body.
  if (needsInLoopReuseBarrier(loopOp.getOperation()) &&
      !isInsideConditional(rewriter.getInsertionBlock()))
    emitGPUBarrierWorkgroup(rewriter, loopOp->getLoc());

  for (auto &bodyOp : loopOp.getBody()->getOperations()) {
    if (preProcessedPrivateLocals.contains(&bodyOp))
      continue;
    processOp(&bodyOp);
  }

  mapping.map(loopOp.getResults(), newLoop.getResults());
  rewriter.setInsertionPointAfter(newLoop);

  // Postpone the barrier when trailing work in this block still separates the
  // loop from the next reconvergence point.
  if (hasTrailingSideEffectSiblings(loopOp.getOperation()))
    deferredBarrierSeqLoops.push_back(loopOp.getOperation());
  else
    createBarrierAfterSeqLoop(loopOp.getOperation());
}

void ACCCGToGPULowering::flushDeferredBarriersBefore(Operation *beforeOp) {
  Block *block = beforeOp->getBlock();
  SmallVector<Operation *, 4> toFlush;
  for (Operation *loopOp : deferredBarrierSeqLoops)
    if (loopOp->getBlock() == block && loopOp->isBeforeInBlock(beforeOp))
      toFlush.push_back(loopOp);
  if (toFlush.empty())
    return;
  llvm::sort(toFlush,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  for (Operation *loopOp : toFlush)
    createBarrierAfterSeqLoop(loopOp);
  deferredBarrierSeqLoops.erase(
      std::remove_if(deferredBarrierSeqLoops.begin(),
                     deferredBarrierSeqLoops.end(),
                     [&](Operation *loopOp) {
                       return loopOp->getBlock() == block &&
                              loopOp->isBeforeInBlock(beforeOp);
                     }),
      deferredBarrierSeqLoops.end());
}

// try to process op as a loop mapped to a gpu parallelism
// failure signifies not a loop and needs different processing
void ACCCGToGPULowering::processParallelOp(scf::ParallelOp parallelOp) {
  LLVM_DEBUG(llvm::dbgs() << "processing par loop: ";
             parallelOp->print(llvm::dbgs()); llvm::dbgs() << "\n");
  assert(mlir::acc::hasParDimsAttr(parallelOp) &&
         "requires parallel dimensions attribute");
  mlir::acc::GPUParallelDimsAttr pDimsAttr =
      mlir::acc::getParDimsAttr(parallelOp);
  // both of these should be dealt with before compiler reaches ACCCGToGPU
  // Invalid parallel-loop structure should be rejected before acc-cg-to-gpu.
  assert(pDimsAttr.getArray().size() == 1 &&
         "expected a single par dim in acc-cg-to-gpu");
  assert(parallelOp.getInductionVars().size() == 1 &&
         "expected a single induction variable in acc-cg-to-gpu");

  mlir::acc::GPUParallelDimAttr parDim = pDimsAttr.getArray().front();

  bool savedGridStrideFlag = insideAccumulateGridStride;
  Value savedReductionBuf = reductionSharedBuf;
  if (parDim.isThreadX()) {
    bool found = false;
    parallelOp.getBody()->walk([&](acc::ReductionAccumulateOp accOp) {
      bool hasBlockDim = false;
      bool hasThreadDim = false;
      for (auto d : accOp.getParDims().getArray()) {
        if (d.isAnyBlock())
          hasBlockDim = true;
        if (d.isThreadX() || d.isThreadY())
          hasThreadDim = true;
      }
      if (hasThreadDim && !hasBlockDim) {
        found = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (found)
      insideAccumulateGridStride = true;
  }

  // common loop body processing for both par0 and 1+
  auto processLoopBody = [&]() {
    // process inner ops recursively
    for (auto &bodyOp : parallelOp.getBody()->getOperations()) {
      if (bodyOp.hasTrait<OpTrait::IsTerminator>()) {
        // Non-cloned parallel loops reconverge at their terminator.
        flushDeferredBarriersBefore(&bodyOp);
        continue;
      }
      // Non-terminator body ops are processed recursively.
      processOp(&bodyOp);
    }
  };

  if (parDim.isSeq()) {
    LLVM_DEBUG(llvm::dbgs() << "loop: parDim: " << parDim << " as gpu seq\n");
    // Sequential loops here are remainder loops from partitioned parallel
    // loops - clone them as-is but process the body as a parallel region.
    // When blockDim.x >= subgroupSize and the loop contains a thread-level
    // accumulate, inactive grid-stride threads cannot participate in subgroup
    // reductions, so we use atomic-to-shared-memory reduction instead.
    bool needsAtomicReduction = false;
    bool hasAccumulateSibling = false;
    if (scf::ParallelOp parentPar =
            parallelOp->getParentOfType<scf::ParallelOp>()) {
      if (mlir::acc::GPUParallelDimsAttr parentDims =
              mlir::acc::getParDimsAttr(parentPar);
          parentDims && llvm::any_of(parentDims.getArray(),
                                     [](auto d) { return d.isThreadX(); })) {
        for (auto &op : parentPar.getBody()->getOperations()) {
          if (acc::ReductionAccumulateOp acc =
                  dyn_cast<acc::ReductionAccumulateOp>(op)) {
            bool hasBlockDim = false;
            bool hasThreadDim = false;
            for (auto d : acc.getParDims().getArray()) {
              if (d.isAnyBlock())
                hasBlockDim = true;
              if (d.isThreadX() || d.isThreadY())
                hasThreadDim = true;
            }
            if (hasThreadDim && !hasBlockDim)
              hasAccumulateSibling = true;
          }
        }
      }
    }
    if (insideAccumulateGridStride || hasAccumulateSibling) {
      for (auto launchArg : computeRegion.getLaunchArgs()) {
        if (acc::ParWidthOp pw = launchArg.getDefiningOp<acc::ParWidthOp>()) {
          if (pw.getParDim().isThreadX()) {
            if (auto cval = getConstantIntValue(pw.getLaunchArg()))
              needsAtomicReduction = (*cval >= options.subgroupSize);
            else
              needsAtomicReduction = true;
            break;
          }
        }
      }
    }
    if (needsAtomicReduction && !reductionSharedBuf) {
      Type elemTy;
      parallelOp.getBody()->walk([&](acc::ReductionAccumulateOp accOp) {
        Type t = accOp.getValue().getType();
        if (isa<FloatType, IntegerType>(t))
          elemTy = t;
        return elemTy ? WalkResult::interrupt() : WalkResult::advance();
      });
      if (!elemTy)
        needsAtomicReduction = false;
    }
    if (needsAtomicReduction && !reductionSharedBuf) {
      Location seqLoc = parallelOp->getLoc();
      gpu::AddressSpaceAttr workgroupAS = gpu::AddressSpaceAttr::get(
          computeRegion->getContext(),
          gpu::GPUDialect::getWorkgroupAddressSpace());
      Type elemTy;
      parallelOp.getBody()->walk([&](acc::ReductionAccumulateOp accOp) {
        Type t = accOp.getValue().getType();
        if (isa<FloatType, IntegerType>(t))
          elemTy = t;
        return elemTy ? WalkResult::interrupt() : WalkResult::advance();
      });
      assert(elemTy && "expected scalar reduction element type");
      unsigned elemBytes = elemTy.getIntOrFloatBitWidth() / 8;
      MemRefType bufTy = MemRefType::get({options.subgroupSize}, elemTy,
                                         AffineMap{}, workgroupAS);
      reductionSharedBuf = acc::GPUSharedMemoryOp::create(
          rewriter, seqLoc, bufTy, rewriter.getI64IntegerAttr(1),
          rewriter.getI64IntegerAttr(options.subgroupSize * elemBytes),
          ValueRange{}, IntegerAttr{}, IntegerAttr{});
      Value tidY = getThreadId(seqLoc, gpu::Dimension::y);
      Value identity;
      if (isa<FloatType>(elemTy)) {
        identity = arith::ConstantOp::create(
            rewriter, seqLoc, elemTy, rewriter.getFloatAttr(elemTy, 0.0));
      } else {
        identity = arith::ConstantIntOp::create(rewriter, seqLoc, elemTy, 0);
      }
      memref::StoreOp::create(rewriter, seqLoc, identity, reductionSharedBuf,
                              tidY);
      createPerRowBarrier(seqLoc);
    }
    processSeqLoop(parallelOp);
    loopReductions.push_back(parallelOp);
  } else {
    LLVM_DEBUG(llvm::dbgs()
               << "processing loop: parDim: " << parDim << " as gpu par\n");
    // actual parallel loops get their iv mapped to gpu hierarchy
    // and the loop construct is not cloned to gpu kernel only the
    // ops are cloned with mapping of gpu id for original loop iv
    Value gpuThreadId = getGPUThreadIdFor(parDim.getProcessor());
    mapping.map(parallelOp.getInductionVars()[0], gpuThreadId);

    processLoopBody();

    // All threads of the row (or block) must finish their iterations before
    // any of them continues past the loop. The sequential nest around the loop
    // is executed by every thread, so without a barrier its later code can read
    // results that another thread has not stored yet.
    if (needsBarrierAfterThreadLoop(parallelOp))
      createBarrier(parallelOp->getLoc(), pDimsAttr);

    // Since the loop is not copied over, create dummy mappings for_each
    // of the loop results. These will ultimately by replaced with a
    // reduction
    llvm::for_each(parallelOp.getResults(), [&](Value v) {
      Type valTy = v.getType();
      TypedAttr zeroAttr = rewriter.getZeroAttr(valTy);
      auto zero = arith::ConstantOp::create(rewriter, parallelOp->getLoc(),
                                            valTy, zeroAttr);
      mapping.map(v, zero);
    });
    loopReductions.push_back(parallelOp);
  }
  insideAccumulateGridStride = savedGridStrideFlag;
  if (!insideAccumulateGridStride && !savedReductionBuf)
    reductionSharedBuf = Value();
}

/// Map an atomic RMW kind to the corresponding `gpu.all_reduce` operation.
static gpu::AllReduceOperation
getAllReduceOperation(arith::AtomicRMWKind kind) {
  switch (kind) {
  case arith::AtomicRMWKind::addf:
  case arith::AtomicRMWKind::addi:
    return gpu::AllReduceOperation::ADD;
  case arith::AtomicRMWKind::mulf:
  case arith::AtomicRMWKind::muli:
    return gpu::AllReduceOperation::MUL;
  case arith::AtomicRMWKind::minu:
    return gpu::AllReduceOperation::MINUI;
  case arith::AtomicRMWKind::mins:
    return gpu::AllReduceOperation::MINSI;
  case arith::AtomicRMWKind::minnumf:
    return gpu::AllReduceOperation::MINNUMF;
  case arith::AtomicRMWKind::maxu:
    return gpu::AllReduceOperation::MAXUI;
  case arith::AtomicRMWKind::maxs:
    return gpu::AllReduceOperation::MAXSI;
  case arith::AtomicRMWKind::maxnumf:
    return gpu::AllReduceOperation::MAXNUMF;
  case arith::AtomicRMWKind::ori:
    return gpu::AllReduceOperation::OR;
  case arith::AtomicRMWKind::andi:
    return gpu::AllReduceOperation::AND;
  case arith::AtomicRMWKind::xori:
    return gpu::AllReduceOperation::XOR;
  case arith::AtomicRMWKind::minimumf:
    return gpu::AllReduceOperation::MINIMUMF;
  case arith::AtomicRMWKind::maximumf:
    return gpu::AllReduceOperation::MAXIMUMF;
  case arith::AtomicRMWKind::assign:
    break;
  }
  llvm_unreachable("unsupported atomic kind");
}

void ACCCGToGPULowering::constructAtomicAccumulation(
    Location loc, Value memref, ValueRange indices, Value input,
    acc::ReductionOperator redOp) {
  assert(!memref.getDefiningOp<memref::AllocaOp>() &&
         "cannot lower atomic accumulation on an stack variable");

  // acc.atomic.update derives the element address from the memref descriptor's
  // base pointer and offset field; it has no subscript operand. When the store
  // being lowered targets a specific array element (e.g. result(idx) =
  // max(...)), fold the indices into the descriptor offset with a subview so
  // the atomic updates the intended element. Otherwise the atomic always hits
  // element 0, so any reduction whose destination index is non-zero is
  // miscompiled (the result lands in element 0 while the intended element keeps
  // its identity-init value).
  Value target = memref;
  if (!indices.empty()) {
    MemRefType memrefTy = cast<MemRefType>(memref.getType());
    unsigned rank = memrefTy.getRank();
    assert(indices.size() == rank && "expected one index per memref dimension");
    SmallVector<OpFoldResult> offsets(indices.begin(), indices.end());
    SmallVector<OpFoldResult> sizes(rank, rewriter.getIndexAttr(1));
    SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
    target = memref::SubViewOp::create(rewriter, loc, memref, offsets, sizes,
                                       strides);
  }

  auto atomicUpdateOp =
      acc::AtomicUpdateOp::create(rewriter, loc, target, /*ifCond=*/Value());
  Region &region = atomicUpdateOp->getRegion(0);
  Block *block =
      rewriter.createBlock(&region, region.begin(), {input.getType()}, {loc});
  rewriter.setInsertionPointToStart(block);
  Value reductionExpr =
      generateReductionOp(rewriter, loc, input, block->getArgument(0), redOp);
  acc::YieldOp::create(rewriter, loc, reductionExpr);
  rewriter.setInsertionPointAfter(atomicUpdateOp);
}

void ACCCGToGPULowering::createGPUAllReduceOp(
    Location loc, Value input, Value memref, acc::ReductionOperator redOp,
    mlir::acc::GPUParallelDimsAttr parDimsAttr, ValueRange indices,
    bool isPerThreadPrivateTarget) {
  auto emitAllReduce = [&](Value operand,
                           arith::AtomicRMWKind rmwKind) -> Value {
    gpu::AllReduceOperationAttr attr = gpu::AllReduceOperationAttr::get(
        computeRegion->getContext(), getAllReduceOperation(rmwKind));
    auto allReduceOp =
        gpu::AllReduceOp::create(rewriter, loc, operand, attr, true);
    mlir::acc::setParDimsAttr(allReduceOp, parDimsAttr);
    return allReduceOp;
  };

  Value reducedValue;
  if (auto reducible = dyn_cast<acc::ReducibleType>(input.getType())) {
    arith::AtomicRMWKind loweredKind;
    Value converted = reducible.convertToReductionType(rewriter, loc, input,
                                                       redOp, loweredKind);
    if (!converted) {
      std::string msg;
      llvm::raw_string_ostream os(msg);
      os << "reduction operator (" << redOp << ") for type " << input.getType();
      (void)accSupport.emitNYI(loc, os.str());
      hasFailed = true;
      return;
    }
    Value rawReduced = emitAllReduce(converted, loweredKind);
    reducedValue =
        reducible.convertFromReductionType(rewriter, loc, rawReduced, redOp);
    assert(reducedValue && "expected convertFromReductionType to succeed after "
                           "convertToReductionType");
  } else if (auto complexType = dyn_cast<ComplexType>(input.getType())) {
    FailureOr<arith::AtomicRMWKind> kindOr =
        getReductionKind(redOp, input.getType(), loc);
    if (failed(kindOr)) {
      hasFailed = true;
      return;
    }
    arith::AtomicRMWKind kind = *kindOr;
    // gpu.all_reduce takes only integers and floats, so a complex value has to
    // go through as components. Addition is the one operator reaching here
    // where that is equivalent: multiplication mixes the components, and
    // min/max have no ordering on complex at all.
    if (kind != arith::AtomicRMWKind::addf) {
      std::string msg;
      llvm::raw_string_ostream os(msg);
      os << "reduction: " << arith::stringifyAtomicRMWKind(kind) << " of "
         << complexType << " across threads";
      (void)accSupport.emitNYI(loc, os.str());
      hasFailed = true;
      return;
    }
    Type elementType = complexType.getElementType();
    Value realResult = emitAllReduce(
        complex::ReOp::create(rewriter, loc, elementType, input), kind);
    Value imagResult = emitAllReduce(
        complex::ImOp::create(rewriter, loc, elementType, input), kind);
    reducedValue = complex::CreateOp::create(rewriter, loc, complexType,
                                             realResult, imagResult);
  } else {
    FailureOr<arith::AtomicRMWKind> kindOr =
        getReductionKind(redOp, input.getType(), loc);
    if (failed(kindOr)) {
      hasFailed = true;
      return;
    }
    reducedValue = emitAllReduce(input, *kindOr);
  }
  // Predicate the store on the thread-level dimensions being reduced so that
  // only one thread per reduced group writes the result. Only dimensions in
  // parDimsAttr are included; sweeping over all dimensions between the highest
  // par_dim and thread_x would incorrectly add unrelated dimensions (e.g.
  // thread_y for a thread_x-only reduction), preventing other rows from
  // storing their independent results.
  SmallVector<mlir::acc::GPUParallelDimAttr> inactiveParDims;
  MLIRContext *ctx = computeRegion->getContext();
  bool hasThreadX = false;
  for (auto parDim : parDimsAttr.getArray()) {
    if (parDim.isAnyBlock())
      continue;
    if (parDim.isThreadX())
      hasThreadX = true;
    if (computeRegion.getLaunchArg(parDim) ||
        isInsideACCSpecializedRoutine(computeRegion)) {
      inactiveParDims.push_back(parDim);
    }
  }
  // Subgroup alignment may introduce extra ThreadX lanes even when ThreadX is
  // not part of the reduction. Predicate on ThreadX so only one lane stores.
  // A single-thread worker launch is left unaligned, so it has no such lanes.
  if (!hasThreadX && !isSingleThreadWorkerLaunch())
    inactiveParDims.push_back(mlir::acc::GPUParallelDimAttr::threadXDim(ctx));
  Value predicate = emitPredicate(loc, inactiveParDims);
  // Predication is only needed when the store target is visible to
  // multiple threads (shared/global memory). Per-thread targets like
  // memref.alloca are thread-private: gpu.all_reduce returns the same
  // value on all threads, so each can safely store to its own copy.
  // Detect per-thread storage by walking through conversion ops to
  // find the underlying allocation.
  bool isPerThreadPrivate = isPerThreadPrivateTarget ||
                            isa_and_nonnull<memref::AllocaOp>(
                                unwrapMemRefConversion(memref).getDefiningOp());
  // combine
  scf::IfOp ifOp;
  if (predicate && !isPerThreadPrivate) {
    ifOp =
        scf::IfOp::create(rewriter, loc, predicate, /*withElseRegion=*/false);
    Region &thenRegion = ifOp.getThenRegion();
    Block &thenBlock = thenRegion.back();
    rewriter.setInsertionPoint(thenBlock.getTerminator());
  }
  memref::StoreOp::create(rewriter, loc, reducedValue, memref, indices);
  if (predicate && !isPerThreadPrivate)
    rewriter.setInsertionPointAfter(ifOp);
  // A later block combine reuses this instead of reloading the slot. This only
  // applies to scalar accumulators; array elements are indexed individually.
  if (indices.empty())
    reductionAccumValue[memref] = reducedValue;
}

void ACCCGToGPULowering::postprocessAccumulateOp(
    acc::ReductionAccumulateOp op) {
  Location loc = op->getLoc();

  rewriter.setInsertionPoint(op);

  // Check whether this accumulate has only block-level par dims (no thread
  // dims).  gpu.all_reduce reduces across threads within a block, which is
  // wrong for block-only reductions - the loop result is already per-thread
  // and only needs a predicated store to the memref.
  bool hasThreadDim = false;
  SmallVector<mlir::acc::GPUParallelDimAttr> threadParDims;
  for (auto parDim : op.getParDims().getArray()) {
    if (!parDim.isAnyBlock()) {
      hasThreadDim = true;
      threadParDims.push_back(parDim);
    }
  }

  if (hasThreadDim &&
      failed(checkReductionOperatorSupported(op.getReductionOperator(),
                                             op.getValue().getType(), loc)))
    return;

  if (hasThreadDim && reductionSharedBuf &&
      op.getValue().getType() ==
          cast<MemRefType>(reductionSharedBuf.getType()).getElementType()) {
    FailureOr<arith::AtomicRMWKind> kind = getReductionKind(
        op.getReductionOperator(), op.getValue().getType(), loc);
    if (failed(kind))
      return;
    Value val = op.getValue();
    Value mem = op.getMemref();
    Value tidY = getThreadId(loc, gpu::Dimension::y);
    memref::AtomicRMWOp::create(rewriter, loc, *kind, val, reductionSharedBuf,
                                ValueRange{tidY});
    createPerRowBarrier(loc);
    Value result =
        memref::LoadOp::create(rewriter, loc, reductionSharedBuf, tidY);
    memref::StoreOp::create(rewriter, loc, result, mem);
    reductionAccumValue[mem] = result;
  } else if (hasThreadDim) {
    createGPUAllReduceOp(loc, op.getValue(), op.getMemref(),
                         op.getReductionOperator(), op.getParDims());
    // Nothing replaced the accumulate, so leave it in place rather than
    // erasing it below.
    if (hasFailed)
      return;
  } else {
    // Block-only: no gpu.all_reduce needed (all threads have the same
    // value after broadcast).  Just store the value to the memref.
    // Predicate on all thread dims when the target is shared memory.
    Value val = mapping.lookupOrDefault(op.getValue());
    Value mem = mapping.lookupOrDefault(op.getMemref());
    bool isPerThreadPrivate = isa_and_nonnull<memref::AllocaOp>(
        unwrapMemRefConversion(mem).getDefiningOp());
    if (!isPerThreadPrivate) {
      SmallVector<mlir::acc::GPUParallelDimAttr> predDims;
      for (auto parDim : computeRegion.getLaunchParDims())
        if (!parDim.isAnyBlock())
          predDims.push_back(parDim);
      if (predDims.empty()) {
        predDims.push_back(mlir::acc::GPUParallelDimAttr::threadXDim(
            computeRegion->getContext()));
      }
      Value predicate = emitPredicate(loc, predDims);
      auto ifOp =
          scf::IfOp::create(rewriter, loc, predicate, /*withElseRegion=*/false);
      rewriter.setInsertionPoint(ifOp.getThenRegion().back().getTerminator());
      memref::StoreOp::create(rewriter, loc, val, mem);
      rewriter.setInsertionPointAfter(ifOp);
    } else {
      memref::StoreOp::create(rewriter, loc, val, mem);
    }
  }

  // erase acc.reduction_accumulate
  rewriter.eraseOp(op);
}

void ACCCGToGPULowering::postprocessLoopReduction(scf::ParallelOp parLoop) {
  if (parLoop.getNumReductions() == 0)
    return;

  for (unsigned i = 0; i < parLoop.getNumResults(); ++i) {
    for (Operation *user :
         mapping.lookupOrDefault(parLoop.getResult(i)).getUsers()) {
      if (acc::ReductionAccumulateOp accumulateOp =
              dyn_cast<acc::ReductionAccumulateOp>(user)) {
        postprocessAccumulateOp(accumulateOp);
      }
    }
  }
}

void ACCCGToGPULowering::processExecuteRegion(scf::ExecuteRegionOp op) {
  LLVM_DEBUG(llvm::dbgs() << "processing execute region op: ";
             op->print(llvm::dbgs()); llvm::dbgs() << "\n");
  Location loc = op->getLoc();
  auto types = op.getResultTypes();
  Region &oldRegion = op.getRegion();
  // create the executeRegion op inside gpu launch
  auto executeRegionOp = scf::ExecuteRegionOp::create(rewriter, loc, types);
  Region &region = executeRegionOp.getRegion();
  rewriter.createBlock(&region);
  rewriter.setInsertionPointToEnd(&region.front());

  llvm::DenseMap<Block *, Block *> blockMap;
  blockMap[&oldRegion.front()] = &region.front();

  // Create blocks in the new operation corresponding to all blocks in the
  // original op
  for (auto &oldBlock : llvm::drop_begin(oldRegion.getBlocks())) {
    TypeRange argTypes = oldBlock.getArgumentTypes();
    size_t numArgs = argTypes.size();
    // Create new block with same argument types
    Block *newBlock = rewriter.createBlock(&region, region.end(), argTypes,
                                           SmallVector<Location>(numArgs, loc));
    blockMap[&oldBlock] = newBlock;
    // Map block arguments
    mapping.map(oldBlock.getArguments(), newBlock->getArguments());
  }

  // Process the blocks in reverse post-order, not in their order in the
  // region. A block can come before a block that dominates it (e.g. after a
  // forward branch) and use values defined there; those values must be mapped
  // before the use is cloned.
  llvm::ReversePostOrderTraversal<Block *> rpot(&oldRegion.front());
  SmallVector<Block *> blockOrder(rpot.begin(), rpot.end());
  assert(blockOrder.size() == oldRegion.getBlocks().size() &&
         "expected all blocks to be reachable from the entry block");

  // Iterate over all blocks of oldRegion and all operations inside them
  // process all the ops except the terminator
  for (Block *oldBlock : blockOrder) {
    Block &newBlock = *blockMap.lookup(oldBlock);
    OpBuilder::InsertionGuard blockGuard(rewriter);
    rewriter.setInsertionPointToStart(&newBlock);
    for (auto &bodyOp : oldBlock->getOperations()) {
      // Skip terminators during normal iteration - handle them separately
      if (bodyOp.hasTrait<OpTrait::IsTerminator>())
        continue;
      processOp(&bodyOp);
    }

    // Copy the terminator from old block to new block
    Operation *oldTerminator = oldBlock->getTerminator();
    rewriter.setInsertionPointToEnd(&newBlock);
    Operation *newTerminator = rewriter.clone(*oldTerminator, mapping);

    // Replace successors with mapped blocks
    for (unsigned i = 0; i < oldTerminator->getNumSuccessors(); ++i) {
      Block *oldDest = oldTerminator->getSuccessor(i);
      Block *newDest = blockMap.lookup(oldDest);
      assert(newDest && "Successor block must be in blockMap");
      newTerminator->setSuccessor(newDest, i);
    }
  }
  mapping.map(op->getResults(), executeRegionOp->getResults());
  rewriter.setInsertionPointAfter(executeRegionOp);
}

void ACCCGToGPULowering::processAccumulateOp(acc::ReductionAccumulateOp op) {
  LLVM_DEBUG(llvm::dbgs() << "processing accumulate op: " << *op << "\n");
  Value accumulateValue = op.getValue();
  if (reductionSharedBuf &&
      mapping.lookupOrDefault(accumulateValue).getType() ==
          cast<MemRefType>(reductionSharedBuf.getType()).getElementType()) {
    Location loc = op->getLoc();
    FailureOr<arith::AtomicRMWKind> kind = getReductionKind(
        op.getReductionOperator(), accumulateValue.getType(), loc);
    if (failed(kind))
      return;
    Value mappedValue = mapping.lookupOrDefault(accumulateValue);
    Value memref = mapping.lookupOrDefault(op.getMemref());
    Value tidY = getThreadId(loc, gpu::Dimension::y);
    memref::AtomicRMWOp::create(rewriter, loc, *kind, mappedValue,
                                reductionSharedBuf, ValueRange{tidY});
    createPerRowBarrier(loc);
    Value result =
        memref::LoadOp::create(rewriter, loc, reductionSharedBuf, tidY);
    memref::StoreOp::create(rewriter, loc, result, memref);
    reductionAccumValue[memref] = result;
    return;
  }
  if (accumulateValue.getDefiningOp<scf::ParallelOp>()) {
    Operation *newOp = rewriter.clone(*op, mapping);
    mapping.map(op->getResults(), newOp->getResults());
  } else if (isRedundantChainAccumulate(op)) {
    // The destination memref already holds the correctly aggregated value
    // (atomically reduced by a preceding acc.reduction_combine with a block
    // par_dim). Skip the redundant gpu.all_reduce + atomic.update; emit a
    // Workgroup-wide barrier so downstream readers see all prior atomic
    // updates.
    LLVM_DEBUG(llvm::dbgs() << "  skipped: redundant chain accumulate\n");
    gpu::BarrierOp::create(rewriter, op->getLoc());
  } else {
    Value mappedValue = mapping.lookupOrDefault(accumulateValue);
    Value memref = mapping.lookupOrDefault(op.getMemref());
    if (failed(checkReductionOperatorSupported(
            op.getReductionOperator(), accumulateValue.getType(), op.getLoc())))
      return;
    createGPUAllReduceOp(op->getLoc(), mappedValue, memref,
                         op.getReductionOperator(), op.getParDims());
  }
}

/// True when \p v takes a distinct value per thread: it derives from a thread
/// id, either directly or through the bounds of an enclosing loop. By this
/// point a thread-mapped loop carries its mapping in its bounds rather than in
/// `acc.par_dims`, so the bounds are what must be inspected.
static bool isThreadVarying(Value v, ArrayRef<Value> threadIds,
                            DenseSet<Value> &visited) {
  if (!v || !visited.insert(v).second)
    return false;
  if (llvm::is_contained(threadIds, v))
    return true;
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    Operation *owner = arg.getOwner()->getParentOp();
    unsigned dim = arg.getArgNumber();
    if (auto loop = dyn_cast<scf::ParallelOp>(owner)) {
      if (dim >= loop.getLowerBound().size())
        return false;
      return isThreadVarying(loop.getLowerBound()[dim], threadIds, visited) ||
             isThreadVarying(loop.getStep()[dim], threadIds, visited);
    }
    if (auto loop = dyn_cast<scf::ForOp>(owner))
      return dim == 0 &&
             (isThreadVarying(loop.getLowerBound(), threadIds, visited) ||
              isThreadVarying(loop.getStep(), threadIds, visited));
    return false;
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (isa<gpu::ThreadIdOp, gpu::LaneIdOp>(def))
    return true;
  return llvm::any_of(def->getOperands(), [&](Value o) {
    return isThreadVarying(o, threadIds, visited);
  });
}

/// Strips view and memory-space-cast chains to the underlying buffer.
static Value accumulatorRoot(Value v) {
  while (Operation *op = v.getDefiningOp()) {
    if (auto cast = dyn_cast<memref::MemorySpaceCastOp>(op)) {
      v = cast.getSource();
      continue;
    }
    if (auto viewLike = dyn_cast<ViewLikeOpInterface>(op)) {
      if (isa<MemRefType>(viewLike.getViewSource().getType())) {
        v = viewLike.getViewSource();
        continue;
      }
    }
    break;
  }
  return v;
}

/// Matches `%l = load %m[%i]` / `%c = combine(%l, %x)` / `store %c, %m[%i]` on
/// the accumulator \p accum and returns the contributed value `%x`.
static Value matchAccumulatorUpdate(memref::StoreOp store, Value accum) {
  if (accumulatorRoot(store.getMemRef()) != accum)
    return {};
  Operation *combine = store.getValueToStore().getDefiningOp();
  if (!combine || combine->getNumOperands() != 2)
    return {};
  for (unsigned i = 0; i != 2; ++i) {
    auto load = combine->getOperand(i).getDefiningOp<memref::LoadOp>();
    if (!load || accumulatorRoot(load.getMemRef()) != accum)
      continue;
    if (!llvm::equal(load.getIndices(), store.getIndices()))
      continue;
    return combine->getOperand(1 - i);
  }
  return {};
}

/// A block-shared accumulator is updated in place by the loop body, so several
/// threads may hit the same element. Make those updates atomic unless the
/// element index provably varies across the participating threads.
static void atomicizeSharedAccumulatorUpdates(
    Value accum, std::optional<arith::AtomicRMWKind> kind,
    ArrayRef<Value> threadIds, RewriterBase &rewriter,
    llvm::function_ref<void(Location, Value, ValueRange, Value)>
        emitAtomicUpdate) {
  OpBuilder::InsertionGuard guard(rewriter);
  SmallVector<memref::StoreOp> stores;
  SmallVector<Value> worklist{accum};
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    for (Operation *user : cur.getUsers()) {
      if (auto store = dyn_cast<memref::StoreOp>(user))
        stores.push_back(store);
      else if (isa<ViewLikeOpInterface, memref::MemorySpaceCastOp>(user))
        llvm::append_range(worklist, user->getResults());
    }
  }

  for (memref::StoreOp store : stores) {
    Value contribution = matchAccumulatorUpdate(store, accum);
    if (!contribution)
      continue;
    // A thread-varying index means each thread owns its element, so the
    // existing plain update is already race-free.
    if (llvm::any_of(store.getIndices(), [&](Value idx) {
          DenseSet<Value> visited;
          return isThreadVarying(idx, threadIds, visited);
        }))
      continue;
    Operation *combine = store.getValueToStore().getDefiningOp();
    rewriter.setInsertionPoint(store);
    if (kind && !isa<acc::ReducibleType>(contribution.getType())) {
      memref::AtomicRMWOp::create(rewriter, store.getLoc(), *kind, contribution,
                                  store.getMemRef(), store.getIndices());
    } else {
      emitAtomicUpdate(store.getLoc(), store.getMemRef(), store.getIndices(),
                       contribution);
    }
    rewriter.eraseOp(store);
    if (combine && combine->use_empty())
      rewriter.eraseOp(combine);
  }
}

void ACCCGToGPULowering::processAccumulateArrayOp(
    acc::ReductionAccumulateArrayOp op) {
  LLVM_DEBUG(llvm::dbgs() << "processing accumulate array op: " << *op << "\n");
  Location loc = op.getLoc();

  Value memref = mapping.lookupOrDefault(op.getMemref());
  MemRefType memrefTy = dyn_cast<MemRefType>(memref.getType());
  if (!memrefTy) {
    (void)accSupport.emitNYI(loc, "reduction: non-MemRefTy accumulate array");
    return;
  }
  acc::ReductionOperator redOp = op.getReductionOperator();
  if (failed(checkReductionOperatorSupported(redOp, memrefTy.getElementType(),
                                             loc)))
    return;

  // The (already mapped/cloned) acc.bounds op describes the element range; it
  // is dead after lowering since we read its operands directly.
  acc::DataBoundsOp boundsOp = mapping.lookupOrDefault(op.getBounds())
                                   .getDefiningOp<acc::DataBoundsOp>();
  assert(boundsOp && "expected acc.bounds defining op for array accumulate");
  auto eraseDeadBounds = [&] {
    if (boundsOp->use_empty())
      rewriter.eraseOp(boundsOp);
  };

  auto isUnitExtent = [&](mlir::acc::GPUParallelDimAttr parDim) {
    std::optional<uint64_t> width =
        computeRegion.getKnownConstantLaunchArg(parDim);
    return width && *width == 1;
  };

  // A dimension launched one wide partitions nothing, so skip it.
  bool hasThreadDim = false;
  for (auto pd : op.getParDims().getArray()) {
    if (isUnitExtent(pd))
      continue;
    hasThreadDim |= pd.isAnyThread();
  }

  // Without a thread dimension no two threads share an accumulator copy, so
  // each copy already holds a complete total and nothing has to be merged
  // here. Merging across gangs, if any, is left to the combine.
  if (!hasThreadDim) {
    eraseDeadBounds();
    return;
  }

  // Per-element gpu.all_reduce is only correct when each thread owns its own
  // accumulator copy. For a statically-shaped accumulator, classify from the
  // operand: an explicit shared/heap allocation is block-shared regardless of
  // size, and a stack alloca (or a view over one) is per-thread when it fits
  // the per-thread stack budget. Storage `acc.par_dims` without thread_x means
  // gang-/worker-scoped privacy (shared among vector lanes) even if the type
  // would fit on the stack. For a dynamically-shaped accumulator the type
  // conveys no size, so classify from storage/accumulate thread_x dims.
  auto storageIsThreadXPrivate = [&](Value v) -> bool {
    acc::PrivateLocalOp privateLocal = getPrivateLocalForMemref(v);
    GPUParallelDimsAttr dims =
        privateLocal ? getPrivateParDims(privateLocal, computeRegion)
                     : GPUParallelDimsAttr();
    if (!dims) {
      if (Operation *root = unwrapMemRefConversion(v).getDefiningOp())
        dims = getParDimsAttr(root);
    }
    return !dims ||
           llvm::any_of(dims.getArray(), [](auto d) { return d.isThreadX(); });
  };
  Operation *rootOp = unwrapMemRefConversion(memref).getDefiningOp();
  bool isSharedStorage = isa_and_nonnull<memref::AllocOp>(rootOp) ||
                         isa_and_nonnull<acc::GPUSharedMemoryOp>(rootOp);
  if (auto addrSpace = dyn_cast_if_present<gpu::AddressSpaceAttr>(
          memrefTy.getMemorySpace())) {
    isSharedStorage |=
        addrSpace.getValue() == gpu::GPUDialect::getWorkgroupAddressSpace();
  }
  bool isPerThreadPrivate =
      !isSharedStorage && storageIsThreadXPrivate(op.getMemref()) &&
      (memrefTy.hasStaticShape()
           ? canUseStackAlloca(memrefTy, loc, options.maxThreadPrivateStack)
           : llvm::any_of(op.getParDims().getArray(),
                          [](mlir::acc::GPUParallelDimAttr d) {
                            return d.isThreadX();
                          }));
  if (!isPerThreadPrivate) {
    // Block-shared accumulator: the body already updated it in place, so the
    // block partial is complete and the atomic combine finishes across blocks.
    // Threads that share an element must not race, so their in-place updates
    // become atomic.
    SmallVector<Value> threadIds;
    if (Value xId = getGPUThreadIdFor(gpu::Processor::ThreadX))
      threadIds.push_back(xId);
    if (Value yId = getGPUThreadIdFor(gpu::Processor::ThreadY))
      threadIds.push_back(yId);
    if (Value zId = getGPUThreadIdFor(gpu::Processor::ThreadZ))
      threadIds.push_back(zId);
    std::optional<arith::AtomicRMWKind> kind =
        translateACCReductionOperator(redOp, memrefTy.getElementType());
    atomicizeSharedAccumulatorUpdates(
        accumulatorRoot(memref), kind, threadIds, rewriter,
        [&](Location updateLoc, Value targetMemref, ValueRange indices,
            Value contribution) {
          constructAtomicAccumulation(updateLoc, targetMemref, indices,
                                      contribution, redOp);
        });
    eraseDeadBounds();
    return;
  }

  // Bounds are normalized to be zero-based.
  auto toIndex = [&](Value v) -> Value {
    if (v.getType().isIndex())
      return v;
    return arith::IndexCastOp::create(rewriter, loc, rewriter.getIndexType(),
                                      v);
  };

  Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value lb =
      boundsOp.getLowerbound() ? toIndex(boundsOp.getLowerbound()) : zero;
  Value step = boundsOp.getStride() ? toIndex(boundsOp.getStride()) : one;
  // Exclusive upper bound. `extent` counts elements, so the span is
  // `extent * step` (for the common unit-stride case step is 1); fall back to
  // the inclusive upperbound when no extent is given.
  Value ub;
  if (boundsOp.getExtent()) {
    Value span = arith::MulIOp::create(rewriter, loc,
                                       toIndex(boundsOp.getExtent()), step);
    ub = arith::AddIOp::create(rewriter, loc, lb, span);
  } else {
    assert(boundsOp.getUpperbound() &&
           "acc.bounds must specify an extent or upperbound");
    ub = arith::AddIOp::create(rewriter, loc, toIndex(boundsOp.getUpperbound()),
                               one);
  }

  // Reduce each array element across the requested parallel dimensions.
  auto forOp = scf::ForOp::create(rewriter, loc, lb, ub, step);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(forOp.getBody()->getTerminator());
    Value iv = forOp.getInductionVar();
    SmallVector<Value> indices{iv};
    if (memrefTy.getRank() > 1) {
      indices.resize(memrefTy.getRank());
      Value linearIndex = iv;
      for (int64_t dim = memrefTy.getRank() - 1; dim >= 0; --dim) {
        Value dimSize =
            memrefTy.isDynamicDim(dim)
                ? memref::DimOp::create(rewriter, loc, memref, dim).getResult()
                : arith::ConstantIndexOp::create(rewriter, loc,
                                                 memrefTy.getDimSize(dim))
                      .getResult();
        indices[dim] =
            arith::RemUIOp::create(rewriter, loc, linearIndex, dimSize);
        if (dim != 0)
          linearIndex =
              arith::DivUIOp::create(rewriter, loc, linearIndex, dimSize);
      }
    }
    Value elem = memref::LoadOp::create(rewriter, loc, memref, indices);
    createGPUAllReduceOp(loc, elem, memref, op.getReductionOperator(),
                         op.getParDims(), indices,
                         /*isPerThreadPrivateTarget=*/true);
  }

  eraseDeadBounds();
}

void ACCCGToGPULowering::processReductionOp(acc::ReductionInitOp op) {
  // Clone the inner ops of the reduction op only
  op.getRegion().walk<WalkOrder::PreOrder>([&](Operation *innerOp) {
    if (acc::YieldOp yieldOp = dyn_cast<acc::YieldOp>(innerOp)) {
      op.getResult().replaceAllUsesWith(mapping.lookup(yieldOp.getOperand(0)));
      return WalkResult::interrupt();
    }
    if (innerOp->getNumRegions() > 0) {
      processOp(innerOp);
      return WalkResult::skip();
    }
    rewriter.clone(*innerOp, mapping);
    return WalkResult::advance();
  });
}

void ACCCGToGPULowering::processReductionCombineOp(acc::ReductionCombineOp op) {
  LLVM_DEBUG(llvm::dbgs() << "processing reduction combine op: ";
             op->print(llvm::dbgs()); llvm::dbgs() << "\n");
  Location loc = op.getLoc();
  MemRefType memrefType = dyn_cast<MemRefType>(op.getSrcMemref().getType());
  assert(memrefType && "expected memref type for reduction combine op");
  assert(memrefType.getRank() == 0 &&
         "expected scalar memref type for reduction combine op");
  Type elTy = memrefType.getElementType();
  acc::ReductionOperator redOp = op.getReductionOperator();
  if (failed(checkReductionOperatorSupported(redOp, elTy, loc)))
    return;

  Value srcMemref = mapping.lookupOrDefault(op.getSrcMemref());
  Value destMemref = mapping.lookupOrDefault(op.getDestMemref());

  // A block par_dim normally means the accumulator is shared across blocks and
  // must be updated atomically. But when the destination resolves to a
  // thread-private stack alloca (e.g. an inner-loop reduction combining one
  // private accumulator into another private accumulator for the same thread),
  // the update is not visible to other threads and must not be atomic. Treat
  // such destinations as a plain load/combine/store below.
  bool destIsPerThreadPrivate = isa_and_nonnull<memref::AllocaOp>(
      unwrapMemRefConversion(destMemref).getDefiningOp());

  SmallVector<mlir::acc::GPUParallelDimAttr> parDims =
      getReductionCombineParDims(op);
  // An atomic is needed exactly when more than one block can reach the
  // destination. A block dimension in the reduction's parallel dims implies
  // that; so does a thread-only reduction in a multi-block launch, where every
  // block combines its own partial into the same shared slot.
  bool destIsGridShared =
      !destIsPerThreadPrivate &&
      (llvm::any_of(parDims,
                    [](mlir::acc::GPUParallelDimAttr parDim) {
                      return parDim.isAnyBlock();
                    }) ||
       computeRegion.launchesMultipleBlocks());
  if (destIsGridShared) {
    // The predication (tid.x == 0 when subgroup-aligned) is already handled
    // by the parent predicate_region processing.
    // Reloading a grid-shared slot races with other blocks; record it and
    // replace with the block-reduced register value in the fixup.
    auto srcLoad =
        memref::LoadOp::create(rewriter, loc, srcMemref, ValueRange{});
    pendingCombineReloads.push_back({srcMemref, srcLoad});
    constructAtomicAccumulation(loc, destMemref, /*indices=*/{}, srcLoad,
                                redOp);
    return;
  }

  // Atomic construction is not needed; lower this operation to typical
  // reduction update operations. E.g. dest = dest <redOp> src
  auto srcLoad = memref::LoadOp::create(rewriter, loc, srcMemref, ValueRange{});
  auto destLoad =
      memref::LoadOp::create(rewriter, loc, destMemref, ValueRange{});
  Value combine = generateReductionOp(rewriter, loc, srcLoad, destLoad, redOp);
  memref::StoreOp::create(rewriter, loc, combine, destMemref, ValueRange{});
}

void ACCCGToGPULowering::processCombineRegionOp(
    acc::ReductionCombineRegionOp op) {
  LLVM_DEBUG(llvm::dbgs() << "processing combine region op: ";
             op->print(llvm::dbgs()); llvm::dbgs() << "\n");
  // A block par_dim on a combine into a thread-private stack alloca is not a
  // real cross-block accumulation (the alloca is not shared across blocks), so
  // it must use a plain load/combine/store rather than an atomic update.
  bool destIsPerThreadPrivate = isa_and_nonnull<memref::AllocaOp>(
      unwrapMemRefConversion(mapping.lookupOrDefault(op.getDestVar()))
          .getDefiningOp());
  SmallVector<mlir::acc::GPUParallelDimAttr> parDims =
      getReductionCombineParDims(op);
  for (auto parDim : parDims) {
    if (parDim.isAnyBlock() && !destIsPerThreadPrivate) {
      // Block reduction directly stores to the accumulator using atomic.
      // The predication (tid.x == 0 when subgroup-aligned) is already handled
      // by the parent predicate_region processing.
      for (Operation *user : op.getSrcVar().getUsers()) {
        if (acc::ReductionAccumulateOp accumulateOp =
                dyn_cast<acc::ReductionAccumulateOp>(user)) {
          Location loc = accumulateOp.getLoc();
          acc::ReductionOperator redOp = accumulateOp.getReductionOperator();
          if (failed(checkReductionOperatorSupported(
                  redOp, accumulateOp.getValue().getType(), loc)))
            return;
          Value srcMemref = mapping.lookupOrDefault(accumulateOp.getMemref());
          // Recorded and patched in the fixup to avoid the reload race.
          auto reductionLoad =
              memref::LoadOp::create(rewriter, loc, srcMemref, ValueRange{});
          pendingCombineReloads.push_back({srcMemref, reductionLoad});
          constructAtomicAccumulation(loc,
                                      mapping.lookupOrDefault(op.getDestVar()),
                                      /*indices=*/{}, reductionLoad, redOp);
          return;
        }
      }
      // For decomposed complex reductions, the AccumulateOp was replaced
      // with real/imag AccumulateOps. Load from the private memref which
      // holds the reconstructed complex value.
      Value privateMemref = mapping.lookupOrDefault(op.getSrcVar());
      MemRefType memrefTy = cast<MemRefType>(privateMemref.getType());
      if (isa<ComplexType>(memrefTy.getElementType())) {
        Location loc = op.getLoc();
        Value reductionResult =
            memref::LoadOp::create(rewriter, loc, privateMemref, ValueRange{});
        acc::ReductionOperator redOp = acc::ReductionOperator::AccAdd;
        op.getRegion().walk([&](Operation *innerOp) {
          if (isa<complex::MulOp>(innerOp))
            redOp = acc::ReductionOperator::AccMul;
        });
        constructAtomicAccumulation(loc,
                                    mapping.lookupOrDefault(op.getDestVar()),
                                    /*indices=*/{}, reductionResult, redOp);
        return;
      }
    }
  }
  op.getRegion().walk<WalkOrder::PreOrder>([&](Operation *innerOp) {
    if (acc::YieldOp yieldOp = dyn_cast<acc::YieldOp>(innerOp))
      return WalkResult::interrupt();
    if (innerOp->getNumRegions() > 0) {
      processOp(innerOp);
      return WalkResult::skip();
    }
    rewriter.clone(*innerOp, mapping);
    return WalkResult::advance();
  });
}

void ACCCGToGPULowering::processReductionDestroyOp(acc::ReductionDestroyOp op) {
  // Inline the destroy code in place of the op.
  for (Operation &innerOp : op.getRegion().front().without_terminator())
    processOp(&innerOp);
}

void ACCCGToGPULowering::processGenericOp(Operation *op) {
  // Operations with no regions or operations for which we know
  // no recursive processing is needed can be fully cloned.
  LLVM_DEBUG(llvm::dbgs() << "processing generic op, cloning: ";
             op->print(llvm::dbgs()); llvm::dbgs() << "\n");
  Operation *newOp = rewriter.clone(*op, mapping);
  // update mapping as cloning creates different result values
  mapping.map(op->getResults(), newOp->getResults());
}

void ACCCGToGPULowering::processGenericOpWithRegions(Operation *op) {
  // Generic handling for operations with regions
  LLVM_DEBUG(llvm::dbgs() << "processing generic op with regions: ";
             op->print(llvm::dbgs()); llvm::dbgs() << "\n");

  // Clone the operation structure without its regions
  Operation *newOp = rewriter.cloneWithoutRegions(*op, mapping);

  // Process each region recursively
  for (auto [oldRegion, newRegion] :
       llvm::zip(op->getRegions(), newOp->getRegions())) {
    // Create blocks in the new region corresponding to old region blocks
    for (auto &oldBlock : oldRegion.getBlocks()) {
      TypeRange argTypes = oldBlock.getArgumentTypes();
      size_t numArgs = argTypes.size();
      // Create new block with same argument types
      Block *newBlock =
          rewriter.createBlock(&newRegion, newRegion.end(), argTypes,
                               SmallVector<Location>(numArgs, op->getLoc()));

      // Map block arguments
      mapping.map(oldBlock.getArguments(), newBlock->getArguments());

      // Process each operation in the block
      for (auto &innerOp : oldBlock.getOperations()) {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToEnd(newBlock);
        processOp(&innerOp);
      }
    }
  }
  rewriter.setInsertionPointAfter(newOp);

  // Update mapping for results
  mapping.map(op->getResults(), newOp->getResults());
}

// thread through par dim to verify redundant/0 execution modes
void ACCCGToGPULowering::processOp(Operation *op) {
  if (isDeferredBarrierFlushPoint(op))
    flushDeferredBarriersBefore(op);
  if (mlir::acc::hasParDimsAttr(op) && isa<scf::ParallelOp>(op)) {
    // parallel loops require special processing based on parallel dimension
    // this is mutually recursive with processOp
    scf::ParallelOp parallelOp = cast<scf::ParallelOp>(op);
    processParallelOp(parallelOp);
  } else if (scf::ForOp seqLoop = dyn_cast<scf::ForOp>(op)) {
    processSeqLoop(seqLoop);
  } else if (acc::PrivatizeOp privatize = dyn_cast<acc::PrivatizeOp>(op)) {
    processPrivatize(privatize);
  } else if (acc::PrivateLocalOp privateLocal =
                 dyn_cast<acc::PrivateLocalOp>(op)) {
    processPrivateLocal(privateLocal);
  } else if (acc::PredicateRegionOp predicateRegionOp =
                 dyn_cast<acc::PredicateRegionOp>(op)) {
    processPredicateRegion(predicateRegionOp);
  } else if (acc::ReductionAccumulateOp accumulateOp =
                 dyn_cast<acc::ReductionAccumulateOp>(op)) {
    processAccumulateOp(accumulateOp);
  } else if (auto accumulateArrayOp =
                 dyn_cast<acc::ReductionAccumulateArrayOp>(op)) {
    processAccumulateArrayOp(accumulateArrayOp);
  } else if (acc::ReductionInitOp reductionInitOp =
                 dyn_cast<acc::ReductionInitOp>(op)) {
    processReductionOp(reductionInitOp);
  } else if (acc::ReductionCombineOp reductionCombineOp =
                 dyn_cast<acc::ReductionCombineOp>(op)) {
    processReductionCombineOp(reductionCombineOp);
  } else if (auto combineRegionOp =
                 dyn_cast<acc::ReductionCombineRegionOp>(op)) {
    processCombineRegionOp(combineRegionOp);
  } else if (auto destroyOp = dyn_cast<acc::ReductionDestroyOp>(op)) {
    processReductionDestroyOp(destroyOp);
  } else if (acc::ReductionOp accReductionOp = dyn_cast<acc::ReductionOp>(op)) {
    mapping.map(accReductionOp->getResult(0), accReductionOp.getVarPtr());
  } else if (mapping.contains(op)) {
    // do nothing, operation in mapping signals it is already taken care of
    LLVM_DEBUG(llvm::dbgs() << "skipping mapped op: " << *op << "\n");
  } else if (isa<acc::YieldOp>(op)) {
    for (auto [operand, result] :
         llvm::zip(op->getOperands(), op->getParentOp()->getResults())) {
      result.replaceAllUsesWith(mapping.lookup(operand));
    }
  } else if (isa<scf::ExecuteRegionOp>(op)) {
    processExecuteRegion(cast<scf::ExecuteRegionOp>(op));
  } else if (op->getNumRegions() == 0 ||
             isa<acc::OpenACCDialect>(op->getDialect())) {
    processGenericOp(op);
  } else {
    processGenericOpWithRegions(op);
  }
}

/// Fold `acc.par_width` to its launch operand or constant one.
class RemoveParWidth : public OpRewritePattern<acc::ParWidthOp> {
  using OpRewritePattern<acc::ParWidthOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(acc::ParWidthOp op,
                                PatternRewriter &rewriter) const override {
    if (Value launchArg = op.getLaunchArg()) {
      rewriter.replaceOp(op, launchArg);
    } else {
      Value one = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 1);
      rewriter.replaceOp(op, one);
    }
    return success();
  }
};

/// Rewrite pattern that lowers `acc.compute_region` via ACCCGToGPULowering.
class ACCComputeRegionToGPUPattern
    : public OpRewritePattern<acc::ComputeRegionOp> {
public:
  ACCComputeRegionToGPUPattern(MLIRContext *context,
                               acc::OpenACCSupport &accSupport,
                               const ACCCGToGPUOptions &options,
                               const RoutineSlotInfo *routineSlotInfo)
      : OpRewritePattern<acc::ComputeRegionOp>(context), accSupport(accSupport),
        options(options), routineSlotInfo(routineSlotInfo) {}

  LogicalResult matchAndRewrite(acc::ComputeRegionOp op,
                                PatternRewriter &rewriter) const override {
    ACCCGToGPULowering kernelOpRewriter(op, rewriter, accSupport, options,
                                        routineSlotInfo);
    return kernelOpRewriter.rewrite();
  }

private:
  acc::OpenACCSupport &accSupport;
  const ACCCGToGPUOptions &options;
  const RoutineSlotInfo *routineSlotInfo;
};

class ACCCGToGPU : public acc::impl::ACCCGToGPUBase<ACCCGToGPU> {
public:
  using acc::impl::ACCCGToGPUBase<ACCCGToGPU>::ACCCGToGPUBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    acc::impl::ACCCGToGPUBase<ACCCGToGPU>::getDependentDialects(registry);
    acc::registerAllExtensions(registry);
  }

  void runOnOperation() override {
    FunctionOpInterface funcOp = getOperation();
    MLIRContext *context = funcOp->getContext();

    assert(deviceType != mlir::acc::DeviceType::Host &&
           deviceType != mlir::acc::DeviceType::Multicore &&
           "ACCCGToGPU only supports GPU device types");

    // Validate parallel-loop mappings before any compute region is rewritten.
    // Loops outside compute regions do not require GPU mappings.
    WalkResult result = funcOp->walk([](scf::ParallelOp loop) {
      if (!loop->getParentOfType<acc::ComputeRegionOp>() ||
          mlir::acc::hasParDimsAttr(loop))
        return WalkResult::advance();
      loop.emitOpError("requires an 'acc.par_dims' attribute");
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted()) {
      signalPassFailure();
      return;
    }

    ACCCGToGPUOptions options;
    options.deviceType = deviceType;
    options.maxWorkgroupSharedMemory = maxWorkgroupSharedMemory;
    options.maxThreadPrivateStack = maxThreadPrivateStack;
    options.subgroupSize = subgroupSize;

    // Try to get cached parent analysis first, fall back to local analysis.
    std::optional<std::reference_wrapper<acc::OpenACCSupport>> cachedAnalysis =
        getCachedParentAnalysis<acc::OpenACCSupport>(funcOp->getParentOp());
    acc::OpenACCSupport &accSupport = cachedAnalysis
                                          ? cachedAnalysis->get()
                                          : getAnalysis<acc::OpenACCSupport>();

    RewritePatternSet patterns(context);
    // Computed by acc-routine-slot-analysis, if that ran on the module.
    std::optional<std::reference_wrapper<RoutineSlotInfo>> routineSlotInfo =
        getCachedParentAnalysis<RoutineSlotInfo>(
            funcOp->getParentOfType<ModuleOp>());
    patterns.insert<ACCComputeRegionToGPUPattern>(
        context, accSupport, options,
        routineSlotInfo ? &routineSlotInfo->get() : nullptr);
    patterns.insert<RemoveParWidth>(context);
    ConversionTarget target(getContext());
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    target.addIllegalOp<acc::ComputeRegionOp, acc::ParWidthOp>();
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

class ACCRoutineSlotAnalysis
    : public acc::impl::ACCRoutineSlotAnalysisBase<ACCRoutineSlotAnalysis> {
public:
  void runOnOperation() override {
    getAnalysis<RoutineSlotInfo>();
    markAllAnalysesPreserved();
  }
};
} // namespace
