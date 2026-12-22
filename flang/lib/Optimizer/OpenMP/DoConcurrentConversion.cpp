//===- DoConcurrentConversion.cpp -- map `DO CONCURRENT` to OpenMP loops --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Analysis/AliasAnalysis.h"
#include "flang/Optimizer/Builder/DirectivesCommon.h"
#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Builder/HLFIRTools.h"
#include "flang/Optimizer/Builder/Todo.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/OpenMP/Passes.h"
#include "flang/Optimizer/OpenMP/Utils.h"
#include "flang/Support/OpenMP-utils.h"
#include "flang/Utils/OpenMP.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Frontend/OpenMP/OMPConstants.h"
#include "llvm/Support/CheckedArithmetic.h"

#define GEN_PASS_DEF_DOCONCURRENTCONVERSIONPASS
#include "flang/Optimizer/OpenMP/Passes.h.inc"

#define DEBUG_TYPE "do-concurrent-conversion"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE << "]: ")

namespace {
namespace looputils {
/// Stores info needed about the induction/iteration variable for each `do
/// concurrent` in a loop nest.
struct InductionVariableInfo {
  InductionVariableInfo(fir::DoConcurrentLoopOp loop,
                        mlir::Value inductionVar) {
    populateInfo(loop, inductionVar);
  }
  /// The operation allocating memory for iteration variable.
  mlir::Operation *iterVarMemDef;
  /// the operation(s) updating the iteration variable with the current
  /// iteration number.
  llvm::SmallVector<mlir::Operation *, 2> indVarUpdateOps;

private:
  /// For the \p doLoop parameter, find the following:
  ///
  /// 1. The operation that declares its iteration variable or allocates memory
  /// for it. For example, give the following loop:
  /// ```
  ///   ...
  ///   %i:2 = hlfir.declare %0 {uniq_name = "_QFEi"} : ...
  ///   ...
  ///   fir.do_concurrent.loop (%ind_var) = (%lb) to (%ub) step (%s) {
  ///     %ind_var_conv = fir.convert %ind_var : (index) -> i32
  ///     fir.store %ind_var_conv to %i#1 : !fir.ref<i32>
  ///     ...
  ///   }
  /// ```
  ///
  /// This function sets the `iterVarMemDef` member to the `hlfir.declare` op
  /// for `%i`.
  ///
  /// 2. The operation(s) that update the loop's iteration variable from its
  /// induction variable. For the above example, the `indVarUpdateOps` is
  /// populated with the first 2 ops in the loop's body.
  ///
  /// Note: The current implementation is dependent on how flang emits loop
  /// bodies; which is sufficient for the current simple test/use cases. If this
  /// proves to be insufficient, this should be made more generic.
  void populateInfo(fir::DoConcurrentLoopOp loop, mlir::Value inductionVar) {
    mlir::Value result = nullptr;

    // Checks if a StoreOp is updating the memref of the loop's iteration
    // variable.
    auto isStoringIV = [&](fir::StoreOp storeOp) {
      // Direct store into the IV memref.
      if (storeOp.getValue() == inductionVar) {
        indVarUpdateOps.push_back(storeOp);
        return true;
      }

      // Indirect store into the IV memref.
      if (auto convertOp = mlir::dyn_cast<fir::ConvertOp>(
              storeOp.getValue().getDefiningOp())) {
        if (convertOp.getOperand() == inductionVar) {
          indVarUpdateOps.push_back(convertOp);
          indVarUpdateOps.push_back(storeOp);
          return true;
        }
      }

      return false;
    };

    for (mlir::Operation &op : loop) {
      if (auto storeOp = mlir::dyn_cast<fir::StoreOp>(op))
        if (isStoringIV(storeOp)) {
          result = storeOp.getMemref();
          break;
        }
    }

    assert(result != nullptr && result.getDefiningOp() != nullptr);
    iterVarMemDef = result.getDefiningOp();
  }
};

using InductionVariableInfos = llvm::SmallVector<InductionVariableInfo>;

/// Collect the list of values used inside the loop but defined outside of it.
void collectLoopLiveIns(fir::DoConcurrentLoopOp loop,
                        llvm::SmallVectorImpl<mlir::Value> &liveIns) {
  llvm::SmallDenseSet<mlir::Value> seenValues;
  llvm::SmallPtrSet<mlir::Operation *, 8> seenDeclares;

  for (auto [lb, ub, st] : llvm::zip_equal(
           loop.getLowerBound(), loop.getUpperBound(), loop.getStep())) {
    liveIns.push_back(lb);
    liveIns.push_back(ub);
    liveIns.push_back(st);
  }

  mlir::visitUsedValuesDefinedAbove(
      loop.getRegion(), [&](mlir::OpOperand *operand) {
        mlir::Value value = operand->get();
        if (!seenValues.insert(value).second)
          return;

        // Both results of an `hlfir.declare` are views of the same variable,
        // which is mapped once. Results of other multi-result ops (e.g.
        // `fir.box_dims`) are independent values and each must be mapped.
        if (auto declareOp = value.getDefiningOp<hlfir::DeclareOp>())
          if (!seenDeclares.insert(declareOp).second)
            return;

        liveIns.push_back(value);
      });

  for (mlir::Value local : loop.getLocalVars())
    liveIns.push_back(local);

  for (mlir::Value reduce : loop.getReduceVars())
    liveIns.push_back(reduce);
}

/// Collects values that are local to a loop: "loop-local values". A loop-local
/// value is one that is used exclusively inside the loop but allocated outside
/// of it. This usually corresponds to temporary values that are used inside the
/// loop body for initialzing other variables for example.
///
/// See `flang/test/Transforms/DoConcurrent/locally_destroyed_temp.f90` for an
/// example of why we need this.
///
/// \param [in] doLoop - the loop within which the function searches for values
/// used exclusively inside.
///
/// \param [out] locals - the list of loop-local values detected for \p doLoop.
void collectLoopLocalValues(fir::DoConcurrentLoopOp loop,
                            llvm::SetVector<mlir::Value> &locals) {
  loop.walk([&](mlir::Operation *op) {
    for (mlir::Value operand : op->getOperands()) {
      if (locals.contains(operand))
        continue;

      bool isLocal = true;

      if (!mlir::isa_and_present<fir::AllocaOp>(operand.getDefiningOp()))
        continue;

      // Values defined inside the loop are not interesting since they do not
      // need to be localized.
      if (loop->isAncestor(operand.getDefiningOp()))
        continue;

      for (auto *user : operand.getUsers()) {
        if (!loop->isAncestor(user)) {
          isLocal = false;
          break;
        }
      }

      if (isLocal)
        locals.insert(operand);
    }
  });
}

/// For a "loop-local" value \p local within a loop's scope, localizes that
/// value within the scope of the parallel region the loop maps to. Towards that
/// end, this function moves the allocation of \p local within \p allocRegion.
///
/// \param local - the value used exclusively within a loop's scope (see
/// collectLoopLocalValues).
///
/// \param allocRegion - the parallel region where \p local's allocation will be
/// privatized.
///
/// \param rewriter - builder used for updating \p allocRegion.
static void localizeLoopLocalValue(mlir::Value local, mlir::Region &allocRegion,
                                   mlir::ConversionPatternRewriter &rewriter) {
  rewriter.moveOpBefore(local.getDefiningOp(), &allocRegion.front().front());
}

/// Quick check whether the innermost loop of \p loop is likely to be vectorized
/// when kept as a serial loop: the body has no calls, no ops with regions other
/// than `fir.if` and no operations on whole arrays or array sections, and the
/// innermost index is the first subscript of some array element access that is
/// contiguous in its first dimension, and never a later subscript.
static bool isInnermostLoopVectorizable(fir::DoConcurrentLoopOp loop,
                                        const InductionVariableInfos &ivInfos) {
  mlir::Value iv = loop.getLoopInductionVars()->back();
  mlir::Operation *ivMemDef = ivInfos.back().iterVarMemDef;

  // Whether `index` is the innermost index, possibly converted between
  // integer types.
  auto isIV = [&](mlir::Value index) {
    while (auto convert = index.getDefiningOp<fir::ConvertOp>()) {
      if (!convert.getValue().getType().isIntOrIndex() ||
          !convert.getType().isIntOrIndex())
        return false;
      index = convert.getValue();
    }
    if (auto load = index.getDefiningOp<fir::LoadOp>())
      return load.getMemref().getDefiningOp() == ivMemDef;
    return index == iv;
  };

  bool hasContiguousAccess = false;
  mlir::WalkResult result = loop.getRegion().walk([&](mlir::Operation *op) {
    if (mlir::isa<fir::CallOp, fir::DispatchOp>(op) ||
        (op->getNumRegions() != 0 && !mlir::isa<fir::IfOp>(op)))
      return mlir::WalkResult::interrupt();
    auto designate = mlir::dyn_cast<hlfir::DesignateOp>(op);
    if (!designate) {
      // Operations on whole arrays, such as array expressions or
      // transformational intrinsics like SUM or DOT_PRODUCT, do their own
      // array-sized work on every iteration. Loading the descriptor of an
      // allocatable or pointer array is not such work.
      auto isArrayData = [](mlir::Type type) {
        return hlfir::isFortranArrayObject(type) &&
               !hlfir::isBoxAddressOrValueType(type);
      };
      if (llvm::any_of(op->getOperandTypes(), hlfir::isFortranArrayObject) ||
          llvm::any_of(op->getResultTypes(), isArrayData))
        return mlir::WalkResult::interrupt();
      return mlir::WalkResult::advance();
    }
    // An array section: its indices hold triplets, so they do not map one to
    // one to the dimensions.
    if (hlfir::isFortranArrayObject(designate.getType()))
      return mlir::WalkResult::interrupt();
    if (designate.getIndices().empty())
      return mlir::WalkResult::advance();
    // Fortran arrays are column-major: only the first subscript walks
    // consecutive elements in memory. The innermost index in a later subscript
    // means a strided access on every iteration.
    if (llvm::any_of(designate.getIndices().drop_front(), isIV))
      return mlir::WalkResult::interrupt();
    if (isIV(designate.getIndices().front())) {
      if (!hlfir::isSimplyContiguous(designate.getMemref(),
                                     /*checkWhole=*/false))
        return mlir::WalkResult::interrupt();
      hasContiguousAccess = true;
    }
    return mlir::WalkResult::advance();
  });
  return !result.wasInterrupted() && hasContiguousAccess;
}

/// Whether the loops of \p loop other than the innermost one are known to run
/// too few iterations to keep the threads busy once the innermost loop is left
/// out of the collapse. Only compile-time constant bounds are considered.
static bool hasFewOuterIterations(fir::DoConcurrentLoopOp loop) {
  constexpr int64_t minOuterIterations = 64;
  auto getConstant = [](mlir::Value value) {
    if (auto convert = value.getDefiningOp<fir::ConvertOp>())
      value = convert.getValue();
    return mlir::getConstantIntValue(value);
  };
  int64_t numIterations = 1;
  for (auto [lb, ub, st] : llvm::drop_end(llvm::zip_equal(
           loop.getLowerBound(), loop.getUpperBound(), loop.getStep()))) {
    std::optional<int64_t> lbCst = getConstant(lb), ubCst = getConstant(ub),
                           stCst = getConstant(st);
    if (!lbCst || !ubCst || !stCst || *stCst == 0)
      return false;
    std::optional<int64_t> span = llvm::checkedSub(*ubCst, *lbCst);
    if (span)
      span = llvm::checkedAdd(*span, *stCst);
    if (!span)
      return false;
    int64_t tripCount = std::max<int64_t>(*span / *stCst, 0);
    // Also keeps the product below from overflowing.
    if (tripCount >= minOuterIterations)
      return false;
    numIterations *= tripCount;
    if (numIterations >= minOuterIterations)
      return false;
  }
  return true;
}

/// Holds information needed to inline a LOCAL_INIT copy_region into the
/// omp.loop_nest body for per-iteration initialization.
///
/// Fortran LOCAL_INIT semantics require that at the start of each iteration,
/// the private variable is re-initialized from the host (original) variable.
/// OpenMP firstprivate (omp.private copy_region) only initializes once per
/// thread, which is wrong. Instead, we:
///   (A) Create the omp.private privatizer the same way as LOCAL (no
///       copy_region on the privatizer — just init + dealloc).
///   (B) Inline the copy_region ops at the top of the omp.loop_nest body so
///       re-initialization happens every iteration.
///
/// This struct carries the info collected during (A) in genPrivatizers() that
/// is consumed during (B) in matchAndRewrite() after block arg remapping.
///
/// Example of what the generated IR looks like (host path):
///
///   omp.private {type = private} @tmp.omp : f32  // no copy_region
///
///   omp.parallel {
///     omp.wsloop private(@tmp.omp %orig -> %priv : !fir.ref<f32>) {
///       omp.loop_nest (%iv) = (%lb) to (%ub) step (%st) {
///         // --- inlined copy_region (per-iteration) ---
///         %val = fir.load %orig : !fir.ref<f32>
///         fir.store %val to %priv : !fir.ref<f32>
///         // --- end inlined copy ---
///         ... loop body ...
///         omp.yield
///       }
///     }
///     omp.terminator
///   }
struct LocalInitCopyInfo {
  /// The fir.local op whose copy_region will be inlined. The copy_region
  /// contains the operations that initialize the private variable from the
  /// original (e.g., load from original, store to private).
  fir::LocalitySpecifierOp localizer;

  /// The host (original) variable that the copy reads from. When the loop is
  /// not moved into a new target region (`remapsLiveIns` is false), this is
  /// the raw SSA value from the enclosing scope. Otherwise it is the
  /// device-mapped value obtained via mapper.lookup().
  mlir::Value originalVar;

  /// Index into the privateClauseOps.privateVars list. After genEntryBlock()
  /// creates block args for the wsloop (host) or parallel (device) op, this
  /// index resolves to the actual block arg representing private storage.
  unsigned privateVarIdx;
};

/// Inlines the operations from a fir.local copy_region into an existing block,
/// at the beginning of that block. This is used for LOCAL_INIT to achieve
/// per-iteration initialization within the omp.loop_nest body.
///
/// The copy_region has two block arguments:
///   - arg0: the original (mold) variable to read from
///   - arg1: the private variable to write to
///
/// These are mapped to \p originalVar and \p privateVar respectively via an
/// IRMapping. Each operation in the copy_region (except the fir.yield
/// terminator) is cloned into the target block.
///
/// This is modeled on the cloneLocalizerRegion lambda in
/// SimplifyFIROperations.cpp, which does the same thing for the non-OpenMP
/// path. We cannot use cloneFIRRegionToOMP or rewriter.cloneRegionBefore
/// because those would create a new block in the target region, but
/// omp.loop_nest needs its body in a single block.
///
/// For a simple scalar f32 LOCAL_INIT, the copy_region typically contains:
///   ^bb0(%orig: !fir.ref<f32>, %priv: !fir.ref<f32>):
///     %val = fir.load %orig : !fir.ref<f32>
///     fir.store %val to %priv : !fir.ref<f32>
///     fir.yield(%priv : !fir.ref<f32>)
///
/// After inlining into the loop body (with mapping orig->originalVar,
/// priv->privateVar), the loop body starts with:
///     %val = fir.load %originalVar : !fir.ref<f32>
///     fir.store %val to %privateVar : !fir.ref<f32>
///     ... rest of loop body ...
static mlir::LogicalResult
inlineCopyRegionToLoopBody(mlir::ConversionPatternRewriter &rewriter,
                           mlir::Region &copyRegion, mlir::Value originalVar,
                           mlir::Value privateVar, mlir::Block &loopBody) {
  // At this point in the pipeline (before CFG conversion), control-flow
  // constructs like `if` are still represented by their encapsulating
  // structured FIR ops (e.g. fir.if), so regions are expected to have a
  // single block containing straight-line code. Multi-block copy regions
  // could theoretically arise if CFG conversion ran earlier or if a complex
  // type's copy involves lowered control flow, but this is not expected at
  // this pipeline stage. If it does happen, bail out with a diagnostic
  // rather than silently miscompiling.
  //
  // TODO: Support multi-block copy regions if the need arises. This would
  // require inlining the full CFG (multiple blocks with branches) into the
  // loop body, not just cloning ops from a single block.
  if (!copyRegion.hasOneBlock())
    return mlir::emitError(copyRegion.getLoc())
           << "LOCAL_INIT copy region with multiple blocks is not yet "
              "supported in OpenMP conversion. Expected single-block "
              "straight-line code at this pipeline stage.";

  mlir::OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(&loopBody);

  // Map the copy_region's block arguments to the concrete SSA values:
  //   copy_region arg0 (mold/original) -> originalVar
  //   copy_region arg1 (private)       -> privateVar
  mlir::IRMapping mapping;
  mapping.map(copyRegion.getArgument(0), originalVar);
  mapping.map(copyRegion.getArgument(1), privateVar);

  // Clone each operation except the terminator (fir.yield). The fir.yield's
  // result is not needed — the copy is purely side-effecting (load + store).
  for (mlir::Operation &op : copyRegion.front().without_terminator())
    rewriter.clone(op, mapping);

  return mlir::success();
}

} // namespace looputils

/// Describes *what* the pattern emits for one particular `do concurrent` loop.
///
/// The `-fdo-concurrent-to-openmp=host|device` option only states the user's
/// request (the pass's `map-to` option). Which OpenMP construct nest is
/// actually generated for a given loop is a separate, per-loop decision. It is
/// made for every loop before the conversion starts, by
/// `computeEmissionContexts` (which calls `computeEmissionContext` for each
/// loop), and looked up at the start of `matchAndRewrite`, which then threads
/// it through all the `gen*` helpers.
///
/// Keeping the request and the decision apart lets the pass emit different
/// nests for loops in different surroundings (for example a loop that is
/// already inside an `omp.target` region) without re-testing the raw option
/// in every helper. The request maps to a context as follows (see
/// `computeEmissionContext`):
///
///   =host                                         -> Host
///   =device, loop not inside any omp.target       -> NewDeviceTarget
///   =device, loop inside a user omp.target where
///            a teams nest may be emitted          -> TeamsInUserTarget
///   =device, loop inside a user omp.target
///            otherwise                            -> ParallelInUserTarget
///
/// A context value is never inspected directly by the code that builds the
/// OpenMP ops. Instead, four predicate functions defined right after this enum
/// each map a context to one boolean property of the nest to generate:
///
///   createsTargetRegion    - create a new omp.target (with map_entries for
///                            the live-ins and host_eval loop bounds)?
///   remapsLiveIns          - must host SSA values be replaced by their
///                            device-side counterparts (via the IRMapping)
///                            before being used as clause operands?
///   distributesAcrossTeams - emit omp.teams + omp.distribute, making the nest
///                            a composite `distribute parallel do`?
///   privatizesOnParallel   - attach `private` clauses to omp.parallel
///                            instead of omp.wsloop?
///
/// The code in `matchAndRewrite` and the `gen*` helpers only calls these
/// predicates (e.g. `if (createsTargetRegion(ctx)) ...`). Keeping the four
/// properties separate allows a context in which, for instance, teams are
/// distributed but no new target region is created (TeamsInUserTarget).
/// Adding a new context therefore means adding an enumerator, returning it
/// from `computeEmissionContext`, and defining the value of each of the four
/// predicates for it.
enum class EmissionContext {
  /// Parallelize on the host CPU. Generates (simplified):
  ///
  ///   omp.parallel {                       // omp.combined
  ///     omp.wsloop private(...) reduction(...) {
  ///       omp.loop_nest (...) { ... }
  ///     }
  ///   }
  ///
  /// Live-ins are used directly: `omp.parallel` is not IsolatedFromAbove, so
  /// host values remain visible inside the region (i.e. they are shared).
  Host,

  /// Offload to a device with a *new* target region created by the pass.
  /// Generates (simplified):
  ///
  ///   omp.target host_eval(lb, ub, step) map_entries(live-ins...) {
  ///     omp.teams reduction(...) {         // target and teams: omp.combined
  ///       omp.parallel private(...) {      // omp.composite
  ///         omp.distribute {               // omp.composite
  ///           omp.wsloop reduction(...) {  // omp.composite
  ///             omp.loop_nest (...) { ... }
  ///   } } } } }
  ///
  /// `omp.target` is IsolatedFromAbove, so every live-in is mapped through an
  /// `omp.map.info` op and host values are remapped (via an `IRMapping`) to the
  /// corresponding target block arguments.
  NewDeviceTarget,

  /// Offload requested, but the loop is already directly inside a target
  /// region written by the user (e.g. `!$omp target` around the loop), and
  /// apart from the loop, the region only contains variable declarations (and
  /// the code computing their shapes) and constants, and the computations the
  /// loop depends on (typically its bounds) do not read memory (see
  /// `canEmitTeamsInTarget`). Generates the same nest as `NewDeviceTarget`
  /// but *inside the existing target*, without creating a new one, and turns
  /// the user's target into an SPMD kernel. The two modules differ in where
  /// the loop bounds are computed. In the device module (the GPU kernel):
  ///
  ///   omp.target kernel_type(spmd) map_entries(...) {  // user's op, combined
  ///     ...declarations (and code computing their shapes), constants...
  ///     omp.teams reduction(...) {          // omp.combined
  ///       omp.parallel private(...) {       // omp.composite
  ///         ...bound computations, re-evaluated here
  ///            (see cloneTargetBodyValuesIntoParallel)...
  ///         omp.distribute {                // omp.composite
  ///           omp.wsloop reduction(...) {   // omp.composite
  ///             omp.loop_nest (...) { ... }
  ///   } } } } }
  ///
  /// In the host module (the host fallback, and the kernel launch), the bound
  /// computations are repeated before the target and passed in as `host_eval`
  /// operands, which the loop nest uses directly
  /// (see hostEvaluateLoopBounds):
  ///
  ///   %lb, %ub, %step = ...                // cloned from the target body
  ///   omp.target kernel_type(spmd) host_eval(%lb -> %hlb, %ub -> %hub,
  ///                                          %step -> %hstep : ...)
  ///                                map_entries(...) {
  ///     ...
  ///     omp.teams ... { omp.parallel ... { omp.distribute { omp.wsloop {
  ///       omp.loop_nest (%i) = (%hlb) to (%hub) inclusive step (%hstep) {...}
  ///
  /// This is the form lowering produces for hand-written `!$omp target` +
  /// `!$omp teams distribute parallel do`: `host_eval` exists only in the host
  /// module, where translation computes the loop's trip count from it for
  /// the kernel launch and passes the values to the host fallback; the GPU
  /// kernel computes the bounds from its own data environment.
  ///
  /// Why not just create a nested `omp.target`? OpenMP does not allow a target
  /// construct to be encountered inside a target region (unspecified in 4.5 /
  /// 5.0, prohibited since 5.1 except for reverse offload), and in practice the
  /// nested region silently does not run the loop.
  ///
  /// The user's target op gets the `omp.combined` marker (a target whose only
  /// construct is a teams region must have it, as lowering does for
  /// `!$omp target` + nested `!$omp teams`) and the `spmd` kernel type.
  ///
  /// Why an SPMD kernel rather than the user's (normally `generic`) kernel
  /// type?
  ///  - The kernel launch is sized from the loop's trip count, which the host
  ///    computes from the `host_eval` bounds, like for the hand-written
  ///    construct. A generic kernel gets a fixed number of teams instead.
  ///  - In an SPMD kernel the OpenMPIRBuilder passes values computed before
  ///    omp.parallel to the parallel region in private stack slots. In a
  ///    generic kernel it uses `__kmpc_alloc_shared`, and OpenMPOpt's
  ///    conversion of such a kernel to SPMD can leave those allocations
  ///    unguarded while guarding the stores into them, so that threads read
  ///    uninitialized values.
  ///
  /// No live-in mapping is needed: the new ops are created inside the user's
  /// target region, where every value the loop uses is already a device value.
  TeamsInUserTarget,

  /// Offload requested and the loop is inside a target region written by the
  /// user, but a teams nest is not possible there: the loop is not directly in
  /// the target's body (e.g. it is inside an `if` or a sequential loop in the
  /// target), or the target also contains other code that must not be run
  /// repeatedly, as code outside the teams region would be (stores, calls,
  /// allocations, another loop). OpenMP requires a
  /// `teams` construct nested in a `target` to be the only thing in it.
  ///
  /// Falls back to the same nest as `Host`, placed inside the target region:
  ///
  ///   omp.target ... {                        // user's op, left untouched
  ///     ...
  ///     omp.parallel {                        // omp.combined
  ///       omp.wsloop private(...) reduction(...) {
  ///         omp.loop_nest (...) { ... }
  ///   } } }
  ///
  /// This is always legal and correct, but it runs on a single team.
  ParallelInUserTarget,
};

/// Returns true if the pass creates a new `omp.target` region for the loop.
/// This also implies mapping live-ins with `omp.map.info` ops and evaluating
/// the loop bounds on the host (`host_eval`).
static bool createsTargetRegion(EmissionContext ctx) {
  return ctx == EmissionContext::NewDeviceTarget;
}

/// Returns true if host-side SSA values used by the loop must be looked up in
/// the host-to-device `IRMapping` before being used as clause operands (e.g.
/// privatized or reduced variables). This is the case exactly when the loop
/// is moved into a new, IsolatedFromAbove `omp.target` region.
static bool remapsLiveIns(EmissionContext ctx) {
  return createsTargetRegion(ctx);
}

/// Returns true if the generated nest distributes iterations across teams,
/// i.e. it contains `omp.teams` and `omp.distribute`. In that case
/// `omp.parallel`, `omp.distribute` and `omp.wsloop` together form the
/// composite `distribute parallel do` construct and are marked
/// `omp.composite`; otherwise `omp.parallel` + `omp.wsloop` form the combined
/// `parallel do` construct and `omp.parallel` is marked `omp.combined`.
static bool distributesAcrossTeams(EmissionContext ctx) {
  return ctx == EmissionContext::NewDeviceTarget ||
         ctx == EmissionContext::TeamsInUserTarget;
}

/// Returns true if `private` clauses (for LOCAL / LOCAL_INIT variables) are
/// attached to `omp.parallel`, false if they are attached to `omp.wsloop`.
///
/// In a `distribute parallel do` composite nest, `omp.distribute` sits between
/// `omp.parallel` and `omp.wsloop`, and the privatized storage must be
/// allocated per thread by the parallel region that encloses both of them.
/// In a plain `parallel do` nest the worksharing loop owns the privates.
static bool privatizesOnParallel(EmissionContext ctx) {
  return distributesAcrossTeams(ctx);
}

//===----------------------------------------------------------------------===//
// Loops inside a user-written omp.target region
//===----------------------------------------------------------------------===//
//
// With -fdo-concurrent-to-openmp=device, a `do concurrent` loop that is
// already inside a user's `!$omp target` region is converted in place,
// without a new omp.target. For
//
//   !$omp target map(tofrom: a) map(to: n)
//   do concurrent (i = 1:n)
//     a(i) = a(i) + 1
//   end do
//   !$omp end target
//
// the target region reaches the pass as
//
//   omp.target kernel_type(generic) map_entries(%ma -> %a_arg, %mn -> %n_arg) {
//     %a:2 = hlfir.declare %a_arg(%shape) ...   // declarations (and the code
//     %n:2 = hlfir.declare %n_arg ...           //   computing their shapes)
//     %lb = ...                                 // bound computations
//     %ub = fir.convert (fir.load %n#0)
//     fir.do_concurrent {
//       %i_storage = fir.alloca i32             // loop variable storage
//       fir.do_concurrent.loop (%iv) = (%lb) to (%ub) step (%st) {
//         ...body, using %a#0...
//       }
//     }
//     omp.terminator
//   }
//
// and becomes one of two nests.
//
// (1) If canEmitTeamsInTarget accepts the loop (EmissionContext
// TeamsInUserTarget), a `teams distribute parallel do` nest, with the user's
// target turned into an SPMD kernel. The declarations stay where they are;
// the bound computations move, differently in the two modules:
//
//   // device module: every thread computes the bounds
//   omp.target kernel_type(spmd) map_entries(%ma -> %a_arg, %mn -> %n_arg) {
//     %a:2 = hlfir.declare %a_arg(%shape) ...
//     %n:2 = hlfir.declare %n_arg ...
//     omp.teams {
//       omp.parallel {
//         %lb' = ...  %ub' = fir.convert (fir.load %n#0)   // cloned
//         omp.distribute { omp.wsloop {
//           omp.loop_nest (%iv) = (%lb') to (%ub') step (%st') { ...body... }
//     } } } } {omp.combined}
//   }
//
//   // host module: the bounds are computed before the target
//   %n_h:2 = hlfir.declare ...                  // the host's declaration of n
//   %lb_h = ...  %ub_h = fir.convert (fir.load %n_h#0)     // cloned
//   omp.target kernel_type(spmd) host_eval(%lb_h -> %hlb, %ub_h -> %hub, ...)
//       map_entries(...) {
//     ...declarations...
//     omp.teams { omp.parallel { omp.distribute { omp.wsloop {
//       omp.loop_nest (%iv) = (%hlb) to (%hub) step (%hst) { ...body... }
//     } } } } {omp.combined}
//   }
//
// (2) Otherwise (EmissionContext ParallelInUserTarget), a `parallel do` nest
// in the user's target, which is left as it was, including its kernel type:
//
//   omp.target kernel_type(generic) map_entries(...) {
//     ...declarations, bound computations (unchanged)...
//     omp.parallel { omp.wsloop {
//       omp.loop_nest (%iv) = (%lb) to (%ub) step (%st) { ...body... }
//     } } {omp.combined}
//   }
//
// The teams nest is only correct under conditions on the code around the
// loop, which canEmitTeamsInTarget checks (it documents all six); the
// helpers below each serve one of them:
//  - The code left before omp.teams runs on every thread of every team:
//    isSafeToRunRepeatedly (condition 3).
//  - The computations the loop depends on, found by
//    collectTargetBodyDependencies, are re-run by every thread too, so they
//    must not read memory that the loop may write: isByCopySnapshotLoad,
//    loopMayModify, readsOnlyMemoryLoopDoesNotModify (condition 4).
//  - The ops in the `fir.do_concurrent` wrapper move into omp.parallel:
//    getLoopVariableStorageOps (condition 5).
//  - The bound computations must be repeatable on the host, before the
//    target: collectHostEvaluableBoundComputations, which replaces map block
//    arguments by the map's `var_ptr` and target-side declarations by the
//    host's (findHostDeclaration) (condition 6).
// computeEmissionContexts records the decision for every loop before the
// conversion starts. The nests themselves are built by
// DoConcurrentConversion::matchAndRewrite, which uses
// cloneTargetBodyValuesIntoParallel (device module) and
// hostEvaluateLoopBounds (host module) to place the bound computations.

/// Returns true if \p op can be executed many times instead of once without
/// changing the program's results: \p op (including any ops nested in its
/// regions) either has no memory effects, only reads memory, or only touches
/// flang's `fir::DebuggingResource` (which is how `hlfir.declare` /
/// `fir.declare` model their effect; declaring a variable allocates nothing
/// at run time).
///
/// Used for the code left in a user's target region before the teams region
/// the pass creates. In the SPMD kernel the pass emits, every thread of every
/// team runs that code. (In a generic kernel, each team's main thread would
/// run it, once per team.) Whether a read is also safe when the loop may
/// write the location concurrently is a separate question, answered by
/// condition 4 of canEmitTeamsInTarget.
///
/// Anything that writes, allocates or frees real memory (e.g. `fir.store`,
/// `fir.alloca`, `hlfir.assign`), and any op whose effects are unknown (e.g. a
/// `fir.call`), is rejected.
static bool isSafeToRunRepeatedly(mlir::Operation *op) {
  std::optional<llvm::SmallVector<mlir::MemoryEffects::EffectInstance>>
      effects = mlir::getEffectsRecursively(op);
  // No memory effect interface somewhere in `op`: effects are unknown.
  if (!effects)
    return false;

  return llvm::all_of(
      *effects, [](const mlir::MemoryEffects::EffectInstance &effect) {
        return mlir::isa<mlir::MemoryEffects::Read>(effect.getEffect()) ||
               mlir::isa<fir::DebuggingResource>(effect.getResource());
      });
}

/// Returns the `omp.map.info` op of the `map` clause entry that \p value is
/// the entry block argument of, in \p targetOp. Returns a null op if
/// \p value is not a map entry block argument of \p targetOp (e.g. it is
/// defined by an op, or is a `host_eval` or `private` block argument).
///
///   %m = omp.map.info var_ptr(%x : ...) ...
///   omp.target ... map_entries(%m -> %arg3 : ...) {
///     ... %arg3 ...                 // getMapInfoOfBlockArg(%arg3) == %m
static mlir::omp::MapInfoOp getMapInfoOfBlockArg(mlir::Value value,
                                                 mlir::omp::TargetOp targetOp) {
  auto blockArg = mlir::dyn_cast<mlir::BlockArgument>(value);
  if (!blockArg || blockArg.getOwner() != &targetOp.getRegion().front())
    return {};
  auto argIface = mlir::cast<mlir::omp::BlockArgOpenMPOpInterface>(*targetOp);
  llvm::ArrayRef<mlir::BlockArgument> mapArgs = argIface.getMapBlockArgs();
  auto it = llvm::find(mapArgs, blockArg);
  if (it == mapArgs.end())
    return {};
  // The map entry block arguments correspond one-to-one, in order, to the
  // target's `map_entries` operands, and the omp.target verifier requires each
  // of those operands to be defined by an omp.map.info op. The cast therefore
  // cannot fail on valid IR.
  return mlir::cast<mlir::omp::MapInfoOp>(
      targetOp.getMapVars()[std::distance(mapArgs.begin(), it)]
          .getDefiningOp());
}

/// Returns true if \p op is a `fir.load` that reads a by-copy snapshot passed
/// into \p targetOp: its address is an entry block argument of the target
/// that comes from a `map` clause with `capture(ByCopy)`, and every use of
/// that block argument in the target is a `fir.load`.
///
/// Such snapshots are how lowering passes the specification expressions of
/// explicit-shape dummies into a target region. For `real :: a(n)`, the
/// extent is copied into a compiler temporary on entry to the procedure
/// (Fortran evaluates the bounds of an explicit-shape array once, there, and
/// later writes to `n` do not change the shape), and that temporary is
/// implicitly mapped by copy:
///
///   %snap = fir.alloca i32                       // host, before the target
///   fir.store %n to %snap
///   %m = omp.map.info var_ptr(%snap : ...) map_clauses(implicit)
///        capture(ByCopy) -> !fir.ref<i32>
///   omp.target ... map_entries(%m -> %arg3 : !fir.ref<i32>) {
///     %17 = fir.load %arg3 : !fir.ref<i32>       // <- this load
///     ...
///     %a:2 = hlfir.declare %arg2(%shape) ...      // shape computed from %17
///
/// Reading the snapshot is safe from any thread at any time during the
/// region: a by-copy map gives the region its own copy of the value, the
/// procedure's statements refer to `n` and not to the temporary, and
/// requiring every use of the block argument to be a load ensures that
/// nothing in the region writes the copy either.
static bool isByCopySnapshotLoad(mlir::Operation *op,
                                 mlir::omp::TargetOp targetOp) {
  auto load = mlir::dyn_cast<fir::LoadOp>(op);
  if (!load)
    return false;

  mlir::omp::MapInfoOp mapInfo =
      getMapInfoOfBlockArg(load.getMemref(), targetOp);
  if (!mapInfo ||
      mapInfo.getMapCaptureType() != mlir::omp::VariableCaptureKind::ByCopy)
    return false;

  return llvm::all_of(load.getMemref().getUsers(), [](mlir::Operation *user) {
    return mlir::isa<fir::LoadOp>(user);
  });
}

/// Returns true if anything in the `fir.do_concurrent` loop \p loop may
/// write the memory at \p address, according to \p aa.
///
/// The query cannot simply be `aa.getModRef(loop.getRegion(), address)`:
/// neither `fir.do_concurrent` nor `fir.do_concurrent.loop` describes its
/// memory effects (no `MemoryEffectOpInterface`, no `RecursiveMemoryEffects`
/// trait), so the alias analysis treats the `fir.do_concurrent.loop` op in
/// the wrapper region as reading and writing anything. Instead, the parts
/// are queried separately:
///
///   fir.do_concurrent {                          // the wrapper (\p loop)
///     %i = fir.alloca i32                        // each wrapper op: getModRef
///     %i_decl:2 = hlfir.declare %i ...           //   on the op
///     fir.do_concurrent.loop (%iv) = ... {       // the loop op: getModRef on
///       ...body...                               //   its body region
///     }
///   }
///
/// The code of the loop's locality clauses (`fir.local` init/copy/dealloc
/// regions, `fir.declare_reduction` regions) lives in separate symbol ops and
/// is not visited here. LOCAL and LOCAL_INIT only write the loop's private
/// copies; REDUCE also writes the original variable, which callers must
/// handle themselves (see readsOnlyMemoryLoopDoesNotModify).
static bool loopMayModify(fir::DoConcurrentOp loop, mlir::Value address,
                          fir::AliasAnalysis &aa) {
  auto loopOp = mlir::cast<fir::DoConcurrentLoopOp>(
      loop.getRegion().back().getTerminator());
  for (mlir::Operation &op : loop.getRegion().front()) {
    mlir::ModRefResult modRef = &op == loopOp.getOperation()
                                    ? aa.getModRef(loopOp.getRegion(), address)
                                    : aa.getModRef(&op, address);
    if (modRef.isMod())
      return true;
  }
  return false;
}

/// Returns true if \p op only reads memory, every read names its address,
/// and the `fir.do_concurrent` loop \p loop provably writes none of those
/// addresses (loopMayModify), nor may they be the original variable of one
/// of the loop's REDUCE clauses.
///
/// Used by canEmitTeamsInTarget (condition 4) for the computations the loop
/// depends on: in the SPMD kernel the pass emits, every thread of every team
/// runs them, at different times, possibly after other threads have started
/// iterating. A read is only safe then if no iteration can change what it
/// reads. For example, for
///
///   !$omp target map(tofrom: a) map(to: nn)
///   do concurrent (i = 1:nn)
///     a(i) = a(i) + 1
///   end do
///
/// the upper bound is `%ub = fir.load %nn_decl#0`, and the body only writes
/// elements of `a`, which the alias analysis proves distinct from `nn` (it
/// follows the declaration of the map block argument to the mapped host
/// variable). If the body also wrote `nn`, the answer would be "may modify",
/// and the pass would fall back to `parallel do`.
///
/// Why REDUCE originals are excluded: the loop writes the original variable
/// of a REDUCE clause once, when the reduction completes. Whether a thread
/// of a team that starts late could still read it after that depends on how
/// the device runtime implements teams reductions, which OpenMP does not
/// specify. A bound that reads a reduction variable is unusual, so such
/// loops fall back rather than relying on it.
///
/// Anything else, e.g. an op with a write effect, a read effect without an
/// address, or no memory-effect information at all, returns false.
static bool readsOnlyMemoryLoopDoesNotModify(mlir::Operation *op,
                                             fir::DoConcurrentOp loop,
                                             fir::AliasAnalysis &aa) {
  auto memOp = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(op);
  if (!memOp || op->getNumRegions() != 0)
    return false;
  llvm::SmallVector<mlir::MemoryEffects::EffectInstance> effects;
  memOp.getEffects(effects);

  auto loopOp = mlir::cast<fir::DoConcurrentLoopOp>(
      loop.getRegion().back().getTerminator());
  for (const mlir::MemoryEffects::EffectInstance &effect : effects) {
    // Effects on resources that are not memory (e.g. the debugging resource
    // of declarations) cannot interfere with the loop.
    if (!effect.getResource()->isAddressable())
      continue;
    if (!mlir::isa<mlir::MemoryEffects::Read>(effect.getEffect()))
      return false;
    mlir::Value address = effect.getValue();
    if (!address)
      return false;
    if (loopMayModify(loop, address, aa))
      return false;
    for (mlir::Value reduceVar : loopOp.getReduceVars())
      if (!aa.alias(address, reduceVar).isNo())
        return false;
  }
  return true;
}

/// Returns, in program order, the ops in \p targetOp's body that \p loop
/// depends on: every op directly in the target's body (not nested in another
/// op of the body) whose result is used, directly or transitively, anywhere
/// in the `fir.do_concurrent` wrapper \p loop. Declarations and the loop
/// itself are never in the result.
///
/// For a loop alone in a user target these are typically the loop's bound
/// computations, e.g. for `do concurrent (i = 1:nn)`:
///
///   %lb = fir.convert %c1_i32 : (i32) -> index
///   %n  = fir.load %nn_decl#0 : !fir.ref<i32>
///   %ub = fir.convert %n : (i32) -> index
///
/// (`%n` reads memory, so canEmitTeamsInTarget accepts this loop only if the
/// loop cannot write `nn`; see its condition 4.)
///
/// By default the walk stops at declarations: a declaration the loop uses is
/// used in place (it is not re-evaluated in omp.parallel), so the ops that
/// compute its shape or type parameters are not dependencies to re-evaluate.
/// With \p lookThroughDeclarations, the walk continues into the operands of
/// such declarations and returns those ops too, e.g. for an explicit-shape
/// dummy `a(n)` that the loop uses:
///
///   %n     = fir.load %arg5 : !fir.ref<i32>       // returned only with
///   %ext   = fir.convert %n : (i32) -> index      //   lookThroughDeclarations
///   %shape = fir.shape %ext : (index) -> !fir.shape<1>
///   %a:2   = hlfir.declare %arg3(%shape) ...       // never returned
///
/// Used both to decide whether the teams nest may be emitted
/// (canEmitTeamsInTarget, which looks through declarations) and to
/// re-evaluate the loop's own computations inside omp.parallel
/// (cloneTargetBodyValuesIntoParallel, which does not). Sharing the walk keeps
/// the two consistent: every op that is cloned has also been checked.
static llvm::SmallVector<mlir::Operation *>
collectTargetBodyDependencies(fir::DoConcurrentOp loop,
                              mlir::omp::TargetOp targetOp,
                              bool lookThroughDeclarations = false) {
  auto isInTargetBody = [&](mlir::Operation *op) {
    return op && op->getParentOp() == targetOp.getOperation() &&
           op != loop.getOperation();
  };
  auto isDeclaration = [](mlir::Operation *op) {
    return mlir::isa<hlfir::DeclareOp, fir::DeclareOp>(op);
  };

  llvm::SetVector<mlir::Operation *> deps;
  llvm::SmallVector<mlir::Value> worklist;
  // Seed the worklist with every value used anywhere in the
  // `fir.do_concurrent` wrapper but defined outside it. This is deliberately
  // the wrapper and not the inner `fir.do_concurrent.loop` op (whose
  // live-ins `collectLoopLiveIns` computes): ops in the wrapper itself, such
  // as the loop variables' allocations and declarations, may also use values
  // from the target body (e.g. a dynamic size, a shape or type parameters),
  // and those must be found too.
  mlir::visitUsedValuesDefinedAbove(
      loop->getRegions(),
      [&](mlir::OpOperand *operand) { worklist.push_back(operand->get()); });
  // Declarations already visited when looking through them. They are tracked
  // separately because they are never part of the result.
  llvm::SmallPtrSet<mlir::Operation *, 8> visitedDeclarations;
  while (!worklist.empty()) {
    mlir::Operation *def = worklist.pop_back_val().getDefiningOp();
    if (!isInTargetBody(def))
      continue;
    if (isDeclaration(def)) {
      // Stop here, unless asked to look through the declaration. Then follow
      // its operands (shape, type parameters, ...), which were computed in
      // the target body before the loop, without returning the declaration.
      if (!lookThroughDeclarations || !visitedDeclarations.insert(def).second)
        continue;
    } else if (!deps.insert(def)) {
      continue;
    }
    for (mlir::Value operand : def->getOperands())
      worklist.push_back(operand);
  }

  // Program order, so that operands precede their users when cloned.
  llvm::SmallVector<mlir::Operation *> ordered(deps.begin(), deps.end());
  llvm::sort(ordered, [](mlir::Operation *a, mlir::Operation *b) {
    return a->isBeforeInBlock(b);
  });
  return ordered;
}

/// Returns the ops in the `fir.do_concurrent` wrapper \p loop that hold the
/// loop variables: for each induction variable, the op defining the memory it
/// is stored to (normally its `hlfir.declare`) and the ops defining that op's
/// operands (normally its `fir.alloca`). These are the ops that
/// genLoopNestIndVarAllocs copies into omp.parallel; the converted loop body
/// uses the copies.
static llvm::SmallPtrSet<mlir::Operation *, 4>
getLoopVariableStorageOps(fir::DoConcurrentOp loop) {
  llvm::SmallPtrSet<mlir::Operation *, 4> ops;
  auto loopOp = mlir::cast<fir::DoConcurrentLoopOp>(
      loop.getRegion().back().getTerminator());
  for (mlir::Value iv : *loopOp.getLoopInductionVars()) {
    looputils::InductionVariableInfo info(loopOp, iv);
    ops.insert(info.iterVarMemDef);
    for (mlir::Value operand : info.iterVarMemDef->getOperands())
      if (mlir::Operation *def = operand.getDefiningOp())
        ops.insert(def);
  }
  return ops;
}

/// The host counterpart of a declaration in a user target's body: the host
/// `hlfir.declare` of the variable that the declaration's map block argument
/// maps. Returns a null op if there is none that hostEvaluateLoopBounds can
/// use in its place.
///
/// For `do concurrent (i = 1:nn)` with `map(to: nn)`:
///
///   %6:2 = hlfir.declare %arg1 ... uniq_name("..Enn")         // host
///   %16 = omp.map.info var_ptr(%6#1 : !fir.ref<i32>, i32) ...
///   omp.target ... map_entries(%16 -> %arg3 : !fir.ref<i32>) {
///     %20:2 = hlfir.declare %arg3 uniq_name("..Enn")          // target
///     %22 = fir.load %20#0                                    // the bound
///
/// The counterpart of `%20` is `%6`: the op defining the map's `var_ptr`,
/// which must be its result #1 (the base address that lowering maps). The
/// two declarations describe the same variable, so their results correspond
/// position by position (`%20#0` to `%6#0`, `%20#1` to `%6#1`), provided
/// their types are equal. Mapping only part of an array (`map(a(2:5))`)
/// changes what is transferred (`omp.map.bounds`), never the declared shape,
/// and the dynamic extents and length parameters used by the target-side
/// declaration are by-copy snapshots of the host's values, so they are equal
/// at the launch.
///
/// Not handled: a `var_ptr` that is not a declaration. For an assumed-shape
/// dummy `a(:)`, lowering maps a temporary holding the descriptor, filled by
/// two stores (a placeholder, then the real descriptor if the dummy is
/// present). TODO: follow those stores, so that bounds like `size(a)` of an
/// assumed-shape dummy can be computed on the host too.
static hlfir::DeclareOp findHostDeclaration(hlfir::DeclareOp targetDecl,
                                            mlir::omp::TargetOp targetOp) {
  mlir::omp::MapInfoOp mapInfo =
      getMapInfoOfBlockArg(targetDecl.getMemref(), targetOp);
  if (!mapInfo)
    return {};

  auto varPtr = mlir::dyn_cast<mlir::OpResult>(mapInfo.getVarPtr());
  if (!varPtr || varPtr.getResultNumber() != 1)
    return {};
  auto hostDecl = mlir::dyn_cast<hlfir::DeclareOp>(varPtr.getOwner());
  if (!hostDecl || hostDecl->getResultTypes() != targetDecl->getResultTypes())
    return {};
  return hostDecl;
}

/// The computations of a loop's bounds and steps in a user target's body that
/// can be repeated on the host, before the target (see
/// collectHostEvaluableBoundComputations).
struct HostEvaluableBounds {
  /// The ops to clone before the target, in program order.
  llvm::SmallVector<mlir::Operation *> ops;
  /// Declarations in the target's body that the ops use, each with its host
  /// counterpart (findHostDeclaration). They are not cloned: the clones use
  /// the host declaration's results instead.
  llvm::SmallVector<std::pair<hlfir::DeclareOp, hlfir::DeclareOp>> declarations;
};

/// Returns the ops in \p targetOp's body that compute the bounds and steps
/// of \p loop, provided those computations can be repeated on the host,
/// before \p targetOp. Returns std::nullopt otherwise.
///
/// For a loop alone in a user target, the pass emits the target as an SPMD
/// kernel. In the host module an SPMD target must receive its loop bounds as
/// `host_eval` operands, computed before the target (see
/// DoConcurrentConversion::hostEvaluateLoopBounds). The ops returned here
/// are the ones cloned there. For `do concurrent (i = 1:nn)` with
/// `map(to: nn)` they are, e.g.:
///
///   %c1_i32 = arith.constant 1 : i32
///   %lb     = fir.convert %c1_i32 : (i32) -> index
///   %n      = fir.load %nn_decl#0 : !fir.ref<i32>     // uses a declaration
///   %ub     = fir.convert %n : (i32) -> index
///   %st     = arith.constant 1 : index
///
/// A computation can be repeated on the host if every value it uses is
///  - computed by another op directly in the target's body that can itself be
///    repeated on the host, or
///  - an entry block argument of the target that comes from a `map` clause:
///    on the host it is replaced by the mapped host variable (the map's
///    `var_ptr`), or
///  - a result of a declaration of such a block argument that has a host
///    counterpart (findHostDeclaration, e.g. `%nn_decl` above): on the host
///    it is replaced by the corresponding result of the host declaration.
///    The declaration itself is not cloned.
/// Other declarations, ops with regions, values defined inside the
/// `fir.do_concurrent` wrapper, and any other entry block argument (e.g. a
/// private copy) cannot be repeated on the host. canEmitTeamsInTarget
/// (condition 6) falls back to `parallel do` in that case, so the host and
/// device modules always make the same decision.
static std::optional<HostEvaluableBounds>
collectHostEvaluableBoundComputations(fir::DoConcurrentOp loop,
                                      mlir::omp::TargetOp targetOp) {
  auto loopOp = mlir::cast<fir::DoConcurrentLoopOp>(
      loop.getRegion().back().getTerminator());

  HostEvaluableBounds result;
  llvm::SetVector<mlir::Operation *> ops;
  llvm::SmallPtrSet<mlir::Operation *, 4> seenDeclarations;
  llvm::SmallVector<mlir::Value> worklist;
  for (auto bounds :
       {loopOp.getLowerBound(), loopOp.getUpperBound(), loopOp.getStep()})
    worklist.append(bounds.begin(), bounds.end());

  while (!worklist.empty()) {
    mlir::Value value = worklist.pop_back_val();

    // An entry block argument of the target: only map block arguments have a
    // host counterpart (the map's `var_ptr`).
    if (mlir::isa<mlir::BlockArgument>(value)) {
      if (getMapInfoOfBlockArg(value, targetOp))
        continue;
      return std::nullopt;
    }

    // Only ops directly in the target's body can be cloned before the
    // target. A value computed inside the `fir.do_concurrent` wrapper (or in
    // any other nested region) is not available there.
    mlir::Operation *def = value.getDefiningOp();
    if (def->getParentOp() != targetOp.getOperation())
      return std::nullopt;

    // A declaration is replaced by its host counterpart, if it has one. Its
    // operands (the shape and type parameters computed in the target's body)
    // are not needed on the host.
    if (mlir::isa<hlfir::DeclareOp, fir::DeclareOp>(def)) {
      auto targetDecl = mlir::dyn_cast<hlfir::DeclareOp>(def);
      hlfir::DeclareOp hostDecl =
          targetDecl ? findHostDeclaration(targetDecl, targetOp)
                     : hlfir::DeclareOp{};
      if (!hostDecl)
        return std::nullopt;
      if (seenDeclarations.insert(def).second)
        result.declarations.push_back({targetDecl, hostDecl});
      continue;
    }

    if (def->getNumRegions() != 0)
      return std::nullopt;
    if (!ops.insert(def))
      continue;
    worklist.append(def->getOperands().begin(), def->getOperands().end());
  }

  // Program order, so that operands precede their users when cloned.
  result.ops.assign(ops.begin(), ops.end());
  llvm::sort(result.ops, [](mlir::Operation *a, mlir::Operation *b) {
    return a->isBeforeInBlock(b);
  });
  return result;
}

/// Decides whether a `teams distribute parallel do` nest may be emitted for
/// \p loop inside the user-written target region \p targetOp.
///
/// OpenMP requires that "if a teams construct is nested within a target
/// construct, that target construct must contain no statements, declarations
/// or directives outside of the teams construct". Flang's semantic checks
/// enforce this on user source, but this pass runs after semantics and
/// creates the teams construct itself, so it must check on its own.
///
/// The rule is stated on source statements while this pass sees FIR ops, and
/// some ops in the target come from the loop header rather than from separate
/// statements. For example, for
///
///   !$omp target map(tofrom: a) map(to: n)
///   do concurrent (i = 1:n)
///     a(i) = a(i) + 1
///   end do
///   !$omp end target
///
/// the target region contains, besides the loop, the `hlfir.declare` ops of
/// the mapped variables and a `fir.load` of `n` computing the upper bound.
/// What actually matters is the consequence of the rule: code that is inside
/// the target but outside the teams region is executed many times. In the
/// SPMD kernel the pass emits (see TeamsInUserTarget), every thread of every
/// team runs it, at different times; in a generic kernel, each team's main
/// thread would. Pure computation is harmless when repeated, writes and
/// calls are not (`x = x + 1` would run once per thread). Reads are harmless
/// when repeated only if the loop cannot write what they read, since a
/// thread may run them after other threads have started iterating (see
/// condition 4). Therefore a teams nest is emitted only if:
///
///   1. \p loop is directly in the body of \p targetOp (not inside an
///      `fir.if`, a sequential loop, or another OpenMP construct within the
///      target; a teams region there would be illegal);
///   2. \p loop is the only `fir.do_concurrent` in \p targetOp (a target may
///      contain at most one teams region);
///   3. every other op in the target's body exists only to serve the loop or
///      to declare a mapped variable: it is a declaration, or each of its
///      users is the loop, a declaration, or another such op (unused ops must
///      be constants). In addition, each such op must be safe to run
///      repeatedly, by every thread (`isSafeToRunRepeatedly`);
///   4. the computations the loop depends on (its bounds, and the shapes or
///      type parameters of the declarations it uses) do not read memory the
///      loop may write. Every thread runs them: the bounds inside
///      omp.parallel (cloneTargetBodyValuesIntoParallel), the shapes before
///      omp.teams. So each op either has no memory effects, or loads a
///      by-copy snapshot (isByCopySnapshotLoad, e.g. for `a(n)`), or reads
///      only memory the alias analysis proves the loop does not modify
///      (readsOnlyMemoryLoopDoesNotModify, e.g. a mapped `nn` the body never
///      writes);
///   5. ops in the `fir.do_concurrent` wrapper other than the loop variables'
///      storage have no memory effects (or are declarations) and do not use
///      that storage, so they can be moved into omp.parallel;
///   6. the computations of the loop's bounds and steps can be repeated on
///      the host, before the target (collectHostEvaluableBoundComputations).
///      The target is emitted as an SPMD kernel, which in the host module
///      needs its loop bounds as `host_eval` operands. A bound read through
///      the declaration of a mapped variable uses the host's declaration of
///      that variable instead (findHostDeclaration).
///
/// Condition 3 makes the rewrite equivalent, in source terms, to turning a
/// target region that contains only the `do concurrent` into one that
/// contains only a `teams distribute parallel do` construct, which is legal
/// OpenMP. After the conversion, the code left in the target body before
/// omp.teams is only declarations, constants and shape computations, the
/// same as lowering produces for the hand-written construct. The loop's own
/// computations are re-evaluated in omp.parallel in the device module
/// (cloneTargetBodyValuesIntoParallel) and computed before the target as
/// `host_eval` operands in the host module (hostEvaluateLoopBounds); the
/// originals are erased. Shape computations that read memory the loop may
/// write may remain only for declarations the loop does not use
/// (condition 4).
static bool canEmitTeamsInTarget(fir::DoConcurrentOp loop,
                                 mlir::omp::TargetOp targetOp) {
  if (loop->getParentOp() != targetOp.getOperation())
    return false;

  unsigned numLoops = 0;
  targetOp.getRegion().walk([&](fir::DoConcurrentOp) { ++numLoops; });
  if (numLoops != 1)
    return false;

  // Condition 3: every other op only serves the loop or declares a mapped
  // variable. The body is visited in reverse so that, when an op is examined,
  // all of its users in the body have already been classified.
  if (!targetOp.getRegion().hasOneBlock())
    return false;
  mlir::Block &body = targetOp.getRegion().front();
  llvm::SmallPtrSet<mlir::Operation *, 16> servesLoop;
  for (mlir::Operation &op : llvm::reverse(body)) {
    if (&op == loop.getOperation() || mlir::isa<mlir::omp::TerminatorOp>(op))
      continue;

    // Even code that only serves the loop is executed by every thread of
    // every team, so it must not write, allocate or call anything.
    if (!isSafeToRunRepeatedly(&op))
      return false;

    // Declarations of variables (typically the mapped variables) are allowed
    // regardless of their users: they only give a name and, for arrays, a
    // shape to storage that already exists. Lowering emits them in the
    // target body for legal `!$omp target` + `!$omp teams ...` code too.
    if (mlir::isa<hlfir::DeclareOp, fir::DeclareOp>(op)) {
      servesLoop.insert(&op);
      continue;
    }

    // Unused ops are only allowed if they are constants. Anything else
    // without users (an unused read, or an unused computation that would make
    // an otherwise unrelated read look like it serves the loop) did not come
    // from the loop header or a declaration.
    if (op.use_empty()) {
      if (!op.hasTrait<mlir::OpTrait::ConstantLike>())
        return false;
      servesLoop.insert(&op);
      continue;
    }

    // Every user must be the loop (a bound, or a value used in the loop
    // body), a declaration, or another op that itself only serves the loop.
    // For example, a `fir.load` of an extent feeding the shape of an
    // explicit-shape dummy array's declaration passes. (A `fir.load` feeding
    // the loop's own bound, or the shape of an array the loop uses, also
    // passes this condition, but must then satisfy condition 4 below: it
    // must read a by-copy snapshot or memory the loop does not modify.)
    for (mlir::Operation *user : op.getUsers()) {
      mlir::Operation *userInBody = body.findAncestorOpInBlock(*user);
      if (userInBody == loop.getOperation() ||
          (userInBody && servesLoop.contains(userInBody)))
        continue;
      return false;
    }
    servesLoop.insert(&op);
  }

  // Condition 4: the computations the loop depends on must not read memory
  // that the loop may write. These are
  //  - the loop's own computations, typically its bounds. In the device
  //    module they are re-evaluated by every thread inside omp.parallel
  //    (cloneTargetBodyValuesIntoParallel);
  //  - the computations of the shape or type parameters of the declarations
  //    the loop uses. They stay in the target body, before omp.teams, with
  //    their declaration (they are not re-evaluated in omp.parallel), but in
  //    the SPMD kernel the pass emits (see TeamsInUserTarget) that code is
  //    run by every thread of every team too.
  // Either way, threads run this code at different times. If it read memory
  // that the loop may write, a thread that starts late could observe a write
  // made by an iteration another thread already executed, e.g.
  //
  //   do concurrent (i = 1:nn)      ! upper bound reads nn
  //     if (i == 1) nn = 10         ! conforming: a single iteration writes nn
  //
  // where late threads would compute a different iteration space. Fortran
  // evaluates the bounds (and the shapes of explicit-shape arrays) once,
  // before the loop. The `parallel do` fallback does exactly that, reading
  // them once before omp.parallel, so the pass falls back for such reads.
  //
  // So each of these ops (collectTargetBodyDependencies, looking through
  // declarations) must
  //  - have no memory effects (constants, conversions, `fir.box_dims`), or
  //  - be a load of a by-copy snapshot (isByCopySnapshotLoad), which nothing
  //    in the loop can write. Lowering reads the specification expressions
  //    of explicit-shape dummies from such snapshots, taken on entry to the
  //    procedure; e.g. for a dummy `a(n)`, both the extent in `a`'s
  //    declaration and `size(a)` / `ubound(a, 1)` used as a bound come from
  //
  //      %17 = fir.load %arg3 : !fir.ref<i32>   // snapshot of n (by-copy map)
  //      %21 = arith.select ...                 // extent = max(n, 0)
  //
  //    The alias analysis cannot classify a load straight from a block
  //    argument, so these are recognized structurally instead; or
  //  - only read memory that the loop provably does not modify, and that is
  //    not the original variable of a REDUCE clause
  //    (readsOnlyMemoryLoopDoesNotModify), e.g. a bound `nn` read through
  //    the declaration of a mapped variable that the body never writes.
  //
  // Example: for
  //
  //   !$omp target map(tofrom: a) map(to: nn)
  //   do concurrent (i = 1:nn) local(t)
  //     t = a(i) * 2.0
  //     a(i) = t + 1.0
  //   end do
  //
  // the bound reads `nn` (`fir.load %nn_decl#0`); the body writes `a(i)`,
  // which does not alias `nn`, and the private copy of `t`. The alias
  // analysis only recognizes a private copy as separate storage if it
  // classifies the loop's LOCAL (and REDUCE) region arguments as such.
  // Where it does not, a write to the copy may alias anything, and the loop
  // falls back.
  //
  // (Values computed before omp.teams and used inside omp.parallel reach the
  // parallel region of the SPMD kernel in private stack slots. A *generic*
  // kernel would pass them in memory from __kmpc_alloc_shared, which the GPU
  // device link miscompiles when the device code is not optimized
  // beforehand, flang without a -O flag: OpenMPOpt turns the generic kernel
  // into an SPMD kernel but leaves those allocations unguarded while
  // guarding the stores into them, so every thread except thread 0 reads an
  // uninitialized value. Hand-written OpenMP with a statement inside
  // `!$omp teams` before `!$omp distribute parallel do` is miscompiled that
  // way.)
  fir::AliasAnalysis aliasAnalysis;
  for (mlir::Operation *dep : collectTargetBodyDependencies(
           loop, targetOp, /*lookThroughDeclarations=*/true)) {
    if (mlir::isMemoryEffectFree(dep) || isByCopySnapshotLoad(dep, targetOp))
      continue;
    if (!readsOnlyMemoryLoopDoesNotModify(dep, loop, aliasAnalysis))
      return false;
  }

  // Condition 5: the `fir.do_concurrent` wrapper must not contain ops that
  // cannot be moved into omp.parallel.
  //
  // Besides the inner `fir.do_concurrent.loop` op, the wrapper normally holds
  // only the loop variables' storage (an `fir.alloca` and its declaration per
  // variable). The op allows anything else there, though, and the loop body
  // may use it, e.g. a constant:
  //
  //   fir.do_concurrent {
  //     %i = fir.alloca i32 <{bindc_name = "i"}>          // loop variable
  //     %i_decl:2 = hlfir.declare %i uniq_name("_QFEi")   //   storage
  //     %w = arith.constant 7.000000e+00 : f32            // any other op
  //     fir.do_concurrent.loop (%iv) = (%lb) to (%ub) step (%st) {
  //       ...
  //       hlfir.assign %w to %elt : f32, !fir.ref<f32>    // used in the body
  //     }
  //   }
  //
  // In the teams nest the wrapper is erased, not moved into the target body,
  // and the loop variables' storage is replaced by copies inside
  // omp.parallel. The loop body copied into omp.loop_nest still uses `%w`, so
  // every other op in the wrapper is moved into omp.parallel instead (see
  // matchAndRewrite). There it runs once per thread, which is only safe if it
  // has no memory effects (see condition 4) or is a declaration. It also
  // must not use the loop variables' storage, which is erased with the
  // wrapper. A wrapper holding, for example,
  //
  //     %w = fir.load %m_decl#0 : !fir.ref<f32>
  //
  // therefore makes the pass use the `parallel do` fallback, which runs the
  // load once, before omp.parallel. Flang's lowering does not emit such ops;
  // the check keeps the conversion correct for IR that contains them.
  llvm::SmallPtrSet<mlir::Operation *, 4> ivStorage =
      getLoopVariableStorageOps(loop);
  for (mlir::Operation &op : llvm::drop_end(loop.getRegion().front())) {
    if (ivStorage.contains(&op))
      continue;
    if (!mlir::isMemoryEffectFree(&op) &&
        !mlir::isa<hlfir::DeclareOp, fir::DeclareOp>(op))
      return false;
    for (mlir::Value operand : op.getOperands())
      if (ivStorage.contains(operand.getDefiningOp()))
        return false;
  }

  // Condition 6: the loop's bounds and steps can be computed on the host,
  // before the target. The target is emitted as an SPMD kernel (see
  // TeamsInUserTarget), and the verifier of an SPMD `omp.target` in the host
  // module requires the bounds of its captured loop to be `host_eval` block
  // arguments, i.e. values computed before the target. The device module
  // computes them inside the target instead, but both modules must make the
  // same decision, so a loop whose bound computations cannot be repeated on
  // the host falls back to `parallel do` in both.
  if (!collectHostEvaluableBoundComputations(loop, targetOp))
    return false;

  return true;
}

/// Decide which construct nest to emit for \p doLoop (see `EmissionContext`).
///
/// This is the single place that interprets the user's
/// `-fdo-concurrent-to-openmp` request (\p mapToDevice is true for `=device`,
/// false for `=host`). The decision also depends on where \p doLoop is:
///
///   =host                                     -> Host
///   =device, not inside any omp.target        -> NewDeviceTarget
///   =device, inside a user omp.target, and a teams nest may be emitted
///            there (canEmitTeamsInTarget)     -> TeamsInUserTarget
///   =device, inside a user omp.target otherwise -> ParallelInUserTarget
///
/// With =host, a loop inside a user target also gets the Host nest, which is
/// legal there.
///
/// Only called by `computeEmissionContexts`, before the conversion starts.
static EmissionContext computeEmissionContext(fir::DoConcurrentOp doLoop,
                                              bool mapToDevice) {
  if (!mapToDevice)
    return EmissionContext::Host;

  auto enclosingTarget = doLoop->getParentOfType<mlir::omp::TargetOp>();
  if (!enclosingTarget)
    return EmissionContext::NewDeviceTarget;

  return canEmitTeamsInTarget(doLoop, enclosingTarget)
             ? EmissionContext::TeamsInUserTarget
             : EmissionContext::ParallelInUserTarget;
}

/// The emission decision for every `fir.do_concurrent` op in a module, keyed
/// by the op. Filled once by `computeEmissionContexts` before the conversion
/// starts, and only read afterwards (by `DoConcurrentConversion`).
using EmissionContextMap = llvm::DenseMap<fir::DoConcurrentOp, EmissionContext>;

/// Decide, for every `fir.do_concurrent` op in \p module, which construct nest
/// to emit (`computeEmissionContext`), before any loop is converted.
///
/// Why decide everything up front instead of in `matchAndRewrite`?
///
///  - The decision is about the program as written: whether a teams nest may
///    replace the loop inside a user target depends on what else is in that
///    target (canEmitTeamsInTarget). Deciding before the conversion means
///    every decision sees the original IR, never IR that the conversion of
///    another loop has already changed, so the decisions do not depend on the
///    order in which the conversion driver visits loops.
///  - Analyses that a decision may need, such as `fir::AliasAnalysis` (it
///    looks up symbols and follows values through ops), must not run on IR
///    in the middle of a dialect conversion, where ops can be partially
///    rewritten or scheduled for erasure. Here they run on a stable module.
///
/// Nested loops get an entry too, although they never reach the conversion:
/// when a loop is converted, every `fir.do_concurrent` op that ends up inside
/// the new loop nest (the converted loop's body, moved or copied there) is
/// marked as skipped (`concurrentLoopsToSkip`) and stays as it is. The
/// conversion creates no other `fir.do_concurrent` ops. So every loop that
/// reaches `matchAndRewrite` existed before the conversion started, and has
/// an entry.
static EmissionContextMap computeEmissionContexts(mlir::ModuleOp module,
                                                  bool mapToDevice) {
  EmissionContextMap contexts;
  module.walk([&](fir::DoConcurrentOp doLoop) {
    contexts[doLoop] = computeEmissionContext(doLoop, mapToDevice);
  });
  return contexts;
}

class DoConcurrentConversion
    : public mlir::OpConversionPattern<fir::DoConcurrentOp> {
public:
  using mlir::OpConversionPattern<fir::DoConcurrentOp>::OpConversionPattern;

  DoConcurrentConversion(
      mlir::MLIRContext *context, const EmissionContextMap &emissionContexts,
      llvm::DenseSet<fir::DoConcurrentOp> &concurrentLoopsToSkip,
      mlir::SymbolTable &moduleSymbolTable)
      : OpConversionPattern(context), emissionContexts(emissionContexts),
        concurrentLoopsToSkip(concurrentLoopsToSkip),
        moduleSymbolTable(moduleSymbolTable) {}

  mlir::LogicalResult
  matchAndRewrite(fir::DoConcurrentOp doLoop, OpAdaptor adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    looputils::InductionVariableInfos ivInfos;
    auto loop = mlir::cast<fir::DoConcurrentLoopOp>(
        doLoop.getRegion().back().getTerminator());

    auto indVars = loop.getLoopInductionVars();
    assert(indVars.has_value());

    for (mlir::Value indVar : *indVars)
      ivInfos.emplace_back(loop, indVar);

    llvm::SmallVector<mlir::Value> loopNestLiveIns;
    looputils::collectLoopLiveIns(loop, loopNestLiveIns);
    assert(!loopNestLiveIns.empty());

    llvm::SetVector<mlir::Value> locals;
    looputils::collectLoopLocalValues(loop, locals);

    // We do not want to map "loop-local" values to the device through
    // `omp.map.info` ops. Therefore, we remove them from the list of live-ins.
    loopNestLiveIns.erase(llvm::remove_if(loopNestLiveIns,
                                          [&](mlir::Value liveIn) {
                                            return locals.contains(liveIn);
                                          }),
                          loopNestLiveIns.end());

    // Look up which construct nest to emit for this particular loop. The
    // decision was made for every loop before the conversion started (see
    // computeEmissionContexts), on the unconverted module. The code below
    // never tests `ctx` (or the `map-to` option) directly; it calls the
    // predicates defined next to `EmissionContext` (createsTargetRegion,
    // remapsLiveIns, distributesAcrossTeams, privatizesOnParallel), each of
    // which derives one property of the nest from `ctx`.
    auto contextIt = emissionContexts.find(doLoop);
    assert(contextIt != emissionContexts.end() &&
           "every loop reaching the conversion existed before it started, so "
           "computeEmissionContexts must have recorded a decision for it");
    const EmissionContext ctx = contextIt->second;

    mlir::omp::TargetOp targetOp;
    mlir::omp::LoopNestOperands loopNestClauseOps;

    mlir::IRMapping mapper;

    if (createsTargetRegion(ctx)) {
      mlir::ModuleOp module = doLoop->getParentOfType<mlir::ModuleOp>();
      bool isTargetDevice =
          llvm::cast<mlir::omp::OffloadModuleInterface>(*module)
              .getIsTargetDevice();

      mlir::omp::TargetExtOperands targetClauseOps;
      genLoopNestClauseOps(doLoop.getLoc(), rewriter, loop, ivInfos, ctx,
                           loopNestClauseOps,
                           isTargetDevice ? nullptr : &targetClauseOps);

      Fortran::utils::openmp::LiveInShapeInfoMap liveInShapeInfoMap;
      fir::FirOpBuilder builder(
          rewriter,
          fir::getKindMapping(doLoop->getParentOfType<mlir::ModuleOp>()));

      for (mlir::Value liveIn : loopNestLiveIns) {
        bool isReductionVar = llvm::find(loop.getReduceVars(), liveIn) !=
                              loop.getReduceVars().end();
        targetClauseOps.mapVars.push_back(
            Fortran::utils::openmp::genMapInfoOpForLiveIn(builder, liveIn,
                                                          isReductionVar));
        liveInShapeInfoMap.insert(
            {liveIn,
             Fortran::utils::openmp::TargetDeclareShapeCreationInfo(liveIn)});
      }

      targetClauseOps.kernelType = mlir::omp::TargetExecModeAttr::get(
          rewriter.getContext(), mlir::omp::TargetExecMode::spmd);
      targetOp = Fortran::utils::openmp::genTargetOp(
          doLoop.getLoc(), rewriter, mapper, loopNestLiveIns, targetClauseOps,
          loopNestClauseOps, liveInShapeInfoMap);
      targetOp.setCombined(true);
    }

    // The teams construct is created whenever iterations are distributed
    // across teams: either directly inside the new target region created
    // above (NewDeviceTarget), or inside the user's existing target region
    // (TeamsInUserTarget).
    if (distributesAcrossTeams(ctx)) {
      auto teamsOp = genTeamsOp(rewriter, loop, mapper, ctx);
      teamsOp.setCombined(true);

      // Mark the user's target `omp.combined`, exactly as lowering does for
      // user code written as `!$omp target` + nested `!$omp teams ...` (it
      // marks such a target combined even when its kernel type stays
      // `generic`). The marker is what makes the target "capture" the nested
      // teams construct (`ComposableOpInterface::findCapturedOp`), and
      // translation to LLVM IR uses the captured op to set up the kernel's
      // launch configuration. Without the marker the kernel is treated as one
      // without a teams construct: it still computes the right result, but
      // the host requests a single team (the runtime's "no teams" value, -1),
      // so the whole loop runs on one compute unit. With it, the runtime
      // chooses the number of teams (for the SPMD kernel, from the loop's
      // trip count: e.g. 416 teams of 256 threads on gfx90a for 1000000
      // iterations).
      //
      // The user's target also becomes an SPMD kernel, in both modules (see
      // TeamsInUserTarget for why). Its region now holds exactly the shape
      // of an SPMD kernel: declarations and constants, then
      // `teams distribute parallel do`. In the host module, the SPMD kernel
      // type additionally requires the loop bounds to be `host_eval`
      // operands; hostEvaluateLoopBounds, called below, provides them.
      if (ctx == EmissionContext::TeamsInUserTarget) {
        auto userTargetOp = doLoop->getParentOfType<mlir::omp::TargetOp>();
        rewriter.modifyOpInPlace(userTargetOp, [&] {
          userTargetOp.setCombined(true);
          userTargetOp.setKernelType(mlir::omp::TargetExecMode::spmd);
        });
      }
    }

    // Collects info about LOCAL_INIT variables that need per-iteration copy
    // inlining. Populated by genPrivatizers(), which is called from
    // genParallelOp or from genWsLoopOp depending on `privatizesOnParallel`.
    // Consumed below after block arg remapping to inline the copy_region into
    // omp.loop_nest.
    llvm::SmallVector<looputils::LocalInitCopyInfo> localInitCopies;

    mlir::omp::ParallelOp parallelOp =
        genParallelOp(rewriter, loop, ivInfos, mapper, localInitCopies, ctx);

    // For a loop in the user's target region, decide where the computations
    // the loop depends on (its bounds, mostly) are evaluated. Lowering does
    // the same for hand-written `!$omp target` + `!$omp teams distribute
    // parallel do`, and the two modules differ:
    //  - device module (the GPU kernel): every thread evaluates them inside
    //    omp.parallel, from the kernel's own data environment
    //    (cloneTargetBodyValuesIntoParallel);
    //  - host module: the bounds are evaluated on the host, before the
    //    target, and passed in as `host_eval` operands, from which the kernel
    //    launch's trip count is computed and which the host fallback uses as
    //    its bounds (hostEvaluateLoopBounds).
    // In both cases the mapper sends each original bound to its replacement;
    // genLoopNestClauseOps' results are looked up in it below. The returned
    // originals are erased once the loop is gone.
    llvm::SmallVector<mlir::Operation *> clonedTargetBodyOps;
    if (ctx == EmissionContext::TeamsInUserTarget) {
      auto userTargetOp = doLoop->getParentOfType<mlir::omp::TargetOp>();
      mlir::ModuleOp module = doLoop->getParentOfType<mlir::ModuleOp>();
      bool isTargetDevice =
          llvm::cast<mlir::omp::OffloadModuleInterface>(*module)
              .getIsTargetDevice();
      if (isTargetDevice)
        clonedTargetBodyOps = cloneTargetBodyValuesIntoParallel(
            rewriter, doLoop, userTargetOp, mapper);
      else
        clonedTargetBodyOps =
            hostEvaluateLoopBounds(rewriter, doLoop, userTargetOp, mapper);
    }

    // Only set as composite when part of `distribute parallel do`, and only set
    // as combined when part of `parallel do`.
    parallelOp.setComposite(distributesAcrossTeams(ctx));
    parallelOp.setCombined(!distributesAcrossTeams(ctx));

    // When a new target region is created, the loop nest clause operands were
    // already generated above (their bounds must be host-evaluated and remapped
    // into the target region). Otherwise generate them here, in place.
    if (!createsTargetRegion(ctx)) {
      genLoopNestClauseOps(doLoop.getLoc(), rewriter, loop, ivInfos, ctx,
                           loopNestClauseOps);
      // Bounds computed in the user's target body have replacements: clones
      // in the parallel region (cloneTargetBodyValuesIntoParallel, device
      // module) or `host_eval` block arguments of the target
      // (hostEvaluateLoopBounds, host module). Use them.
      for (auto *bounds :
           {&loopNestClauseOps.loopLowerBounds,
            &loopNestClauseOps.loopUpperBounds, &loopNestClauseOps.loopSteps})
        for (mlir::Value &bound : *bounds)
          bound = mapper.lookupOrDefault(bound);
    }

    for (mlir::Value local : locals)
      looputils::localizeLoopLocalValue(local, parallelOp.getRegion(),
                                        rewriter);

    if (distributesAcrossTeams(ctx))
      genDistributeOp(doLoop.getLoc(), rewriter).setComposite(/*val=*/true);

    auto [loopNestOp, wsLoopOp] = genWsLoopOp(
        rewriter, loop, mapper, loopNestClauseOps, localInitCopies, ctx);

    // `local` region arguments are transferred/cloned from the `do concurrent`
    // loop to the loopnest op when the region is cloned above. Instead, these
    // region arguments should be on the op that owns the corresponding clause:
    //   - privates:   omp.parallel (privatizesOnParallel) or omp.wsloop;
    //   - reductions: omp.wsloop in both cases.
    if (privatizesOnParallel(ctx)) {
      for (auto [parallelArg, loopNestArg] : llvm::zip_equal(
               parallelOp.getRegion().getArguments(),
               loopNestOp.getRegion().getArguments().slice(
                   loop.getLocalOperandsStart(), loop.getNumLocalOperands())))
        rewriter.replaceAllUsesWith(loopNestArg, parallelArg);

      for (auto [wsloopArg, loopNestArg] : llvm::zip_equal(
               wsLoopOp.getRegion().getArguments(),
               loopNestOp.getRegion().getArguments().slice(
                   loop.getReduceOperandsStart(), loop.getNumReduceOperands())))
        rewriter.replaceAllUsesWith(loopNestArg, wsloopArg);
    } else {
      for (auto [wsloopArg, loopNestArg] :
           llvm::zip_equal(wsLoopOp.getRegion().getArguments(),
                           loopNestOp.getRegion().getArguments().drop_front(
                               loopNestClauseOps.loopLowerBounds.size())))
        rewriter.replaceAllUsesWith(loopNestArg, wsloopArg);
    }

    for (unsigned i = 0;
         i < loop.getLocalVars().size() + loop.getReduceVars().size(); ++i)
      loopNestOp.getRegion().eraseArgument(
          loopNestClauseOps.loopLowerBounds.size());

    // Inline copy_region for LOCAL_INIT variables at the top of the
    // omp.loop_nest body. This must happen after the block arg remapping above,
    // because we need the final (remapped) private block args to map the
    // copy_region's arguments to.
    //
    // For each LOCAL_INIT variable, we resolve the privateVarIdx to the actual
    // block arg on whichever op holds the private clause (omp.parallel for
    // device, omp.wsloop for host), then inline the copy_region ops at the
    // start of the loop_nest body. This gives per-iteration initialization:
    //
    //   omp.loop_nest (%iv) = ... {
    //     // inlined copy: re-init private from original every iteration
    //     %v = fir.load %originalVar
    //     fir.store %v to %privateVar
    //     // ... rest of loop body ...
    //   }
    if (!localInitCopies.empty()) {
      for (auto &info : localInitCopies) {
        // Resolve the private block arg. Privates are on omp.parallel when
        // `privatizesOnParallel(ctx)` holds (distribute parallel do nest), and
        // on omp.wsloop otherwise (parallel do nest).
        //
        // We use BlockArgOpenMPOpInterface::getPrivateBlockArgs() rather than
        // raw getRegion().getArgument(idx) because the block arg layout
        // depends on which clause types are present. The layout order is:
        //   hasDeviceAddr, hostEval, inReduction, map, private, reduction, ...
        // Using getPrivateBlockArgs() correctly accounts for any preceding
        // clause block args, making the indexing robust if new clause types
        // are added to the op in the future.
        mlir::Operation *privArgOwner = privatizesOnParallel(ctx)
                                            ? parallelOp.getOperation()
                                            : wsLoopOp.getOperation();
        auto blockArgIface =
            mlir::cast<mlir::omp::BlockArgOpenMPOpInterface>(privArgOwner);
        mlir::Value privateBlockArg =
            blockArgIface.getPrivateBlockArgs()[info.privateVarIdx];

        if (mlir::failed(looputils::inlineCopyRegionToLoopBody(
                rewriter, info.localizer.getCopyRegion(), info.originalVar,
                privateBlockArg, loopNestOp.getRegion().front())))
          return mlir::failure();
      }
    }

    rewriter.setInsertionPoint(doLoop);
    fir::FirOpBuilder builder(
        rewriter,
        fir::getKindMapping(doLoop->getParentOfType<mlir::ModuleOp>()));

    // Collect iteration variable(s) allocations so that we can move them
    // outside the `fir.do_concurrent` wrapper (before erasing it).
    //
    // Not for TeamsInUserTarget: there the nearest allocation block is the
    // user's target body, i.e. the code before omp.teams, which must only
    // contain declarations, constants and shape computations (see
    // canEmitTeamsInTarget). Instead:
    //   - the loop variables' storage is left in the wrapper and erased with
    //     it: the converted loop body uses the copies created inside
    //     omp.parallel by genLoopNestIndVarAllocs (mapped via `mapper`);
    //   - any other op in the wrapper is moved to the start of the
    //     omp.parallel region. The loop body was cloned out of the wrapper
    //     into omp.loop_nest with only the loop variables mapped, so the clone
    //     may still use such an op; erasing it would leave dangling uses.
    //     canEmitTeamsInTarget (condition 5) guarantees these ops have no
    //     memory effects (or are declarations) and do not use the loop
    //     variables' storage, so running them per thread is safe and their
    //     operands are available there. Flang's lowering does not emit such
    //     ops; this handles IR that contains them.
    if (ctx == EmissionContext::TeamsInUserTarget) {
      llvm::SmallPtrSet<mlir::Operation *, 4> ivStorage =
          getLoopVariableStorageOps(doLoop);
      mlir::Block &parallelEntry = parallelOp.getRegion().front();
      // Moving each op, in program order, before the same anchor keeps their
      // relative order.
      mlir::Operation *anchor = &parallelEntry.front();
      for (mlir::Operation &op : llvm::make_early_inc_range(
               llvm::drop_end(doLoop.getRegion().front())))
        if (!ivStorage.contains(&op))
          rewriter.moveOpBefore(&op, anchor);
    } else {
      // Host and ParallelInUserTarget: ops other than the loop variables'
      // storage are moved to just before the generated omp.parallel (the
      // outermost new op in these contexts), not to the allocation block: an
      // arbitrary op may use values defined after the start of the allocation
      // block (e.g. a load of a variable declared later in the target body),
      // and before omp.parallel it still runs once, before the loop, as in the
      // original wrapper, and dominates its uses inside the parallel region.
      // Flang's lowering only puts the loop variables' storage in the
      // wrapper, so for lowered code there is nothing else to move. In
      // NewDeviceTarget all wrapper ops go to the allocation block instead:
      // there the loop body moves into a new IsolatedFromAbove omp.target,
      // which other wrapper ops could not be used from anyway.
      if (ctx != EmissionContext::NewDeviceTarget) {
        llvm::SmallPtrSet<mlir::Operation *, 4> ivStorage =
            getLoopVariableStorageOps(doLoop);
        for (mlir::Operation &op : llvm::make_early_inc_range(
                 llvm::drop_end(doLoop.getRegion().front())))
          if (!ivStorage.contains(&op))
            rewriter.moveOpBefore(&op, parallelOp);
      }

      llvm::SmallVector<mlir::Operation *> opsToMove;
      for (mlir::Operation &op : llvm::drop_end(doLoop))
        opsToMove.push_back(&op);

      mlir::Block *allocBlock = builder.getAllocaBlock();

      for (mlir::Operation *op : llvm::reverse(opsToMove)) {
        rewriter.moveOpBefore(op, allocBlock, allocBlock->begin());
      }
    }

    // Mark `unordered` loops that are not perfectly nested to be skipped from
    // the legality check of the `ConversionTarget` since we are not interested
    // in mapping them to OpenMP.
    loopNestOp->walk([&](fir::DoConcurrentOp doLoop) {
      concurrentLoopsToSkip.insert(doLoop);
    });

    rewriter.eraseOp(doLoop);

    // The originals of the target-body computations that were re-evaluated in
    // omp.parallel (device module) or before the target (host module) were
    // only used by the (now erased) loop. Erase them, users before
    // definitions, so that the code before omp.teams is the same as lowering
    // produces for `!$omp target` + `!$omp teams distribute parallel do`. An
    // original that still has users is kept.
    for (mlir::Operation *op : llvm::reverse(clonedTargetBodyOps))
      if (op->use_empty())
        rewriter.eraseOp(op);

    return mlir::success();
  }

private:
  /// For a loop converted inside the user's target region (TeamsInUserTarget),
  /// clone into the just-created omp.parallel region every computation from
  /// the target's body whose result the loop uses (typically the loop bounds,
  /// e.g. conversions of constants), and map the originals to the clones in
  /// \p mapper. The insertion point must be inside the parallel region,
  /// before the omp.distribute op is created.
  ///
  /// Why: this reproduces where lowering places such computations. For user
  /// code written as `!$omp target` / `!$omp teams` / `!$omp distribute
  /// parallel do`, lowering evaluates the loop bounds inside omp.parallel,
  /// right before omp.distribute (it cannot place statements between `target`
  /// and `teams`, which OpenMP forbids). Leaving the computations in the
  /// target body and using their results as bounds of the composite
  /// `distribute parallel do` nest of a *generic* kernel was observed to
  /// miscompile: with unoptimized front-end output that OpenMPOpt promotes to
  /// Generic-SPMD during device LTO (flang's default when no -O flag is
  /// given), a bound loaded in the target body reached the loop with a wrong
  /// value (writing 40 of 10000 elements, or a GPU memory access fault).
  ///
  /// The cause is probably the device-link miscompile of generic kernels
  /// described in condition 4 of canEmitTeamsInTarget, though this case was
  /// not investigated as closely: a value computed before omp.teams and used
  /// inside omp.parallel is passed to the parallel region in memory from
  /// __kmpc_alloc_shared, and OpenMPOpt's SPMD conversion leaves that
  /// allocation unguarded while guarding the store into it. The pass emits an
  /// SPMD kernel, which passes such values in private stack slots, but keeps
  /// the bounds inside omp.parallel so that the device code has the same
  /// shape as lowering's.
  ///
  /// Cloning is safe: condition 4 of canEmitTeamsInTarget only accepts
  /// computations here that have no memory effects, such as constants and
  /// conversions, or that read memory the loop cannot write (by-copy
  /// snapshots, or variables the alias analysis proves the loop does not
  /// modify); a bound that reads other memory makes the pass use the
  /// `parallel do` fallback instead. Every thread that runs the cloned ops
  /// therefore computes the same values, so the results do not change.
  /// Declarations are not cloned; they only rename mapped variables and are
  /// used as is.
  ///
  /// Returns the original ops that were cloned, in program order. Once the
  /// `fir.do_concurrent` op is erased they normally have no users left, and
  /// the caller erases them, so that only declarations, constants and shape
  /// computations remain in the target body before omp.teams.
  llvm::SmallVector<mlir::Operation *> cloneTargetBodyValuesIntoParallel(
      mlir::ConversionPatternRewriter &rewriter, fir::DoConcurrentOp doLoop,
      mlir::omp::TargetOp targetOp, mlir::IRMapping &mapper) const {
    // The clones must end up inside omp.parallel, before omp.distribute is
    // created. The caller relies on genParallelOp leaving the insertion point
    // before the parallel region's terminator; check it so that a future
    // reordering of matchAndRewrite does not silently place them elsewhere.
    assert(mlir::isa<mlir::omp::ParallelOp>(
               rewriter.getInsertionBlock()->getParentOp()) &&
           "expected the insertion point to be inside the omp.parallel region");

    // canEmitTeamsInTarget has checked that none of these reads memory the
    // loop may write, so re-evaluating them in every thread is safe.
    llvm::SmallVector<mlir::Operation *> ordered =
        collectTargetBodyDependencies(doLoop, targetOp);
    for (mlir::Operation *op : ordered)
      rewriter.clone(*op, mapper);
    return ordered;
  }

  /// For a loop converted inside the user's target region (TeamsInUserTarget)
  /// in the host module, compute the loop's bounds and steps on the host and
  /// pass them into \p targetOp as `host_eval` operands. Each original bound
  /// value in the target body is mapped in \p mapper to the new `host_eval`
  /// entry block argument, which the omp.loop_nest then uses.
  ///
  /// Why: the user's target is emitted as an SPMD kernel, and in the host
  /// module the verifier requires the loop bounds of an SPMD target to be
  /// `host_eval` block arguments. Translation to LLVM IR computes the trip
  /// count for the kernel launch from the `host_eval` operands, and the host
  /// fallback receives them as parameters. The device module has no
  /// `host_eval` operands: there the GPU kernel computes its bounds itself
  /// (cloneTargetBodyValuesIntoParallel). This matches what lowering
  /// produces for hand-written `!$omp target` + `!$omp teams distribute
  /// parallel do`.
  ///
  /// For `do concurrent (i = 1:100)` in a user target, the target body
  ///
  ///   omp.target kernel_type(spmd) map_entries(%m -> %arg0 : ...) {
  ///     %c1_i32 = arith.constant 1 : i32
  ///     %lb = fir.convert %c1_i32 : (i32) -> index
  ///     ...
  ///     omp.teams { ... omp.loop_nest (%i) = (%lb) to (%ub) ... }
  ///
  /// becomes (the originals are erased by the caller once the loop is gone):
  ///
  ///   %c1_i32 = arith.constant 1 : i32
  ///   %lb = fir.convert %c1_i32 : (i32) -> index
  ///   ...
  ///   omp.target kernel_type(spmd)
  ///       host_eval(%lb -> %hlb, %ub -> %hub, %st -> %hst : ...)
  ///       map_entries(%m -> %arg0 : ...) {
  ///     omp.teams { ... omp.loop_nest (%i) = (%hlb) to (%hub) ... }
  ///
  /// The ops to clone come from collectHostEvaluableBoundComputations. In the
  /// clones, an operand that is a map entry block argument is replaced by the
  /// mapped host variable (the `var_ptr` of the map's `omp.map.info`), and a
  /// result of a declaration of such an argument by the corresponding result
  /// of the host's declaration of the variable (findHostDeclaration). For
  /// `do concurrent (i = 1:nn)` with `map(to: nn)`:
  ///
  ///   %6:2 = hlfir.declare %arg1 ... "..Enn"       // host declaration of nn
  ///   ...
  ///   %h = fir.load %6#0                           // clone of the bound,
  ///   %ub = fir.convert %h                         //   reading the host's nn
  ///   omp.target kernel_type(spmd) host_eval(..., %ub -> %hub, ...)
  ///       map_entries(%m -> %arg3 : ...) {
  ///     %20:2 = hlfir.declare %arg3 ... "..Enn"    // stays: the body uses it
  ///
  /// Condition 6 of canEmitTeamsInTarget guarantees that this succeeds.
  ///
  /// The cloned bounds read the host's data, before the region starts. The
  /// original ops would have read the device's copies at the start of the
  /// region. These are the same values when the map clauses copy the data in
  /// at this target. They can differ if the variable was already present on
  /// the device (e.g. mapped by an enclosing `target data` and changed on the
  /// device since), but that is harmless: in the host module the bounds only
  /// size the kernel launch (the trip count) and serve as the bounds of the
  /// host fallback, which runs on the host's data; the device module never
  /// sees them and computes its own bounds from the device's data
  /// (cloneTargetBodyValuesIntoParallel). Lowering makes the same choice for
  /// hand-written `!$omp target` + `!$omp teams distribute parallel do`.
  ///
  /// Returns the original ops in the target body that were cloned, in
  /// program order, for the caller to erase when unused.
  llvm::SmallVector<mlir::Operation *> hostEvaluateLoopBounds(
      mlir::ConversionPatternRewriter &rewriter, fir::DoConcurrentOp doLoop,
      mlir::omp::TargetOp targetOp, mlir::IRMapping &mapper) const {
    std::optional<HostEvaluableBounds> boundOps =
        collectHostEvaluableBoundComputations(doLoop, targetOp);
    assert(boundOps && "canEmitTeamsInTarget (condition 6) checked that the "
                       "bounds can be computed on the host");

    auto argIface = mlir::cast<mlir::omp::BlockArgOpenMPOpInterface>(*targetOp);

    // Clone the bound computations before the target. Inside the target a
    // map entry block argument stands for the mapped variable; on the host
    // the variable itself (the map's `var_ptr`) is used instead.
    mlir::IRMapping hostMapper;
    for (auto [mapVar, mapArg] :
         llvm::zip_equal(targetOp.getMapVars(), argIface.getMapBlockArgs()))
      hostMapper.map(
          mapArg,
          mlir::cast<mlir::omp::MapInfoOp>(mapVar.getDefiningOp()).getVarPtr());
    // A declaration in the target body is not cloned: its results stand for
    // the corresponding results of the host's declaration of the variable.
    for (auto [targetDecl, hostDecl] : boundOps->declarations)
      for (auto [targetResult, hostResult] :
           llvm::zip_equal(targetDecl->getResults(), hostDecl->getResults()))
        hostMapper.map(targetResult, hostResult);
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(targetOp);
      for (mlir::Operation *op : boundOps->ops)
        rewriter.clone(*op, hostMapper);
    }

    // Collect the distinct bound values, in the order lower bounds, upper
    // bounds, steps (a value used for several bounds, e.g. the constant 1 as
    // lower bound and step, is passed once).
    auto loop = mlir::cast<fir::DoConcurrentLoopOp>(
        doLoop.getRegion().back().getTerminator());
    llvm::SetVector<mlir::Value> bounds;
    for (auto values :
         {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()})
      bounds.insert(values.begin(), values.end());

    // Append them to the target's `host_eval` operands, together with the
    // matching entry block arguments. The `host_eval` block arguments come
    // first in the entry block (before map, private, ... arguments), so the
    // new ones are inserted right after the existing `host_eval` ones.
    unsigned insertAt =
        argIface.getHostEvalBlockArgsStart() + argIface.numHostEvalBlockArgs();
    llvm::SmallVector<mlir::Value> hostValues;
    for (mlir::Value bound : bounds)
      hostValues.push_back(hostMapper.lookup(bound));
    rewriter.modifyOpInPlace(targetOp, [&] {
      targetOp.getHostEvalVarsMutable().append(hostValues);
    });
    mlir::Region &region = targetOp.getRegion();
    for (auto [i, bound] : llvm::enumerate(bounds))
      mapper.map(bound, region.insertArgument(insertAt + i, bound.getType(),
                                              bound.getLoc()));

    return boundOps->ops;
  }

  mlir::omp::ParallelOp genParallelOp(
      mlir::ConversionPatternRewriter &rewriter, fir::DoConcurrentLoopOp loop,
      looputils::InductionVariableInfos &ivInfos, mlir::IRMapping &mapper,
      llvm::SmallVectorImpl<looputils::LocalInitCopyInfo> &localInitCopies,
      EmissionContext ctx) const {
    mlir::omp::ParallelOperands parallelOps;

    // In a `distribute parallel do` nest, private variables are attached to
    // omp.parallel (not omp.wsloop); see `privatizesOnParallel`.
    // genPrivatizers populates localInitCopies for any LOCAL_INIT variables
    // encountered.
    if (privatizesOnParallel(ctx))
      genPrivatizers(rewriter, mapper, loop, parallelOps, localInitCopies, ctx);

    mlir::Location loc = loop.getLoc();
    auto parallelOp = mlir::omp::ParallelOp::create(rewriter, loc, parallelOps);
    Fortran::common::openmp::EntryBlockArgs parallelArgs;
    parallelArgs.privVars = parallelOps.privateVars;
    Fortran::common::openmp::genEntryBlock(rewriter, parallelArgs,
                                           parallelOp.getRegion());
    rewriter.setInsertionPoint(mlir::omp::TerminatorOp::create(rewriter, loc));

    genLoopNestIndVarAllocs(rewriter, ivInfos, mapper);
    return parallelOp;
  }

  void genLoopNestIndVarAllocs(mlir::ConversionPatternRewriter &rewriter,
                               looputils::InductionVariableInfos &ivInfos,
                               mlir::IRMapping &mapper) const {

    for (auto &indVarInfo : ivInfos)
      genInductionVariableAlloc(rewriter, indVarInfo.iterVarMemDef, mapper);
  }

  mlir::Operation *
  genInductionVariableAlloc(mlir::ConversionPatternRewriter &rewriter,
                            mlir::Operation *indVarMemDef,
                            mlir::IRMapping &mapper) const {
    assert(
        indVarMemDef != nullptr &&
        "Induction variable memdef is expected to have a defining operation.");

    llvm::SmallSetVector<mlir::Operation *, 2> indVarDeclareAndAlloc;
    for (auto operand : indVarMemDef->getOperands())
      indVarDeclareAndAlloc.insert(operand.getDefiningOp());
    indVarDeclareAndAlloc.insert(indVarMemDef);

    mlir::Operation *result;
    for (mlir::Operation *opToClone : indVarDeclareAndAlloc)
      result = rewriter.clone(*opToClone, mapper);

    return result;
  }

  void genLoopNestClauseOps(
      mlir::Location loc, mlir::ConversionPatternRewriter &rewriter,
      fir::DoConcurrentLoopOp loop,
      const looputils::InductionVariableInfos &ivInfos, EmissionContext ctx,
      mlir::omp::LoopNestOperands &loopNestClauseOps,
      mlir::omp::TargetExtOperands *targetClauseOps = nullptr) const {
    assert(loopNestClauseOps.loopLowerBounds.empty() &&
           "Loop nest bounds were already emitted!");

    auto populateBounds = [](mlir::Value var,
                             llvm::SmallVectorImpl<mlir::Value> &bounds) {
      bounds.push_back(var.getDefiningOp()->getResult(0));
    };

    auto hostEvalCapture = [&](mlir::Value var,
                               llvm::SmallVectorImpl<mlir::Value> &bounds) {
      populateBounds(var, bounds);

      // Ensure that loop-nest bounds are evaluated in the host and forwarded to
      // the nested omp constructs when we map to the device.
      if (targetClauseOps)
        targetClauseOps->hostEvalVars.push_back(var);
    };

    for (auto [lb, ub, st] : llvm::zip_equal(
             loop.getLowerBound(), loop.getUpperBound(), loop.getStep())) {
      hostEvalCapture(lb, loopNestClauseOps.loopLowerBounds);
      hostEvalCapture(ub, loopNestClauseOps.loopUpperBounds);
      hostEvalCapture(st, loopNestClauseOps.loopSteps);
    }

    loopNestClauseOps.loopInclusive = rewriter.getUnitAttr();
    auto computeNumCollapse = [&]() -> int64_t {
      int64_t numLoops = loopNestClauseOps.loopLowerBounds.size();
      // On the host, keep a vectorizable innermost loop out of the collapse:
      // collapsing it requires recomputing every index from the collapsed
      // iteration number on each iteration and prevents its vectorization.
      // Collapse it anyway when the outer loops alone are too short to keep
      // the threads busy. Loops that run on a device always collapse fully.
      if (ctx == EmissionContext::Host && numLoops > 1 &&
          !looputils::hasFewOuterIterations(loop) &&
          looputils::isInnermostLoopVectorizable(loop, ivInfos))
        return numLoops - 1;
      return numLoops;
    };

    loopNestClauseOps.collapseNumLoops =
        rewriter.getI64IntegerAttr(computeNumCollapse());
  }

  std::pair<mlir::omp::LoopNestOp, mlir::omp::WsloopOp> genWsLoopOp(
      mlir::ConversionPatternRewriter &rewriter, fir::DoConcurrentLoopOp loop,
      mlir::IRMapping &mapper, const mlir::omp::LoopNestOperands &clauseOps,
      llvm::SmallVectorImpl<looputils::LocalInitCopyInfo> &localInitCopies,
      EmissionContext ctx) const {
    mlir::omp::WsloopOperands wsloopClauseOps;
    // In a plain `parallel do` nest, private variables are attached to
    // omp.wsloop (not omp.parallel); see `privatizesOnParallel`.
    // genPrivatizers populates localInitCopies for any LOCAL_INIT variables
    // encountered.
    if (!privatizesOnParallel(ctx))
      genPrivatizers(rewriter, mapper, loop, wsloopClauseOps, localInitCopies,
                     ctx);

    genReductions(rewriter, mapper, loop, wsloopClauseOps, ctx);

    auto wsloopOp =
        mlir::omp::WsloopOp::create(rewriter, loop.getLoc(), wsloopClauseOps);
    // The worksharing loop is part of the composite `distribute parallel do`
    // construct exactly when iterations are also distributed across teams.
    wsloopOp.setComposite(distributesAcrossTeams(ctx));

    Fortran::common::openmp::EntryBlockArgs wsloopArgs;
    wsloopArgs.privVars = wsloopClauseOps.privateVars;
    wsloopArgs.reductionVars = wsloopClauseOps.reductionVars;
    Fortran::common::openmp::genEntryBlock(rewriter, wsloopArgs,
                                           wsloopOp.getRegion());

    auto loopNestOp =
        mlir::omp::LoopNestOp::create(rewriter, loop.getLoc(), clauseOps);

    // Clone the loop's body inside the loop nest construct using the
    // mapped values.
    rewriter.cloneRegionBefore(loop.getRegion(), loopNestOp.getRegion(),
                               loopNestOp.getRegion().begin(), mapper);

    rewriter.setInsertionPointToEnd(&loopNestOp.getRegion().back());
    mlir::omp::YieldOp::create(rewriter, loop->getLoc());

    return {loopNestOp, wsloopOp};
  }

  mlir::omp::TeamsOp genTeamsOp(mlir::ConversionPatternRewriter &rewriter,
                                fir::DoConcurrentLoopOp loop,
                                mlir::IRMapping &mapper,
                                EmissionContext ctx) const {
    mlir::omp::TeamsOperands teamsOps;
    genReductions(rewriter, mapper, loop, teamsOps, ctx);

    // omp.teams must be nested directly in an omp.target region: the new one
    // created by genTargetOp (NewDeviceTarget), or the user's target containing
    // the loop (TeamsInUserTarget, where the insertion point is still the
    // driver's default, right before the loop). Checked after genReductions,
    // which temporarily moves the insertion point to create the reduction
    // declarations and must restore it.
    assert(mlir::isa<mlir::omp::TargetOp>(
               rewriter.getInsertionBlock()->getParentOp()) &&
           "expected the insertion point to be directly inside an omp.target");

    mlir::Location loc = loop.getLoc();
    auto teamsOp = mlir::omp::TeamsOp::create(rewriter, loc, teamsOps);
    Fortran::common::openmp::EntryBlockArgs teamsArgs;
    teamsArgs.reductionVars = teamsOps.reductionVars;
    Fortran::common::openmp::genEntryBlock(rewriter, teamsArgs,
                                           teamsOp.getRegion());

    rewriter.setInsertionPoint(mlir::omp::TerminatorOp::create(rewriter, loc));

    for (auto [loopVar, teamsArg] : llvm::zip_equal(
             loop.getReduceVars(), teamsOp.getRegion().getArguments())) {
      mapper.map(loopVar, teamsArg);
    }

    return teamsOp;
  }

  mlir::omp::DistributeOp
  genDistributeOp(mlir::Location loc,
                  mlir::ConversionPatternRewriter &rewriter) const {
    auto distOp = mlir::omp::DistributeOp::create(
        rewriter, loc, /*clauses=*/mlir::omp::DistributeOperands{});

    rewriter.createBlock(&distOp.getRegion());
    return distOp;
  }

  void cloneFIRRegionToOMP(mlir::ConversionPatternRewriter &rewriter,
                           mlir::Region &firRegion,
                           mlir::Region &ompRegion) const {
    if (!firRegion.empty()) {
      rewriter.cloneRegionBefore(firRegion, ompRegion, ompRegion.begin());
      auto firYield =
          mlir::cast<fir::YieldOp>(ompRegion.back().getTerminator());
      rewriter.setInsertionPoint(firYield);
      mlir::omp::YieldOp::create(rewriter, firYield.getLoc(),
                                 firYield.getOperands());
      rewriter.eraseOp(firYield);
    }
  }

  /// Generate bodies of OpenMP privatizers by cloning the bodies of FIR
  /// privatizers.
  ///
  /// For both LOCAL and LOCAL_INIT variables, this creates an omp.private op
  /// with DataSharingClauseType::Private and clones the init and dealloc
  /// regions. The copy_region is NOT cloned into omp.private for LOCAL_INIT
  /// because omp.private copy_region fires once per thread (firstprivate
  /// semantics), but LOCAL_INIT requires per-iteration initialization. Instead,
  /// LOCAL_INIT copy info is recorded in \p localInitCopies for later inlining
  /// into the omp.loop_nest body by the caller.
  ///
  /// \param [in] rewriter - used to drive IR generation for privatizers.
  /// \param [in] mapper - value mapping from FIR to OpenMP constructs.
  /// \param [in] loop - FIR loop to convert its localizers.
  ///
  /// \param [out] privateClauseOps - OpenMP privatizers to gen their bodies.
  /// \param [out] localInitCopies - info for LOCAL_INIT variables that need
  ///   per-iteration copy inlining. Populated here, consumed after block arg
  ///   remapping in matchAndRewrite().
  /// \param [in] ctx - the emission context of the loop; decides whether
  ///   \p loop's local variables must be remapped to device values.
  void genPrivatizers(
      mlir::ConversionPatternRewriter &rewriter, mlir::IRMapping &mapper,
      fir::DoConcurrentLoopOp loop,
      mlir::omp::PrivateClauseOps &privateClauseOps,
      llvm::SmallVectorImpl<looputils::LocalInitCopyInfo> &localInitCopies,
      EmissionContext ctx) const {
    // For `local` and `local_init` operands, emit corresponding `private`
    // clauses and attach these clauses to the workshare loop (host) or
    // parallel op (device).
    if (!loop.getLocalVars().empty()) {
      // Track the index into privateClauseOps.privateVars so we can later
      // resolve it to the wsloop/parallel block arg for LOCAL_INIT inlining.
      unsigned privateVarIdx = 0;

      for (auto [var, sym, arg] : llvm::zip_equal(
               loop.getLocalVars(),
               loop.getLocalSymsAttr().getAsRange<mlir::SymbolRefAttr>(),
               loop.getRegionLocalArgs())) {
        auto localizer = moduleSymbolTable.lookup<fir::LocalitySpecifierOp>(
            sym.getLeafReference());

        // Both LOCAL and LOCAL_INIT get the same omp.private {type = private}
        // privatizer with init + dealloc regions (no copy_region). This gives
        // each thread its own storage.
        mlir::OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointAfter(localizer);

        auto privatizer = mlir::omp::PrivateClauseOp::create(
            rewriter, localizer.getLoc(), sym.getLeafReference().str() + ".omp",
            /*sym_visibility=*/nullptr, localizer.getTypeAttr().getValue(),
            mlir::omp::DataSharingClauseType::Private);

        cloneFIRRegionToOMP(rewriter, localizer.getInitRegion(),
                            privatizer.getInitRegion());
        cloneFIRRegionToOMP(rewriter, localizer.getDeallocRegion(),
                            privatizer.getDeallocRegion());

        moduleSymbolTable.insert(privatizer);

        // When the loop was moved into a new (IsolatedFromAbove) target
        // region, use the mapped (device-side) value. Otherwise use the raw
        // value, which is still visible because omp.parallel is not
        // IsolatedFromAbove.
        mlir::Value actualVar = remapsLiveIns(ctx) ? mapper.lookup(var) : var;
        privateClauseOps.privateVars.push_back(actualVar);
        privateClauseOps.privateSyms.push_back(
            mlir::SymbolRefAttr::get(privatizer));

        // For LOCAL_INIT, record the info needed for per-iteration copy
        // inlining. The copy_region on the fir.local op will be inlined at
        // the top of the omp.loop_nest body later in matchAndRewrite(), after
        // block arg remapping has established the final SSA values.
        if (localizer.getLocalitySpecifierType() ==
            fir::LocalitySpecifierType::LocalInit) {
          localInitCopies.push_back({/*localizer=*/localizer,
                                     /*originalVar=*/actualVar,
                                     /*privateVarIdx=*/privateVarIdx});
        }

        ++privateVarIdx;
      }
    }
  }

  /// Generate `omp.declare_reduction` ops for \p loop's `reduce` operands
  /// (cloning the bodies of the corresponding `fir.declare_reduction` ops, or
  /// reusing an already converted one) and append the reduction clause
  /// operands to \p reductionClauseOps. \p ctx decides whether the reduced
  /// variables must be remapped to device values first.
  void genReductions(mlir::ConversionPatternRewriter &rewriter,
                     mlir::IRMapping &mapper, fir::DoConcurrentLoopOp loop,
                     mlir::omp::ReductionClauseOps &reductionClauseOps,
                     EmissionContext ctx) const {
    if (!loop.getReduceVars().empty()) {
      for (auto [var, byRef, sym, arg] : llvm::zip_equal(
               loop.getReduceVars(), loop.getReduceByrefAttr().asArrayRef(),
               loop.getReduceSymsAttr().getAsRange<mlir::SymbolRefAttr>(),
               loop.getRegionReduceArgs())) {
        auto firReducer = moduleSymbolTable.lookup<fir::DeclareReductionOp>(
            sym.getLeafReference());

        mlir::OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointAfter(firReducer);
        std::string ompReducerName = sym.getLeafReference().str() + ".omp";

        auto ompReducer =
            moduleSymbolTable.lookup<mlir::omp::DeclareReductionOp>(
                rewriter.getStringAttr(ompReducerName));

        if (!ompReducer) {
          ompReducer = mlir::omp::DeclareReductionOp::create(
              rewriter, firReducer.getLoc(), ompReducerName,
              /*sym_visibility=*/nullptr, firReducer.getTypeAttr().getValue(),
              firReducer.getByrefElementTypeAttr());

          cloneFIRRegionToOMP(rewriter, firReducer.getAllocRegion(),
                              ompReducer.getAllocRegion());
          cloneFIRRegionToOMP(rewriter, firReducer.getInitializerRegion(),
                              ompReducer.getInitializerRegion());
          cloneFIRRegionToOMP(rewriter, firReducer.getReductionRegion(),
                              ompReducer.getReductionRegion());
          cloneFIRRegionToOMP(rewriter, firReducer.getAtomicReductionRegion(),
                              ompReducer.getAtomicReductionRegion());
          cloneFIRRegionToOMP(rewriter, firReducer.getCleanupRegion(),
                              ompReducer.getCleanupRegion());
          moduleSymbolTable.insert(ompReducer);
        }

        // Which SSA value is reduced into depends on what was created before
        // this clause:
        //   - Host / ParallelInUserTarget: nothing remaps `var`, use it as is.
        //   - NewDeviceTarget, teams clause: `var` was mapped to the new
        //     target's block argument by genTargetOp.
        //   - NewDeviceTarget / TeamsInUserTarget, wsloop clause: genTeamsOp
        //     mapped `var` to the omp.teams reduction block argument, so the
        //     worksharing loop reduces into the per-team private copy, which
        //     the teams reduction then combines.
        // `lookupOrDefault` covers all cases; when the loop was moved into a
        // new target region a mapping must exist.
        assert((!remapsLiveIns(ctx) || mapper.contains(var)) &&
               "reduction variable not mapped into the new target region");
        reductionClauseOps.reductionVars.push_back(mapper.lookupOrDefault(var));
        reductionClauseOps.reductionByref.push_back(byRef);
        reductionClauseOps.reductionSyms.push_back(
            mlir::SymbolRefAttr::get(ompReducer));
      }
    }
  }

  /// The emission decision for every loop, made before the conversion started
  /// (computeEmissionContexts). All code generation is driven by these
  /// decisions; the user's `map-to` request is only read when they are made.
  const EmissionContextMap &emissionContexts;
  llvm::DenseSet<fir::DoConcurrentOp> &concurrentLoopsToSkip;
  mlir::SymbolTable &moduleSymbolTable;
};

/// A listener that forwards notifyOperationErased to the given callback.
struct CallbackListener : public mlir::RewriterBase::Listener {
  CallbackListener(std::function<void(mlir::Operation *op)> onOperationErased)
      : onOperationErased(onOperationErased) {}

  void notifyOperationErased(mlir::Operation *op) override {
    onOperationErased(op);
  }

  std::function<void(mlir::Operation *op)> onOperationErased;
};

class DoConcurrentConversionPass
    : public flangomp::impl::DoConcurrentConversionPassBase<
          DoConcurrentConversionPass> {
public:
  DoConcurrentConversionPass() = default;

  DoConcurrentConversionPass(
      const flangomp::DoConcurrentConversionPassOptions &options)
      : DoConcurrentConversionPassBase(options) {}

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext *context = &getContext();
    mlir::SymbolTable moduleSymbolTable(module);

    if (mapTo != flangomp::DoConcurrentMappingKind::DCMK_Host &&
        mapTo != flangomp::DoConcurrentMappingKind::DCMK_Device) {
      mlir::emitWarning(mlir::UnknownLoc::get(context),
                        "DoConcurrentConversionPass: invalid `map-to` value. "
                        "Valid values are: `host` or `device`");
      return;
    }

    // Decide, for every loop, which construct nest to emit, while the module
    // is still unchanged (see computeEmissionContexts). The conversion below
    // only looks the decisions up.
    const EmissionContextMap emissionContexts = computeEmissionContexts(
        module, mapTo == flangomp::DoConcurrentMappingKind::DCMK_Device);

    llvm::DenseSet<fir::DoConcurrentOp> concurrentLoopsToSkip;
    CallbackListener callbackListener([&](mlir::Operation *op) {
      if (auto loop = mlir::dyn_cast<fir::DoConcurrentOp>(op))
        concurrentLoopsToSkip.erase(loop);
    });
    mlir::RewritePatternSet patterns(context);
    patterns.insert<DoConcurrentConversion>(
        context, emissionContexts, concurrentLoopsToSkip, moduleSymbolTable);
    mlir::ConversionTarget target(*context);
    target.addDynamicallyLegalOp<fir::DoConcurrentOp>(
        [&](fir::DoConcurrentOp op) {
          return concurrentLoopsToSkip.contains(op);
        });
    target.markUnknownOpDynamicallyLegal(
        [](mlir::Operation *) { return true; });

    mlir::ConversionConfig config;
    config.allowPatternRollback = false;
    config.listener = &callbackListener;
    if (mlir::failed(mlir::applyFullConversion(module, target,
                                               std::move(patterns), config))) {
      signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
flangomp::createDoConcurrentConversionPass(bool mapToDevice) {
  DoConcurrentConversionPassOptions options;
  options.mapTo = mapToDevice ? flangomp::DoConcurrentMappingKind::DCMK_Device
                              : flangomp::DoConcurrentMappingKind::DCMK_Host;

  return std::make_unique<DoConcurrentConversionPass>(options);
}
