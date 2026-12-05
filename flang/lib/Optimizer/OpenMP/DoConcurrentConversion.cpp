//===- DoConcurrentConversion.cpp -- map `DO CONCURRENT` to OpenMP loops --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Builder/DirectivesCommon.h"
#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Builder/HLFIRTools.h"
#include "flang/Optimizer/Builder/Todo.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIROpsSupport.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/OpenMP/Passes.h"
#include "flang/Optimizer/OpenMP/Utils.h"
#include "flang/Optimizer/Support/InternalNames.h"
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

namespace flangomp {
#define GEN_PASS_DEF_DOCONCURRENTCONVERSIONPASS
#include "flang/Optimizer/OpenMP/Passes.h.inc"
} // namespace flangomp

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

  /// The host (original) variable that the copy reads from. On the host path,
  /// this is the raw SSA value from the function scope. On the device path,
  /// this is the device-mapped value obtained via mapper.lookup().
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

/// Returns true if \p value is an integer constant, possibly wrapped in
/// `fir.convert` ops.
static bool isIntConstant(mlir::Value value) {
  while (auto convertOp = value.getDefiningOp<fir::ConvertOp>())
    value = convertOp.getValue();
  return fir::getIntIfConstant(value).has_value();
}

class DoConcurrentConversion
    : public mlir::OpConversionPattern<fir::DoConcurrentOp> {
private:
  struct TargetDeclareShapeCreationInfo {
    // Note: We use `std::vector` (rather than `llvm::SmallVector` as usual) to
    // interface more easily `ShapeShiftOp::getOrigins()` which returns
    // `std::vector`.
    std::vector<mlir::Value> startIndices;
    std::vector<mlir::Value> extents;

    TargetDeclareShapeCreationInfo(mlir::Value liveIn) {
      mlir::Value shape = nullptr;
      mlir::Operation *liveInDefiningOp = liveIn.getDefiningOp();
      auto declareOp =
          mlir::dyn_cast_if_present<hlfir::DeclareOp>(liveInDefiningOp);

      if (declareOp != nullptr)
        shape = declareOp.getShape();

      if (!shape)
        return;

      mlir::Operation *shapeDefOp = shape.getDefiningOp();

      if (auto shapeOp = mlir::dyn_cast_if_present<fir::ShapeOp>(shapeDefOp)) {
        extents.assign(shapeOp.getExtents().begin(),
                       shapeOp.getExtents().end());
      } else if (auto shapeShiftOp =
                     mlir::dyn_cast_if_present<fir::ShapeShiftOp>(shapeDefOp)) {
        startIndices = shapeShiftOp.getOrigins();
        extents = shapeShiftOp.getExtents();
      } else if (auto shiftOp =
                     mlir::dyn_cast_if_present<fir::ShiftOp>(shapeDefOp)) {
        startIndices.assign(shiftOp.getOrigins().begin(),
                            shiftOp.getOrigins().end());
      }
    }

    bool isShapedValue() const {
      return !extents.empty() || !startIndices.empty();
    }
    bool isShapeShiftedValue() const {
      return !startIndices.empty() && !extents.empty();
    }
    bool isShiftedValue() const {
      return !startIndices.empty() && extents.empty();
    }
  };

  using LiveInShapeInfoMap =
      llvm::DenseMap<mlir::Value, TargetDeclareShapeCreationInfo>;

public:
  using mlir::OpConversionPattern<fir::DoConcurrentOp>::OpConversionPattern;

  DoConcurrentConversion(
      mlir::MLIRContext *context, bool mapToDevice,
      llvm::DenseSet<fir::DoConcurrentOp> &concurrentLoopsToSkip,
      mlir::SymbolTable &moduleSymbolTable)
      : OpConversionPattern(context), mapToDevice(mapToDevice),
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

    mlir::omp::TargetOp targetOp;
    mlir::omp::LoopNestOperands loopNestClauseOps;

    mlir::IRMapping mapper;

    if (mapToDevice) {
      mlir::ModuleOp module = doLoop->getParentOfType<mlir::ModuleOp>();
      bool isTargetDevice =
          llvm::cast<mlir::omp::OffloadModuleInterface>(*module)
              .getIsTargetDevice();

      mlir::omp::TargetExtOperands targetClauseOps;
      genLoopNestClauseOps(doLoop.getLoc(), rewriter, loop, ivInfos,
                           loopNestClauseOps,
                           isTargetDevice ? nullptr : &targetClauseOps);

      LiveInShapeInfoMap liveInShapeInfoMap;
      fir::FirOpBuilder builder(
          rewriter,
          fir::getKindMapping(doLoop->getParentOfType<mlir::ModuleOp>()));

      for (mlir::Value liveIn : loopNestLiveIns) {
        bool isReductionVar = llvm::find(loop.getReduceVars(), liveIn) !=
                              loop.getReduceVars().end();
        targetClauseOps.mapVars.push_back(
            genMapInfoOpForLiveIn(builder, liveIn, isReductionVar));
        liveInShapeInfoMap.insert(
            {liveIn, TargetDeclareShapeCreationInfo(liveIn)});
      }

      targetClauseOps.kernelType = mlir::omp::TargetExecModeAttr::get(
          rewriter.getContext(), mlir::omp::TargetExecMode::spmd);
      targetOp =
          genTargetOp(doLoop.getLoc(), rewriter, mapper, loopNestLiveIns,
                      targetClauseOps, loopNestClauseOps, liveInShapeInfoMap);
      auto teamsOp = genTeamsOp(rewriter, loop, mapper);
      targetOp.setCombined(true);
      teamsOp.setCombined(true);
    }

    // Collects info about LOCAL_INIT variables that need per-iteration copy
    // inlining. Populated by genPrivatizers() (called from genParallelOp on the
    // device path, or from genWsLoopOp on the host path). Consumed below after
    // block arg remapping to inline the copy_region into omp.loop_nest.
    llvm::SmallVector<looputils::LocalInitCopyInfo> localInitCopies;

    mlir::omp::ParallelOp parallelOp =
        genParallelOp(rewriter, loop, ivInfos, mapper, localInitCopies);

    // Only set as composite when part of `distribute parallel do`, and only set
    // as combined when part of `parallel do`.
    parallelOp.setComposite(mapToDevice);
    parallelOp.setCombined(!mapToDevice);

    if (!mapToDevice)
      genLoopNestClauseOps(doLoop.getLoc(), rewriter, loop, ivInfos,
                           loopNestClauseOps);

    for (mlir::Value local : locals)
      looputils::localizeLoopLocalValue(local, parallelOp.getRegion(),
                                        rewriter);

    if (mapToDevice)
      genDistributeOp(doLoop.getLoc(), rewriter).setComposite(/*val=*/true);

    auto [loopNestOp, wsLoopOp] =
        genWsLoopOp(rewriter, loop, mapper, loopNestClauseOps,
                    /*isComposite=*/mapToDevice, localInitCopies);

    // `local` region arguments are transferred/cloned from the `do concurrent`
    // loop to the loopnest op when the region is cloned above. Instead, these
    // region arguments should be on the workshare loop's region.
    if (mapToDevice) {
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
        // Resolve the private block arg. On the device path, privates are on
        // omp.parallel; on the host path, they are on omp.wsloop.
        //
        // We use BlockArgOpenMPOpInterface::getPrivateBlockArgs() rather than
        // raw getRegion().getArgument(idx) because the block arg layout
        // depends on which clause types are present. The layout order is:
        //   hasDeviceAddr, hostEval, inReduction, map, private, reduction, ...
        // Using getPrivateBlockArgs() correctly accounts for any preceding
        // clause block args, making the indexing robust if new clause types
        // are added to the op in the future.
        mlir::Operation *privArgOwner =
            mapToDevice ? parallelOp.getOperation() : wsLoopOp.getOperation();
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
    llvm::SmallVector<mlir::Operation *> opsToMove;
    for (mlir::Operation &op : llvm::drop_end(doLoop))
      opsToMove.push_back(&op);

    mlir::Block *allocBlock = builder.getAllocaBlock();

    for (mlir::Operation *op : llvm::reverse(opsToMove)) {
      rewriter.moveOpBefore(op, allocBlock, allocBlock->begin());
    }

    // Mark `unordered` loops that are not perfectly nested to be skipped from
    // the legality check of the `ConversionTarget` since we are not interested
    // in mapping them to OpenMP.
    loopNestOp->walk([&](fir::DoConcurrentOp doLoop) {
      concurrentLoopsToSkip.insert(doLoop);
    });

    rewriter.eraseOp(doLoop);

    return mlir::success();
  }

private:
  mlir::omp::ParallelOp genParallelOp(
      mlir::ConversionPatternRewriter &rewriter, fir::DoConcurrentLoopOp loop,
      looputils::InductionVariableInfos &ivInfos, mlir::IRMapping &mapper,
      llvm::SmallVectorImpl<looputils::LocalInitCopyInfo> &localInitCopies)
      const {
    mlir::omp::ParallelOperands parallelOps;

    // On the device path, private variables are attached to omp.parallel
    // (not omp.wsloop). genPrivatizers populates localInitCopies for any
    // LOCAL_INIT variables encountered.
    if (mapToDevice)
      genPrivatizers(rewriter, mapper, loop, parallelOps, localInitCopies);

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
      const looputils::InductionVariableInfos &ivInfos,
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
      // the threads busy.
      if (!mapToDevice && numLoops > 1 &&
          !looputils::hasFewOuterIterations(loop) &&
          looputils::isInnermostLoopVectorizable(loop, ivInfos))
        return numLoops - 1;
      return numLoops;
    };

    loopNestClauseOps.collapseNumLoops =
        rewriter.getI64IntegerAttr(computeNumCollapse());
  }

  std::pair<mlir::omp::LoopNestOp, mlir::omp::WsloopOp>
  genWsLoopOp(mlir::ConversionPatternRewriter &rewriter,
              fir::DoConcurrentLoopOp loop, mlir::IRMapping &mapper,
              const mlir::omp::LoopNestOperands &clauseOps, bool isComposite,
              llvm::SmallVectorImpl<looputils::LocalInitCopyInfo>
                  &localInitCopies) const {
    mlir::omp::WsloopOperands wsloopClauseOps;
    // On the host path, private variables are attached to omp.wsloop
    // (not omp.parallel). genPrivatizers populates localInitCopies for any
    // LOCAL_INIT variables encountered.
    if (!mapToDevice)
      genPrivatizers(rewriter, mapper, loop, wsloopClauseOps, localInitCopies);

    genReductions(rewriter, mapper, loop, wsloopClauseOps);

    auto wsloopOp =
        mlir::omp::WsloopOp::create(rewriter, loop.getLoc(), wsloopClauseOps);
    wsloopOp.setComposite(isComposite);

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

  void genBoundsOps(fir::FirOpBuilder &builder, mlir::Value liveIn,
                    mlir::Value rawAddr,
                    llvm::SmallVectorImpl<mlir::Value> &boundsOps) const {
    fir::ExtendedValue extVal =
        hlfir::translateToExtendedValue(rawAddr.getLoc(), builder,
                                        hlfir::Entity{liveIn},
                                        /*contiguousHint=*/
                                        true)
            .first;
    fir::factory::AddrAndBoundsInfo info = fir::factory::getDataOperandBaseAddr(
        builder, rawAddr, /*isOptional=*/false, rawAddr.getLoc());
    boundsOps = fir::factory::genImplicitBoundsOps<mlir::omp::MapBoundsOp,
                                                   mlir::omp::MapBoundsType>(
        builder, info, extVal,
        /*dataExvIsAssumedSize=*/false, rawAddr.getLoc());
  }

  static bool recordHasAllocatableMember(fir::RecordType recordType) {
    for (auto [fieldName, fieldType] : recordType.getTypeList()) {
      if (fir::isPointerType(fir::unwrapRefType(fieldType)))
        continue;

      if (fir::isAllocatableType(fieldType))
        return true;

      if (auto nestedRec = mlir::dyn_cast<fir::RecordType>(
              fir::getFortranElementType(fieldType)))
        if (recordHasAllocatableMember(nestedRec))
          return true;
    }

    return false;
  }

  mlir::omp::MapInfoOp
  genMapInfoOpForLiveIn(fir::FirOpBuilder &builder, mlir::Value liveIn,
                        bool isReductionVar = false) const {
    mlir::Value rawAddr = liveIn;
    llvm::StringRef name;

    mlir::Operation *liveInDefiningOp = liveIn.getDefiningOp();
    auto declareOp =
        mlir::dyn_cast_if_present<hlfir::DeclareOp>(liveInDefiningOp);

    if (declareOp != nullptr) {
      // Use the raw address to avoid unboxing `fir.box` values whenever
      // possible. Put differently, if we have access to the direct value memory
      // reference/address, we use it.
      rawAddr = declareOp.getOriginalBase();
      name = declareOp.getUniqName();
    }

    if (!llvm::isa<mlir::omp::PointerLikeType>(rawAddr.getType())) {
      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointAfter(liveInDefiningOp);
      auto copyVal = builder.createTemporary(liveIn.getLoc(), liveIn.getType());
      builder.createStoreWithConvert(copyVal.getLoc(), liveIn, copyVal);
      rawAddr = copyVal;
    }

    mlir::Type liveInType = liveIn.getType();
    mlir::Type eleType = liveInType;
    if (auto refType = mlir::dyn_cast<fir::ReferenceType>(liveInType))
      eleType = refType.getElementType();

    mlir::omp::ClauseMapFlags mapFlag = mlir::omp::ClauseMapFlags::implicit;
    mlir::omp::VariableCaptureKind captureKind =
        mlir::omp::VariableCaptureKind::ByRef;

    if (isReductionVar) {
      mapFlag |= mlir::omp::ClauseMapFlags::to;
      mapFlag |= mlir::omp::ClauseMapFlags::from;
    } else if (fir::isa_trivial(eleType) || fir::isa_char(eleType)) {
      captureKind = mlir::omp::VariableCaptureKind::ByCopy;
    } else if (!fir::isa_builtin_cptr_type(eleType)) {
      mapFlag |= mlir::omp::ClauseMapFlags::to;
      mapFlag |= mlir::omp::ClauseMapFlags::from;
    }

    llvm::SmallVector<mlir::Value> boundsOps;
    genBoundsOps(builder, liveIn, rawAddr, boundsOps);

    fir::RecordType recordType = mlir::dyn_cast<fir::RecordType>(
        fir::getDerivedType(fir::unwrapRefType(eleType)));

    bool requiresImplicitMapper =
        recordType && recordHasAllocatableMember(recordType);

    mlir::FlatSymbolRefAttr mapperId;
    if (requiresImplicitMapper) {
      std::string mapperIdName =
          Fortran::utils::openmp::getCanonicalDefaultDeclareMapperName(
              recordType);
      mapperId = Fortran::utils::openmp::getOrGenImplicitDefaultDeclareMapper(
          builder, liveIn.getLoc(), recordType, mapperIdName);
    }

    return Fortran::utils::openmp::createMapInfoOp(
        builder, liveIn.getLoc(), rawAddr,
        /*varPtrPtr=*/{}, name.str(), boundsOps,
        /*members=*/{},
        /*membersIndex=*/mlir::ArrayAttr{}, mapFlag, captureKind,
        rawAddr.getType(), /*partialMap=*/false, mapperId);
  }

  mlir::omp::TargetOp
  genTargetOp(mlir::Location loc, mlir::ConversionPatternRewriter &rewriter,
              mlir::IRMapping &mapper, llvm::ArrayRef<mlir::Value> mappedVars,
              mlir::omp::TargetExtOperands &clauseOps,
              mlir::omp::LoopNestOperands &loopNestClauseOps,
              const LiveInShapeInfoMap &liveInShapeInfoMap) const {
    auto targetOp = mlir::omp::TargetOp::create(rewriter, loc, clauseOps);
    auto argIface = llvm::cast<mlir::omp::BlockArgOpenMPOpInterface>(*targetOp);

    mlir::Region &region = targetOp.getRegion();

    llvm::SmallVector<mlir::Type> regionArgTypes;
    llvm::SmallVector<mlir::Location> regionArgLocs;

    for (auto var : llvm::concat<const mlir::Value>(clauseOps.hostEvalVars,
                                                    clauseOps.mapVars)) {
      regionArgTypes.push_back(var.getType());
      regionArgLocs.push_back(var.getLoc());
    }

    rewriter.createBlock(&region, {}, regionArgTypes, regionArgLocs);
    fir::FirOpBuilder builder(
        rewriter,
        fir::getKindMapping(targetOp->getParentOfType<mlir::ModuleOp>()));

    // Within the loop, it is possible that we discover other values that need
    // to be mapped to the target region (the shape info values for arrays, for
    // example). Therefore, the map block args might be extended and resized.
    // Hence, we invoke `argIface.getMapBlockArgs()` every iteration to make
    // sure we access the proper vector of data.
    int idx = 0;
    for (auto [mapInfoOp, mappedVar] :
         llvm::zip_equal(clauseOps.mapVars, mappedVars)) {
      auto miOp = mlir::cast<mlir::omp::MapInfoOp>(mapInfoOp.getDefiningOp());
      hlfir::DeclareOp liveInDeclare =
          genLiveInDeclare(builder, targetOp, argIface.getMapBlockArgs()[idx],
                           miOp, liveInShapeInfoMap.at(mappedVar));
      ++idx;

      // If `mappedVar.getDefiningOp()` is a `fir::BoxAddrOp`, we probably
      // need to "unpack" the box by getting the defining op of it's value.
      // However, we did not hit this case in reality yet so leaving it as a
      // todo for now.
      if (mlir::isa<fir::BoxAddrOp>(mappedVar.getDefiningOp()))
        TODO(mappedVar.getLoc(),
             "Mapped variabled defined by `BoxAddrOp` are not supported yet");

      auto mapHostValueToDevice = [&](mlir::Value hostValue,
                                      mlir::Value deviceValue) {
        if (!llvm::isa<mlir::omp::PointerLikeType>(hostValue.getType()))
          mapper.map(hostValue,
                     builder.loadIfRef(hostValue.getLoc(), deviceValue));
        else
          mapper.map(hostValue, deviceValue);
      };

      // Only one result of a host `hlfir.declare` is collected as a live-in,
      // but the loop may use both, so map both regardless of which one it is.
      if (auto origDeclareOp = mlir::dyn_cast_if_present<hlfir::DeclareOp>(
              mappedVar.getDefiningOp())) {
        mapHostValueToDevice(origDeclareOp.getOriginalBase(),
                             liveInDeclare.getOriginalBase());
        mapHostValueToDevice(origDeclareOp.getBase(), liveInDeclare.getBase());
      } else {
        mapHostValueToDevice(mappedVar, liveInDeclare.getOriginalBase());
      }
    }

    for (auto [arg, hostEval] : llvm::zip_equal(argIface.getHostEvalBlockArgs(),
                                                clauseOps.hostEvalVars))
      mapper.map(hostEval, arg);

    for (unsigned i = 0; i < loopNestClauseOps.loopLowerBounds.size(); ++i) {
      loopNestClauseOps.loopLowerBounds[i] =
          mapper.lookup(loopNestClauseOps.loopLowerBounds[i]);
      loopNestClauseOps.loopUpperBounds[i] =
          mapper.lookup(loopNestClauseOps.loopUpperBounds[i]);
      loopNestClauseOps.loopSteps[i] =
          mapper.lookup(loopNestClauseOps.loopSteps[i]);
    }

    // Check if cloning the bounds introduced any dependency on the outer
    // region. If so, then either clone them as well if they are
    // MemoryEffectFree, or else copy them to a new temporary and add them to
    // the map and block_argument lists and replace their uses with the new
    // temporary.
    Fortran::utils::openmp::cloneOrMapRegionOutsiders(builder, targetOp);
    rewriter.setInsertionPoint(
        mlir::omp::TerminatorOp::create(rewriter, targetOp.getLoc()));

    return targetOp;
  }

  hlfir::DeclareOp genLiveInDeclare(
      fir::FirOpBuilder &builder, mlir::omp::TargetOp targetOp,
      mlir::Value liveInArg, mlir::omp::MapInfoOp liveInMapInfoOp,
      const TargetDeclareShapeCreationInfo &targetShapeCreationInfo) const {
    mlir::Type liveInType = liveInArg.getType();
    std::string liveInName = liveInMapInfoOp.getName().has_value()
                                 ? liveInMapInfoOp.getName().value().str()
                                 : std::string("");
    if (fir::isa_ref_type(liveInType))
      liveInType = fir::unwrapRefType(liveInType);

    // Constants are left for `cloneOrMapRegionOutsiders` to rematerialize
    // inside the target region instead of being mapped through a temporary.
    auto mapShapeValue = [&](mlir::Value value, llvm::StringRef kind,
                             size_t dim) -> mlir::Value {
      if (isIntConstant(value))
        return value;
      return Fortran::utils::openmp::mapTemporaryValue(
          builder, targetOp, value,
          liveInName + "." + kind.str() + ".dim" + std::to_string(dim));
    };

    if (targetShapeCreationInfo.isShiftedValue()) {
      // A `fir.shift` is only valid on a box value. Box live-ins are mapped
      // through a temporary, so load the box before re-declaring it.
      assert(fir::isa_ref_type(liveInArg.getType()) &&
             "expected a box live-in mapped through a temporary");
      mlir::Value box =
          fir::LoadOp::create(builder, liveInArg.getLoc(), liveInArg);
      llvm::SmallVector<mlir::Value> origins;
      for (auto [idx, startIndex] :
           llvm::enumerate(targetShapeCreationInfo.startIndices))
        origins.push_back(mapShapeValue(startIndex, "start_idx", idx));
      auto shiftType =
          fir::ShiftType::get(builder.getContext(), origins.size());
      mlir::Value shift =
          fir::ShiftOp::create(builder, liveInArg.getLoc(), shiftType, origins);
      return hlfir::DeclareOp::create(builder, liveInArg.getLoc(), box,
                                      liveInName, shift);
    }

    mlir::Value shape = [&]() -> mlir::Value {
      if (!targetShapeCreationInfo.isShapedValue())
        return {};

      if (targetShapeCreationInfo.isShapeShiftedValue()) {
        llvm::SmallVector<mlir::Value> shapeShiftOperands;

        size_t shapeIdx = 0;
        for (auto [startIndex, extent] :
             llvm::zip_equal(targetShapeCreationInfo.startIndices,
                             targetShapeCreationInfo.extents)) {
          shapeShiftOperands.push_back(
              mapShapeValue(startIndex, "start_idx", shapeIdx));
          shapeShiftOperands.push_back(
              mapShapeValue(extent, "extent", shapeIdx));
          ++shapeIdx;
        }

        auto shapeShiftType = fir::ShapeShiftType::get(
            builder.getContext(), shapeShiftOperands.size() / 2);
        return fir::ShapeShiftOp::create(builder, liveInArg.getLoc(),
                                         shapeShiftType, shapeShiftOperands);
      }

      llvm::SmallVector<mlir::Value> shapeOperands;
      size_t shapeIdx = 0;
      for (auto extent : targetShapeCreationInfo.extents) {
        shapeOperands.push_back(mapShapeValue(extent, "extent", shapeIdx));
        ++shapeIdx;
      }

      return fir::ShapeOp::create(builder, liveInArg.getLoc(), shapeOperands);
    }();

    return hlfir::DeclareOp::create(builder, liveInArg.getLoc(), liveInArg,
                                    liveInName, shape);
  }

  mlir::omp::TeamsOp genTeamsOp(mlir::ConversionPatternRewriter &rewriter,
                                fir::DoConcurrentLoopOp loop,
                                mlir::IRMapping &mapper) const {
    mlir::omp::TeamsOperands teamsOps;
    genReductions(rewriter, mapper, loop, teamsOps);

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
  void genPrivatizers(mlir::ConversionPatternRewriter &rewriter,
                      mlir::IRMapping &mapper, fir::DoConcurrentLoopOp loop,
                      mlir::omp::PrivateClauseOps &privateClauseOps,
                      llvm::SmallVectorImpl<looputils::LocalInitCopyInfo>
                          &localInitCopies) const {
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

        // On the device path, use the mapped (device-side) value. On the host
        // path, use the raw value since omp.parallel is not IsolatedFromAbove.
        mlir::Value actualVar = mapToDevice ? mapper.lookup(var) : var;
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

  void genReductions(mlir::ConversionPatternRewriter &rewriter,
                     mlir::IRMapping &mapper, fir::DoConcurrentLoopOp loop,
                     mlir::omp::ReductionClauseOps &reductionClauseOps) const {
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

        reductionClauseOps.reductionVars.push_back(
            mapToDevice ? mapper.lookup(var) : var);
        reductionClauseOps.reductionByref.push_back(byRef);
        reductionClauseOps.reductionSyms.push_back(
            mlir::SymbolRefAttr::get(ompReducer));
      }
    }
  }

  bool mapToDevice;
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

/// Warns about pure procedures that are reachable from a `do concurrent` loop
/// mapped to the device, but are only declared in this translation unit and
/// have no `declare target` information. Implicit `declare target` only
/// applies to procedures defined in the same translation unit, so no device
/// version of these procedures is emitted unless the user marks them
/// `declare target` where they are defined.
static void
warnAboutCalleesWithoutDeviceVersion(mlir::ModuleOp module,
                                     mlir::SymbolTable &moduleSymbolTable) {
  llvm::SmallPtrSet<mlir::Operation *, 16> visitedCallees;
  llvm::SmallVector<mlir::Operation *> worklist;
  module.walk([&](fir::DoConcurrentOp loop) { worklist.push_back(loop); });

  while (!worklist.empty()) {
    mlir::Operation *op = worklist.pop_back_val();
    op->walk([&](fir::CallOp callOp) {
      mlir::SymbolRefAttr callee = callOp.getCalleeAttr();
      if (!callee)
        return;

      auto funcOp = moduleSymbolTable.lookup<mlir::func::FuncOp>(
          callee.getRootReference());
      if (!funcOp || !visitedCallees.insert(funcOp).second)
        return;

      if (!funcOp.isExternal()) {
        worklist.push_back(funcOp);
        return;
      }

      if (!fir::hasProcedureAttr<fir::FortranProcedureFlagsEnum::pure>(funcOp))
        return;

      auto declareTargetOp =
          mlir::dyn_cast<mlir::omp::DeclareTargetInterface>(*funcOp);
      if (!declareTargetOp || declareTargetOp.getDeclareTarget())
        return;

      mlir::emitWarning(callOp.getLoc())
          << "'"
          << fir::NameUniquer::deconstruct(funcOp.getSymName()).second.name
          << "' is called from device code generated for a DO CONCURRENT "
             "loop, but it is not defined in this file and is not marked "
             "DECLARE TARGET; add '!$omp declare target' to its definition, or "
             "compile the file defining it with "
             "'-fdo-concurrent-device-pure-procedures', to generate a device "
             "version of it";
    });
  }
}

/// Only pure procedures can be referenced in a `do concurrent` loop, but the
/// loop and the procedure can be in different translation units. Marks every
/// pure procedure defined here as implicitly `declare target`, so that a device
/// version is emitted for device-mapped loops in other translation units.
static void markPureProceduresDeclareTarget(mlir::ModuleOp module) {
  for (auto funcOp : module.getOps<mlir::func::FuncOp>()) {
    if (funcOp.isExternal() ||
        !fir::hasProcedureAttr<fir::FortranProcedureFlagsEnum::pure>(funcOp))
      continue;

    auto declareTargetOp =
        mlir::dyn_cast<mlir::omp::DeclareTargetInterface>(*funcOp);
    if (!declareTargetOp || declareTargetOp.getDeclareTarget())
      continue;

    declareTargetOp.setDeclareTarget(mlir::omp::DeclareTargetDeviceType::any,
                                     mlir::omp::DeclareTargetCaptureClause::to,
                                     /*automap=*/false, /*implicit=*/true);
  }
}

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

    if (mapTo == flangomp::DoConcurrentMappingKind::DCMK_Device) {
      if (devicePureProcedures)
        markPureProceduresDeclareTarget(module);
      else
        warnAboutCalleesWithoutDeviceVersion(module, moduleSymbolTable);
    }

    llvm::DenseSet<fir::DoConcurrentOp> concurrentLoopsToSkip;
    CallbackListener callbackListener([&](mlir::Operation *op) {
      if (auto loop = mlir::dyn_cast<fir::DoConcurrentOp>(op))
        concurrentLoopsToSkip.erase(loop);
    });
    mlir::RewritePatternSet patterns(context);
    patterns.insert<DoConcurrentConversion>(
        context, mapTo == flangomp::DoConcurrentMappingKind::DCMK_Device,
        concurrentLoopsToSkip, moduleSymbolTable);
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
flangomp::createDoConcurrentConversionPass(bool mapToDevice,
                                           bool devicePureProcedures) {
  DoConcurrentConversionPassOptions options;
  options.mapTo = mapToDevice ? flangomp::DoConcurrentMappingKind::DCMK_Device
                              : flangomp::DoConcurrentMappingKind::DCMK_Host;
  options.devicePureProcedures = devicePureProcedures;

  return std::make_unique<DoConcurrentConversionPass>(options);
}
