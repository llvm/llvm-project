//===- StackArrays.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "StackArrays.h"
#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Builder/LowLevelIntrinsics.h"
#include "flang/Optimizer/Dialect/FIRAttr.h"
#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIROpsSupport.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/Dialect/Support/FIRContext.h"
#include "flang/Optimizer/Support/AllocationPolicy.h"
#include "flang/Optimizer/Support/DataLayout.h"
#include "flang/Optimizer/Transforms/Passes.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/DenseAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMCodeGenIntrinsicOps.h"
#include "mlir/Dialect/LLVMIR/LLVMMemoryOps.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>

namespace fir {
#define GEN_PASS_DEF_STACKARRAYS
#include "flang/Optimizer/Transforms/Passes.h.inc"
} // namespace fir

#define DEBUG_TYPE "stack-arrays"

static llvm::cl::opt<std::size_t> maxAllocsPerFunc(
    "stack-arrays-max-allocs",
    llvm::cl::desc("The maximum number of heap allocations to consider in one "
                   "function before skipping (to save compilation time). Set "
                   "to 0 for no limit."),
    llvm::cl::init(1000), llvm::cl::Hidden);

static llvm::cl::opt<bool> emitLifetimeMarkers(
    "stack-arrays-lifetime",
    llvm::cl::desc("Add lifetime markers to generated constant size allocas"),
    llvm::cl::init(false), llvm::cl::Hidden);

namespace {

/// The state of an SSA value at each program point
enum class AllocationState {
  /// This means that the allocation state of a variable cannot be determined
  /// at this program point, e.g. because one route through a conditional freed
  /// the variable and the other route didn't.
  /// This asserts a known-unknown: different from the unknown-unknown of having
  /// no AllocationState stored for a particular SSA value
  Unknown,
  /// Means this SSA value was allocated on the heap in this function and has
  /// now been freed
  Freed,
  /// Means this SSA value was allocated on the heap in this function and is a
  /// candidate for moving to the stack
  Allocated,
};

/// Maps SSA values to their AllocationState at a particular program point.
/// Also caches the insertion points for the new alloca operations
class LatticePoint : public mlir::dataflow::AbstractDenseLattice {
  // Maps all values we are interested in to states
  llvm::SmallDenseMap<mlir::Value, AllocationState, 1> stateMap;

public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LatticePoint)
  using AbstractDenseLattice::AbstractDenseLattice;

  bool operator==(const LatticePoint &rhs) const {
    return stateMap == rhs.stateMap;
  }

  /// Join the lattice accross control-flow edges
  mlir::ChangeResult join(const AbstractDenseLattice &lattice) override;

  void print(llvm::raw_ostream &os) const override;

  /// Clear all modifications
  mlir::ChangeResult reset();

  /// Set the state of an SSA value
  mlir::ChangeResult set(mlir::Value value, AllocationState state);

  /// Set the state of the allocated values satisfying \p predicate to Unknown
  mlir::ChangeResult
  setAllocatedToUnknownIf(llvm::function_ref<bool(mlir::Value)> predicate);

  /// Get fir.allocmem ops which were allocated in this function and always
  /// freed before the function returns, plus whre to insert replacement
  /// fir.alloca ops
  void appendFreedValues(llvm::DenseSet<mlir::Value> &out) const;

  std::optional<AllocationState> get(mlir::Value val) const;
};

class AllocationAnalysis
    : public mlir::dataflow::DenseForwardDataFlowAnalysis<LatticePoint> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AllocationAnalysis)

  AllocationAnalysis(mlir::DataFlowSolver &solver,
                     mlir::DominanceInfo &dominanceInfo)
      : DenseForwardDataFlowAnalysis(solver), dominanceInfo(dominanceInfo) {}

  mlir::LogicalResult visitOperation(mlir::Operation *op,
                                     const LatticePoint &before,
                                     LatticePoint *after) override;

  /// At an entry point, the last modifications of all memory resources are
  /// yet to be determined
  void setToEntryState(LatticePoint *lattice) override;

protected:
  /// Visit control flow operations and decide whether to call visitOperation
  /// to apply the transfer function
  mlir::LogicalResult processOperation(mlir::Operation *op) override;

private:
  mlir::DominanceInfo &dominanceInfo;
};

class StackArraysPass : public fir::impl::StackArraysBase<StackArraysPass> {
public:
  StackArraysPass() = default;
  StackArraysPass(const StackArraysPass &pass);

  llvm::StringRef getDescription() const override;

  void runOnOperation() override;

private:
  Statistic runCount{this, "stackArraysRunCount",
                     "Number of heap allocations moved to the stack"};
};

} // namespace

static void print(llvm::raw_ostream &os, AllocationState state) {
  switch (state) {
  case AllocationState::Unknown:
    os << "Unknown";
    break;
  case AllocationState::Freed:
    os << "Freed";
    break;
  case AllocationState::Allocated:
    os << "Allocated";
    break;
  }
}

/// Join two AllocationStates for the same value coming from different CFG
/// blocks
static AllocationState join(AllocationState lhs, AllocationState rhs) {
  //           | Allocated | Freed     | Unknown
  // ========= | ========= | ========= | =========
  // Allocated | Allocated | Unknown   | Unknown
  // Freed     | Unknown   | Freed     | Unknown
  // Unknown   | Unknown   | Unknown   | Unknown
  if (lhs == rhs)
    return lhs;
  return AllocationState::Unknown;
}

mlir::ChangeResult LatticePoint::join(const AbstractDenseLattice &lattice) {
  const auto &rhs = static_cast<const LatticePoint &>(lattice);
  mlir::ChangeResult changed = mlir::ChangeResult::NoChange;

  // add everything from rhs to map, handling cases where values are in both
  for (const auto &[value, rhsState] : rhs.stateMap) {
    auto it = stateMap.find(value);
    if (it != stateMap.end()) {
      // value is present in both maps
      AllocationState myState = it->second;
      AllocationState newState = ::join(myState, rhsState);
      if (newState != myState) {
        changed = mlir::ChangeResult::Change;
        it->getSecond() = newState;
      }
    } else {
      // value not present in current map: add it
      stateMap.insert({value, rhsState});
      changed = mlir::ChangeResult::Change;
    }
  }

  return changed;
}

void LatticePoint::print(llvm::raw_ostream &os) const {
  for (const auto &[value, state] : stateMap) {
    os << "\n * " << value << ": ";
    ::print(os, state);
  }
}

mlir::ChangeResult LatticePoint::reset() {
  if (stateMap.empty())
    return mlir::ChangeResult::NoChange;
  stateMap.clear();
  return mlir::ChangeResult::Change;
}

mlir::ChangeResult LatticePoint::set(mlir::Value value, AllocationState state) {
  if (stateMap.count(value)) {
    // already in map
    AllocationState &oldState = stateMap[value];
    if (oldState != state) {
      stateMap[value] = state;
      return mlir::ChangeResult::Change;
    }
    return mlir::ChangeResult::NoChange;
  }
  stateMap.insert({value, state});
  return mlir::ChangeResult::Change;
}

mlir::ChangeResult LatticePoint::setAllocatedToUnknownIf(
    llvm::function_ref<bool(mlir::Value)> predicate) {
  mlir::ChangeResult changed = mlir::ChangeResult::NoChange;
  for (auto &[value, state] : stateMap)
    if (state == AllocationState::Allocated && predicate(value)) {
      state = AllocationState::Unknown;
      changed = mlir::ChangeResult::Change;
    }
  return changed;
}

/// Get values which were allocated in this function and always freed before
/// the function returns
void LatticePoint::appendFreedValues(llvm::DenseSet<mlir::Value> &out) const {
  for (auto &[value, state] : stateMap) {
    if (state == AllocationState::Freed)
      out.insert(value);
  }
}

std::optional<AllocationState> LatticePoint::get(mlir::Value val) const {
  auto it = stateMap.find(val);
  if (it == stateMap.end())
    return {};
  return it->second;
}

static mlir::Value lookThroughDeclaresAndConverts(mlir::Value value) {
  while (mlir::Operation *op = value.getDefiningOp()) {
    if (auto declareOp = llvm::dyn_cast<fir::DeclareOp>(op))
      value = declareOp.getMemref();
    else if (auto convertOp = llvm::dyn_cast<fir::ConvertOp>(op))
      value = convertOp->getOperand(0);
    else if (auto noReassoc = llvm::dyn_cast<fir::NoReassocOp>(op))
      value = noReassoc.getVal();
    else if (auto boxAddr = llvm::dyn_cast<fir::BoxAddrOp>(op)) {
      auto box = lookThroughDeclaresAndConverts(boxAddr.getVal());
      if (auto embox = box.getDefiningOp<fir::EmboxCharOp>())
        value = embox.getMemref();
      else
        return value;
    } else
      return value;
  }
  return value;
}

mlir::LogicalResult AllocationAnalysis::visitOperation(
    mlir::Operation *op, const LatticePoint &before, LatticePoint *after) {
  LLVM_DEBUG(llvm::dbgs() << "StackArrays: Visiting operation: " << *op
                          << "\n");
  LLVM_DEBUG(llvm::dbgs() << "--Lattice in: " << before << "\n");

  // propagate before -> after
  mlir::ChangeResult changed = after->join(before);

  if (auto allocmem = mlir::dyn_cast<fir::AllocMemOp>(op)) {
    assert(op->getNumResults() == 1 && "fir.allocmem has one result");
    auto attr = op->getAttrOfType<fir::MustBeHeapAttr>(
        fir::MustBeHeapAttr::getAttrName());
    if (attr && attr.getValue()) {
      LLVM_DEBUG(llvm::dbgs() << "--Found fir.must_be_heap: skipping\n");
      // skip allocation marked not to be moved
      return mlir::success();
    }

    auto retTy = allocmem.getAllocatedType();
    if (!fir::isStackArraysCandidateType(retTy)) {
      LLVM_DEBUG(
          llvm::dbgs()
          << "--Allocation is not for an array or character: skipping\n");
      return mlir::success();
    }

    mlir::Value result = op->getResult(0);
    changed |= after->set(result, AllocationState::Allocated);
  } else if (mlir::isa<fir::FreeMemOp>(op)) {
    assert(op->getNumOperands() == 1 && "fir.freemem has one operand");
    mlir::Value operand = op->getOperand(0);

    // Note: StackArrays is scheduled in the pass pipeline after lowering hlfir
    // to fir. Therefore, we only need to handle `fir::DeclareOp`s. Also look
    // past converts in case the pointer was changed between different pointer
    // types.
    operand = lookThroughDeclaresAndConverts(operand);

    std::optional<AllocationState> operandState = before.get(operand);
    if (operandState && *operandState == AllocationState::Allocated) {
      // don't tag things not allocated in this function as freed, so that we
      // don't think they are candidates for moving to the stack
      changed |= after->set(operand, AllocationState::Freed);
    }
  } else if (auto restore = mlir::dyn_cast<mlir::LLVM::StackRestoreOp>(op)) {
    // The stack storage allocated since the matching llvm.stacksave is
    // reclaimed here. A replacement fir.alloca is created where the
    // fir.allocmem was or earlier, so an allocation that is still live here
    // can only be moved to the stack if it is made before the llvm.stacksave.
    // Lowering frees the temporaries created inside a stacksave/stackrestore
    // pair before the stackrestore, so other cases are simply left on the heap.
    auto save = restore.getPtr().getDefiningOp<mlir::LLVM::StackSaveOp>();
    changed |= after->setAllocatedToUnknownIf([&](mlir::Value value) {
      return !save ||
             !dominanceInfo.properlyDominates(value.getDefiningOp(), save);
    });
  } else if (mlir::isa<fir::ResultOp>(op)) {
    mlir::Operation *parent = op->getParentOp();
    LatticePoint *parentLattice = getLattice(getProgramPointAfter(parent));
    assert(parentLattice);
    mlir::ChangeResult parentChanged = parentLattice->join(*after);
    propagateIfChanged(parentLattice, parentChanged);
  }

  // we pass lattices straight through fir.call because called functions should
  // not deallocate flang-generated array temporaries

  LLVM_DEBUG(llvm::dbgs() << "--Lattice out: " << *after << "\n");
  propagateIfChanged(after, changed);
  return mlir::success();
}

void AllocationAnalysis::setToEntryState(LatticePoint *lattice) {
  propagateIfChanged(lattice, lattice->reset());
}

/// Mostly a copy of AbstractDenseLattice::processOperation - the difference
/// being that call operations are passed through to the transfer function
mlir::LogicalResult AllocationAnalysis::processOperation(mlir::Operation *op) {
  mlir::ProgramPoint *point = getProgramPointAfter(op);
  // If the containing block is not executable, bail out.
  if (op->getBlock() != nullptr &&
      !getOrCreateFor<mlir::dataflow::Executable>(
           point, getProgramPointBefore(op->getBlock()))
           ->isLive())
    return mlir::success();

  // Get the dense lattice to update
  mlir::dataflow::AbstractDenseLattice *after = getLattice(point);

  // If this op implements region control-flow, then control-flow dictates its
  // transfer function.
  if (auto branch = mlir::dyn_cast<mlir::RegionBranchOpInterface>(op)) {
    visitRegionBranchOperation(point, branch, after);
    return mlir::success();
  }

  // pass call operations through to the transfer function

  // Get the dense state before the execution of the op.
  const mlir::dataflow::AbstractDenseLattice *before =
      getLatticeFor(point, getProgramPointBefore(op));

  /// Invoke the operation transfer function
  return visitOperationImpl(op, *before, after);
}

llvm::LogicalResult
fir::StackArraysAnalysisWrapper::analyseFunction(mlir::Operation *func) {
  assert(mlir::isa<mlir::func::FuncOp>(func));
  size_t nAllocs = 0;
  func->walk([&nAllocs](fir::AllocMemOp) { nAllocs++; });
  // don't bother with the analysis if there are no heap allocations
  if (nAllocs == 0)
    return mlir::success();
  if ((maxAllocsPerFunc != 0) && (nAllocs > maxAllocsPerFunc)) {
    LLVM_DEBUG(llvm::dbgs() << "Skipping stack arrays for function with "
                            << nAllocs << " heap allocations");
    return mlir::success();
  }

  mlir::DominanceInfo dominanceInfo(func);
  mlir::DataFlowSolver solver;
  // constant propagation is required for dead code analysis, dead code analysis
  // is required to mark blocks live (required for mlir dense dfa)
  solver.load<mlir::dataflow::SparseConstantPropagation>();
  solver.load<mlir::dataflow::DeadCodeAnalysis>();

  auto [it, inserted] = funcMaps.try_emplace(func);
  AllocMemMap &candidateOps = it->second;

  solver.load<AllocationAnalysis>(dominanceInfo);
  if (failed(solver.initializeAndRun(func))) {
    llvm::errs() << "DataFlowSolver failed!";
    return mlir::failure();
  }

  LatticePoint point{solver.getProgramPointAfter(func)};
  auto joinOperationLattice = [&](mlir::Operation *op) {
    const LatticePoint *lattice =
        solver.lookupState<LatticePoint>(solver.getProgramPointAfter(op));
    // there will be no lattice for an unreachable block
    if (lattice)
      (void)point.join(*lattice);
  };

  func->walk([&](mlir::func::ReturnOp child) { joinOperationLattice(child); });
  func->walk([&](fir::UnreachableOp child) { joinOperationLattice(child); });
  func->walk(
      [&](mlir::omp::TerminatorOp child) { joinOperationLattice(child); });
  func->walk([&](mlir::omp::YieldOp child) { joinOperationLattice(child); });

  llvm::DenseSet<mlir::Value> freedValues;
  point.appendFreedValues(freedValues);

  // Find all fir.freemem operations corresponding to fir.allocmem
  // in freedValues. It is best to find the association going back
  // from fir.freemem to fir.allocmem through the def-use chains,
  // so that we can use lookThroughDeclaresAndConverts same way
  // the AllocationAnalysis is handling them.
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Operation *>>
      allocToFreeMemMap;
  func->walk([&](fir::FreeMemOp freeOp) {
    mlir::Value memref = lookThroughDeclaresAndConverts(freeOp.getHeapref());
    if (!freedValues.count(memref))
      return;

    auto allocMem = memref.getDefiningOp<fir::AllocMemOp>();
    allocToFreeMemMap[allocMem].push_back(freeOp);
  });

  // We only replace allocations which are definately freed on all routes
  // through the function because otherwise the allocation may have an intende
  // lifetime longer than the current stack frame (e.g. a heap allocation which
  // is then freed by another function).
  fir::BlockStackScopesMap blockStackScopes;
  for (mlir::Value freedValue : freedValues) {
    fir::AllocMemOp allocmem = freedValue.getDefiningOp<fir::AllocMemOp>();
    InsertionPoint insertionPoint =
        AllocMemConversion::findAllocaInsertionPoint(
            allocmem, allocToFreeMemMap[allocmem], blockStackScopes);
    if (insertionPoint)
      candidateOps.insert({allocmem, insertionPoint});
  }

  LLVM_DEBUG(for (auto [allocMemOp, _] : candidateOps) {
    llvm::dbgs() << "StackArrays: Found candidate op: " << *allocMemOp << '\n';
  });
  return mlir::success();
}

const fir::StackArraysAnalysisWrapper::AllocMemMap *
fir::StackArraysAnalysisWrapper::getCandidateOps(mlir::Operation *func) {
  if (!funcMaps.contains(func))
    if (mlir::failed(analyseFunction(func)))
      return nullptr;
  return &funcMaps[func];
}

/// Restore the old allocation type exected by existing code
static mlir::Value convertAllocationType(mlir::PatternRewriter &rewriter,
                                         const mlir::Location &loc,
                                         mlir::Value heap, mlir::Value stack) {
  mlir::Type heapTy = heap.getType();
  mlir::Type stackTy = stack.getType();

  if (heapTy == stackTy)
    return stack;

  fir::HeapType firHeapTy = mlir::cast<fir::HeapType>(heapTy);
  [[maybe_unused]] fir::ReferenceType firRefTy =
      mlir::cast<fir::ReferenceType>(stackTy);
  assert(firHeapTy.getElementType() == firRefTy.getElementType() &&
         "Allocations must have the same type");

  auto insertionPoint = rewriter.saveInsertionPoint();
  rewriter.setInsertionPointAfter(stack.getDefiningOp());
  mlir::Value conv =
      fir::ConvertOp::create(rewriter, loc, firHeapTy, stack).getResult();
  rewriter.restoreInsertionPoint(insertionPoint);
  return conv;
}

llvm::LogicalResult fir::AllocMemConversion::matchAndRewrite(
    fir::AllocMemOp allocmem, mlir::PatternRewriter &rewriter) const {
  auto oldInsertionPt = rewriter.saveInsertionPoint();
  // add alloca operation
  std::optional<fir::AllocaOp> alloca = insertAlloca(allocmem, rewriter);
  rewriter.restoreInsertionPoint(oldInsertionPt);
  if (!alloca)
    return mlir::failure();

  // remove freemem operations
  llvm::SmallVector<mlir::Operation *> erases;
  mlir::Operation *parent = allocmem->getParentOp();
  // TODO: this shouldn't need to be re-calculated for every allocmem
  parent->walk([&](fir::FreeMemOp freeOp) {
    if (lookThroughDeclaresAndConverts(freeOp->getOperand(0)) == allocmem)
      erases.push_back(freeOp);
  });

  // now we are done iterating the users, it is safe to mutate them
  for (mlir::Operation *erase : erases)
    rewriter.eraseOp(erase);

  // replace references to heap allocation with references to stack allocation
  mlir::Value newValue = convertAllocationType(
      rewriter, allocmem.getLoc(), allocmem.getResult(), alloca->getResult());
  rewriter.replaceOp(allocmem, newValue);

  return mlir::success();
}

/// Return true if \p block can reach itself, i.e. it belongs to a control flow
/// graph loop. This mirrors the control flow graph part of
/// mlir::LoopLikeOpInterface::blockIsInLoop, which cannot be used here because
/// it also walks the parent operations (see isInStackGrowingLoop).
static bool isInCFGLoop(mlir::Block *block) {
  llvm::DenseSet<mlir::Block *> visited;
  llvm::SmallVector<mlir::Block *> stack{block};
  while (!stack.empty()) {
    mlir::Block *current = stack.pop_back_val();
    if (!visited.insert(current).second) {
      if (current == block)
        return true;
      continue;
    }
    for (mlir::Block *successor : current->getSuccessors())
      stack.push_back(successor);
  }
  return false;
}

/// Return true if a stack allocation placed in \p block would be repeated
/// without its stack space being given back, making the stack grow. Such an
/// allocation needs an explicit stack save/restore around it.
static bool isInStackGrowingLoop(mlir::Block *block) {
  while (block) {
    if (isInCFGLoop(block))
      return true;
    mlir::Operation *parent = block->getParentOp();
    if (!parent || mlir::isa<mlir::FunctionOpInterface>(parent))
      return false;
    // OpenMP loop bodies run once per iteration, but they are neither a
    // control flow graph loop nor a LoopLikeOpInterface.
    if (mlir::isa<mlir::omp::LoopNestOp, mlir::omp::CanonicalLoopOp>(parent))
      return true;
    // A loop whose body is an automatic allocation scope (acc.loop for
    // instance) gives its stack space back at the end of every iteration.
    if (mlir::isa<mlir::LoopLikeOpInterface>(parent))
      return !parent->hasTrait<mlir::OpTrait::AutomaticAllocationScope>();
    block = parent->getBlock();
  }
  return false;
}

static bool isInStackGrowingLoop(mlir::Operation *op) {
  return isInStackGrowingLoop(op->getBlock());
}

fir::InsertionPoint fir::AllocMemConversion::findAllocaInsertionPoint(
    fir::AllocMemOp &oldAlloc,
    const llvm::SmallVector<mlir::Operation *> &freeOps,
    fir::BlockStackScopesMap &blockStackScopes) {
  // Ideally the alloca should be inserted at the end of the function entry
  // block so that we do not allocate stack space in a loop. However,
  // the operands to the alloca may not be available that early, so insert it
  // after the last operand becomes available
  // It must also stay in the block where the enclosing construct expects its
  // stack allocations: a construct modelling parallelism (an OpenACC compute
  // construct or an outlineable OpenMP operation for instance) needs a distinct
  // allocation for each of its concurrent executions.
  LLVM_DEBUG(llvm::dbgs() << "StackArrays: findAllocaInsertionPoint: "
                          << oldAlloc << "\n");

  // check that an Operation or Block we are about to return does not make the
  // stack grow
  auto checkReturn = [&](auto *point) -> InsertionPoint {
    if (isInStackGrowingLoop(point)) {
      mlir::Operation *oldAllocOp = oldAlloc.getOperation();
      if (isInStackGrowingLoop(oldAllocOp)) {
        // where we want to put it is in a loop, and even the old location is in
        // a loop. Give up.
        return findAllocaLoopInsertionPoint(oldAlloc, freeOps,
                                            blockStackScopes);
      }
      return {oldAllocOp};
    }
    return {point};
  };

  // The earliest block where the alloca may be created, and the region it is
  // part of, which the allocation cannot leave.
  mlir::Block *allocaBlock = fir::getAllocaBlock(*oldAlloc->getParentRegion());
  mlir::Region *allocaRegion = allocaBlock->getParent();

  // Find when the last operand value becomes available
  mlir::Block *operandsBlock = nullptr;
  mlir::Operation *lastOperand = nullptr;
  for (mlir::Value operand : oldAlloc.getOperands()) {
    LLVM_DEBUG(llvm::dbgs() << "--considering operand " << operand << "\n");
    mlir::Operation *op = operand.getDefiningOp();
    if (!op)
      return checkReturn(oldAlloc.getOperation());
    if (!operandsBlock)
      operandsBlock = op->getBlock();
    else if (operandsBlock != op->getBlock()) {
      LLVM_DEBUG(llvm::dbgs()
                 << "----operand declared in a different block!\n");
      // Operation::isBeforeInBlock requires the operations to be in the same
      // block. The best we can do is the location of the allocmem.
      return checkReturn(oldAlloc.getOperation());
    }
    if (!lastOperand || lastOperand->isBeforeInBlock(op))
      lastOperand = op;
  }

  if (lastOperand) {
    // There were value operands to the allocmem so insert after the last one
    LLVM_DEBUG(llvm::dbgs()
               << "--Placing after last operand: " << *lastOperand << "\n");
    // Check we aren't moving across a stackrestore scope boundary.
    // The last operand may have been defined in an earlier stacksave/
    // stackrestore scope. Placing the alloca at the operand's location would
    // put it in the wrong scope, causing it to get reclaimed before its
    // actual use.
    //
    // To start, we find the ancestor of oldAlloc that resides in lastOperand's
    // block. If oldAlloc is in the same block, this is oldAlloc itself.
    // If oldAlloc is nested in a region, this is the enclosing op in
    // lastOperand's block. If no such ancestor exists (e.g. the blocks are
    // siblings), conservatively fall back to the allocmem's own location.
    mlir::Operation *target = oldAlloc.getOperation();
    while (target && target->getBlock() != lastOperand->getBlock())
      target = target->getParentOp();
    if (!target) {
      LLVM_DEBUG(llvm::dbgs()
                 << "--Cannot find allocmem ancestor in lastOperand's "
                    "block, falling back to allocmem location\n");
      return checkReturn(oldAlloc.getOperation());
    }

    // Walk from lastOperand to target in the same block, checking for
    // stackrestore ops. We do not descend into regions of intervening
    // operations; a stackrestore inside a region is expected to be paired
    // with its own stacksave and does not affect the enclosing scope.
    for (mlir::Operation *op = lastOperand->getNextNode(); op && op != target;
         op = op->getNextNode()) {
      if (mlir::isa<mlir::LLVM::StackRestoreOp>(op)) {
        LLVM_DEBUG(llvm::dbgs()
                   << "--stackrestore found between lastOperand and "
                      "allocmem, falling back to allocmem location\n");
        return checkReturn(oldAlloc.getOperation());
      }
    }

    // Check we aren't moving the allocation out of the region it belongs to.
    if (allocaRegion->isAncestor(lastOperand->getParentRegion()))
      return checkReturn(lastOperand);

    // The operands became ready before the start of the enclosing construct.
    LLVM_DEBUG(llvm::dbgs() << "--Last operand is defined outside of the "
                               "region the allocation belongs to\n");
    return checkReturn(allocaBlock);
  }

  // There were no value operands to the allocmem so we are safe to insert it
  // as early as we want
  LLVM_DEBUG(llvm::dbgs() << "--Placing at the start of the alloca block\n");
  return checkReturn(allocaBlock);
}

/// Find whether a stack scope covering the whole \p block can be added without
/// reclaiming pre-existing stack storage or interfering with another stack
/// scope. The stack storage allocated inside an llvm.stacksave/
/// llvm.stackrestore pair of the block, like the ones lowering emits around
/// calls with a runtime-sized result, is reclaimed by that pair. These pairs
/// are added to \p pairs when provided. Nested heap allocations are analyzed
/// independently and either stay on the heap or receive a safe allocation scope
/// of their own.
static bool canAddBlockStackScope(
    mlir::Block &block,
    llvm::SmallVectorImpl<std::pair<mlir::Operation *, mlir::Operation *>>
        *pairs = nullptr) {
  for (auto it = block.begin(), end = block.end(); it != end; ++it) {
    mlir::Operation *op = &*it;
    if (mlir::isa<fir::AllocaOp, mlir::LLVM::AllocaOp,
                  mlir::LLVM::StackRestoreOp>(op))
      return false;
    if (mlir::isa<mlir::LLVM::StackSaveOp>(op)) {
      if (!op->hasOneUse())
        return false;
      mlir::Operation *restore = *op->user_begin();
      if (!mlir::isa<mlir::LLVM::StackRestoreOp>(restore) ||
          restore->getBlock() != &block)
        return false;
      if (pairs)
        pairs->push_back({op, restore});
      it = mlir::Block::iterator(restore);
      continue;
    }
    if (op->hasTrait<mlir::OpTrait::AutomaticAllocationScope>())
      continue;
    for (mlir::Region &region : op->getRegions())
      for (mlir::Block &nested : region)
        if (!canAddBlockStackScope(nested))
          return false;
  }
  return true;
}

fir::InsertionPoint fir::AllocMemConversion::findAllocaLoopInsertionPoint(
    fir::AllocMemOp &oldAlloc,
    const llvm::SmallVector<mlir::Operation *> &freeOps,
    fir::BlockStackScopesMap &blockStackScopes) {
  mlir::Block *block = oldAlloc->getBlock();
  assert(!freeOps.empty() && "DFA should only return freed memory");
  // A single block scope reclaims every promoted allocation together,
  // regardless of whether the individual lifetimes are nested or crossing. The
  // stack space used by the block is then the sum of these allocations.
  for (mlir::Operation *free : freeOps)
    if (free->getBlock() != block)
      return {nullptr};

  auto [it, inserted] = blockStackScopes.try_emplace(block);
  if (inserted)
    it->second.canSaveRestore =
        canAddBlockStackScope(*block, &it->second.pairs);
  if (!it->second.canSaveRestore)
    return {nullptr};
  // An existing stack scope reclaims the allocations made inside it, so an
  // allocation made inside one does not need a scope of its own. The
  // AllocationAnalysis ensures that it is freed before the scope ends.
  bool saveRestoreStack = llvm::none_of(it->second.pairs, [&](auto pair) {
    return pair.first->isBeforeInBlock(oldAlloc) &&
           oldAlloc->isBeforeInBlock(pair.second);
  });
  return InsertionPoint{oldAlloc.getOperation(), saveRestoreStack};
}

std::optional<fir::AllocaOp>
fir::AllocMemConversion::insertAlloca(fir::AllocMemOp &oldAlloc,
                                      mlir::PatternRewriter &rewriter) const {
  auto it = candidateOps.find(oldAlloc.getOperation());
  if (it == candidateOps.end())
    return {};
  InsertionPoint insertionPoint = it->second;
  if (!insertionPoint)
    return {};

  if (insertionPoint.shouldSaveRestoreStack())
    insertStackSaveRestore(oldAlloc, rewriter);

  mlir::Location loc = oldAlloc.getLoc();
  mlir::Type varTy = oldAlloc.getInType();
  if (mlir::Operation *op = insertionPoint.tryGetOperation()) {
    rewriter.setInsertionPointAfter(op);
  } else {
    mlir::Block *block = insertionPoint.tryGetBlock();
    assert(block && "There must be a valid insertion point");
    rewriter.setInsertionPointToStart(block);
  }

  auto unpackName = [](std::optional<llvm::StringRef> opt) -> llvm::StringRef {
    if (opt)
      return *opt;
    return {};
  };

  llvm::StringRef uniqName = unpackName(oldAlloc.getUniqName());
  llvm::StringRef bindcName = unpackName(oldAlloc.getBindcName());
  auto alloca =
      fir::AllocaOp::create(rewriter, loc, varTy, uniqName, bindcName,
                            oldAlloc.getTypeparams(), oldAlloc.getShape());
  // Keep a requested alignment across the heap-to-stack conversion.
  if (std::optional<std::int64_t> alignment = oldAlloc.getAlignment())
    alloca.setAlignment(*alignment);
  if (emitLifetimeMarkers)
    insertLifetimeMarkers(oldAlloc, alloca, rewriter);

  return alloca;
}

static void
visitFreeMemOp(fir::AllocMemOp oldAlloc,
               const std::function<void(mlir::Operation *)> &callBack) {
  mlir::Operation *parent = oldAlloc->getParentOp();
  parent->walk([&](fir::FreeMemOp freeOp) {
    if (lookThroughDeclaresAndConverts(freeOp->getOperand(0)) == oldAlloc)
      callBack(freeOp);
  });
}

void fir::AllocMemConversion::insertStackSaveRestore(
    fir::AllocMemOp oldAlloc, mlir::PatternRewriter &rewriter) const {
  mlir::Block *block = oldAlloc->getBlock();
  if (!blocksWithStackSaveRestore.insert(block).second)
    return;
  mlir::OpBuilder::InsertionGuard insertGuard(rewriter);
  auto mod = oldAlloc->getParentOfType<mlir::ModuleOp>();
  fir::FirOpBuilder builder{rewriter, mod};
  builder.setInsertionPointToStart(block);
  mlir::Value sp = builder.genStackSave(oldAlloc.getLoc());
  builder.setInsertionPoint(block->getTerminator());
  builder.genStackRestore(oldAlloc.getLoc(), sp);
}

void fir::AllocMemConversion::insertLifetimeMarkers(
    fir::AllocMemOp oldAlloc, fir::AllocaOp newAlloc,
    mlir::PatternRewriter &rewriter) const {
  if (!dl || !kindMap)
    return;
  llvm::StringRef attrName = fir::getHasLifetimeMarkerAttrName();
  // Do not add lifetime markers if the alloca already has any.
  if (newAlloc->hasAttr(attrName))
    return;
  if (std::optional<int64_t> size =
          fir::getAllocaByteSize(newAlloc, *dl, *kindMap)) {
    mlir::OpBuilder::InsertionGuard insertGuard(rewriter);
    rewriter.setInsertionPoint(oldAlloc);
    mlir::Value ptr = fir::factory::genLifetimeStart(
        rewriter, newAlloc.getLoc(), newAlloc, &*dl);
    visitFreeMemOp(oldAlloc, [&](mlir::Operation *op) {
      rewriter.setInsertionPoint(op);
      fir::factory::genLifetimeEnd(rewriter, op->getLoc(), ptr);
    });
    newAlloc->setAttr(attrName, rewriter.getUnitAttr());
  }
}

StackArraysPass::StackArraysPass(const StackArraysPass &pass)
    : fir::impl::StackArraysBase<StackArraysPass>(pass) {}

llvm::StringRef StackArraysPass::getDescription() const {
  return "Move heap allocated array temporaries to the stack";
}

void StackArraysPass::runOnOperation() {
  mlir::func::FuncOp func = getOperation();

  // This pass only runs under -fstack-arrays, so honor a function that opted
  // out in its own policy (device code, where the stack is tiny). Functions
  // without a policy of their own are left to the module setting.
  if (std::optional<fir::AllocationPolicy> policy =
          fir::getLocalAllocationPolicy(func))
    if (!policy->stackArrays)
      return;

  auto &analysis = getAnalysis<fir::StackArraysAnalysisWrapper>();
  const fir::StackArraysAnalysisWrapper::AllocMemMap *candidateOps =
      analysis.getCandidateOps(func);
  if (!candidateOps) {
    signalPassFailure();
    return;
  }

  // An offload region runs on the device stack, which is far smaller than the
  // host one, so its allocations stay on the heap like in a device procedure.
  llvm::SmallVector<mlir::Operation *> opsToConvert;
  opsToConvert.reserve(candidateOps->size());
  for (auto [op, _] : *candidateOps)
    if (!fir::isInOffloadRegion(op))
      opsToConvert.push_back(op);

  if (opsToConvert.empty())
    return;
  runCount += opsToConvert.size();

  mlir::MLIRContext &context = getContext();
  mlir::RewritePatternSet patterns(&context);
  mlir::GreedyRewriteConfig config;
  // prevent the pattern driver form merging blocks
  config.setRegionSimplificationLevel(
      mlir::GreedySimplifyRegionLevel::Disabled);

  auto module = func->getParentOfType<mlir::ModuleOp>();
  std::optional<mlir::DataLayout> dl =
      module ? fir::support::getOrSetMLIRDataLayout(
                   module, /*allowDefaultLayout=*/false)
             : std::nullopt;
  std::optional<fir::KindMapping> kindMap;
  if (module)
    kindMap = fir::getKindMapping(module);

  patterns.insert<fir::AllocMemConversion>(&context, *candidateOps, dl,
                                           kindMap);
  if (mlir::failed(mlir::applyOpPatternsGreedily(
          opsToConvert, std::move(patterns), config))) {
    mlir::emitError(func->getLoc(), "error in stack arrays optimization\n");
    signalPassFailure();
  }
}
