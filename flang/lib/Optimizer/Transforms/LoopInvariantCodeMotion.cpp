//===- LoopInvariantCodeMotion.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// FIR-specific Loop Invariant Code Motion pass.
/// The pass relies on FIR types and interfaces to prove the safety
/// of hoisting invariant operations out of loop-like operations.
/// It may be run on both HLFIR and FIR representations.
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Analysis/AliasAnalysis.h"
#include "flang/Optimizer/Dialect/FIROperationMoveOpInterface.h"
#include "flang/Optimizer/Dialect/FIROpsSupport.h"
#include "flang/Optimizer/Dialect/FortranVariableInterface.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/Support/Utils.h"
#include "flang/Optimizer/Transforms/Passes.h"
#include "mlir/Dialect/OpenACC/OpenACCUtils.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>
#include <utility>

namespace fir {
#define GEN_PASS_DEF_LOOPINVARIANTCODEMOTION
#include "flang/Optimizer/Transforms/Passes.h.inc"
} // namespace fir

#define DEBUG_TYPE "flang-licm"

// Temporary engineering option for triaging LICM.
static llvm::cl::opt<bool> disableFlangLICM(
    "disable-flang-licm", llvm::cl::init(false), llvm::cl::Hidden,
    llvm::cl::desc("Disable Flang's loop invariant code motion"));

namespace {

using namespace mlir;

/// The pass tries to hoist loop invariant operations with only
/// MemoryEffects::Read effects (MemoryEffects::Write support
/// may be added later).
/// The safety of hoisting is proven by:
///   * Proving that the loop runs at least one iteration.
///   * Proving that it is always safe to load from this location
///     (see isSafeToHoistLoad() comments below).
struct LoopInvariantCodeMotion
    : fir::impl::LoopInvariantCodeMotionBase<LoopInvariantCodeMotion> {
  using LoopInvariantCodeMotionBase::LoopInvariantCodeMotionBase;
  void runOnOperation() override;
};

} // namespace

/// Returns 'loc' with its line and column cleared but the file and surrounding
/// structure kept. Line zero marks the location as compiler-generated; the
/// file is kept for consumers that require a file:line.
static Location dropLineInfo(Location loc) {
  if (auto fileLoc = dyn_cast<FileLineColRange>(loc)) {
    return FileLineColLoc::get(fileLoc.getFilename(), /*line=*/0, /*column=*/0);
  }
  if (auto fusedLoc = dyn_cast<FusedLoc>(loc)) {
    llvm::SmallVector<Location> locs;
    for (Location nested : fusedLoc.getLocations()) {
      locs.push_back(dropLineInfo(nested));
    }
    return FusedLoc::get(locs, fusedLoc.getMetadata(), loc.getContext());
  }
  if (auto callSiteLoc = dyn_cast<CallSiteLoc>(loc)) {
    return CallSiteLoc::get(dropLineInfo(callSiteLoc.getCallee()),
                            callSiteLoc.getCaller());
  }
  return loc;
}

/// 'location' is a memory reference used by a memory access.
/// The type of 'location' defines the data type of the access
/// (e.g. it is considered to be invalid to access 'i64'
/// data using '!fir.ref<i32>`).
/// For the given location, this function returns true iff
/// the Fortran object being accessed is a scalar that
/// may not be OPTIONAL.
///
/// Note that the '!fir.ref<!fir.box<>>' accesses are considered
/// to be scalar, even if the underlying data is an array.
///
/// Note that an access of '!fir.ref<scalar>' may access
/// an array object. For example:
///   real :: x(:)
///   do i=...
///     = x(10)
/// 'x(10)' accesses array 'x', and it may be unsafe to hoist
/// it without proving that '10' is a valid index for the array.
/// The fact that 'x' is not OPTIONAL does not allow hoisting
/// on its own.
static bool isNonOptionalScalar(Value location) {
  while (true) {
    LDBG() << "Checking location:\n" << location;
    Type dataType = fir::unwrapRefType(location.getType());
    if (!isa<fir::BaseBoxType>(location.getType()) &&
        (!dataType ||
         (!isa<fir::BaseBoxType>(dataType) && !fir::isa_trivial(dataType) &&
          !fir::isa_derived(dataType)))) {
      LDBG() << "Failure: data access is not scalar";
      return false;
    }
    Operation *defOp = location.getDefiningOp();
    if (!defOp) {
      // A compute-region argument forwards a mapped input. Recover its storage
      // provenance before checking whether a speculative scalar read is safe.
      if (Value operand = acc::getACCOperandForBlockArg(location)) {
        location = operand;
        continue;
      }
      // If this is a function argument
      auto blockArg = cast<BlockArgument>(location);
      Block *block = blockArg.getOwner();
      if (block && block->isEntryBlock())
        if (auto funcOp =
                dyn_cast_if_present<FunctionOpInterface>(block->getParentOp()))
          if (!funcOp.getArgAttrOfType<UnitAttr>(blockArg.getArgNumber(),
                                                 fir::getOptionalAttrName())) {
            LDBG() << "Success: is non optional scalar dummy";
            return true;
          }

      LDBG() << "Failure: no defining operation";
      return false;
    }

    // Scalars "defined" by fir.address_of or that are new
    // allocations (e.g. fir.alloca, cuf.alloc, etc.) are present.
    if (isa<fir::AddrOfOp>(defOp) ||
        fir::isNewAllocationResult(cast<OpResult>(location)).value_or(false)) {
      LDBG() << "Success: is non optional scalar";
      return true;
    }

    if (auto varIface = dyn_cast<fir::FortranVariableOpInterface>(defOp)) {
      if (varIface.isOptional()) {
        // The variable is optional, so do not look further.
        // Note that it is possible to deduce that the optional
        // is actually present, but we are not doing it now.
        LDBG() << "Failure: is optional";
        return false;
      }

      // In case of MLIR inlining and ASSOCIATE an [hl]fir.declare
      // may declare a scalar variable that is actually a "view"
      // of an array element. Originally, such [hl]fir.declare
      // would be located inside the loop preventing the hoisting.
      // But if we decide to hoist such [hl]fir.declare in future,
      // we cannot rely on their attributes/types.
      // Use reliable checks based on the variable storage.

      // If the variable has storage specifier (e.g. it is a member
      // of COMMON, etc.), we can rely that the storage is present,
      // and we can also rely on its FortranVariableOpInterface
      // definition type (which is a scalar due to previous checks).
      if (auto storageIface =
              dyn_cast<fir::FortranVariableStorageOpInterface>(defOp))
        if (Value storage = storageIface.getStorage()) {
          LDBG() << "Success: is scalar with existing storage";
          return true;
        }

      // TODO: we can probably use FIR AliasAnalysis' getSource()
      // method to identify the storage in more cases.
      location = llvm::TypeSwitch<Operation *, Value>(defOp)
                     .Case<fir::DeclareOp, hlfir::DeclareOp>(
                         [](auto op) { return op.getMemref(); })
                     .Default([](auto) { return nullptr; });

      if (location)
        continue;

      LDBG() << "Failure: cannot reason about variable storage";
      return false;
    }
    if (auto viewIface = dyn_cast<fir::FortranObjectViewOpInterface>(defOp)) {
      location = viewIface.getViewSource(cast<OpResult>(location));
      if (!location)
        return false;
    } else {
      LDBG() << "Failure: unknown operation:\n" << *defOp;
      return false;
    }
  }
}

/// Caches, for one run of the pass, which locations the alias analysis said
/// may be modified inside which loops. Hoisting a load asks this for every
/// location it reads, and the same location is read by many loads of a loop,
/// while the answer depends only on the loop and the location.
///
/// This is valid for the whole run because the pass only hoists operations
/// that have no effects or only read: it never moves a write, and so never
/// makes a location that is not modified in a loop modified in it.
class LoopModifiesLocationCache {
public:
  /// Whether \p aliasAnalysis says that \p loopLike may modify \p location.
  bool mayModify(AliasAnalysis &aliasAnalysis, LoopLikeOpInterface loopLike,
                 Value location) {
    auto key = std::make_pair(loopLike.getOperation(), location);
    auto [it, inserted] = answers.try_emplace(key);
    if (!inserted) {
      ++numHits;
      return it->second;
    }
    ++numMisses;
    bool modifies =
        aliasAnalysis.getModRef(loopLike.getOperation(), location).isMod();
    it->second = modifies;
    return modifies;
  }

  /// How many queries were answered from the cache, and how many had to ask the
  /// alias analysis (one for each distinct loop and location).
  unsigned getNumHits() const { return numHits; }
  unsigned getNumMisses() const { return numMisses; }

private:
  llvm::DenseMap<std::pair<Operation *, Value>, bool> answers;
  unsigned numHits = 0;
  unsigned numMisses = 0;
};

/// Returns true iff it is safe to hoist the given load-like operation 'op',
/// which access given memory 'locations', out of the operation 'loopLike'.
/// The current safety conditions are:
///   * The load is known to be unconditionally executed in the loop and the
///     loop runs at least one iteration, OR
///   * all the accessed locations are inside scalar non-OPTIONAL
///     Fortran objects (Fortran descriptors are considered to be scalars).
///
/// When \p maybeConditionallyExecuted is true, the load may be inside a
/// conditional region (e.g. scf.if) within the loop, so the trip count
/// shortcut cannot be used: even if the loop runs, the condition might never
/// be true and the load might access an invalid location.
/// TODO: analyze the parent operation to determine whether it truly
/// conditionally executes its body (e.g. scf.execute_region always does).
static bool isSafeToHoistLoad(Operation *op, ArrayRef<Value> locations,
                              LoopLikeOpInterface loopLike,
                              AliasAnalysis &aliasAnalysis,
                              LoopModifiesLocationCache &modifiesCache,
                              bool maybeConditionallyExecuted) {
  for (Value location : locations)
    if (modifiesCache.mayModify(aliasAnalysis, loopLike, location)) {
      LDBG() << "Failure: reads location:\n"
             << location << "\nwhich is modified inside the loop";
      return false;
    }

  // Check that it is safe to read from all the locations before the loop.
  if (!maybeConditionallyExecuted) {
    std::optional<llvm::APInt> tripCount = loopLike.getStaticTripCount();
    if (tripCount && !tripCount->isZero()) {
      // Loop executes at least one iteration and the load is unconditionally
      // executed in the loop body, so it is safe to hoist.
      LDBG() << "Success: loop has non-zero iterations";
      return true;
    }
  }

  // Check whether the access must always be valid.
  return llvm::all_of(
      locations, [&](Value location) { return isNonOptionalScalar(location); });
  // TODO: consider hoisting under condition of the loop's trip count
  // being non-zero.
}

/// Returns true iff the given 'op' is a load-like operation,
/// and it can be hoisted out of 'loopLike' operation.
/// See isSafeToHoistLoad for the meaning of \p maybeConditionallyExecuted.
static bool canHoistLoad(Operation *op, LoopLikeOpInterface loopLike,
                         AliasAnalysis &aliasAnalysis,
                         LoopModifiesLocationCache &modifiesCache,
                         bool maybeConditionallyExecuted) {
  LDBG() << "Checking operation:\n" << *op;
  if (auto effectInterface = dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<MemoryEffects::EffectInstance> effects;
    effectInterface.getEffects(effects);
    if (effects.empty()) {
      LDBG() << "Failure: not a load";
      return false;
    }
    llvm::SetVector<Value> locations;
    for (const MemoryEffects::EffectInstance &effect : effects) {
      Value location = effect.getValue();
      if (!isa<MemoryEffects::Read>(effect.getEffect())) {
        LDBG() << "Failure: has unsupported effects";
        return false;
      } else if (!location) {
        LDBG() << "Failure: reads from unknown location";
        return false;
      }
      locations.insert(location);
    }
    return isSafeToHoistLoad(op, locations.getArrayRef(), loopLike,
                             aliasAnalysis, modifiesCache,
                             maybeConditionallyExecuted);
  }
  LDBG() << "Failure: has unknown effects";
  return false;
}

/// Returns true iff hoisting \p op out of a nested region is expected to be
/// inexpensive. This is a cost heuristic only; the safety of the hoisting is
/// established separately.
///
/// fir.convert and fir.address_of are at most one instruction and are often
/// free. A load of a trivial non-vector type is a single access, and a load of
/// a descriptor of known rank is a fixed-size copy. Vector loads may be large,
/// an assumed-rank descriptor load lowers to a runtime-sized memcpy, and
/// CHARACTER, derived types and arrays may be arbitrarily large, so those are
/// left to the aggressive mode.
static bool isCheapToHoistFromNestedRegion(Operation *op) {
  if (isa<fir::ConvertOp, fir::AddrOfOp>(op))
    return true;
  if (auto load = dyn_cast<fir::LoadOp>(op)) {
    Type resultType = load.getType();
    if (isa<fir::BaseBoxType>(resultType))
      return !fir::isa_unknown_size_box(resultType);
    return fir::isa_trivial(resultType) && !fir::isa_vector(resultType);
  }
  return false;
}

/// Recursively collect regions from operations inside \p region, skipping
/// IsolatedFromAbove operations (whose regions form a separate scope) and
/// LoopLikeOpInterface operations (which have their own LICM invocation).
static void collectNestedRegions(Region &region,
                                 SmallVectorImpl<Region *> &result) {
  for (Operation &op : region.getOps()) {
    if (op.hasTrait<OpTrait::IsIsolatedFromAbove>())
      continue;
    if (isa<LoopLikeOpInterface>(&op))
      continue;
    for (Region &nested : op.getRegions()) {
      result.push_back(&nested);
      collectNestedRegions(nested, result);
    }
  }
}

void LoopInvariantCodeMotion::runOnOperation() {
  if (disableFlangLICM) {
    LDBG() << "Skipping [HL]FIR LoopInvariantCodeMotion()";
    return;
  }

  LDBG() << "Enter [HL]FIR LoopInvariantCodeMotion()";

  // Build a recursive-effects cache scoped to this pass run and link it to
  // a fir::AliasAnalysis that will live inside the mlir::AliasAnalysis
  // aggregator. Every query against that AliasAnalysis (direct, or via the
  // aggregator) now routes recursive-effect ops through the cache. The
  // cache's destructor nulls the back-pointer on the registered
  // AliasAnalysis when LICM exits, so the aggregator never dereferences a
  // dead cache.
  //
  // LICM only hoists pure-read ops out of loops; writes are never moved,
  // ops are never erased, and SSA values are not RAUW'd. That matches the
  // cache's safety invariant for the whole pass run on this function.
  fir::AliasAnalysisRecursiveEffectsCache cachedAA;
  auto &aliasAnalysis = getAnalysis<AliasAnalysis>();
  // Two independent, complementary caches are enabled for this pass:
  //
  //   * the recursive-effects cache (`cachedAA`), which memoizes per-operation
  //     read/write summaries so mod-ref queries do not re-walk the regions of
  //     ops with HasRecursiveMemoryEffects, and
  //   * getSource() memoization, which memoizes source classification keyed on
  //     (value, flags).
  //
  // Both are frozen-snapshot caches with no automatic invalidation, and both
  // are sound here for the same reason: LICM only hoists pure-read ops, never
  // moves writes, erases ops, or RAUWs values, so neither the effects of an
  // operation nor the source of a value changes across the hoists. They live
  // no longer than this analysis instance, which the pass manager drops when
  // the analysis is invalidated after the pass.
  fir::AliasAnalysis firAliasAnalysis{cachedAA};
  firAliasAnalysis.enableSourceCache();
  aliasAnalysis.addAnalysisImplementation(std::move(firAliasAnalysis));

  // Owned by this run, like the caches above: the answers of the alias analysis
  // that hoisting a load asks for, see LoopModifiesLocationCache.
  LoopModifiesLocationCache modifiesCache;

  std::function<bool(Operation *, LoopLikeOpInterface, bool)>
      shouldMoveOutOfLoop = [&](Operation *op, LoopLikeOpInterface loopLike,
                                bool maybeConditionallyExecuted) {
        // Never hoist a producer of a !fir.field. Lowering a consumer of a
        // field value inspects its defining operation: for a record whose
        // layout is known at compile time the field becomes an LLVM GEP struct
        // index, which must be a constant. Hoisting fir.field_index out of the
        // arms of a construct (e.g. the CASEs of a SELECT CASE, each passing a
        // different component of the same derived type) leaves those arms as
        // otherwise-identical blocks differing only in this operand, which lets
        // block merging thread it through a new block argument -- destroying
        // the defining operation that codegen needs.
        if (llvm::any_of(op->getResultTypes(),
                         [](mlir::Type t) { return isa<fir::FieldType>(t); })) {
          LDBG() << "Not hoisting producer of a field value: " << *op;
          return false;
        }

        // Never hoist a loop. Moving it out of the loop it is nested in
        // changes how it is scheduled relative to the iterations of that loop
        // (e.g. an inner loop of an OpenACC parallel loop that ends up outside
        // of the parallel region is no longer executed by every iteration of
        // the parallel loop).
        // TODO This is a workaround, we should find a better solution here.
        if (isa<LoopLikeOpInterface>(op)) {
          LDBG() << "Not hoisting loop-like operation: " << *op;
          return false;
        }

        if (isPure(op)) {
          LDBG() << "Pure operation: " << *op;
          return true;
        }

        // Handle RecursivelySpeculatable operations that have
        // RecursiveMemoryEffects by checking if all their
        // nested operations can be hoisted.
        auto iface = dyn_cast<ConditionallySpeculatable>(op);
        if (iface && iface.getSpeculatability() ==
                         Speculation::RecursivelySpeculatable) {
          if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
            LDBG() << "Checking recursive operation:\n" << *op;
            llvm::SmallVector<Operation *> nestedOps;
            for (Region &region : op->getRegions())
              for (Block &block : region)
                for (Operation &nestedOp : block)
                  nestedOps.push_back(&nestedOp);

            bool result = llvm::all_of(nestedOps, [&](Operation *nestedOp) {
              return shouldMoveOutOfLoop(nestedOp, loopLike,
                                         maybeConditionallyExecuted);
            });
            LDBG() << "Recursive operation can" << (result ? "" : "not")
                   << " be hoisted";

            // If nested operations cannot be hoisted, there is nothing
            // else to check. Also if the operation itself does not have
            // any memory effects, we can return the result now.
            // Otherwise, we have to check the operation itself below.
            if (!result || !isa<MemoryEffectOpInterface>(op))
              return result;
          }
        }
        return canHoistLoad(op, loopLike, aliasAnalysis, modifiesCache,
                            maybeConditionallyExecuted);
      };

  // Resolve the name once: ancestor checks compare interned operation names,
  // not strings. Keep analysis scope independent of the selected loop scope.
  std::optional<OperationName> scopeOpName;
  if (!onlyInside.empty())
    scopeOpName.emplace(onlyInside, &getContext());
  Operation *function = getOperation();
  function->walk([&](LoopLikeOpInterface loopLike) {
    if (scopeOpName) {
      Operation *scope = loopLike->getParentOp();
      while (scope != function && scope->getName() != *scopeOpName)
        scope = scope->getParentOp();
      if (scope->getName() != *scopeOpName) {
        LDBG() << "Skipping loop-like without " << *scopeOpName << " parent";
        return;
      }
    }
    if (!fir::canMoveOutOf(loopLike, nullptr)) {
      LDBG() << "Cannot hoist anything out of loop operation: ";
      LDBG_OS([&](llvm::raw_ostream &os) {
        loopLike->print(os, OpPrintingFlags().skipRegions());
      });
      return;
    }
    // We always hoist operations to the parent operation of the loopLike.
    // Check that the parent operation allows the hoisting, e.g.
    // omp::LoopWrapperInterface operations assume tight nesting
    // of the inner maybe loop-like operations, so hoisting
    // to such a parent would be invalid. We rely on
    // fir::canMoveFromDescendant() to identify whether the hoisting
    // is allowed.
    Operation *parentOp = loopLike->getParentOp();
    if (!parentOp) {
      LDBG() << "Skipping top-level loop-like operation?";
      return;
    } else if (!fir::canMoveFromDescendant(parentOp, loopLike, nullptr)) {
      LDBG() << "Cannot hoist anything into operation: ";
      LDBG_OS([&](llvm::raw_ostream &os) {
        parentOp->print(os, OpPrintingFlags().skipRegions());
      });
      return;
    }
    auto isDefinedOutsideRegion = [&](Value value, Region *) {
      return loopLike.isDefinedOutsideOfLoop(value);
    };
    // Check canMoveOutOf for the candidate and all its nested operations.
    // Moving an operation with regions also moves its contents, so
    // restrictions like cuf.kernel blocking !fir.ref operands must be
    // checked transitively.
    auto canMoveOutOfOp = [&](Operation *regionOwner, Operation *candidate) {
      // fir::canMoveOutOf() consults only the region owner's
      // OperationMoveOpInterface. Without it, the candidate and everything
      // nested in it may move, so skip the walk over the candidate's
      // regions: repeating it for every nested candidate and every
      // intermediate ancestor is quadratic in the size of the loop body.
      if (!isa<fir::OperationMoveOpInterface>(regionOwner))
        return true;
      if (!fir::canMoveOutOf(regionOwner, candidate))
        return false;
      bool blocked = false;
      candidate->walk([&](Operation *nested) {
        if (nested != candidate && !fir::canMoveOutOf(regionOwner, nested))
          blocked = true;
        return blocked ? WalkResult::interrupt() : WalkResult::advance();
      });
      return !blocked;
    };
    auto canMoveOutOfLoop = [&](Operation *op) {
      if (!canMoveOutOfOp(loopLike, op)) {
        LDBG() << "Cannot hoist " << *op << " out of the loop";
        return false;
      }
      if (!fir::canMoveFromDescendant(parentOp, loopLike, op)) {
        LDBG() << "Cannot hoist " << *op << " into the parent of the loop";
        return false;
      }
      return true;
    };
    auto moveOutOfRegion = [&](Operation *op, Region *) {
      loopLike.moveOutOfLoop(op);
      // A hoisted operation no longer belongs to the statement it was written
      // in. Clear its debug location to avoid reporting that line early.
      op->setLoc(dropLineInfo(op->getLoc()));
    };

    moveLoopInvariantCode(
        loopLike.getLoopRegions(), isDefinedOutsideRegion,
        /*shouldMoveOutOfRegion=*/
        [&](Operation *op, Region *) {
          return canMoveOutOfLoop(op) &&
                 shouldMoveOutOfLoop(op, loopLike,
                                     /*maybeConditionallyExecuted=*/false);
        },
        moveOutOfRegion);

    if (hoistFromNestedRegions == fir::LICMNestedHoistingMode::None)
      return;

    // Hoist loop-invariant ops from nested regions (e.g., fir.convert
    // inside scf.if) out of the loop. This enables CSE to deduplicate
    // converted memrefs, which improves alias analysis for parallelization.
    // The callbacks close over loopLike (ignoring the Region* parameter),
    // so invariance and movement are evaluated against the loop, not the
    // nested region.
    // Loads hoisted from nested regions are treated as maybe-conditionally
    // executed: we do not know whether the parent operation always executes
    // its body (e.g. scf.execute_region does, scf.if might not), so the
    // trip count shortcut cannot prove safety.
    // TODO: analyze the parent operation to determine whether it truly
    // conditionally executes its body.
    SmallVector<Region *> nestedRegions;
    for (Region *loopRegion : loopLike.getLoopRegions())
      collectNestedRegions(*loopRegion, nestedRegions);

    if (nestedRegions.empty())
      return;

    auto shouldMoveFromNestedRegion = [&](Operation *op, Region *) {
      // Check that all intermediate operations between op and the loop
      // allow the candidate to be moved out.  For example, cuf.kernel
      // restricts hoisting of operations with !fir.ref operands.
      for (Operation *ancestor = op->getParentOp();
           ancestor != loopLike.getOperation();
           ancestor = ancestor->getParentOp()) {
        if (!ancestor) {
          // The operation is no longer nested inside the loop (a parent
          // operation was already hoisted out). Nothing to do.
          return false;
        }
        if (!canMoveOutOfOp(ancestor, op)) {
          LDBG() << "Cannot hoist " << *op
                 << " out of intermediate operation: ";
          LDBG_OS([&](llvm::raw_ostream &os) {
            ancestor->print(os, OpPrintingFlags().skipRegions());
          });
          return false;
        }
      }
      return canMoveOutOfLoop(op) &&
             shouldMoveOutOfLoop(op, loopLike,
                                 /*maybeConditionallyExecuted=*/true);
    };
    if (hoistFromNestedRegions == fir::LICMNestedHoistingMode::Aggressive) {
      moveLoopInvariantCode(nestedRegions, isDefinedOutsideRegion,
                            shouldMoveFromNestedRegion, moveOutOfRegion);
    } else {
      // "cheap" mode: only hoist operations that are inexpensive to move.
      moveLoopInvariantCode(
          nestedRegions, isDefinedOutsideRegion,
          /*shouldMoveOutOfRegion=*/
          [&](Operation *op, Region *region) {
            return isCheapToHoistFromNestedRegion(op) &&
                   shouldMoveFromNestedRegion(op, region);
          },
          moveOutOfRegion);
    }
  });

  // Enable with -debug-only=flang-licm-cache: a summary of the cache for each
  // run that made queries, without the output of the rest of the pass. The
  // line is written at once, as passes on other functions may print at the same
  // time.
  DEBUG_WITH_TYPE("flang-licm-cache", {
    unsigned numQueries =
        modifiesCache.getNumHits() + modifiesCache.getNumMisses();
    if (numQueries > 0) {
      std::string summary;
      llvm::raw_string_ostream os(summary);
      os << "flang-licm-cache: @" << getOperation().getName() << ": "
         << modifiesCache.getNumHits() << " hits, "
         << modifiesCache.getNumMisses() << " misses\n";
      llvm::dbgs() << summary;
    }
  });

  LDBG() << "Exit [HL]FIR LoopInvariantCodeMotion()";
}
