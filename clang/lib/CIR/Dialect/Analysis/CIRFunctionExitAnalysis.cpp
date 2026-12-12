//===- CIRFunctionExitAnalysis.cpp - How control leaves a function --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A reachability walk over structured CIR. Each region reports how control
// leaves it (falling through, break, continue, explicit return, or reaching an
// `implicit` terminator). Operations implementing RegionBranchOpInterface are
// walked through their region successors, narrowed by constant operands;
// break, continue, switches and cleanup scopes are handled on their own.
// Reachable noreturn calls, user traps and throws no catch-all handler catches
// are one more kind of exit, the edges CheckFallThrough uses to tell
// MaybeFallThrough from AlwaysFallThrough. Constructs not classified the way
// the CFG does yet make the result Unknown.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Analysis/CIRFunctionExitAnalysis.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Remarks.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Threading.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "clang/CIR/Dialect/Analysis/CIRConstantFolding.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/TimeProfiler.h"

using namespace cir;

namespace {

LLVM_ENABLE_BITMASK_ENUMS_IN_NAMESPACE();

/// How control can leave a region or a structured operation.
enum class Exits : uint8_t {
  None = 0,
  /// Falls through to the next operation.
  Normal = 1 << 0,
  /// `cir.break` out of the enclosing loop or switch.
  Break = 1 << 1,
  /// `cir.continue` to the next loop iteration.
  Continue = 1 << 2,
  /// `cir.return` from a return statement, or `cir.co_return`.
  ExplicitReturn = 1 << 3,
  /// Reaches the implicit `cir.return` at the end of the body.
  ImplicitReturn = 1 << 4,
  /// Noreturn call, trap, throw or `__builtin_unreachable`.
  NoReturn = 1 << 5,
  LLVM_MARK_AS_BITMASK_ENUM(/*LargestValue=*/NoReturn)
};

} // namespace

/// The exits that leave the whole function.
static constexpr Exits functionExits =
    Exits::ExplicitReturn | Exits::ImplicitReturn | Exits::NoReturn;

/// The exits that leave an enclosing operation too, not just the region.
static constexpr Exits escapingExits =
    Exits::Break | Exits::Continue | functionExits;

/// Whether control may leave through any of `kinds`.
static bool mayExitVia(Exits exits, Exits kinds) {
  return (exits & kinds) != Exits::None;
}

namespace {

/// The labels whose address a global takes, by function. Collected once per
/// module, when an analysis first reaches an indirect goto; thread-safe.
class GlobalBlockAddresses {
public:
  explicit GlobalBlockAddresses(mlir::ModuleOp module) : module(module) {}

  llvm::ArrayRef<mlir::StringAttr> lookup(mlir::StringAttr func) {
    llvm::call_once(collected, [&] { collect(); });
    auto it = labels.find(func);
    return it == labels.end() ? llvm::ArrayRef<mlir::StringAttr>() : it->second;
  }

private:
  void collect() {
    if (!module)
      return;
    for (GlobalOp global : module.getOps<GlobalOp>())
      global->walk([&](mlir::Operation *op) {
        walkBlockAddressLabels(
            op, [&](mlir::StringAttr func, mlir::StringAttr label) {
              labels[func].push_back(label);
            });
      });
  }

  mlir::ModuleOp module;
  llvm::once_flag collected;
  llvm::DenseMap<mlir::StringAttr, llvm::SmallVector<mlir::StringAttr>> labels;
};

/// The labels gotos can reach. A reached goto may target a label in a region
/// a walk saw as dead, so the function is walked again until no new label
/// becomes a target.
class GotoTargets {
public:
  GotoTargets(FuncOp func, GlobalBlockAddresses &globalAddresses)
      : func(func), globalAddresses(globalAddresses) {}

  /// Forget the gotos the previous walk reached.
  void startWalk() {
    reachedGotos.clear();
    reachedIndirectGoto = false;
  }
  void addReachedGoto(GotoOp op) { reachedGotos.insert(op.getLabelAttr()); }
  /// A cir.indirect_goto can reach every label whose address is taken.
  void addReachedIndirectGoto() { reachedIndirectGoto = true; }
  /// Add the labels the walk's gotos target; whether any of them is new.
  bool finishWalk();

  bool empty() const { return targets.empty(); }
  bool isTarget(mlir::Operation *op) const {
    auto label = mlir::dyn_cast<LabelOp>(op);
    return label && targets.contains(label.getLabelAttr());
  }
  /// Whether a target is nested in `op`, so a dead `op` still needs a visit.
  bool enclosesTarget(mlir::Operation *op) const {
    return targetAncestors.contains(op);
  }

private:
  void addAddressTakenLabels();
  void updateTargetAncestors();

  FuncOp func;
  GlobalBlockAddresses &globalAddresses;
  llvm::DenseSet<mlir::StringAttr> targets;
  llvm::DenseSet<mlir::Operation *> targetAncestors;
  llvm::DenseSet<mlir::StringAttr> reachedGotos;
  bool reachedIndirectGoto = false;
  bool addedAddressTakenLabels = false;
  /// The function's labels, collected once a goto makes them matter. Never
  /// empty after that, since a goto only targets a label of this function.
  llvm::SmallVector<LabelOp> labels;
};

class FunctionExitAnalyzer {
public:
  FunctionExitAnalyzer(FuncOp func, GlobalBlockAddresses &globalAddresses)
      : func(func), gotoTargets(func, globalAddresses) {}

  void run(FunctionExitResult &result);

private:
  using BranchTerminators =
      llvm::SmallVectorImpl<mlir::RegionBranchTerminatorOpInterface>;

  /// With `branchTerms`, the reached region branch terminators are collected
  /// there; otherwise reaching one is a Normal exit.
  Exits visitRegion(mlir::Region &region, bool entered,
                    BranchTerminators *branchTerms = nullptr);
  Exits visitStructured(mlir::Operation *op, bool entered);
  Exits visitRegionBranch(mlir::RegionBranchOpInterface op, bool entered);
  Exits visitSwitch(SwitchOp op, bool entered);
  Exits visitCleanupScope(CleanupScopeOp op, bool entered);
  void visitTerminator(mlir::Operation *op, Exits &exits,
                       llvm::SmallVectorImpl<mlir::Block *> &liveSuccessors,
                       BranchTerminators *branchTerms);
  bool isCaughtByCatchAll(ThrowOp op) const;
  bool setsNoReturnFlag(mlir::Operation &op) const;

  /// Records an operation the analysis does not support, once.
  void markUnsupported(mlir::Operation *op, llvm::StringRef reason) {
    unsupported.try_emplace(op, reason);
  }

  FuncOp func;
  /// The region analyzed: the function's body, or a coroutine's user body.
  mlir::Region *body = nullptr;
  GotoTargets gotoTargets;
  ConstantFolder folder;
  /// The unsupported operations reached, in the order they were reached.
  llvm::SmallMapVector<mlir::Operation *, llvm::StringRef, 1> unsupported;
  /// Flags of the enclosing cleanup scopes that guard a noreturn call in their
  /// cleanup.
  llvm::SmallVector<mlir::Value> noReturnFlags;
  /// The enclosing switches, innermost last. A reachable switch dispatches to
  /// all of its cases, wherever they are nested in its body.
  struct SwitchState {
    bool entered = false;
    bool hasDefault = false;
  };
  llvm::SmallVector<SwitchState> switches;

  /// Makes a switch the innermost one while it is in scope.
  class SwitchScope {
  public:
    SwitchScope(FunctionExitAnalyzer &analyzer, bool entered)
        : switches(analyzer.switches) {
      switches.push_back({entered, /*hasDefault=*/false});
    }
    SwitchScope(const SwitchScope &) = delete;
    SwitchScope &operator=(const SwitchScope &) = delete;
    ~SwitchScope() { switches.pop_back(); }

    /// Whether a default case was dispatched to so far.
    bool hasDefault() const { return switches.back().hasDefault; }

  private:
    llvm::SmallVector<SwitchState> &switches;
  };

  bool inEnteredSwitch() const {
    return !switches.empty() && switches.back().entered;
  }
};

} // namespace

/// The constant values of `op`'s operands, null where unknown, as the region
/// branch interfaces take them. Only conditions select successors, so only
/// `!cir.bool` operands are folded.
static llvm::SmallVector<mlir::Attribute>
getConstantOperands(ConstantFolder &folder, mlir::Operation *op) {
  return llvm::map_to_vector(op->getOperands(), [&](mlir::Value value) {
    return mlir::isa<BoolType>(value.getType()) ? folder.fold(value)
                                                : mlir::Attribute();
  });
}

/// Where a `cir.continue` in `loop`'s body goes: where the end of the body
/// goes.
static mlir::Region &getLatch(LoopOpInterface loop) {
  if (mlir::Region *step = loop.maybeGetStep())
    return *step;
  if (mlir::Region *cleanup = loop.maybeGetCleanup())
    return *cleanup;
  return loop.getCond();
}

/// Whether `op` is a call known not to return, e.g. to a [[noreturn]]
/// function.
static bool isNoReturnCall(mlir::Operation *op) {
  auto call = mlir::dyn_cast<CIRCallOpInterface>(op);
  return call && call.isNoReturn();
}

/// Whether `value` is the address of a noreturn function.
static bool isNoReturnFunctionAddress(mlir::Value value) {
  mlir::FlatSymbolRefAttr symbol;
  if (auto getGlobal = value.getDefiningOp<GetGlobalOp>()) {
    symbol = getGlobal.getNameAttr();
  } else if (auto constant = value.getDefiningOp<ConstantOp>()) {
    auto view = mlir::dyn_cast<GlobalViewAttr>(constant.getValue());
    if (view && !view.getIndices())
      symbol = view.getSymbol();
  }
  if (!symbol)
    return false;
  auto callee = mlir::SymbolTable::lookupNearestSymbolFrom<FuncOp>(
      value.getParentRegion()->getParentOp(), symbol);
  return callee && callee->hasAttr(CIRDialect::getNoReturnAttrName());
}

/// Whether the indirect `call` may call a noreturn function: its callee is a
/// constant address of one, or is loaded from a variable one is stored into.
/// Sema then treats a call right before the end of the body as noreturn.
// TODO: Mirror Sema's areAllValuesNoReturn.
static bool mayCallNoReturnFunctionPointer(CIRCallOpInterface call) {
  if (!call.isIndirect())
    return false;
  mlir::Value callee = call.getIndirectCall();
  if (isNoReturnFunctionAddress(callee))
    return true;
  auto load = callee.getDefiningOp<LoadOp>();
  auto alloca = load ? load.getAddr().getDefiningOp<AllocaOp>() : AllocaOp();
  return alloca && llvm::any_of(alloca->getUsers(), [&](mlir::Operation *user) {
           auto store = mlir::dyn_cast<StoreOp>(user);
           return store && store.getAddr() == alloca.getResult() &&
                  isNoReturnFunctionAddress(store.getValue());
         });
}

/// Adds to `flags` the variables guarding a noreturn call in the `cleanup`
/// region of a cleanup scope, e.g. destroying a temporary with a noreturn
/// destructor made in one arm of a conditional operator.
static void collectNoReturnFlags(mlir::Region &cleanup,
                                 llvm::SmallVectorImpl<mlir::Value> &flags) {
  if (!cleanup.hasOneBlock())
    return;
  for (IfOp ifOp : cleanup.front().getOps<IfOp>()) {
    auto load = ifOp.getCondition().getDefiningOp<LoadOp>();
    // The call is in the entry block, which runs whole.
    if (load && load.getAddr().getDefiningOp<AllocaOp>() &&
        llvm::any_of(ifOp.getThenRegion().front(),
                     [](mlir::Operation &op) { return isNoReturnCall(&op); }))
      flags.push_back(load.getAddr());
  }
}

/// `__builtin_assume(0)` is noreturn for the CFG check.
static bool isAssumeFalse(ConstantFolder &folder, mlir::Operation *op) {
  auto assume = mlir::dyn_cast<AssumeOp>(op);
  return assume && folder.foldBool(assume.getPredicate()) == false;
}

/// The only operation with regions in a single-block \p region, if any.
static mlir::Operation *getOnlyRegionOp(mlir::Region &region) {
  if (!region.hasOneBlock())
    return nullptr;
  mlir::Operation *found = nullptr;
  for (mlir::Operation &op : region.front()) {
    if (op.getNumRegions() == 0)
      continue;
    if (found)
      return nullptr;
    found = &op;
  }
  return found;
}

/// The code written in a coroutine's body, without the implicit `try` (and the
/// `if` around it) CIRGen adds with exceptions: leaving those is not reaching
/// the end of the body.
// TODO: Drop this once CIRGen emits that handling in the coroutine's planned
// `unwind` region, leaving only the user's code in `body`.
static mlir::Region &getCoroutineUserBody(CoroutineOp coro) {
  mlir::Operation *op = getOnlyRegionOp(coro.getBody());
  if (auto ifOp = mlir::dyn_cast_if_present<IfOp>(op);
      ifOp && ifOp.getElseRegion().empty())
    op = getOnlyRegionOp(ifOp.getThenRegion());
  if (auto scope = mlir::dyn_cast_if_present<ScopeOp>(op))
    op = getOnlyRegionOp(scope.getScopeRegion());
  if (auto tryOp = mlir::dyn_cast_if_present<TryOp>(op))
    return tryOp.getTryRegion();
  return coro.getBody();
}

void FunctionExitAnalyzer::run(FunctionExitResult &result) {
  // For a coroutine, the end is that of the code written in its body, and
  // co_return is its return.
  body = &func.getBody();
  if (func.getCoroutineKind().has_value()) {
    CoroutineOp coro;
    func.walk<mlir::WalkOrder::PreOrder>([&](CoroutineOp op) {
      coro = op;
      return mlir::WalkResult::interrupt();
    });
    if (!coro) {
      result.unsupported.push_back({func, "coroutine without a cir.coroutine"});
      return;
    }
    body = &getCoroutineUserBody(coro);
  }

  // Without gotos, one walk.
  Exits exits;
  do {
    gotoTargets.startWalk();
    exits = visitRegion(*body, /*entered=*/true);
  } while (gotoTargets.finishWalk());

  if (!unsupported.empty()) {
    for (auto [op, reason] : unsupported)
      result.unsupported.push_back({op, reason});
    return;
  }
  bool explicitReturn = mayExitVia(exits, Exits::ExplicitReturn);
  if (!mayExitVia(exits, Exits::Normal | Exits::ImplicitReturn))
    result.kind = explicitReturn ? FunctionExitKind::ReturnOnly
                                 : FunctionExitKind::NoReturn;
  else if (explicitReturn || mayExitVia(exits, Exits::NoReturn))
    result.kind = FunctionExitKind::MayReachEnd;
  else
    result.kind = FunctionExitKind::MustReachEnd;
}

bool GotoTargets::finishWalk() {
  size_t numTargets = targets.size();
  targets.insert_range(reachedGotos);
  if (reachedIndirectGoto)
    addAddressTakenLabels();
  if (targets.size() == numTargets)
    return false;
  updateTargetAncestors();
  return true;
}

void GotoTargets::addAddressTakenLabels() {
  if (addedAddressTakenLabels)
    return;
  addedAddressTakenLabels = true;
  mlir::StringAttr funcName = func.getSymNameAttr();
  auto addFromOp = [&](mlir::Operation *op) {
    walkBlockAddressLabels(
        op, [&](mlir::StringAttr labelFunc, mlir::StringAttr label) {
          if (labelFunc == funcName)
            targets.insert(label);
        });
  };
  func.getBody().walk(addFromOp);
  // As in the CFG, addresses taken in static initializers count too.
  targets.insert_range(globalAddresses.lookup(funcName));
}

void GotoTargets::updateTargetAncestors() {
  if (labels.empty())
    func.getBody().walk([&](LabelOp label) { labels.push_back(label); });
  targetAncestors.clear();
  for (LabelOp label : labels) {
    if (!targets.contains(label.getLabelAttr()))
      continue;
    for (mlir::Operation *parent = label->getParentOp(); parent != func;
         parent = parent->getParentOp())
      if (!targetAncestors.insert(parent).second)
        break;
  }
}

Exits FunctionExitAnalyzer::visitRegion(mlir::Region &region, bool entered,
                                        BranchTerminators *branchTerms) {
  if (region.empty())
    return entered ? Exits::Normal : Exits::None;

  // Dead code is still walked when a goto or a switch dispatch may enter it,
  // and walked again if it turns out live.
  bool mayHideCase = inEnteredSwitch();
  auto mustVisitDead = [&](mlir::Operation &op) {
    return (mayHideCase && op.getNumRegions() != 0) ||
           gotoTargets.enclosesTarget(&op);
  };
  // Most regions have a single block, which an inline map holds without
  // allocating.
  Exits exits = Exits::None;
  llvm::SmallDenseMap<mlir::Block *, bool, 4> visited;
  llvm::SmallVector<std::pair<mlir::Block *, bool>> worklist;
  worklist.push_back({&region.front(), entered});
  if (!region.hasOneBlock() && (mayHideCase || !gotoTargets.empty()))
    for (mlir::Block &block : llvm::drop_begin(region))
      if (llvm::any_of(block, [&](mlir::Operation &op) {
            return gotoTargets.isTarget(&op) || mustVisitDead(op);
          }))
        worklist.push_back({&block, false});

  while (!worklist.empty()) {
    auto [block, live] = worklist.pop_back_val();
    auto [it, inserted] = visited.try_emplace(block, live);
    if (!inserted) {
      if (it->second || !live)
        continue;
      it->second = true;
    }

    // Querying the terminator trait once per block rather than per operation
    // is measurably faster.
    mlir::Operation *terminator =
        block->mightHaveTerminator() ? &block->back() : nullptr;
    llvm::SmallVector<mlir::Block *> liveSuccessors;
    for (mlir::Operation &op : *block) {
      if (!live) {
        if (gotoTargets.isTarget(&op)) {
          live = true;
          continue;
        }
        if (!mustVisitDead(op))
          continue;
      }

      if (op.getNumRegions() != 0) {
        Exits opExits = visitStructured(&op, live);
        exits |= opExits & escapingExits;
        live = mayExitVia(opExits, Exits::Normal);
        continue;
      }

      if (!live)
        continue;

      auto call = mlir::dyn_cast<CIRCallOpInterface>(op);
      if (call && mayCallNoReturnFunctionPointer(call))
        markUnsupported(&op, "call through a pointer to a noreturn function");

      if (auto throwOp = mlir::dyn_cast<ThrowOp>(op);
          throwOp && isCaughtByCatchAll(throwOp)) {
        // The handlers are entered with the try.
        live = false;
      } else if ((call && call.isNoReturn()) || isAssumeFalse(folder, &op) ||
                 mlir::isa<ThrowOp>(op) || setsNoReturnFlag(op)) {
        exits |= Exits::NoReturn;
        // A noreturn cir.try_call may still unwind.
        if (auto tryCall = mlir::dyn_cast<TryCallOp>(op))
          liveSuccessors.push_back(tryCall.getUnwindDest());
        live = false;
      } else if (&op == terminator) {
        visitTerminator(&op, exits, liveSuccessors, branchTerms);
        live = false;
      }
    }

    // A block without a terminator falls through to the region's parent.
    if (live)
      exits |= Exits::Normal;

    for (mlir::Block *succ : liveSuccessors)
      worklist.push_back({succ, true});
  }
  return exits;
}

void FunctionExitAnalyzer::visitTerminator(
    mlir::Operation *op, Exits &exits,
    llvm::SmallVectorImpl<mlir::Block *> &liveSuccessors,
    BranchTerminators *branchTerms) {
  llvm::TypeSwitch<mlir::Operation *>(op)
      // cir.resume unwinds: its edge to the parent is not a normal exit.
      .Case<ResumeOp>([](ResumeOp) {})
      // Check the terminators leaving the function first: some are
      // ReturnLike, and so region branch terminators too.
      .Case<CoReturnOp>([&](CoReturnOp) { exits |= Exits::ExplicitReturn; })
      .Case<ReturnOp>([&](ReturnOp ret) {
        exits |=
            ret.getImplicit() ? Exits::ImplicitReturn : Exits::ExplicitReturn;
      })
      // User traps and __builtin_unreachable are noreturn, like in the CFG.
      .Case<TrapOp, UnreachableOp>([&](auto term) {
        exits |= term.getImplicit() ? Exits::ImplicitReturn : Exits::NoReturn;
      })
      .Case<mlir::RegionBranchTerminatorOpInterface>([&](auto branchTerm) {
        if (branchTerms)
          branchTerms->push_back(branchTerm);
        else
          exits |= Exits::Normal;
      })
      .Case<BreakOp>([&](BreakOp) { exits |= Exits::Break; })
      .Case<ContinueOp>([&](ContinueOp) { exits |= Exits::Continue; })
      .Case<BrCondOp>([&](BrCondOp brCond) {
        std::optional<bool> value = folder.foldBool(brCond.getCond());
        if (value != false)
          liveSuccessors.push_back(brCond.getDestTrue());
        if (value != true)
          liveSuccessors.push_back(brCond.getDestFalse());
      })
      .Case<GotoOp>([&](GotoOp gotoOp) { gotoTargets.addReachedGoto(gotoOp); })
      .Case<IndirectGotoOp>(
          [&](IndirectGotoOp) { gotoTargets.addReachedIndirectGoto(); })
      // Everything else with successors (cir.br, cir.switch.flat, ...)
      // reaches all of them.
      .Default([&](mlir::Operation *op) {
        llvm::append_range(liveSuccessors, op->getSuccessors());
      });
}

/// Whether a catch-all handler catches `op`. As in the CFG, a try without one
/// passes the exception on to the enclosing try.
bool FunctionExitAnalyzer::isCaughtByCatchAll(ThrowOp op) const {
  for (mlir::Region *region = op->getParentRegion(); region != body;
       region = region->getParentOp()->getParentRegion()) {
    auto tryOp = mlir::dyn_cast<TryOp>(region->getParentOp());
    if (tryOp && region == &tryOp.getTryRegion() &&
        llvm::any_of(tryOp.getHandlerTypes(), llvm::IsaPred<CatchAllAttr>))
      return true;
  }
  return false;
}

/// Whether `op` sets a flag guarding a noreturn call in the cleanup of an
/// enclosing cleanup scope: leaving the scope then does not return.
bool FunctionExitAnalyzer::setsNoReturnFlag(mlir::Operation &op) const {
  if (noReturnFlags.empty())
    return false;
  auto store = mlir::dyn_cast<StoreOp>(op);
  if (!store || !llvm::is_contained(noReturnFlags, store.getAddr()))
    return false;
  auto value = store.getValue().getDefiningOp<ConstantOp>();
  auto set = value ? mlir::dyn_cast<BoolAttr>(value.getValue()) : BoolAttr();
  return set && set.getValue();
}

Exits FunctionExitAnalyzer::visitStructured(mlir::Operation *op, bool entered) {
  if (auto switchOp = mlir::dyn_cast<SwitchOp>(op))
    return visitSwitch(switchOp, entered);
  if (auto cleanupScope = mlir::dyn_cast<CleanupScopeOp>(op))
    return visitCleanupScope(cleanupScope, entered);

  if (auto caseOp = mlir::dyn_cast<CaseOp>(op)) {
    // A case is entered by falling through from the previous one or by the
    // switch dispatching to it.
    bool dispatched = inEnteredSwitch();
    if (dispatched && caseOp.getKind() == CaseOpKind::Default)
      switches.back().hasDefault = true;
    return visitRegion(caseOp.getCaseRegion(), entered || dispatched);
  }

  // The region successors of other dialects' operations may end in
  // terminators this analysis does not know.
  auto regionBranch = mlir::dyn_cast<mlir::RegionBranchOpInterface>(op);
  if (regionBranch && mlir::isa<CIRDialect>(op->getDialect()))
    return visitRegionBranch(regionBranch, entered);

  // Anything else completes whenever reached.
  Exits exits = entered ? Exits::Normal : Exits::None;
  for (mlir::Region &region : op->getRegions())
    exits |= visitRegion(region, entered) & escapingExits;
  return exits;
}

Exits FunctionExitAnalyzer::visitRegionBranch(mlir::RegionBranchOpInterface op,
                                              bool entered) {
  enum class Visit : uint8_t { None, Dead, Live };
  llvm::SmallVector<Visit, 4> visits(op->getNumRegions(), Visit::None);
  llvm::SmallVector<std::pair<mlir::Region *, bool>, 4> worklist;
  bool completes = false;
  auto addSuccessors = [&](llvm::ArrayRef<mlir::RegionSuccessor> successors) {
    for (const mlir::RegionSuccessor &successor : successors) {
      if (successor.isOperation())
        completes = true;
      else if (visits[successor.getSuccessor()->getRegionNumber()] !=
               Visit::Live)
        worklist.push_back({successor.getSuccessor(), true});
    }
  };

  llvm::SmallVector<mlir::RegionSuccessor> successors;
  if (entered) {
    op.getEntrySuccessorRegions(getConstantOperands(folder, op), successors);
    addSuccessors(successors);
  }

  // Regions control does not enter are still walked when a goto or a switch
  // dispatch may enter them.
  bool mayVisitDead = inEnteredSwitch() || gotoTargets.enclosesTarget(op);
  auto loop = mlir::dyn_cast<LoopOpInterface>(op.getOperation());
  Exits exits = Exits::None;
  while (true) {
    while (!worklist.empty()) {
      auto [region, live] = worklist.pop_back_val();
      Visit &visit = visits[region->getRegionNumber()];
      if (visit == Visit::Live || (visit == Visit::Dead && !live))
        continue;
      visit = live ? Visit::Live : Visit::Dead;

      llvm::SmallVector<mlir::RegionBranchTerminatorOpInterface> branchTerms;
      Exits regionExits = visitRegion(*region, live, &branchTerms);
      exits |= regionExits & escapingExits;
      // Falling off the end of a region returns to the operation.
      if (mayExitVia(regionExits, Exits::Normal))
        completes = true;
      for (mlir::RegionBranchTerminatorOpInterface term : branchTerms) {
        llvm::SmallVector<mlir::Attribute> operands =
            getConstantOperands(folder, term);
        successors.clear();
        term.getSuccessorRegions(operands, successors);
        // A loop condition keeps its exit for any cir.break in the body, but
        // the reached breaks are already Break exits.
        auto cond = mlir::isa<ConditionOp>(term)
                        ? mlir::dyn_cast_if_present<BoolAttr>(operands.front())
                        : BoolAttr();
        if (loop && cond && cond.getValue())
          llvm::erase_if(successors, [&](const mlir::RegionSuccessor &succ) {
            return succ.getSuccessor() != &loop.getBody();
          });
        addSuccessors(successors);
      }
      if (loop && mayExitVia(regionExits, Exits::Continue))
        addSuccessors(mlir::RegionSuccessor(&getLatch(loop)));
    }

    if (!entered || mayVisitDead) {
      for (mlir::Region &region : op->getRegions())
        if (visits[region.getRegionNumber()] == Visit::None)
          worklist.push_back({&region, false});
    }
    if (worklist.empty())
      break;
  }

  // Breaks and continues stop at a loop; what leaves the function leaves it.
  if (loop) {
    completes |= mayExitVia(exits, Exits::Break);
    exits &= functionExits;
  }
  return completes ? exits | Exits::Normal : exits;
}

Exits FunctionExitAnalyzer::visitSwitch(SwitchOp op, bool entered) {
  // TODO: Dispatch only to the matching case, as the CFG does.
  if (entered && folder.fold(op.getCondition()))
    markUnsupported(op, "switch on a constant condition");

  // The switch body is entered through its cases only, so code ahead of the
  // first case is dead.
  SwitchScope scope(*this, entered);
  Exits bodyExits = visitRegion(op.getBody(), /*entered=*/false);

  // Breaks stop at the switch; continues and what leaves the function leave
  // it.
  Exits exits = bodyExits & (Exits::Continue | functionExits);
  // As in the CFG check, a switch listing every enumerator has no implicit
  // default edge.
  if (mayExitVia(bodyExits, Exits::Normal | Exits::Break) ||
      (entered && !scope.hasDefault() && !op.getAllEnumCasesCovered()))
    exits |= Exits::Normal;
  return exits;
}

Exits FunctionExitAnalyzer::visitCleanupScope(CleanupScopeOp op, bool entered) {
  if (op.getCleanupKind() == CleanupKind::EH)
    return visitRegion(op.getBodyRegion(), entered);

  // Leaving the body with a flag set that guards a noreturn call in the
  // cleanup does not return.
  size_t numFlags = noReturnFlags.size();
  collectNoReturnFlags(op.getCleanupRegion(), noReturnFlags);
  Exits bodyExits = visitRegion(op.getBodyRegion(), entered);
  noReturnFlags.truncate(numFlags);

  // A cleanup that cannot complete (e.g. a noreturn destructor) stops every
  // path leaving the body.
  bool leavesBody = mayExitVia(bodyExits, Exits::Normal | escapingExits);
  Exits cleanupExits = visitRegion(op.getCleanupRegion(), leavesBody);
  if (!leavesBody)
    return bodyExits;
  if (!mayExitVia(cleanupExits, Exits::Normal))
    return Exits::NoReturn;
  // The cleanup's own ways of leaving the function add to the body's.
  return bodyExits | (cleanupExits & functionExits);
}

/// The remark tag for `kind`.
static llvm::StringRef stringifyFunctionExitKind(FunctionExitKind kind) {
  switch (kind) {
  case FunctionExitKind::Unknown:
    return "unknown";
  case FunctionExitKind::ReturnOnly:
    return "return_only";
  case FunctionExitKind::NoReturn:
    return "no_return";
  case FunctionExitKind::MayReachEnd:
    return "may_reach_end";
  case FunctionExitKind::MustReachEnd:
    return "must_reach_end";
  }
  llvm_unreachable("unknown FunctionExitKind");
}

/// A plain description of `kind`.
static llvm::StringRef describeFunctionExitKind(FunctionExitKind kind) {
  switch (kind) {
  case FunctionExitKind::Unknown:
    return "the body could not be analyzed";
  case FunctionExitKind::ReturnOnly:
    return "control returns but never reaches the end of the body";
  case FunctionExitKind::NoReturn:
    return "control never returns or reaches the end of the body";
  case FunctionExitKind::MayReachEnd:
    return "control reaches the end of the body on some paths";
  case FunctionExitKind::MustReachEnd:
    return "control leaves only by reaching the end of the body";
  }
  llvm_unreachable("unknown FunctionExitKind");
}

bool cir::mustReturnValue(FuncOp func) {
  // Reaching the end of a coroutine whose promise has return_void() is a
  // co_return, which the analysis classifies as a return.
  if (func.getFunctionType().hasVoidReturn() && !func.getCoroutineKind())
    return false;
  return !func->hasAttr(CIRDialect::getNoReturnAttrName()) &&
         !func->hasAttr(CIRDialect::getNakedAttrName());
}

bool FunctionExitResult::mayReachEndWithoutValue() const {
  return (kind == FunctionExitKind::MayReachEnd ||
          kind == FunctionExitKind::MustReachEnd) &&
         mustReturnValue(func);
}

void FunctionExitResult::emitRemark(llvm::StringRef subCategory) const {
  auto opts = mlir::remark::RemarkOpts::name("function-exit")
                  .category("function-exit")
                  .subCategory(subCategory);
  mlir::remark::analysis(func->getLoc(), opts)
      << mlir::remark::metric("Kind", stringifyFunctionExitKind(kind))
      << mlir::remark::add("{0}", describeFunctionExitKind(kind));
  for (const Unsupported &entry : unsupported)
    mlir::remark::missed(entry.op->getLoc(), opts)
        << mlir::remark::reason("{0}", entry.reason);
}

llvm::SmallVector<FunctionExitResult>
cir::analyzeFunctionExits(mlir::ModuleOp module) {
  // Declarations and aliases have no body to analyze.
  llvm::SmallVector<FuncOp> funcs;
  for (FuncOp func : module.getOps<FuncOp>())
    if (!func.getBody().empty())
      funcs.push_back(func);
  return analyzeFunctionExits(module, funcs);
}

llvm::SmallVector<FunctionExitResult>
cir::analyzeFunctionExits(mlir::ModuleOp module, llvm::ArrayRef<FuncOp> funcs) {
  llvm::TimeTraceScope timeScope("CIRFunctionExitAnalysis");
  llvm::SmallVector<FunctionExitResult> results;
  results.reserve(funcs.size());
  for (FuncOp func : funcs) {
    assert(!func.getBody().empty() && func->getParentOp() == module &&
           "expected a function defined in the module");
    results.emplace_back().func = func;
  }

  // Waking the thread pool costs about as much as analyzing a thousand
  // functions, so smaller modules stay on this thread. Otherwise each task
  // takes every `numTasks`-th function, spreading out costly ones.
  constexpr size_t minFuncsForThreads = 1024;
  constexpr size_t funcsPerTask = 64;
  size_t numTasks = results.size() < minFuncsForThreads
                        ? 1
                        : llvm::divideCeil(results.size(), funcsPerTask);
  GlobalBlockAddresses globalAddresses(module);
  mlir::parallelFor(module.getContext(), 0, numTasks, [&](size_t task) {
    for (size_t i = task; i < results.size(); i += numTasks)
      FunctionExitAnalyzer(results[i].func, globalAddresses).run(results[i]);
  });
  return results;
}
