//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that replaces symbolic `cir.goto` operations
// with control-flow edges, so that the CFG and the region-branch interfaces
// describe every way into a block.
//
// A goto whose label is in the same region becomes a `cir.br`. Any other goto
// stores its label's id in a destination slot, leaves each region between it
// and the closest region that also holds the label through that region's
// normal exit, and is routed onward after each region's op by a dispatch on
// the slot:
//
//   cir.if %c {                       cir.store %zero, %slot
//     cir.goto "out"          ==>     cir.if %c {
//   }                                   cir.store %id, %slot
//   ...                                 cir.yield
//   ^bb1:                             }
//     cir.label "out"                 %v = cir.load %slot
//                                     cir.switch.flat %v : ^cont [
//                                       id: ^to_out ]
//
// Leaving a region the normal way runs exactly what a goto out of it runs:
// a cleanup scope's normal cleanup, a catch handler's end_catch, a loop's
// per-iteration cleanup.
//
// From there the goto enters each region between it and the label through
// that region's entry. The op is steered into the right region without
// evaluating anything the goto skips: its condition or switch value becomes an
// argument of a block right before it, which the goto path sets directly, and
// a while or for loop yields true from its condition without computing it.
// At the start of the region, after its allocas, a dispatch on the slot sends
// the goto on toward the label. No structured op is flattened.
//
// A computed goto becomes a goto to one block that branches on the address
// with `cir.indirect_br`. No `cir.goto` or `cir.indirect_goto` survives the
// pass; one it cannot route, which Sema rejects, is an error.
//
// It is a module pass: whether a label's address is taken depends on
// `cir.global` and `cir.const` attributes anywhere in the module, which a
// function pass may not read. The functions are then processed in parallel.
//
//===----------------------------------------------------------------------===//

#include "PassDetail.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Threading.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "clang/CIR/Dialect/Builder/CIRBaseBuilder.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"
#include "clang/CIR/Interfaces/CIRLoopOpInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;

#define GEN_PASS_DEF_GOTOELIMINATION
#include "clang/CIR/Dialect/Passes.h.inc"

namespace {

/// How control leaves a region of a structured op when a goto crosses it.
enum class RegionExit {
  /// `cir.break`: loop bodies, switch bodies and case regions.
  Break,
  /// `cir.yield` in place: cleanup scope bodies, whose cleanup collects
  /// yields from any block.
  Yield,
  /// `cir.br` to a block that holds only the region's final `cir.yield`:
  /// if, scope, ternary, try and catch handler regions and loop steps, which
  /// must exit from their last block. A region that yields values gets
  /// `#cir.poison` for them on the goto path.
  ExitBlock,
  /// `cir.br` to the block holding the loop's `cir.condition`, passing false:
  /// loop conditions.
  Condition,
};

} // namespace

/// Returns how to leave `region` on the way out of it, or std::nullopt if a
/// goto cannot leave it.
static std::optional<RegionExit> getRegionExit(Region &region) {
  Operation *op = region.getParentOp();
  if (isa<cir::SwitchOp>(op))
    return RegionExit::Break;
  // A cir.break in a case region binds to the switch only if the case is a
  // direct child of it.
  if (auto caseOp = dyn_cast<cir::CaseOp>(op))
    return isa<cir::SwitchOp>(caseOp->getParentOp())
               ? std::optional(RegionExit::Break)
               : std::nullopt;
  if (auto loop = dyn_cast<cir::LoopOpInterface>(op)) {
    if (&region == &loop.getBody())
      return RegionExit::Break;
    if (&region == &loop.getCond())
      return RegionExit::Condition;
    if (&region == loop.maybeGetStep())
      return RegionExit::ExitBlock;
    return std::nullopt;
  }
  if (auto cleanup = dyn_cast<cir::CleanupScopeOp>(op))
    return &region == &cleanup.getBodyRegion()
               ? std::optional(RegionExit::Yield)
               : std::nullopt;
  if (isa<cir::IfOp, cir::ScopeOp, cir::TernaryOp, cir::TryOp>(op))
    return RegionExit::ExitBlock;
  return std::nullopt;
}

/// The loop whose step region is `region`, if any.
static cir::LoopOpInterface getSteppedLoop(Region &region) {
  auto loop = dyn_cast<cir::LoopOpInterface>(region.getParentOp());
  return loop && loop.maybeGetStep() == &region ? loop : nullptr;
}

/// The op that holds `region` one level up: the switch for a case region,
/// whose body is not a level of its own, otherwise the region's parent.
static Operation *getRegionOwner(Region &region) {
  Operation *op = region.getParentOp();
  if (isa<cir::CaseOp>(op))
    return op->getParentOp();
  return op;
}

/// Returns the smallest value that no direct case of `switchOp` matches, or
/// std::nullopt if the cases cover every value of the condition's type.
static std::optional<APInt> getUnusedCaseValue(cir::SwitchOp switchOp) {
  auto condType = cast<cir::IntType>(switchOp.getCondition().getType());
  SmallVector<std::pair<APInt, APInt>> taken;
  for (Operation &op : switchOp.getBody().getOps()) {
    auto other = dyn_cast<cir::CaseOp>(op);
    if (!other)
      continue;
    ArrayAttr values = other.getValue();
    if (other.getKind() == cir::CaseOpKind::Range) {
      taken.emplace_back(cast<cir::IntAttr>(values[0]).getValue(),
                         cast<cir::IntAttr>(values[1]).getValue());
      continue;
    }
    for (Attribute value : values) {
      APInt v = cast<cir::IntAttr>(value).getValue();
      taken.emplace_back(v, v);
    }
  }
  // Sweep the cases by lower bound: the candidate is uncovered once the next
  // case starts above it.
  bool isSigned = condType.isSigned();
  llvm::sort(taken, [&](const auto &a, const auto &b) {
    return isSigned ? a.first.slt(b.first) : a.first.ult(b.first);
  });
  APInt candidate(condType.getWidth(), 0);
  for (auto &[lo, hi] : taken) {
    if (isSigned ? candidate.slt(lo) : candidate.ult(lo))
      break;
    if (isSigned ? candidate.sgt(hi) : candidate.ugt(hi))
      continue;
    if (hi.isAllOnes() || (isSigned && hi.isMaxSignedValue()))
      return std::nullopt;
    candidate = hi + 1;
  }
  return candidate;
}

/// Whether `caseOp` is a GNU range whose upper bound is below its lower one,
/// which no value matches.
static bool isEmptyRange(cir::SwitchOp switchOp, cir::CaseOp caseOp) {
  if (caseOp.getKind() != cir::CaseOpKind::Range)
    return false;
  APInt lo = cast<cir::IntAttr>(caseOp.getValue()[0]).getValue();
  APInt hi = cast<cir::IntAttr>(caseOp.getValue()[1]).getValue();
  return cast<cir::IntType>(switchOp.getCondition().getType()).isSigned()
             ? lo.sgt(hi)
             : lo.ugt(hi);
}

/// Returns the case value that steers `switchOp` into `caseOp`, or
/// std::nullopt if there is none: for the default case, a value no other case
/// matches; for an empty range, none.
static std::optional<APInt> getSteeringValue(cir::SwitchOp switchOp,
                                             cir::CaseOp caseOp) {
  if (isEmptyRange(switchOp, caseOp))
    return std::nullopt;
  if (caseOp.getKind() != cir::CaseOpKind::Default)
    return cast<cir::IntAttr>(caseOp.getValue()[0]).getValue();
  return getUnusedCaseValue(switchOp);
}

/// Whether a goto can enter `region` from the op that holds it.
static bool canEnter(Region &region) {
  Operation *op = region.getParentOp();
  if (auto scope = dyn_cast<cir::ScopeOp>(op))
    return scope->getNumResults() == 0;
  if (isa<cir::IfOp>(op))
    return true;
  if (auto loop = dyn_cast<cir::LoopOpInterface>(op))
    return &region == &loop.getBody() && !loop.maybeGetCleanup();
  if (auto cleanup = dyn_cast<cir::CleanupScopeOp>(op))
    return &region == &cleanup.getBodyRegion();
  if (auto caseOp = dyn_cast<cir::CaseOp>(op)) {
    auto switchOp = dyn_cast<cir::SwitchOp>(caseOp->getParentOp());
    return switchOp && getSteeringValue(switchOp, caseOp);
  }
  return false;
}

/// The operand of `op` that a goto steers, if any.
static OpOperand *getSteeredOperand(Operation *op) {
  if (auto ifOp = dyn_cast<cir::IfOp>(op))
    return &ifOp.getConditionMutable();
  if (auto switchOp = dyn_cast<cir::SwitchOp>(op))
    return &switchOp.getConditionMutable();
  return nullptr;
}

/// Whether `op` computes its result from its attributes alone, such as
/// `cir.const` and `cir.get_global`, so that a copy next to any use is the same
/// value.
static bool isRematerializable(Operation *op) {
  return op && op->getNumOperands() == 0 && op->getNumRegions() == 0 &&
         isPure(op);
}

/// Copies each rematerializable value next to the uses that it no longer
/// dominates once gotos branch past its definition.
static void rematerializeUndominatedUses(cir::FuncOp func,
                                         RewriterBase &rewriter) {
  DominanceInfo dominance(func);
  SmallVector<OpOperand *> uses;
  func.walk([&](Operation *user) {
    for (OpOperand &use : user->getOpOperands()) {
      Operation *def = use.get().getDefiningOp();
      if (isRematerializable(def) && !dominance.properlyDominates(def, user))
        uses.push_back(&use);
    }
  });
  OpBuilder::InsertionGuard guard(rewriter);
  for (OpOperand *use : uses) {
    Operation *user = use->getOwner();
    rewriter.setInsertionPoint(user);
    Value copy = rewriter.clone(*use->get().getDefiningOp())->getResult(0);
    rewriter.modifyOpInPlace(user, [&] { use->set(copy); });
  }
}

/// Whether control may reach `op` through a new block right before it
/// without breaking dominance. That holds unless an op at or after `op` uses
/// a value, other than an alloca, an argument of the region's entry block,
/// `op`'s own steered operand or a value that can be copied next to its uses,
/// that is defined in `op`'s region before `op` or in another block of the
/// region.
static bool canBranchTo(Operation *op) {
  Region *region = op->getParentRegion();
  Block *block = op->getBlock();
  OpOperand *steered = getSteeredOperand(op);
  auto isSafe = [&](Operation *user, Value value) {
    if (user == op && steered && value == steered->get())
      return true;
    Operation *def = value.getDefiningOp();
    Block *defBlock =
        def ? def->getBlock() : cast<BlockArgument>(value).getOwner();
    if (defBlock->getParent() != region ||
        isa_and_present<cir::AllocaOp>(def) || isRematerializable(def) ||
        (!def && defBlock->isEntryBlock()))
      return true;
    return defBlock == block && def && !def->isBeforeInBlock(op);
  };
  for (Operation *at = op; at; at = at->getNextNode()) {
    WalkResult result = at->walk([&](Operation *user) {
      for (Value value : user->getOperands())
        if (!isSafe(user, value))
          return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return false;
  }
  return true;
}

/// Returns the first op of `block` that is not an alloca.
static Block::iterator getFirstNonAlloca(Block &block) {
  return llvm::find_if(block,
                       [](Operation &op) { return !isa<cir::AllocaOp>(op); });
}

/// Makes `region` leave only from a final block that does nothing but yield,
/// as if, scope, ternary and try regions must, and returns that block. The
/// region's yields, which a case region may have in any block, branch to it
/// and pass the values they yield as the block's arguments.
static Block *sinkYieldsToLastBlock(Region &region, RewriterBase &rewriter) {
  // Blocks of a dispatch under construction have no terminator yet.
  SmallVector<cir::YieldOp> yields;
  for (Block &block : region)
    if (auto yield = dyn_cast_if_present<cir::YieldOp>(
            block.empty() ? nullptr : &block.back()))
      yields.push_back(yield);
  TypeRange types = region.getParentOp()->getResultTypes();
  Block *last = &region.back();
  if (types.empty() && yields.size() == 1 && llvm::hasSingleElement(*last) &&
      yields.front()->getBlock() == last)
    return last;
  OpBuilder::InsertionGuard guard(rewriter);
  Location loc = region.getParentOp()->getLoc();
  SmallVector<Location> locs(types.size(), loc);
  Block *exit = rewriter.createBlock(&region, region.end(), types, locs);
  cir::YieldOp::create(rewriter, loc, exit->getArguments());
  for (cir::YieldOp yield : yields) {
    rewriter.setInsertionPoint(yield);
    rewriter.replaceOpWithNewOp<cir::BrOp>(yield, exit, yield.getArgs());
  }
  return exit;
}

namespace {

/// A goto to a label in another region. It leaves `exitedRegions`, innermost
/// first, then enters `enteredRegions`, outermost first.
struct Jump {
  cir::GotoOp gotoOp;
  Block *dest;
  SmallVector<Region *, 4> exitedRegions;
  SmallVector<Region *, 4> enteredRegions;
  /// The loop whose step the goto leaves for the loop's own body. The goto
  /// stays in the loop: the condition, which runs after the step, yields true
  /// for it.
  cir::LoopOpInterface reenteredLoop = nullptr;
};

/// Routes gotos through a destination slot. Each op a goto leaves is followed
/// by a dispatch block that loads the slot and switches on it, and each region
/// a goto enters starts with one, so gotos to different labels can share the
/// same op.
class GotoRewriter {
public:
  /// Routes gotos whose code keeps its allocas in `scope`, the entry block of
  /// the function or of an OpenMP or OpenACC region.
  GotoRewriter(Block &scope, IRRewriter &rewriter)
      : scope(scope), rewriter(rewriter),
        s32Type(cir::IntType::get(rewriter.getContext(), 32,
                                  /*isSigned=*/true)) {}

  void rewrite(MutableArrayRef<Jump> jumps);

private:
  /// A dispatch on the slot: `cont` is where normal execution continues, and
  /// each destination id maps to the block that takes it on.
  struct Dispatch {
    Block *dispatchBlock;
    Block *cont;
    llvm::MapVector<unsigned, Block *> cases;
  };

  Value createConstant(Location loc, unsigned value);
  void storeId(Location loc, unsigned id);
  void createExit(Region &region, Location loc);
  void createEntry(Region &region, Location loc);
  Block *getOrCreateExitBlock(Region &region);
  void createDispatchesAfter(ArrayRef<Operation *> ops);
  Dispatch &getDispatchAfter(Operation *op);
  Dispatch &getOrCreateDispatchAtEntry(Region &region);
  Block *getOrCreatePreBlock(Operation *op);
  Block *getOrCreateConditionBlock(Region &cond);
  void addCase(Dispatch &dispatch, unsigned id,
               llvm::function_ref<void()> buildCase);
  void buildDispatch(Dispatch &dispatch, Location loc);
  void resetInCatchHandlers();

  Block &scope;
  IRRewriter &rewriter;
  cir::IntType s32Type;
  cir::AllocaOp slot;
  llvm::MapVector<Operation *, Dispatch> dispatchesAfter;
  llvm::MapVector<Region *, Dispatch> dispatchesAtEntry;
  llvm::DenseMap<Operation *, Block *> preBlocks;
  llvm::DenseMap<Region *, Block *> conditionBlocks;
  llvm::DenseMap<Region *, Block *> exitBlocks;
};

} // namespace

Value GotoRewriter::createConstant(Location loc, unsigned value) {
  return cir::ConstantOp::create(rewriter, loc,
                                 cir::IntAttr::get(s32Type, value));
}

void GotoRewriter::storeId(Location loc, unsigned id) {
  cir::StoreOp::create(rewriter, loc, createConstant(loc, id), slot);
}

Block *GotoRewriter::getOrCreateExitBlock(Region &region) {
  Block *&exit = exitBlocks[&region];
  if (!exit)
    exit = sinkYieldsToLastBlock(region, rewriter);
  return exit;
}

void GotoRewriter::createExit(Region &region, Location loc) {
  switch (*getRegionExit(region)) {
  case RegionExit::Break:
    cir::BreakOp::create(rewriter, loc);
    return;
  case RegionExit::Yield:
    cir::YieldOp::create(rewriter, loc);
    return;
  case RegionExit::ExitBlock: {
    Block *exit = getOrCreateExitBlock(region);
    SmallVector<Value> poison;
    for (Type type : exit->getArgumentTypes())
      poison.push_back(
          cir::ConstantOp::create(rewriter, loc, cir::PoisonAttr::get(type)));
    cir::BrOp::create(rewriter, loc, exit, poison);
    return;
  }
  case RegionExit::Condition: {
    Value exit = cir::ConstantOp::create(
        rewriter, loc, cir::BoolAttr::get(rewriter.getContext(), false));
    cir::BrOp::create(rewriter, loc, getOrCreateConditionBlock(region), exit);
    return;
  }
  }
}

void GotoRewriter::createEntry(Region &region, Location loc) {
  // Branch to the block right before the op that holds `region`, passing
  // the value that steers the op into `region`.
  Operation *owner = getRegionOwner(region);
  SmallVector<Value, 1> steering;
  if (auto ifOp = dyn_cast<cir::IfOp>(owner)) {
    bool toThen = &region == &ifOp.getThenRegion();
    steering.push_back(cir::ConstantOp::create(
        rewriter, loc, cir::BoolAttr::get(rewriter.getContext(), toThen)));
  } else if (auto switchOp = dyn_cast<cir::SwitchOp>(owner)) {
    auto caseOp = cast<cir::CaseOp>(region.getParentOp());
    APInt value = *getSteeringValue(switchOp, caseOp);
    steering.push_back(cir::ConstantOp::create(
        rewriter, loc,
        cir::IntAttr::get(switchOp.getCondition().getType(), value)));
  }
  cir::BrOp::create(rewriter, loc, getOrCreatePreBlock(owner), steering);
}

void GotoRewriter::createDispatchesAfter(ArrayRef<Operation *> ops) {
  // The dispatches stay in `ops` order, which buildDispatch follows.
  llvm::MapVector<Block *, SmallVector<Operation *>> opsByBlock;
  for (Operation *op : ops) {
    dispatchesAfter.try_emplace(op);
    opsByBlock[op->getBlock()].push_back(op);
  }

  // Split each block after its last op first, so that a split moves only the
  // ops up to the next split instead of the rest of the block.
  OpBuilder::InsertionGuard guard(rewriter);
  for (auto &[block, blockOps] : opsByBlock) {
    llvm::sort(blockOps, [](Operation *a, Operation *b) {
      return b->isBeforeInBlock(a);
    });
    for (Operation *op : blockOps) {
      Dispatch &dispatch = getDispatchAfter(op);
      // Clear the slot on every way into the op, so that the dispatch after it
      // never sees an id from an earlier goto that an exception interrupted.
      Location loc = op->getLoc();
      rewriter.setInsertionPoint(op);
      storeId(loc, 0);

      dispatch.cont = rewriter.splitBlock(block, std::next(op->getIterator()));
      dispatch.dispatchBlock = rewriter.createBlock(dispatch.cont);
      rewriter.setInsertionPointToEnd(block);
      cir::BrOp::create(rewriter, loc, dispatch.dispatchBlock);
    }
  }
}

GotoRewriter::Dispatch &GotoRewriter::getDispatchAfter(Operation *op) {
  auto it = dispatchesAfter.find(op);
  assert(it != dispatchesAfter.end() && "no dispatch after op");
  return it->second;
}

GotoRewriter::Dispatch &
GotoRewriter::getOrCreateDispatchAtEntry(Region &region) {
  auto [it, inserted] = dispatchesAtEntry.try_emplace(&region);
  Dispatch &dispatch = it->second;
  if (!inserted)
    return dispatch;

  // The dispatch goes after the entry block's allocas, so they dominate
  // everything a goto reaches in the region.
  Block *entry = &region.front();
  dispatch.cont = rewriter.splitBlock(entry, getFirstNonAlloca(*entry));
  dispatch.dispatchBlock = entry;
  return dispatch;
}

Block *GotoRewriter::getOrCreatePreBlock(Operation *op) {
  Block *&pre = preBlocks[op];
  if (pre)
    return pre;

  // Normal execution clears the slot and passes the op's own steered operand
  // on; a goto branches here with the slot set and a constant instead.
  OpBuilder::InsertionGuard guard(rewriter);
  Location loc = op->getLoc();
  Block *block = op->getBlock();
  pre = rewriter.splitBlock(block, op->getIterator());
  SmallVector<Value, 1> normalArgs;
  if (OpOperand *steered = getSteeredOperand(op)) {
    BlockArgument arg = pre->addArgument(steered->get().getType(), loc);
    normalArgs.push_back(steered->get());
    rewriter.modifyOpInPlace(op, [&] { steered->set(arg); });
  }
  rewriter.setInsertionPointToEnd(block);
  storeId(loc, 0);
  cir::BrOp::create(rewriter, loc, pre, normalArgs);
  return pre;
}

Block *GotoRewriter::getOrCreateConditionBlock(Region &cond) {
  Block *&conditionBlock = conditionBlocks[&cond];
  if (conditionBlock)
    return conditionBlock;

  // FlattenCFG expects one cir.condition per loop, in the last block. Move it
  // into a new last block that takes the condition as an argument, so a goto
  // can pass true or false without evaluating the condition. A condition that
  // only ends in gotos has no cir.condition yet.
  SmallVector<cir::ConditionOp, 1> conditions;
  for (Block &block : cond)
    if (auto condition = dyn_cast_if_present<cir::ConditionOp>(
            block.empty() ? nullptr : &block.back()))
      conditions.push_back(condition);
  OpBuilder::InsertionGuard guard(rewriter);
  Location loc = cond.getParentOp()->getLoc();
  conditionBlock = rewriter.createBlock(
      &cond, cond.end(), cir::BoolType::get(rewriter.getContext()), loc);
  cir::ConditionOp::create(rewriter, loc, conditionBlock->getArgument(0));
  for (cir::ConditionOp condition : conditions) {
    rewriter.setInsertionPoint(condition);
    rewriter.replaceOpWithNewOp<cir::BrOp>(condition, conditionBlock,
                                           condition.getCondition());
  }
  return conditionBlock;
}

void GotoRewriter::addCase(Dispatch &dispatch, unsigned id,
                           llvm::function_ref<void()> buildCase) {
  Block *&caseBlock = dispatch.cases[id];
  if (caseBlock)
    return;
  OpBuilder::InsertionGuard guard(rewriter);
  caseBlock = rewriter.createBlock(dispatch.cont);
  buildCase();
}

void GotoRewriter::buildDispatch(Dispatch &dispatch, Location loc) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToEnd(dispatch.dispatchBlock);
  Value id = cir::LoadOp::create(rewriter, loc, slot);
  SmallVector<APInt> caseValues;
  SmallVector<Block *> caseDests;
  SmallVector<ValueRange> caseOperands;
  for (auto [caseId, caseBlock] : dispatch.cases) {
    caseValues.push_back(APInt(32, caseId, /*isSigned=*/true));
    caseDests.push_back(caseBlock);
    caseOperands.push_back(ValueRange());
  }
  cir::SwitchFlatOp::create(rewriter, loc, id, dispatch.cont, ValueRange(),
                            caseValues, caseDests, caseOperands);
}

void GotoRewriter::resetInCatchHandlers() {
  // An exception thrown while a goto is on its way out (by a destructor its
  // cleanup runs) can be caught in this function. The handler's normal
  // completion then continues past ops whose dispatch would otherwise see the
  // interrupted goto's id.
  scope.getParent()->walk([&](cir::BeginCatchOp beginCatch) {
    if (cir::getAllocaScopeBlock(beginCatch) != &scope)
      return;
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(beginCatch);
    storeId(beginCatch.getLoc(), 0);
  });
}

void GotoRewriter::rewrite(MutableArrayRef<Jump> jumps) {
  if (jumps.empty())
    return;

  // One i32 slot for the scope, cleared after its allocas. Ids are 1-based in
  // label order; 0 means no goto is in flight.
  {
    OpBuilder::InsertionGuard guard(rewriter);
    Location loc = scope.getParentOp()->getLoc();
    slot = cir::createDestSlot(scope, rewriter, loc, "__goto_dest_slot");
    slot.setGotoDestSlot(true);
    rewriter.restoreInsertionPoint(
        cir::CIRBaseBuilderTy::getBestAllocaInsertPoint(&scope));
    storeId(loc, 0);
  }

  llvm::DenseMap<Block *, unsigned> ids;
  for (const Jump &jump : jumps)
    ids.try_emplace(jump.dest, ids.size() + 1);

  // Build the structure first: the clearing store before an op a goto leaves
  // must end up before the block a goto enters through, never inside it.
  llvm::SetVector<Operation *> exitedOwners;
  for (Jump &jump : jumps) {
    cir::LoopOpInterface reentered = jump.reenteredLoop;
    for (Region *region : jump.exitedRegions) {
      Operation *owner = getRegionOwner(*region);
      if (owner != reentered)
        exitedOwners.insert(owner);
      if (cir::LoopOpInterface loop = getSteppedLoop(*region))
        getOrCreateDispatchAtEntry(loop.getCond());
    }
  }
  createDispatchesAfter(exitedOwners.getArrayRef());
  for (Jump &jump : jumps) {
    cir::LoopOpInterface reentered = jump.reenteredLoop;
    for (Region *region : jump.enteredRegions) {
      Operation *owner = getRegionOwner(*region);
      if (owner != reentered)
        getOrCreatePreBlock(owner);
      getOrCreateDispatchAtEntry(*region);
      if (auto loop = dyn_cast<cir::LoopOpInterface>(region->getParentOp());
          loop && !isa<cir::DoWhileOp>(loop))
        getOrCreateDispatchAtEntry(loop.getCond());
    }
  }

  for (Jump &jump : jumps) {
    unsigned id = ids.lookup(jump.dest);
    Location loc = jump.gotoOp.getLoc();
    ArrayRef<Region *> exited = jump.exitedRegions;
    ArrayRef<Region *> entered = jump.enteredRegions;
    cir::LoopOpInterface reentered = jump.reenteredLoop;

    // Takes the goto on from the closest region holding both it and the
    // label: into the first entered region, or straight to the label.
    auto continueInward = [&] {
      if (entered.empty()) {
        storeId(loc, 0);
        cir::BrOp::create(rewriter, loc, jump.dest);
      } else {
        createEntry(*entered.front(), loc);
      }
    };

    // After each op the goto leaves, either leave the next region out or go
    // on inward. A goto that stays in its loop never gets past it.
    for (size_t level = 0, e = exited.size(); level != e; ++level) {
      Operation *owner = getRegionOwner(*exited[level]);
      if (owner == reentered)
        continue;
      Dispatch &dispatch = getDispatchAfter(owner);
      addCase(dispatch, id, [&] {
        if (level + 1 == e)
          continueInward();
        else
          createExit(*exited[level + 1], loc);
      });
    }

    // A goto that leaves a loop's step runs its condition next, which then
    // yields false so that the loop ends, unless the goto goes back into the
    // loop's body.
    for (Region *region : exited) {
      cir::LoopOpInterface loop = getSteppedLoop(*region);
      if (loop && loop != reentered) {
        addCase(getOrCreateDispatchAtEntry(loop.getCond()), id, [&] {
          Value exit = cir::ConstantOp::create(
              rewriter, loc, cir::BoolAttr::get(rewriter.getContext(), false));
          cir::BrOp::create(rewriter, loc,
                            getOrCreateConditionBlock(loop.getCond()), exit);
        });
      }
    }

    // At the start of each region the goto enters, either enter the next one
    // or, in the label's region, clear the slot and branch to the label. A
    // while or for loop first yields true from its condition.
    for (size_t level = 0, e = entered.size(); level != e; ++level) {
      Region &region = *entered[level];
      if (auto loop = dyn_cast<cir::LoopOpInterface>(region.getParentOp());
          loop && !isa<cir::DoWhileOp>(loop)) {
        addCase(getOrCreateDispatchAtEntry(loop.getCond()), id, [&] {
          Value enter = cir::ConstantOp::create(
              rewriter, loc, cir::BoolAttr::get(rewriter.getContext(), true));
          cir::BrOp::create(rewriter, loc,
                            getOrCreateConditionBlock(loop.getCond()), enter);
        });
      }
      addCase(getOrCreateDispatchAtEntry(region), id, [&] {
        if (level + 1 == e) {
          storeId(loc, 0);
          cir::BrOp::create(rewriter, loc, jump.dest);
        } else {
          createEntry(*entered[level + 1], loc);
        }
      });
    }

    rewriter.setInsertionPoint(jump.gotoOp);
    storeId(loc, id);
    if (exited.empty())
      continueInward();
    else
      createExit(*exited.front(), loc);
    rewriter.eraseOp(jump.gotoOp);
  }

  for (auto &[op, dispatch] : dispatchesAfter)
    buildDispatch(dispatch, op->getLoc());
  for (auto &[region, dispatch] : dispatchesAtEntry)
    buildDispatch(dispatch, region->getParentOp()->getLoc());

  resetInCatchHandlers();
}

/// Returns the closest region that holds every block of `blocks`.
static Region *getCommonRegion(ArrayRef<Block *> blocks) {
  Region *common = blocks.front()->getParent();
  for (Block *block : blocks.drop_front())
    while (!common->isAncestor(block->getParent()))
      common = common->getParentOp()->getParentRegion();
  return common;
}

namespace {

struct GotoEliminationPass
    : public impl::GotoEliminationBase<GotoEliminationPass> {
  using GotoEliminationBase::GotoEliminationBase;

  void runOnOperation() override;
  LogicalResult runOnFunction(cir::FuncOp func,
                              ArrayRef<StringAttr> attrLabels);
  void normalizeComputedGotos(cir::FuncOp func, IRRewriter &rewriter,
                              ArrayRef<StringAttr> attrLabels,
                              llvm::StringSet<> &labelNames,
                              unsigned &nextLabel);
};

} // namespace

/// Returns the labels of `func` that a goto names or whose address is taken,
/// by a `cir.block_address` op in `func` or by an attribute naming one of
/// `attrLabels`. Only code under such a label can be reached other than by
/// falling into it.
static llvm::DenseSet<StringAttr>
collectNamedLabels(cir::FuncOp func, ArrayRef<StringAttr> attrLabels) {
  llvm::DenseSet<StringAttr> named(llvm::from_range, attrLabels);
  func.walk([&](Operation *op) {
    if (auto gotoOp = dyn_cast<cir::GotoOp>(op))
      named.insert(gotoOp.getLabelAttr());
    else if (auto blockAddr = dyn_cast<cir::BlockAddressOp>(op))
      named.insert(blockAddr.getBlockAddrInfo().getLabel());
  });
  return named;
}

/// Erases the labels in `routed`, which gotos named and whose blocks branches
/// now reach, unless a goto still names them or their address is taken. A
/// label that nothing names stays: it keeps the code after it, which classic
/// codegen emits even when nothing reaches it. Returns the number of labels
/// erased.
static unsigned eraseRoutedLabels(cir::FuncOp func, RewriterBase &rewriter,
                                  const llvm::DenseSet<StringAttr> &routed,
                                  ArrayRef<StringAttr> attrLabels) {
  llvm::DenseSet<StringAttr> named = collectNamedLabels(func, attrLabels);
  SmallVector<cir::LabelOp> erased;
  func.walk([&](cir::LabelOp label) {
    if (routed.contains(label.getLabelAttr()) &&
        !named.contains(label.getLabelAttr()))
      erased.push_back(label);
  });
  for (cir::LabelOp label : erased)
    rewriter.eraseOp(label);
  return erased.size();
}

/// Returns the regions a goto from `from` to a label in `to` leaves and
/// enters, or std::nullopt if one of them cannot be left or entered.
/// `branchable` keeps canBranchTo's answers across the gotos of a function:
/// planning changes no op it inspects.
static std::optional<Jump>
planJump(cir::GotoOp gotoOp, Block *dest,
         llvm::DenseMap<Operation *, bool> &branchable) {
  auto canBranchToCached = [&](Operation *op) {
    auto [it, inserted] = branchable.try_emplace(op);
    if (inserted)
      it->second = canBranchTo(op);
    return it->second;
  };
  // Sema keeps a goto and its label in one OpenMP region or OpenACC compute
  // construct, so they share the block that holds their allocas, and with it a
  // slot. Ops of other dialects in between, such as a worksharing loop, keep
  // their allocas there too.
  if (cir::getAllocaScopeBlock(gotoOp) !=
      cir::getAllocaScopeBlock(&dest->front()))
    return std::nullopt;

  // The label's regions, innermost first, up to the function body.
  SmallVector<Region *, 8> labelRegions;
  for (Region *region = dest->getParent(); region;
       region = getRegionOwner(*region)->getParentRegion()) {
    labelRegions.push_back(region);
    if (isa<cir::FuncOp>(region->getParentOp()))
      break;
  }

  Jump jump{gotoOp, dest, {}, {}, nullptr};
  Region *region = gotoOp->getParentRegion();
  auto *common = llvm::find(labelRegions, region);
  while (common == labelRegions.end()) {
    if (!region || !getRegionExit(*region))
      return std::nullopt;
    jump.exitedRegions.push_back(region);
    region = getRegionOwner(*region)->getParentRegion();
    common = llvm::find(labelRegions, region);
  }

  for (auto it = std::make_reverse_iterator(common), e = labelRegions.rend();
       it != e; ++it) {
    if (!canEnter(**it) || !canBranchToCached(getRegionOwner(**it)))
      return std::nullopt;
    jump.enteredRegions.push_back(*it);
  }
  if (!jump.enteredRegions.empty() && !canBranchToCached(&dest->front()))
    return std::nullopt;
  if (!jump.exitedRegions.empty() && !jump.enteredRegions.empty()) {
    cir::LoopOpInterface loop = getSteppedLoop(*jump.exitedRegions.back());
    if (loop && jump.enteredRegions.front()->getParentOp() == loop)
      jump.reenteredLoop = loop;
  }
  return jump;
}

/// Returns a label name not yet used in the function.
static std::string getFreshLabel(llvm::StringSet<> &labelNames,
                                 unsigned &nextLabel, llvm::StringRef prefix) {
  std::string name;
  do
    name = (prefix + "." + llvm::Twine(nextLabel++)).str();
  while (!labelNames.insert(name).second);
  return name;
}

/// Splits `op`'s block before `op`, starts the new block with a fresh label,
/// and returns the label.
static std::string labelBefore(Operation *op, IRRewriter &rewriter,
                               llvm::StringSet<> &labelNames,
                               unsigned &nextLabel, llvm::StringRef prefix) {
  std::string name = getFreshLabel(labelNames, nextLabel, prefix);
  OpBuilder::InsertionGuard guard(rewriter);
  Block *block = op->getBlock();
  Block *labelBlock = rewriter.splitBlock(block, op->getIterator());
  rewriter.setInsertionPointToEnd(block);
  cir::BrOp::create(rewriter, op->getLoc(), labelBlock);
  rewriter.setInsertionPointToStart(labelBlock);
  cir::LabelOp::create(rewriter, op->getLoc(), name);
  return name;
}

/// Moves the code a switch body has before its first case out of the switch
/// when that code holds a label that a goto names or whose address is taken:
/// only gotos reach it, so it can live in the enclosing region off the normal
/// path. Code that nothing reaches stays, dead, as classic codegen emits it.
/// Where it would fall into the first case it jumps to a label at the start of
/// that case; where it would leave the switch (a break, or the end of a switch
/// without cases) it jumps to a label after the switch. Allocas it declares
/// move before the switch, since the cases may use them. Its labels are then
/// ordinary labels of the enclosing region.
static void hoistPreCaseCode(cir::FuncOp func, IRRewriter &rewriter,
                             ArrayRef<StringAttr> attrLabels,
                             llvm::StringSet<> &labelNames,
                             unsigned &nextLabel) {
  llvm::DenseSet<StringAttr> named = collectNamedLabels(func, attrLabels);
  SmallVector<cir::SwitchOp> switches;
  func.walk([&](cir::SwitchOp switchOp) { switches.push_back(switchOp); });

  for (cir::SwitchOp switchOp : switches) {
    Region &body = switchOp.getBody();
    cir::CaseOp firstCase;
    for (Block &block : body) {
      auto cases = block.getOps<cir::CaseOp>();
      if (!cases.empty()) {
        firstCase = *cases.begin();
        break;
      }
    }

    // The blocks before the first case, and the ops before it in its block.
    SmallVector<Block *> preBlocks;
    for (Block &block : body) {
      if (firstCase && &block == firstCase->getBlock())
        break;
      preBlocks.push_back(&block);
    }
    SmallVector<Operation *> preOps;
    if (firstCase)
      for (Operation *op = &firstCase->getBlock()->front(); op != firstCase;
           op = op->getNextNode())
        preOps.push_back(op);

    bool hasLabel = false, blocked = false;
    auto inspect = [&](Operation *op) {
      op->walk([&](Operation *nested) {
        if (auto label = dyn_cast<cir::LabelOp>(nested))
          hasLabel |= named.contains(label.getLabelAttr());
        // Cases of inner switches move along with them; a case of this
        // switch cannot leave it.
        if (auto caseOp = dyn_cast<cir::CaseOp>(nested))
          blocked |= caseOp->getParentOfType<cir::SwitchOp>() == switchOp;
        if (auto alloca = dyn_cast<cir::AllocaOp>(nested))
          blocked |= alloca.isDynamic();
      });
    };
    for (Block *block : preBlocks)
      for (Operation &op : *block)
        inspect(&op);
    for (Operation *op : preOps)
      inspect(op);
    if (!hasLabel || blocked)
      continue;

    Location loc = switchOp.getLoc();
    // Normal execution goes around the hoisted code, straight to the switch,
    // and on to a label after it.
    Block *before = switchOp->getBlock();
    Block *switchBlock = rewriter.splitBlock(before, switchOp->getIterator());
    rewriter.setInsertionPointToEnd(before);
    cir::BrOp::create(rewriter, loc, switchBlock);
    std::string exitLabel = labelBefore(switchOp->getNextNode(), rewriter,
                                        labelNames, nextLabel, "__switch.exit");

    // The ops before the first case become a block of their own.
    std::string caseLabel;
    if (firstCase) {
      Block *caseBlock = firstCase->getBlock();
      rewriter.splitBlock(caseBlock, firstCase->getIterator());
      preBlocks.push_back(caseBlock);
      Block &entry = firstCase.getCaseRegion().front();
      caseLabel = labelBefore(&*getFirstNonAlloca(entry), rewriter, labelNames,
                              nextLabel, "__case.entry");
    }

    // Leaving the switch from the hoisted code goes to the exit label; falling
    // off its end goes into the first case.
    for (Block *block : preBlocks) {
      block->walk<WalkOrder::PreOrder>([&](Operation *op) {
        if (isa<cir::LoopOpInterface, cir::SwitchOp>(op))
          return WalkResult::skip();
        if (isa<cir::BreakOp>(op) ||
            (isa<cir::YieldOp>(op) && op->getParentRegion() == &body)) {
          rewriter.setInsertionPoint(op);
          rewriter.replaceOpWithNewOp<cir::GotoOp>(op, exitLabel);
          return WalkResult::skip();
        }
        return WalkResult::advance();
      });
    }
    if (firstCase) {
      rewriter.setInsertionPointToEnd(preBlocks.back());
      cir::GotoOp::create(rewriter, loc, caseLabel);
    }

    // Allocas move ahead of the switch, then the blocks out of it.
    for (Block *block : preBlocks)
      for (auto alloca :
           llvm::make_early_inc_range(block->getOps<cir::AllocaOp>()))
        rewriter.moveOpBefore(alloca, before->getTerminator());
    for (Block *block : preBlocks)
      rewriter.moveBlockBefore(block, switchBlock);
    if (body.empty()) {
      rewriter.createBlock(&body);
      cir::YieldOp::create(rewriter, loc);
    }
  }
}

/// Returns the block at the end of `switchOp`'s body that holds the direct
/// cases added for nested ones. Nothing falls into it: where the body used to
/// fall off its end, it now leaves the switch first.
static Block *getOrCreateCaseTail(cir::SwitchOp switchOp, IRRewriter &rewriter,
                                  llvm::DenseMap<Operation *, Block *> &tails) {
  Block *&tail = tails[switchOp];
  if (tail)
    return tail;
  OpBuilder::InsertionGuard guard(rewriter);
  Region &body = switchOp.getBody();
  Location loc = switchOp.getLoc();
  Block *last = &body.back();
  if (auto yield = dyn_cast<cir::YieldOp>(last->getTerminator())) {
    rewriter.setInsertionPoint(yield);
    rewriter.replaceOpWithNewOp<cir::BreakOp>(yield);
  }
  tail = rewriter.createBlock(&body, body.end());
  cir::YieldOp::create(rewriter, loc);
  return tail;
}

/// Gives each case that is not a direct child of its switch (as in Duff's
/// device) a direct case instead. Where the case was, a fresh label starts a
/// block and the case's body becomes a scope, which normal execution still
/// runs. A new direct case with the same values, first in the switch body
/// where nothing falls into it, jumps to that label; that goto is then
/// routed like any other.
static void normalizeNestedCases(cir::FuncOp func, IRRewriter &rewriter,
                                 llvm::StringSet<> &labelNames,
                                 unsigned &nextLabel) {
  llvm::DenseMap<Operation *, Block *> caseTails;
  SmallVector<cir::CaseOp> nested;
  func.walk([&](cir::CaseOp caseOp) {
    if (!isa<cir::SwitchOp>(caseOp->getParentOp()))
      nested.push_back(caseOp);
  });

  for (cir::CaseOp caseOp : nested) {
    auto switchOp = caseOp->getParentOfType<cir::SwitchOp>();
    Location loc = caseOp.getLoc();

    // The label and the scope take the case's place.
    std::string name =
        labelBefore(caseOp, rewriter, labelNames, nextLabel, "__case");
    rewriter.setInsertionPoint(caseOp);
    auto scope =
        cir::ScopeOp::create(rewriter, loc, [](OpBuilder &, Location) {});
    rewriter.eraseBlock(&scope.getScopeRegion().front());
    rewriter.inlineRegionBefore(caseOp.getCaseRegion(), scope.getScopeRegion(),
                                scope.getScopeRegion().end());
    sinkYieldsToLastBlock(scope.getScopeRegion(), rewriter);

    // The direct case jumps there.
    rewriter.setInsertionPoint(
        getOrCreateCaseTail(switchOp, rewriter, caseTails)->getTerminator());
    OpBuilder::InsertPoint caseBody;
    cir::CaseOp::create(rewriter, loc, caseOp.getValue(), caseOp.getKind(),
                        caseBody);
    rewriter.restoreInsertionPoint(caseBody);
    cir::GotoOp::create(rewriter, loc, name);
    rewriter.eraseOp(caseOp);
  }
}

/// Replaces the `cir.yield` ops through which `caseRegion` falls into the op
/// after its case with branches to `dest`.
static void redirectFallthroughs(Region &caseRegion, Block *dest,
                                 RewriterBase &rewriter) {
  for (Block &block : caseRegion) {
    if (auto yield = dyn_cast<cir::YieldOp>(block.getTerminator())) {
      rewriter.setInsertionPoint(yield);
      rewriter.replaceOpWithNewOp<cir::BrOp>(yield, dest);
    }
  }
}

/// Gives the code of each case that no value selects and that holds a label
/// that a goto names or whose address is taken a place a goto can enter. Such a
/// case is an empty GNU range, or a default whose switch's other cases cover
/// every value; only the case before it falls into it. Its code is appended to
/// that case, or, in the first case, becomes code before the first case, which
/// hoistPreCaseCode moves out of the switch.
static void mergeUnselectableCases(cir::FuncOp func, IRRewriter &rewriter,
                                   ArrayRef<StringAttr> attrLabels) {
  llvm::DenseSet<StringAttr> named = collectNamedLabels(func, attrLabels);
  SmallVector<cir::CaseOp> cases;
  func.walk([&](cir::CaseOp caseOp) { cases.push_back(caseOp); });

  // Backwards, so that a case that gets a label this way is merged in turn.
  for (cir::CaseOp caseOp : llvm::reverse(cases)) {
    auto switchOp = dyn_cast<cir::SwitchOp>(caseOp->getParentOp());
    if (!switchOp || getSteeringValue(switchOp, caseOp))
      continue;
    bool hasLabel = caseOp
                        .walk([&](cir::LabelOp label) {
                          return named.contains(label.getLabelAttr())
                                     ? WalkResult::interrupt()
                                     : WalkResult::advance();
                        })
                        .wasInterrupted();
    if (!hasLabel)
      continue;
    // Code before the case that is not a case of its own; leave it.
    auto prev = dyn_cast_if_present<cir::CaseOp>(caseOp->getPrevNode());
    Block *block = caseOp->getBlock();
    if (!prev && (caseOp->getPrevNode() || !block->isEntryBlock()))
      continue;

    Region &region = caseOp.getCaseRegion();
    Block *entry = &region.front();
    OpBuilder::InsertionGuard guard(rewriter);
    if (prev) {
      // The case before falls into the code, which keeps falling into the op
      // after the case. Allocas go to the entry block, which a goto passes.
      Region &into = prev.getCaseRegion();
      redirectFallthroughs(into, entry, rewriter);
      Block::iterator firstNonAlloca = getFirstNonAlloca(into.front());
      for (auto alloca :
           llvm::make_early_inc_range(entry->getOps<cir::AllocaOp>()))
        if (!alloca.isDynamic())
          rewriter.moveOpBefore(alloca, &into.front(), firstNonAlloca);
      rewriter.inlineRegionBefore(region, into, into.end());
    } else {
      // Nothing falls into the first case. Its code goes before the op after
      // it, where it is code before the first case.
      Block *rest =
          rewriter.splitBlock(block, std::next(caseOp->getIterator()));
      redirectFallthroughs(region, rest, rewriter);
      rewriter.inlineRegionBefore(region, rest);
      rewriter.setInsertionPointToEnd(block);
      cir::BrOp::create(rewriter, caseOp.getLoc(), entry);
    }
    rewriter.eraseOp(caseOp);
  }
}

/// Rewrites the `cir.indirect_goto` ops of `func` into branches to one block
/// that takes the address as an argument and branches on it with
/// `cir.indirect_br`, as classic codegen's single `indirectgoto` block does.
/// That block sits in the closest region that holds every label whose address
/// is taken; a computed goto in another region stores its address in a slot
/// and becomes a goto to a block that loads it. A label outside the region
/// hands its name, and with it its address, to a stub in the region, which
/// goes on to the label with a goto. The gotos this creates are then routed
/// like any other.
void GotoEliminationPass::normalizeComputedGotos(
    cir::FuncOp func, IRRewriter &rewriter, ArrayRef<StringAttr> attrLabels,
    llvm::StringSet<> &labelNames, unsigned &nextLabel) {
  // The labels attributes name come first, then those of cir.block_address
  // ops in IR order, as the successors of classic codegen's indirectbr.
  SmallVector<cir::IndirectGotoOp> indirectGotos;
  llvm::SmallSetVector<StringAttr, 8> taken(llvm::from_range, attrLabels);
  llvm::DenseMap<StringAttr, cir::LabelOp> labels;
  llvm::DenseMap<StringAttr, SmallVector<cir::GotoOp, 2>> gotosTo;
  func.walk([&](Operation *op) {
    if (auto indirect = dyn_cast<cir::IndirectGotoOp>(op))
      indirectGotos.push_back(indirect);
    else if (auto blockAddr = dyn_cast<cir::BlockAddressOp>(op))
      taken.insert(blockAddr.getBlockAddrInfo().getLabel());
    else if (auto label = dyn_cast<cir::LabelOp>(op))
      labels.try_emplace(label.getLabelAttr(), label);
    else if (auto gotoOp = dyn_cast<cir::GotoOp>(op))
      gotosTo[gotoOp.getLabelAttr()].push_back(gotoOp);
  });
  if (indirectGotos.empty())
    return;

  // With no label's address taken, a computed goto has nowhere to go.
  if (taken.empty()) {
    for (cir::IndirectGotoOp indirect : indirectGotos) {
      rewriter.setInsertionPoint(indirect);
      rewriter.replaceOpWithNewOp<cir::UnreachableOp>(indirect);
    }
    numComputedGotos += indirectGotos.size();
    return;
  }

  // Sema keeps a computed goto and the labels it may reach in one OpenMP or
  // OpenACC region, which holds the address slot.
  SmallVector<cir::LabelOp> targets;
  for (StringAttr name : taken)
    targets.push_back(labels.lookup(name));
  Block *scope = cir::getAllocaScopeBlock(indirectGotos.front());
  auto isRoutable = [&](Operation *op) {
    return op && cir::getAllocaScopeBlock(op) == scope;
  };
  if (!llvm::all_of(indirectGotos, isRoutable) ||
      !llvm::all_of(targets, isRoutable))
    return;

  // The dispatch goes in the closest region that holds every target, but not
  // in a switch body outside its cases, which control can neither enter nor
  // leave a case for.
  SmallVector<Block *> targetBlocks = llvm::map_to_vector(
      targets, [](cir::LabelOp label) { return label->getBlock(); });
  Region *region = getCommonRegion(targetBlocks);
  while (isa<cir::SwitchOp>(region->getParentOp()))
    region = region->getParentOp()->getParentRegion();
  SmallVector<Location> gotoLocs = llvm::map_to_vector(
      indirectGotos, [](cir::IndirectGotoOp op) { return op.getLoc(); });
  Location loc = FusedLoc::get(func.getContext(), gotoLocs);
  Type addrType = indirectGotos.front().getAddr().getType();
  OpBuilder::InsertionGuard guard(rewriter);

  // New blocks go at the end of a function, as classic codegen's, but before
  // the last block of a nested region, which if, scope and loop regions leave
  // from.
  // A region of one block first gets a separate last block, so that the new
  // blocks never become the entry block.
  if (!isa<cir::FuncOp>(region->getParentOp()) && region->hasOneBlock()) {
    Block &only = region->front();
    rewriter.splitBlock(&only, only.getTerminator()->getIterator());
    rewriter.setInsertionPointToEnd(&only);
    cir::BrOp::create(rewriter, loc, &region->back());
  }
  auto createBlock = [&](TypeRange types = {}, ArrayRef<Location> locs = {}) {
    if (isa<cir::FuncOp>(region->getParentOp()))
      return rewriter.createBlock(region, region->end(), types, locs);
    return rewriter.createBlock(&region->back(), types, locs);
  };
  Block *dispatch = createBlock(addrType, loc);

  SmallVector<Block *> successors;
  for (cir::LabelOp label : targets) {
    Block *block = label->getBlock();
    assert(!block->isEntryBlock() && "CIRGen starts a block for each label");
    if (block->getParent() != region) {
      // The stub takes the label's name, so every `&&label` now means the
      // stub; plain gotos to the label go straight to its code.
      Location labelLoc = label.getLoc();
      std::string inner =
          getFreshLabel(labelNames, nextLabel, label.getLabel());
      for (cir::GotoOp gotoOp : gotosTo.lookup(label.getLabelAttr()))
        rewriter.modifyOpInPlace(gotoOp, [&] { gotoOp.setLabel(inner); });
      Block *stub = createBlock();
      rewriter.moveOpBefore(label, stub, stub->end());
      rewriter.setInsertionPointToEnd(stub);
      cir::GotoOp::create(rewriter, labelLoc, inner);
      rewriter.setInsertionPointToStart(block);
      cir::LabelOp::create(rewriter, labelLoc, inner);
      block = stub;
    }
    successors.push_back(block);
  }
  rewriter.setInsertionPointToEnd(dispatch);
  SmallVector<ValueRange> successorOperands(successors.size(), ValueRange());
  cir::IndirectBrOp::create(rewriter, loc, dispatch->getArgument(0),
                            /*poison=*/false, successorOperands, successors);

  // A computed goto in another region stores its address and goes through a
  // goto to a block that loads it.
  cir::AllocaOp addrSlot;
  std::string routedName;
  for (cir::IndirectGotoOp indirect : indirectGotos) {
    rewriter.setInsertionPoint(indirect);
    if (indirect->getParentRegion() == region) {
      rewriter.replaceOpWithNewOp<cir::BrOp>(indirect, dispatch,
                                             indirect.getAddr());
      continue;
    }
    if (!addrSlot) {
      OpBuilder::InsertionGuard routedGuard(rewriter);
      addrSlot = cir::createEntryAlloca(*scope, addrType, rewriter, loc,
                                        "__indirect_goto_addr");
      addrSlot.setGotoDestSlot(true);
      routedName = getFreshLabel(labelNames, nextLabel, "indirect");
      rewriter.createBlock(dispatch);
      cir::LabelOp::create(rewriter, loc, routedName);
      Value addr = cir::LoadOp::create(rewriter, loc, addrSlot);
      cir::BrOp::create(rewriter, loc, dispatch, addr);
    }
    cir::StoreOp::create(rewriter, indirect.getLoc(), indirect.getAddr(),
                         addrSlot);
    rewriter.replaceOpWithNewOp<cir::GotoOp>(indirect, routedName);
  }
  numComputedGotos += indirectGotos.size();
}

void GotoEliminationPass::runOnOperation() {
  ModuleOp module = getOperation();
  cir::AttrBlockAddressLabels attrLabels =
      cir::collectAttrBlockAddressLabels(module);
  SmallVector<cir::FuncOp> funcs(module.getOps<cir::FuncOp>());
  LogicalResult result =
      failableParallelForEach(&getContext(), funcs, [&](cir::FuncOp func) {
        ArrayRef<StringAttr> funcAttrLabels;
        auto it = attrLabels.find(func.getSymName());
        if (it != attrLabels.end())
          funcAttrLabels = it->second.getArrayRef();
        return runOnFunction(func, funcAttrLabels);
      });
  if (failed(result))
    signalPassFailure();
}

LogicalResult
GotoEliminationPass::runOnFunction(cir::FuncOp func,
                                   ArrayRef<StringAttr> attrLabels) {
  IRRewriter rewriter(func.getContext());
  {
    // Only labels, jumps and cases nested below their switch give the pass
    // work.
    llvm::StringSet<> labelNames;
    bool hasJumps = false;
    func.walk([&](Operation *op) {
      if (auto label = dyn_cast<cir::LabelOp>(op))
        labelNames.insert(label.getLabel());
      else if (auto caseOp = dyn_cast<cir::CaseOp>(op))
        hasJumps |= !isa<cir::SwitchOp>(caseOp->getParentOp());
      else
        hasJumps |= isa<cir::GotoOp, cir::IndirectGotoOp>(op);
    });
    if (labelNames.empty() && !hasJumps)
      return success();
    unsigned nextLabel = 0;
    normalizeNestedCases(func, rewriter, labelNames, nextLabel);
    mergeUnselectableCases(func, rewriter, attrLabels);
    hoistPreCaseCode(func, rewriter, attrLabels, labelNames, nextLabel);
    normalizeComputedGotos(func, rewriter, attrLabels, labelNames, nextLabel);
  }

  llvm::DenseMap<StringAttr, cir::LabelOp> labels;
  func.walk([&](cir::LabelOp label) {
    labels.try_emplace(label.getLabelAttr(), label);
  });
  SmallVector<cir::GotoOp> gotos;
  llvm::DenseSet<StringAttr> routed;
  func.walk([&](cir::GotoOp gotoOp) {
    gotos.push_back(gotoOp);
    routed.insert(gotoOp.getLabelAttr());
  });

  // Each OpenMP or OpenACC region that holds its own allocas gets its own slot.
  llvm::MapVector<Block *, SmallVector<Jump>> jumpsByScope;
  llvm::DenseMap<Operation *, bool> branchable;
  for (cir::GotoOp gotoOp : gotos) {
    Block *dest = labels.lookup(gotoOp.getLabelAttr())->getBlock();
    if (dest->getParent() == gotoOp->getParentRegion()) {
      rewriter.setInsertionPoint(gotoOp);
      rewriter.replaceOpWithNewOp<cir::BrOp>(gotoOp, dest);
      ++numSameRegionGotos;
      continue;
    }
    // A goto this cannot route is reported below.
    if (std::optional<Jump> jump = planJump(gotoOp, dest, branchable)) {
      if (jump->enteredRegions.empty())
        ++numOutwardGotos;
      else
        ++numInwardGotos;
      jumpsByScope[cir::getAllocaScopeBlock(gotoOp)].push_back(
          std::move(*jump));
    }
  }

  for (auto &[scope, jumps] : jumpsByScope)
    GotoRewriter(*scope, rewriter).rewrite(jumps);
  if (!jumpsByScope.empty())
    rematerializeUndominatedUses(func, rewriter);

  if (!routed.empty())
    numErasedLabels += eraseRoutedLabels(func, rewriter, routed, attrLabels);

  // Nothing after this pass handles a symbolic jump.
  WalkResult leftover = func.walk([](Operation *op) {
    if (isa<cir::GotoOp>(op))
      op->emitOpError("cannot be routed to its label");
    else if (isa<cir::IndirectGotoOp>(op))
      op->emitOpError("cannot be routed to its labels");
    else
      return WalkResult::advance();
    return WalkResult::interrupt();
  });
  return failure(leftover.wasInterrupted());
}

std::unique_ptr<Pass> mlir::createGotoEliminationPass() {
  return std::make_unique<GotoEliminationPass>();
}
