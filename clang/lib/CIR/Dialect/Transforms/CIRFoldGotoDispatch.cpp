//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that branches straight to the destination of a
// goto once the CFG is flat, by folding the dispatch on the goto destination
// slot that cir-goto-elimination introduced.
//
// The slot is only ever stored constants and loaded, so a forward dataflow
// over the function's blocks tells which constant it holds on each edge. An
// edge into a dispatch whose value is known goes straight to the block the
// dispatch would pick. That repeats until nothing changes, then dispatches
// nothing reaches and the slot, once nothing loads it, are erased.
//
//===----------------------------------------------------------------------===//

#include "PassDetail.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Threading.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/MemorySlotInterfaces.h"
#include "mlir/Transforms/Mem2Reg.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;

#define GEN_PASS_DEF_CIRFOLDGOTODISPATCH
#include "clang/CIR/Dialect/Passes.h.inc"

namespace {

/// What is known about the slot's value at a program point.
class SlotValue {
public:
  /// No path into the point has been seen yet.
  SlotValue() = default;
  static SlotValue unvisited() { return SlotValue(); }
  static SlotValue overdefined() { return SlotValue(State::Overdefined); }
  static SlotValue constant(APInt value) {
    SlotValue result(State::Constant);
    result.value = std::move(value);
    return result;
  }

  bool isUnvisited() const { return state == State::Unvisited; }
  std::optional<APInt> getConstant() const {
    if (state != State::Constant)
      return std::nullopt;
    return value;
  }

  /// Joins the value of another path into the same point.
  SlotValue join(const SlotValue &other) const {
    if (isUnvisited())
      return other;
    if (other.isUnvisited() || *this == other)
      return *this;
    return overdefined();
  }

  bool operator==(const SlotValue &other) const {
    return state == other.state &&
           (state != State::Constant || value == other.value);
  }

private:
  enum class State { Unvisited, Constant, Overdefined };
  explicit SlotValue(State state) : state(state) {}

  State state = State::Unvisited;
  APInt value;
};

/// The forward dataflow of the slot's constant value over a flat region.
///
/// Cleanups need one more fact. FlattenCFG runs a cleanup once for all exits
/// of its scope: each exit stores its own id to the function's cleanup
/// destination slot, and a switch on that slot after the cleanup picks the
/// exit. A goto that leaves the scope is one of those exits, so on a case edge
/// of that switch the goto slot holds what it held where the case's id was
/// stored, even though the paths merged inside the cleanup.
class SlotDataflow {
public:
  SlotDataflow(Region &region, Value slot) : slot(slot) {
    collectCleanupExits(region);
    run(region);
  }

  /// The slot's value when control takes `edge`.
  SlotValue getValueOnEdge(BlockOperand &edge) const;

private:
  void run(Region &region);
  void collectCleanupExits(Region &region);
  SlotValue getValueBefore(Operation *op) const;
  SlotValue getValueAtEnd(Block *block) const;

  Value slot;
  llvm::DenseMap<Block *, SlotValue> entryValues;
  /// The stores of one cleanup id that reach one cleanup dispatch. Unusable
  /// if a path from one of them stores the goto slot.
  struct CleanupExit {
    SmallVector<cir::StoreOp, 2> stores;
    bool usable = true;
  };
  llvm::DenseMap<std::pair<Operation *, int64_t>, CleanupExit> cleanupExits;
  /// Cleanup dispatches reached by a store of an unknown cleanup id, which
  /// could be any of their cases.
  llvm::SmallPtrSet<Operation *, 4> unknownCleanupExits;
};

struct CIRFoldGotoDispatchPass
    : public impl::CIRFoldGotoDispatchBase<CIRFoldGotoDispatchPass> {
  using CIRFoldGotoDispatchBase::CIRFoldGotoDispatchBase;

  void runOnOperation() override;
  void runOnFunction(cir::FuncOp func, ArrayRef<StringAttr> attrLabels);
  void foldSlot(cir::AllocaOp slot);
};

} // namespace

/// Returns the dispatch on `slot` that `block` consists of: a load of the
/// slot followed by a `cir.switch.flat` on the loaded value, and nothing else.
static cir::SwitchFlatOp getDispatch(Block &block, Value slot) {
  if (!llvm::hasNItems(block, 2) || block.getNumArguments() != 0)
    return {};
  auto load = dyn_cast<cir::LoadOp>(block.front());
  auto dispatch = dyn_cast<cir::SwitchFlatOp>(block.back());
  if (!load || !dispatch || load.getAddr() != slot ||
      dispatch.getCondition() != load.getResult())
    return {};
  return dispatch;
}

/// Returns the constant `store` writes, if it writes one.
static std::optional<APInt> getStoredConstant(cir::StoreOp store) {
  auto constant = store.getValue().getDefiningOp<cir::ConstantOp>();
  auto value =
      constant ? dyn_cast<cir::IntAttr>(constant.getValue()) : cir::IntAttr();
  if (!value)
    return std::nullopt;
  return value.getValue();
}

/// Returns the case value that leads `dispatch` along `edge`, if exactly one
/// case and not the default leads there.
static std::optional<APInt> getCaseValueOfEdge(cir::SwitchFlatOp dispatch,
                                               BlockOperand &edge) {
  // Successor 0 is the default and successor `i + 1` is case `i`. An edge that
  // is its block's only one needs no scan of the cases.
  unsigned index = edge.getOperandNumber();
  Block *dest = edge.get();
  if (index == 0 || (!llvm::hasSingleElement(dest->getUses()) &&
                     (dispatch.getDefaultDestination() == dest ||
                      llvm::count(dispatch.getCaseDestinations(), dest) != 1)))
    return std::nullopt;
  return cast<cir::IntAttr>(dispatch.getCaseValues()[index - 1]).getValue();
}

/// Returns the switch that ends `block` if it switches on a value loaded from
/// a `cleanup_dest_slot` alloca in the same block.
static cir::SwitchFlatOp getCleanupDispatch(Block &block) {
  auto dispatch = dyn_cast<cir::SwitchFlatOp>(block.getTerminator());
  if (!dispatch)
    return {};
  auto load = dispatch.getCondition().getDefiningOp<cir::LoadOp>();
  if (!load || load->getBlock() != &block)
    return {};
  auto alloca = load.getAddr().getDefiningOp<cir::AllocaOp>();
  if (!alloca || !alloca.getCleanupDestSlot())
    return {};
  return dispatch;
}

static bool isStoreTo(Operation &op, Value addr) {
  auto store = dyn_cast<cir::StoreOp>(op);
  return store && store.getAddr() == addr;
}

void SlotDataflow::collectCleanupExits(Region &region) {
  // Follow each store of a cleanup id forward until the cleanup slot is
  // written again or a cleanup dispatch reads it.
  region.walk([&](cir::StoreOp exitStore) {
    auto cleanupSlot = exitStore.getAddr().getDefiningOp<cir::AllocaOp>();
    if (!cleanupSlot || !cleanupSlot.getCleanupDestSlot())
      return;
    std::optional<APInt> id = getStoredConstant(exitStore);
    Value cleanupAddr = cleanupSlot.getResult();

    bool writesGotoSlot = false;
    SmallVector<Operation *> reached;
    SmallVector<Operation *> worklist{exitStore->getNextNode()};
    llvm::SmallPtrSet<Block *, 16> visited;
    while (!worklist.empty()) {
      Operation *op = worklist.pop_back_val();
      Block *block = op->getBlock();
      bool stopped = false;
      for (; op; op = op->getNextNode()) {
        if (isStoreTo(*op, cleanupAddr)) {
          stopped = true;
          break;
        }
        writesGotoSlot |= isStoreTo(*op, slot);
      }
      if (stopped)
        continue;
      if (getCleanupDispatch(*block)) {
        reached.push_back(block->getTerminator());
        continue;
      }
      for (Block *succ : block->getSuccessors())
        if (visited.insert(succ).second)
          worklist.push_back(&succ->front());
    }

    for (Operation *dispatch : reached) {
      if (!id) {
        unknownCleanupExits.insert(dispatch);
        continue;
      }
      CleanupExit &exit = cleanupExits[{dispatch, id->getSExtValue()}];
      exit.stores.push_back(exitStore);
      exit.usable &= !writesGotoSlot;
    }
  });
}

SlotValue SlotDataflow::getValueBefore(Operation *op) const {
  for (Operation *prev = op->getPrevNode(); prev; prev = prev->getPrevNode())
    if (auto store = dyn_cast<cir::StoreOp>(prev);
        store && store.getAddr() == slot) {
      std::optional<APInt> value = getStoredConstant(store);
      return value ? SlotValue::constant(*value) : SlotValue::overdefined();
    }
  return entryValues.lookup(op->getBlock());
}

SlotValue SlotDataflow::getValueAtEnd(Block *block) const {
  return getValueBefore(block->getTerminator());
}

SlotValue SlotDataflow::getValueOnEdge(BlockOperand &edge) const {
  Operation *terminator = edge.getOwner();
  Block *block = terminator->getBlock();
  // A case edge of a dispatch on the slot carries the case's value.
  if (auto dispatch = getDispatch(*block, slot))
    if (std::optional<APInt> caseValue = getCaseValueOfEdge(dispatch, edge))
      return SlotValue::constant(*caseValue);

  // A case edge of a cleanup dispatch carries what the slot held where that
  // case's cleanup id was stored.
  if (auto dispatch = getCleanupDispatch(*block);
      dispatch && !unknownCleanupExits.contains(dispatch)) {
    if (std::optional<APInt> caseValue = getCaseValueOfEdge(dispatch, edge)) {
      auto it = cleanupExits.find({dispatch, caseValue->getSExtValue()});
      if (it != cleanupExits.end() && it->second.usable) {
        SlotValue value;
        for (cir::StoreOp exitStore : it->second.stores)
          value = value.join(getValueBefore(exitStore));
        return value;
      }
    }
  }
  return getValueAtEnd(block);
}

void SlotDataflow::run(Region &region) {
  // Code that only a label's address reaches, such as a stub whose indirect
  // branch is gone, starts from that label, where the slot can hold anything.
  SmallVector<Block *> order;
  llvm::SmallPtrSet<Block *, 16> visited;
  llvm::SmallPtrSet<Block *, 4> roots;
  auto addRoot = [&](Block *root) {
    roots.insert(root);
    entryValues[root] = SlotValue::overdefined();
    llvm::append_range(order, llvm::post_order_ext(root, visited));
  };
  addRoot(&region.front());
  for (Block &block : region)
    if (!visited.contains(&block) && isa<cir::LabelOp>(block.front()))
      addRoot(&block);
  std::reverse(order.begin(), order.end());
  bool changed = true;
  while (changed) {
    changed = false;
    for (Block *block : order) {
      if (roots.contains(block))
        continue;
      SlotValue value = SlotValue::unvisited();
      for (BlockOperand &use : block->getUses())
        value = value.join(getValueOnEdge(use));
      SlotValue &entryValue = entryValues[block];
      if (entryValue == value)
        continue;
      entryValue = value;
      changed = true;
    }
  }
}

namespace {
/// The case of a `cir.switch.flat` that each value selects, so that threading
/// many edges through one switch costs one pass over its cases.
class CaseIndex {
public:
  explicit CaseIndex(cir::SwitchFlatOp dispatch) : dispatch(dispatch) {
    for (auto [index, value] :
         llvm::enumerate(dispatch.getCaseValues().getAsRange<cir::IntAttr>()))
      caseOf.try_emplace(value.getValue(), index);
  }

  /// Returns the block the switch sends `value` to.
  Block *getDest(const APInt &value) {
    auto it = caseOf.find(value);
    return it == caseOf.end() ? dispatch.getDefaultDestination()
                              : dispatch.getCaseDestinations()[it->second];
  }

private:
  cir::SwitchFlatOp dispatch;
  llvm::DenseMap<APInt, unsigned> caseOf;
};
} // namespace

/// Whether the slot is only ever stored constants and loaded from, so that
/// nothing else can change it between a store and a dispatch.
static bool isOnlyLoadedAndStored(cir::AllocaOp slot) {
  return llvm::all_of(slot->getUses(), [&](OpOperand &use) {
    if (auto store = dyn_cast<cir::StoreOp>(use.getOwner()))
      return use.get() == store.getAddr() && !store.getIsVolatile() &&
             getStoredConstant(store);
    return isa<cir::LoadOp>(use.getOwner());
  });
}

/// Whether every operand of every successor of `dispatch` is empty, so an
/// edge can move to any of them unchanged.
static bool hasNoSuccessorOperands(cir::SwitchFlatOp dispatch) {
  return dispatch.getDefaultOperands().empty() &&
         llvm::all_of(dispatch.getCaseOperands(),
                      [](ValueRange operands) { return operands.empty(); });
}

/// Whether `block` only forwards control: a lone `cir.br` without operands.
/// A `cir.br` with a loop id is a loop back edge that carries the loop's
/// metadata, so it is an edge of its own.
static bool isForwarder(Block &block) {
  if (block.isEntryBlock() || block.getNumArguments() != 0 ||
      !llvm::hasSingleElement(block))
    return false;
  auto br = dyn_cast<cir::BrOp>(block.front());
  return br && br.getDestOperands().empty() && !br.getLoopIdAttr();
}

/// Collects the edges that reach `target`, looking through blocks that only
/// forward to it: those carry no store, so the slot's value on an edge into a
/// forwarder is its value on the way into `target`.
static void
collectEdgesThroughForwarders(Block *target,
                              SmallVectorImpl<BlockOperand *> &edges) {
  SmallVector<Block *> worklist{target};
  llvm::SmallPtrSet<Block *, 8> seen{target};
  while (!worklist.empty()) {
    for (BlockOperand &use : worklist.pop_back_val()->getUses()) {
      Block *pred = use.getOwner()->getBlock();
      if (!isForwarder(*pred)) {
        edges.push_back(&use);
        continue;
      }
      if (seen.insert(pred).second)
        worklist.push_back(pred);
    }
  }
}

/// Redirects every edge into a dispatch whose slot value is known. Returns
/// whether any edge moved.
static bool threadDispatches(Region &body, Value slot, IRRewriter &rewriter,
                             unsigned &numThreaded) {
  SlotDataflow dataflow(body, slot);
  bool changed = false;
  for (Block &block : body) {
    cir::SwitchFlatOp dispatch = getDispatch(block, slot);
    if (!dispatch || !hasNoSuccessorOperands(dispatch))
      continue;
    SmallVector<BlockOperand *> edges;
    collectEdgesThroughForwarders(&block, edges);
    CaseIndex cases(dispatch);
    for (BlockOperand *edge : edges) {
      std::optional<APInt> value = dataflow.getValueOnEdge(*edge).getConstant();
      if (!value)
        continue;
      Block *dest = cases.getDest(*value);
      if (dest == edge->get() || dest->getNumArguments() != 0)
        continue;
      rewriter.modifyOpInPlace(edge->getOwner(), [&] { edge->set(dest); });
      ++numThreaded;
      changed = true;
    }
  }
  return changed;
}

/// Whether `branch` is a `cir.brcond` or `cir.switch.flat` on `arg` whose
/// successors take no operands, and nothing else uses `arg`: a branch past the
/// block that defines `arg` must not reach a use of it, such as the range
/// checks FlattenCFG puts in the default of a switch.
static bool isOnlyBranchedOn(Value arg, Operation &branch) {
  if (!arg.hasOneUse() || arg.getUses().begin()->getOwner() != &branch)
    return false;
  if (auto brCond = dyn_cast<cir::BrCondOp>(branch))
    return brCond.getDestOperandsTrue().empty() &&
           brCond.getDestOperandsFalse().empty();
  if (auto switchOp = dyn_cast<cir::SwitchFlatOp>(branch))
    return hasNoSuccessorOperands(switchOp);
  return false;
}

/// Returns the successor `branch`, a `cir.brcond` or the `cir.switch.flat`
/// that `cases` indexes, takes when its condition is `value`, or null if
/// `value` has the wrong kind.
static Block *getBranchDest(Operation &branch, std::optional<CaseIndex> &cases,
                            Attribute value) {
  if (auto brCond = dyn_cast<cir::BrCondOp>(branch)) {
    auto boolValue = dyn_cast<cir::BoolAttr>(value);
    if (!boolValue)
      return nullptr;
    return boolValue.getValue() ? brCond.getDestTrue() : brCond.getDestFalse();
  }
  auto intValue = dyn_cast<cir::IntAttr>(value);
  return intValue ? cases->getDest(intValue.getValue()) : nullptr;
}

/// Redirects every edge that passes a constant into a block that does nothing
/// but branch on that argument, possibly after plain branches: the blocks
/// before an op a goto enters, which take the op's steered condition or
/// switch value. The goto's edge then
/// reaches the entered region directly, so its dispatch there folds too.
/// Returns whether any edge moved.
static bool
threadSteeringBlocks(Region &body, IRRewriter &rewriter, unsigned &numThreaded,
                     llvm::SmallPtrSetImpl<Block *> &steeringBlocks) {
  bool changed = false;
  for (Block &block : body) {
    if (block.getNumArguments() != 1)
      continue;
    Value arg = block.getArgument(0);
    // The branch on the argument may follow a chain of plain branches, as
    // FlattenCFG leaves for a switch.
    Block *decider = &block;
    llvm::SmallPtrSet<Block *, 4> chain{decider};
    while (llvm::hasSingleElement(*decider)) {
      auto br = dyn_cast<cir::BrOp>(decider->front());
      if (!br || !br.getDestOperands().empty() ||
          !chain.insert(br.getDest()).second)
        break;
      decider = br.getDest();
    }
    if (!llvm::hasSingleElement(*decider) ||
        !isOnlyBranchedOn(arg, decider->front()))
      continue;
    std::optional<CaseIndex> cases;
    if (auto switchOp = dyn_cast<cir::SwitchFlatOp>(decider->front()))
      cases.emplace(switchOp);

    for (BlockOperand &edge : llvm::make_early_inc_range(block.getUses())) {
      auto branch = dyn_cast<BranchOpInterface>(edge.getOwner());
      if (!branch)
        continue;
      SuccessorOperands operands =
          branch.getSuccessorOperands(edge.getOperandNumber());
      if (operands.size() != 1 || !operands[0])
        continue;
      auto constant = operands[0].getDefiningOp<cir::ConstantOp>();
      Block *dest =
          constant ? getBranchDest(decider->front(), cases, constant.getValue())
                   : nullptr;
      if (!dest || dest->getNumArguments() != 0)
        continue;
      rewriter.modifyOpInPlace(branch, [&] {
        operands.erase(0);
        edge.set(dest);
      });
      steeringBlocks.insert(&block);
      ++numThreaded;
      changed = true;
    }
  }
  return changed;
}

/// Whether the slot `store` writes is written again before anything reads it,
/// following plain branches from the store.
static bool isOverwritten(cir::StoreOp store) {
  Value slot = store.getAddr();
  llvm::SmallPtrSet<Block *, 4> seen;
  Operation *op = store->getNextNode();
  while (op) {
    if (isStoreTo(*op, slot))
      return true;
    if (op->getNumRegions() != 0 || llvm::is_contained(op->getOperands(), slot))
      return false;
    auto br = dyn_cast<cir::BrOp>(op);
    if (!br) {
      op = op->getNextNode();
      continue;
    }
    if (!seen.insert(br.getDest()).second)
      return false;
    op = &br.getDest()->front();
  }
  return false;
}

/// Puts the label of a block that only goes on to other code on a path that
/// normal execution takes to that code.
///
/// Goto elimination gives a label whose code is not in the region of the
/// indirect branch a stub there, which goes on to the code through the goto
/// slot. Once its dispatches are folded, the stub only branches to the code.
/// The label's address must then name a block that normal execution reaches,
/// as classic codegen's does: when no computed goto is left, the stub has no
/// predecessor, and LLVM deletes such a block and replaces its address with a
/// constant, which breaks label differences such as `&&a - &&b` in a static
/// table. So the label moves onto the code, or, if the code has a label of its
/// own, the code's other predecessors go through the stub.
///
/// Only a label whose address is taken, by a `cir.block_address` op or by an
/// attribute naming one of `attrLabels`, can be on a stub. A label that nothing
/// names stays on its block, which classic codegen keeps too.
static void moveLabelsOffStubs(cir::FuncOp func,
                               ArrayRef<StringAttr> attrLabels) {
  llvm::DenseSet<StringAttr> taken(llvm::from_range, attrLabels);
  func.walk([&](cir::BlockAddressOp blockAddr) {
    taken.insert(blockAddr.getBlockAddrInfo().getLabel());
  });
  IRRewriter rewriter(func.getContext());
  SmallVector<cir::LabelOp> labels;
  func.walk([&](cir::LabelOp label) {
    if (taken.contains(label.getLabelAttr()))
      labels.push_back(label);
  });
  // A label that moved may land on a block that only branches on in turn.
  while (!labels.empty()) {
    cir::LabelOp label = labels.pop_back_val();
    Block *stub = label->getBlock();
    auto br = dyn_cast<cir::BrOp>(stub->getTerminator());
    if (!br || !br.getDestOperands().empty() || br.getLoopIdAttr())
      continue;
    Block *code = br.getDest();
    if (code == stub || code->isEntryBlock() || code->getNumArguments() != 0)
      continue;
    // The stub may still store a goto's id, a constant, to a slot that the
    // code overwrites.
    auto isDeadIdStore = [&](Operation &op) {
      if (auto id = dyn_cast<cir::ConstantOp>(op))
        return llvm::all_of(id->getUsers(), [&](Operation *user) {
          return user->getBlock() == stub;
        });
      auto store = dyn_cast<cir::StoreOp>(op);
      auto slot = store ? store.getAddr().getDefiningOp<cir::AllocaOp>()
                        : cir::AllocaOp();
      return slot && slot.getGotoDestSlot() && isOverwritten(store);
    };
    auto body =
        llvm::make_range(std::next(label->getIterator()), br->getIterator());
    if (!llvm::all_of(body, isDeadIdStore))
      continue;
    SmallVector<Operation *> dead =
        llvm::map_to_vector(body, [](Operation &op) { return &op; });
    for (Operation *op : llvm::reverse(dead))
      rewriter.eraseOp(op);

    if (!isa<cir::LabelOp>(code->front())) {
      rewriter.moveOpBefore(label, &code->front());
      rewriter.replaceAllUsesWith(stub, code);
      rewriter.eraseBlock(stub);
      labels.push_back(label);
      continue;
    }
    // An indirect branch keeps its edge: it must list the block of each label
    // it can reach.
    for (BlockOperand &use : llvm::make_early_inc_range(code->getUses())) {
      Operation *pred = use.getOwner();
      if (pred != br && !isa<cir::IndirectBrOp>(pred))
        rewriter.modifyOpInPlace(pred, [&] { use.set(stub); });
    }
  }
}

void CIRFoldGotoDispatchPass::runOnOperation() {
  ModuleOp module = getOperation();
  cir::AttrBlockAddressLabels attrLabels =
      cir::collectAttrBlockAddressLabels(module);
  SmallVector<cir::FuncOp> funcs(module.getOps<cir::FuncOp>());
  parallelForEach(&getContext(), funcs, [&](cir::FuncOp func) {
    ArrayRef<StringAttr> funcAttrLabels;
    auto it = attrLabels.find(func.getSymName());
    if (it != attrLabels.end())
      funcAttrLabels = it->second.getArrayRef();
    runOnFunction(func, funcAttrLabels);
  });
}

void CIRFoldGotoDispatchPass::runOnFunction(cir::FuncOp func,
                                            ArrayRef<StringAttr> attrLabels) {
  // A slot sits in the entry block of the region whose gotos it routes: the
  // function's body, or an OpenMP region that holds its own allocas.
  SmallVector<cir::AllocaOp> slots;
  SmallVector<PromotableAllocationOpInterface> addrSlots;
  func.walk([&](cir::AllocaOp alloca) {
    if (!alloca.getGotoDestSlot() ||
        alloca->getBlock() != &alloca->getParentRegion()->front())
      return;
    if (isa<cir::IntType>(alloca.getAllocaType()))
      slots.push_back(alloca);
    else
      addrSlots.push_back(alloca);
  });
  for (cir::AllocaOp slot : slots)
    if (isOnlyLoadedAndStored(slot))
      foldSlot(slot);
  moveLabelsOffStubs(func, attrLabels);

  // The address of a computed goto that is routed to its indirect branch
  // becomes the branch block's argument again, as classic codegen's phi.
  if (!addrSlots.empty()) {
    OpBuilder builder(&getContext());
    DominanceInfo dominance;
    (void)tryToPromoteMemorySlots(addrSlots, builder, DataLayout::closest(func),
                                  dominance);
  }
}

void CIRFoldGotoDispatchPass::foldSlot(cir::AllocaOp slot) {
  Region &body = *slot->getParentRegion();
  Block &entry = body.front();
  IRRewriter rewriter(&getContext());
  unsigned numThreaded = 0;
  llvm::SmallPtrSet<Block *, 8> steeringBlocks;
  // A thread can make a later edge known, for instance an edge that now
  // leaves a case of an earlier dispatch directly.
  while (true) {
    bool threaded = threadDispatches(body, slot, rewriter, numThreaded);
    bool steered =
        threadSteeringBlocks(body, rewriter, numThreaded, steeringBlocks);
    if (!threaded && !steered)
      break;
    // Blocks left without predecessors would otherwise keep their stale
    // values in the dataflow and their loads of the slot; drop them, and the
    // blocks only they reached, before the next round.
    // A dead block may still use a value of another one, such as the
    // argument of the block before a switch, so drop all of their uses
    // before erasing any.
    while (true) {
      SmallVector<Block *> dead;
      for (Block &block : body)
        if (&block != &entry && block.hasNoPredecessors() &&
            !isa<cir::LabelOp>(block.front()))
          dead.push_back(&block);
      if (dead.empty())
        break;
      for (Block *block : dead)
        block->dropAllDefinedValueUses();
      for (Block *block : dead) {
        steeringBlocks.erase(block);
        rewriter.eraseBlock(block);
      }
    }
  }
  numThreadedEdges += numThreaded;

  // A steering block that only normal execution still reaches needs no block
  // argument: merge it into its predecessor.
  for (Block &block : llvm::make_early_inc_range(body)) {
    if (!steeringBlocks.contains(&block))
      continue;
    Block *pred = block.getSinglePredecessor();
    auto br = pred ? dyn_cast<cir::BrOp>(pred->getTerminator()) : cir::BrOp();
    if (!br)
      continue;
    SmallVector<Value> args(br.getDestOperands());
    rewriter.eraseOp(br);
    rewriter.mergeBlocks(&block, pred, args);
  }

  // Once no dispatch reads the slot, its stores are dead too.
  if (llvm::any_of(slot->getUsers(),
                   [](Operation *user) { return isa<cir::LoadOp>(user); }))
    return;
  for (Operation *user : llvm::make_early_inc_range(slot->getUsers())) {
    Value stored = cast<cir::StoreOp>(user).getValue();
    rewriter.eraseOp(user);
    if (Operation *def = stored.getDefiningOp(); def && def->use_empty())
      rewriter.eraseOp(def);
  }
  rewriter.eraseOp(slot);
  ++numErasedSlots;
}

std::unique_ptr<Pass> mlir::createCIRFoldGotoDispatchPass() {
  return std::make_unique<CIRFoldGotoDispatchPass>();
}
