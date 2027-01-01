//===- CIRUseAfterMoveAnalysis.cpp - Uses of moved-from objects -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Analysis/CIRUseAfterMoveAnalysis.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

using namespace cir;

namespace {

/// An object the analysis can name: a local variable, or a direct data member
/// of one. Equal member indices only denote the same object within the same
/// variable.
struct Object {
  cir::AllocaOp variable;
  std::optional<unsigned> memberIndex;

  explicit operator bool() const { return static_cast<bool>(variable); }
  /// The address of `variable`, which keys what is known about it.
  mlir::Value address() const { return variable->getResult(0); }

  /// Whether this object and `other` can share storage: a variable overlaps
  /// its members, but two different members of a struct don't overlap.
  bool overlaps(const Object &other) const {
    return variable == other.variable && (!memberIndex || !other.memberIndex ||
                                          memberIndex == other.memberIndex);
  }
};

/// The move constructor calls that moved from a variable or its members,
/// keyed by member index, with none for the whole variable.
using MoveMap = llvm::SmallDenseMap<std::optional<unsigned>, cir::CallOp, 2>;

/// What the analysis knows about the objects of a function at one point.
struct State {
  /// The variables whose address escaped.
  llvm::DenseSet<mlir::Value> escaped;
  /// The moves from each variable and its members.
  llvm::DenseMap<mlir::Value, MoveMap> moves;
};

} // namespace

/// Whether `slot` holds a C++ reference the analysis can follow. CIRGen emits
/// a local reference as a constant pointer variable, which is stored to once
/// when the reference is bound. Any other use of the slot could change what
/// it points to without the analysis noticing.
static cir::StoreOp getReferenceStore(cir::AllocaOp slot) {
  if (!slot || slot.isDynamic() || !slot.isPointerType() || !slot.getConstant())
    return {};
  cir::StoreOp binding;
  for (mlir::Operation *user : slot->getUsers()) {
    if (auto store = mlir::dyn_cast<cir::StoreOp>(user)) {
      // Storing the address of the slot itself would let it escape.
      if (store.getAddr() != slot.getAddr() || store.isVolatileOrAtomic() ||
          binding)
        return {};
      binding = store;
    } else if (auto load = mlir::dyn_cast<cir::LoadOp>(user)) {
      if (load.isVolatileOrAtomic())
        return {};
    } else if (!mlir::isa<cir::LifetimeStartOp, cir::LifetimeEndOp>(user)) {
      return {};
    }
  }
  return binding;
}

namespace {

/// Follows the operations of one function in the order CIRGen emitted them,
/// and reports the copies of objects that were moved from earlier on the
/// path. All the state describes a single path: nested scopes share it, and
/// the walk stops where control could arrive from elsewhere.
class FunctionAnalysis {
public:
  FunctionAnalysis(const mlir::SymbolTable &symbols,
                   llvm::function_ref<bool(const UseAfterMoveFinding &)> report)
      : symbols(symbols), report(report) {}

  /// Follow the operations of `region` as long as control falls through them.
  /// Return false if the path ends, or leaves the region in a way the analysis
  /// does not follow.
  bool walk(mlir::Region &region);

private:
  /// Follow `op`. Return false if control does not fall through it.
  bool walkOp(mlir::Operation &op);

  Object identifyVariable(mlir::Value address) const;
  Object identify(mlir::Value address) const;
  Object referent(cir::AllocaOp slot) const;

  /// Drop the moves recorded for `object`, and for whatever overlaps it,
  /// because something may have written to it.
  void forget(Object object);
  /// `address` is used in a way the analysis does not model. Stop tracking
  /// the variable that contains the object, since it can be modified behind
  /// the analysis' back from now on.
  void escape(mlir::Value address);

  cir::CallOp findMove(Object object) const;
  /// Report `use` if `object` is moved-from. Return whether it was accepted.
  bool reportUse(Object object, cir::CallOp use);
  /// Record that `move` moved from `source` into `destination`.
  void recordMove(Object source, cir::CallOp move, Object destination);
  void visitCall(cir::CallOp call);
  void visit(mlir::Operation &op);

  const mlir::SymbolTable &symbols;
  llvm::function_ref<bool(const UseAfterMoveFinding &)> report;
  State state;
  mutable llvm::DenseMap<cir::AllocaOp, Object> referents;
};

} // namespace

bool FunctionAnalysis::walk(mlir::Region &region) {
  if (region.empty())
    return false;
  // Control enters a region through its first block, which CIRGen ends with
  // a terminator where control stops falling through, e.g. after a call that
  // does not return. The code after it, if any, is in another block, which
  // the walk does not follow.
  for (mlir::Operation &op : region.front())
    if (!walkOp(op))
      return false;
  return true;
}

bool FunctionAnalysis::walkOp(mlir::Operation &op) {
  if (auto scope = mlir::dyn_cast<cir::ScopeOp>(op))
    return walk(scope.getScopeRegion());
  if (auto scope = mlir::dyn_cast<cir::CleanupScopeOp>(op)) {
    bool body = walk(scope.getBodyRegion());
    // A cleanup that only runs while an exception unwinds is not on the
    // path.
    if (!body || !scope.getCleanupKindAttr().isNormal())
      return body;
    return walk(scope.getCleanupRegion());
  }
  if (auto tryOp = mlir::dyn_cast<cir::TryOp>(op)) {
    // CIRGen wraps the body of a noexcept function in a try. The body of a
    // try starts on the current path, but its handlers can join the path
    // after it.
    walk(tryOp.getTryRegion());
    return false;
  }
  if (mlir::isa<cir::YieldOp>(op)) {
    // The parent operation can make a yielded address its result.
    for (mlir::Value value : op.getOperands())
      escape(value);
    return true;
  }
  if (op.getNumRegions() || op.hasTrait<mlir::OpTrait::IsTerminator>())
    return false;
  visit(op);
  return true;
}

/// A reference is bound by one operation before any use of its value.
Object FunctionAnalysis::referent(cir::AllocaOp slot) const {
  if (!slot)
    return {};
  // Insert an empty entry before resolving the value, which can itself
  // have been loaded from a reference slot.
  auto [it, inserted] = referents.try_emplace(slot);
  if (!inserted)
    return it->second;
  auto store = getReferenceStore(slot);
  if (!store)
    return {};
  mlir::Value value = store.getValue();
  return referents[slot] = identify(value);
}

Object FunctionAnalysis::identifyVariable(mlir::Value address) const {
  if (auto variable = address.getDefiningOp<cir::AllocaOp>()) {
    if (!variable.isDynamic() &&
        mlir::isa<cir::RecordType>(variable.getAllocaType()))
      return {variable, std::nullopt};
    return {};
  }
  // A pointer loaded from a reference slot.
  if (auto load = address.getDefiningOp<cir::LoadOp>())
    return referent(load.getAddr().getDefiningOp<cir::AllocaOp>());
  return {};
}

Object FunctionAnalysis::identify(mlir::Value address) const {
  auto member = address.getDefiningOp<cir::GetMemberOp>();
  if (!member)
    return identifyVariable(address);
  // Only the data members of a struct are separate objects. The members of
  // a union overlap, and other members of a record can be padding, empty
  // members or bit-field storage. A member of a member is not tracked.
  Object object = identifyVariable(member.getAddr());
  auto record =
      mlir::dyn_cast<cir::StructType>(member.getAddrTy().getPointee());
  if (!object || object.memberIndex || !record ||
      record.getMemberKinds()[member.getIndex()] != cir::RecordMemberKind::Data)
    return {};
  return {object.variable, static_cast<unsigned>(member.getIndex())};
}

void FunctionAnalysis::forget(Object object) {
  if (!object)
    return;
  auto it = state.moves.find(object.address());
  if (it == state.moves.end())
    return;
  if (!object.memberIndex) {
    state.moves.erase(it);
    return;
  }
  // A write to a member also changes the whole variable.
  it->second.erase(std::nullopt);
  it->second.erase(object.memberIndex);
  if (it->second.empty())
    state.moves.erase(it);
}

void FunctionAnalysis::escape(mlir::Value address) {
  Object object = identify(address);
  if (!object)
    object = referent(address.getDefiningOp<cir::AllocaOp>());
  if (!object)
    return;
  // Code the analysis does not see can now write to the variable, e.g. a
  // call that restores it through a saved pointer, so its moves are no
  // longer evidence.
  state.escaped.insert(object.address());
  state.moves.erase(object.address());
}

cir::CallOp FunctionAnalysis::findMove(Object object) const {
  auto it = state.moves.find(object.address());
  if (it == state.moves.end())
    return {};
  return it->second.lookup(object.memberIndex);
}

bool FunctionAnalysis::reportUse(Object object, cir::CallOp use) {
  cir::CallOp move = findMove(object);
  return move && report({move, use, object.variable, object.memberIndex});
}

void FunctionAnalysis::recordMove(Object source, cir::CallOp move,
                                  Object destination) {
  forget(source);
  if (!state.escaped.contains(source.address()) &&
      !source.overlaps(destination))
    state.moves[source.address()][source.memberIndex] = move;
}

void FunctionAnalysis::visitCall(cir::CallOp call) {
  mlir::OperandRange args = call.getArgOperands();
  std::optional<llvm::StringRef> name = call.getCallee();
  auto callee = name ? symbols.lookup<cir::FuncOp>(*name) : cir::FuncOp();
  // Only the effects of special members are modeled. Even a special member
  // can return a reference to an operand, so its effects are only modeled
  // when its result is unused.
  if (!callee || args.empty() || !callee.isCXXSpecialMemberFunction() ||
      !call->use_empty()) {
    for (mlir::Value arg : args)
      escape(arg);
    return;
  }

  mlir::Value destination = args.front();
  if (callee.isCxxDestructor()) {
    forget(identify(destination));
    return;
  }
  if (callee.isCxxSpecialAssignment()) {
    // A user-defined assignment operator can modify both of its operands.
    for (mlir::Value arg : args)
      forget(identify(arg));
    return;
  }

  // Only the ordinary `(this, source)` operands identify the source of a
  // copy or move. A base object constructor of a class with virtual bases
  // also takes a VTT, and a constructor with default arguments takes more
  // operands. They still construct their destination, which is handled
  // below. A trivial move is a copy, which leaves its source unchanged.
  auto ctor = mlir::cast<cir::CXXCtorAttr>(callee.getFuncInfoAttr());
  Object source =
      args.size() == 2 && !ctor.getIsTrivial() ? identify(args[1]) : Object();
  if (source && ctor.getCtorKind() == cir::CtorKind::Copy &&
      reportUse(source, call)) {
    // A copy constructor can modify its source, e.g. a mutable member of it,
    // so another copy needs another move to be reported.
    forget(source);
  }

  // The source is read before the destination is constructed. Constructing
  // an object in storage that held a moved-from object starts a new object.
  Object destinationObject = identify(destination);
  forget(destinationObject);
  if (source && ctor.getCtorKind() == cir::CtorKind::Move) {
    recordMove(source, call, destinationObject);
    return;
  }
  if (!source || ctor.getCtorKind() != cir::CtorKind::Copy)
    for (mlir::Value arg : args.drop_front())
      escape(arg);
}

void FunctionAnalysis::visit(mlir::Operation &op) {
  if (auto call = mlir::dyn_cast<cir::CallOp>(op)) {
    visitCall(call);
  } else if (mlir::isa<cir::LifetimeStartOp, cir::LifetimeEndOp>(op)) {
    // Either marker ends what the analysis knows about the storage. A new
    // lifetime does not inherit the moves from the previous one.
    forget(identify(op.getOperand(0)));
  } else if (auto store = mlir::dyn_cast<cir::StoreOp>(op)) {
    forget(identify(store.getAddr()));
    auto slot = store.getAddr().getDefiningOp<cir::AllocaOp>();
    if (!getReferenceStore(slot))
      escape(store.getValue());
  } else if (auto copy = mlir::dyn_cast<cir::CopyOp>(op)) {
    // A trivial copy says nothing about the value category of its source.
    forget(identify(copy.getDst()));
  } else if (auto member = mlir::dyn_cast<cir::GetMemberOp>(op)) {
    // A member the analysis cannot name could be written to unnoticed.
    if (!identify(member.getResult()))
      escape(member.getAddr());
  } else if (!mlir::isa<cir::LoadOp, cir::AllocaOp>(op)) {
    // This includes casts and base class projections, even at offset zero:
    // they never denote the same object as the whole variable.
    for (mlir::Value operand : op.getOperands())
      escape(operand);
  }
}

void cir::analyzeUseAfterMove(
    mlir::ModuleOp module,
    llvm::function_ref<bool(const UseAfterMoveFinding &)> report) {
  const mlir::SymbolTable symbols(module);
  for (auto func : module.getOps<cir::FuncOp>())
    if (!func.isDeclaration())
      FunctionAnalysis(symbols, report).walk(func.getBody());
}
