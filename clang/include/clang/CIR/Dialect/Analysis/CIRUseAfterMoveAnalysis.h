//===- CIRUseAfterMoveAnalysis.h - Uses of moved-from objects ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares an analysis that finds local objects that are used
// after they were moved from. It identifies a moved object by its storage,
// so a move through a reference to a local variable, or to one of its
// fields, is matched with a use that names the object differently.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_ANALYSIS_CIRUSEAFTERMOVEANALYSIS_H
#define CLANG_CIR_DIALECT_ANALYSIS_CIRUSEAFTERMOVEANALYSIS_H

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace cir {

/// How a finding uses the moved-from object.
enum class UseAfterMoveKind {
  /// A copy constructor or a copy assignment copies it.
  Copy,
  /// A move constructor, a move assignment or a consuming call moves from it
  /// again.
  Move,
  /// A call reads it, or a member address is evaluated.
  Call,
};

/// A call that moves from or uses an object that it receives as an argument.
struct UseAfterMoveEvent {
  cir::CallOp call;
  /// The index of the argument among the argument operands of `call`. The
  /// object of a member function call, or the object that a constructor
  /// initializes, is the first argument.
  unsigned argument;
  bool fromEarlierIteration = false;

  bool operator==(const UseAfterMoveEvent &other) const {
    return call == other.call && argument == other.argument;
  }
};

/// An object that is used after it was moved from.
struct UseAfterMoveFinding {
  /// The moves from the object, at least one. Every path to the use went
  /// through one of them.
  llvm::SmallVector<UseAfterMoveEvent, 2> moves;
  /// The call that uses the moved-from object, if this is not a member access.
  UseAfterMoveEvent use;
  UseAfterMoveKind kind;
  /// The local variable that is, or contains, the object, or the slot of the
  /// local reference that names it if it is not a local variable.
  cir::AllocaOp variable;
  /// The index of the member of `variable` that is the object, as used by
  /// cir.get_member, or none if the object is the whole variable.
  std::optional<unsigned> memberIndex;
  /// The address computation when the use is a data member access.
  cir::GetMemberOp memberAccess = nullptr;
};

/// What a call does with an object that it receives as an argument.
enum class CallArgumentEffect {
  /// The call can modify the object, e.g. restore it after a move.
  Modify,
  /// The call neither modifies the object nor relies on its value, e.g. it
  /// checks whether a smart pointer, which is null after a move, is null.
  Inspect,
  /// The call relies on the value of the object, without modifying it.
  Read,
  /// The call relies on the current value and can modify the object or
  /// return an alias to it, but does not restore the object after a move.
  Update,
  /// The call moves from the object, e.g. because it binds it to an rvalue
  /// reference.
  Consume,
};

/// Returns what the call `call` does with the object that it receives as its
/// argument `argument`.
using ClassifyCallArgument =
    llvm::function_ref<CallArgumentEffect(cir::CallOp call, unsigned argument)>;

/// Find the objects that are used after they were moved from, in each
/// function defined in `module`, and report each use to `report`. The module
/// must be the verified output of CIRGen, before any CIR pass. Return true
/// from `report` to accept a finding and suppress later uses until the next
/// move. `isDeclaredVariable`, when supplied, identifies variables that CIRGen
/// did not mark as initialized. Without it, only allocas marked `init` are
/// considered declared variables.
///
/// - Objects: a local variable of class type, including a parameter passed by
///   value, the object that a local reference or constant pointer refers to if
///   it is not such a variable, like the object of the caller that a reference
///   parameter refers to, or one of their direct data members. Code is assumed
///   to modify such an object only through the reference, or through an
///   address computed from the same values, like the object of the call that
///   returned the reference. Global variables are not tracked. A local
///   reference to an object denotes the same object, and so does its base
///   class subobject, so calling an inherited member function uses the
///   object. Different base class subobjects don't overlap. Accessing a
///   data member uses the enclosing object after a move of the whole object.
///   Writing that member does not restore the whole object.
/// - Calls: a move constructor, or a move assignment whose result is unused,
///   moves from an object. Other calls, including assignments whose result is
///   used, which could be a reference to either operand, do with each object
///   that they receive what `classify` returns, or modify it if there is no
///   `classify`. A call does not move from an object that it can also modify
///   through another argument. CIRGen emits a trivial copy as cir.copy rather
///   than a call, which is not reported, even after a user-defined move.
/// - Changes: the analysis forgets what it knows about an object when the
///   object is assigned to, destroyed or modified by a call. It stops tracking
///   an object whose address is kept in a way the analysis does not follow,
///   e.g. stored, bound to a reference to a base class, or passed to a
///   constructor that does not consume it, since other code can modify the
///   object through it. A returned address may reach a mutable argument
///   whose declared type contains the returned record type. Only the first
///   accepted use after a move is reported.
/// - Control flow: the analysis follows the structured control flow of each
///   function. A use is reported if the object is moved-from on every path to
///   it, in the first iteration of the loops around it or in all their later
///   ones, possibly by a move in an earlier iteration. The analysis gives up
///   on the rest of a function with loops nested so deeply that following them
///   takes too long. It does not follow switches, and the objects that their
///   code uses are no longer tracked after them. Functions with labels are not
///   analyzed, since a goto can reach a label from anywhere.
/// - Exceptions: a catch handler starts with what holds at every operation in
///   the try block that can throw, both before and after it: a call that is
///   not nothrow, a throw, a dynamic_cast to a reference, an array new or
///   delete, or code that the analysis does not follow. A try for a dynamic
///   exception specification is not followed.
/// - Order: the analysis only knows the order in which CIRGen emitted the
///   calls, also for the arguments of a call, whose order is unspecified. A
///   client that reports a finding to users has to establish that C++
///   sequences the move before the use.
void analyzeUseAfterMove(
    mlir::ModuleOp module,
    llvm::function_ref<bool(const UseAfterMoveFinding &)> report,
    ClassifyCallArgument classify = nullptr,
    llvm::function_ref<bool(cir::AllocaOp)> isDeclaredVariable = nullptr);

} // namespace cir

#endif // CLANG_CIR_DIALECT_ANALYSIS_CIRUSEAFTERMOVEANALYSIS_H
