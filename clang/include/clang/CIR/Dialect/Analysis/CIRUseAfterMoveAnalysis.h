//===- CIRUseAfterMoveAnalysis.h - Uses of moved-from objects ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares an analysis that finds local objects that are copied
// after they were moved from. It identifies a moved object by its storage,
// so a move through a reference to a local variable, or to one of its
// fields, is matched with a copy that names the object differently.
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

/// A move constructor call that may have left an object moved-from.
struct UseAfterMoveEvent {
  cir::CallOp call;
  bool fromEarlierIteration = false;
};

/// An object that is used after it was moved from.
struct UseAfterMoveFinding {
  /// The calls of the move constructors that moved from the object, at least
  /// one. Every path to the use went through one of them.
  llvm::SmallVector<UseAfterMoveEvent, 2> moves;
  /// The call that uses the moved-from object. It is never null, and for now
  /// it is always the call of a copy constructor that copies the object.
  cir::CallOp use;
  /// The local variable that is, or contains, the object.
  cir::AllocaOp variable;
  /// The index of the member of `variable` that is the object, as used by
  /// cir.get_member, or none if the object is the whole variable.
  std::optional<unsigned> memberIndex;
};

/// Find the objects that a copy constructor copies after a move constructor
/// moved from them, in each function defined in `module`, and report each
/// pair to `report`. Return true from `report` to accept a finding and suppress
/// subsequent copies until the next move. The module must be the verified
/// output of CIRGen, before any CIR pass.
///
/// - Objects: a local variable of class type, including a parameter passed by
///   value, or one of its direct data members. A local reference to such an
///   object denotes the same object. A copy is only matched with a move of the
///   same object, not of the variable that contains it or of one of its
///   members.
/// - Calls: only calls count. CIRGen emits a trivial copy as cir.copy, which
///   is not reported, even after a user-defined move.
/// - Changes: the analysis forgets what it knows about an object when the
///   object is assigned to or destroyed, and when its address is used in a way
///   the analysis does not model.
/// - Control flow: the analysis follows the structured control flow of each
///   function. A copy is reported if the object is moved-from on every path to
///   it, in the first iteration of the loops around it or in all their later
///   ones, possibly by a move in an earlier iteration. The analysis gives up
///   on the rest of a function with loops nested so deeply that following them
///   takes too long. It does not follow switches or exception handlers, and
///   the objects that their code uses are no longer tracked after them.
///   Functions with labels are not analyzed, since a goto can reach a label
///   from anywhere.
/// - Order: the analysis only knows the order in which CIRGen emitted the
///   calls, also for the arguments of a call, whose order is unspecified. A
///   client that reports a finding to users has to establish that C++
///   sequences the move before the copy.
void analyzeUseAfterMove(
    mlir::ModuleOp module,
    llvm::function_ref<bool(const UseAfterMoveFinding &)> report);

} // namespace cir

#endif // CLANG_CIR_DIALECT_ANALYSIS_CIRUSEAFTERMOVEANALYSIS_H
