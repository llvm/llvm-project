//===----------------------- Exceptions.h  ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_AST_INTERP_EXCEPTIONS_H
#define LLVM_CLANG_AST_INTERP_EXCEPTIONS_H

#include "PrimType.h"
#include "Source.h"
#include "clang/Basic/SourceLocation.h"

// FIXME:
//   1) Since we compile functions anyway, we should record whether they have
//      any kind of throw/catch syntax (and potentially throwing function calls)
//      and mark them nothrow if not.

// Several exceptions can exist at once, e.g. one handled while another
// propagates through a destructor:
//   try {
//     throw 1;
//   } catch (int) {  // 1 is handled.
//     S s;
//     throw 2;  // 2 propagates; ~S() may rethrow 1.
//   }
// InterpState::ThrownValues is ordered by creation, except that a rethrown
// exception moves to the back; so the newest exception in a given state is the
// relevant one.

namespace clang {
class Type;
class ASTContext;
class RecordDecl;

namespace interp {
class Block;

/// Check if a handler of type \p CatchType can catch an exception thrown of
/// type \p ThrowType.
bool canCatch(QualType CatchType, QualType ThrowType, const ASTContext &ASTCtx);

/// A thrown value.
struct ThrowValue final {
  /// The type of the exception thrown. This is information from the AST and
  /// includes casts.
  QualType Ty;
  /// The allocated memory for the exception object.
  Block *B;
  /// The original throw site.
  SourceLocation Loc;
  /// Where the exception entered the current function: the throw (like Loc),
  /// a rethrow, or the call it escaped from. See recordExceptionEntry().
  SourceInfo EntrySource;

  /// Base class the active handler catches the exception object (or the
  /// thrown pointer's pointee) as. See getBasePointer().
  const RecordDecl *CastTo = nullptr;
  unsigned Handlers = 0;
  bool Caught = false;
  bool Rethrown = false;
  bool Thrown = false;

  explicit ThrowValue(QualType Ty, SourceLocation Loc, Block *B)
      : Ty(Ty), B(B), Loc(Loc) {}

  OptPrimType getPrimType() const;
};

llvm::raw_ostream &operator<<(llvm::raw_ostream &OS, const ThrowValue &V);

} // namespace interp
} // namespace clang
#endif
