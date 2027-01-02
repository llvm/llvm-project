//===- InvalidationCause.h - Cause of a region invalidation ------*- C++ -*-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_STATICANALYZER_CORE_PATHSENSITIVE_INVALIDATIONCAUSE_H
#define LLVM_CLANG_STATICANALYZER_CORE_PATHSENSITIVE_INVALIDATIONCAUSE_H

#include "clang/Basic/LLVM.h"
#include "llvm/ADT/FoldingSet.h"
#include "llvm/Support/Compiler.h"
#include <cassert>

namespace clang {
class ASTContext;
class CallExpr;
class Expr;
class Stmt;
} // namespace clang

namespace clang::ento {
class SymbolManager;

/// Describes why a memory region was invalidated.
class InvalidationCause : public llvm::FoldingSetNode {
public:
  enum Kind {
    UnmodeledCallKind,
    UnmodeledExprKind,
    LoopWideningKind,
    BEGIN_UNMODELED_STMT = UnmodeledExprKind,
    END_UNMODELED_STMT = LoopWideningKind,
  };

  Kind getKind() const { return K; }

  /// The statement this invalidation originates from.
  /// Null only for an \c UnmodeledCall without an origin expression
  /// (e.g. an implicit destructor call).
  const Stmt *getStmt() const { return S; }

  void Profile(llvm::FoldingSetNodeID &ID) const { Profile(ID, K, S); }

  static void Profile(llvm::FoldingSetNodeID &ID, Kind K, const Stmt *S) {
    ID.AddInteger((unsigned)K);
    ID.AddPointer(S);
  }

  /// Prints the kind, followed by the details in parentheses, if any.
  /// Statement IDs are only printed if \p Ctx is given.
  void dumpToStream(raw_ostream &OS, const ASTContext *Ctx = nullptr) const;

  LLVM_DUMP_METHOD void dump() const;

protected:
  InvalidationCause(Kind K, const Stmt *S) : K(K), S(S) {}

private:
  Kind K;
  const Stmt *S;
};

/// An invalidation triggered by a call that the analyzer did not fully model.
class UnmodeledCall final : public InvalidationCause {
public:
  /// Returns the origin expression of the call (a \c CallExpr,
  /// \c ObjCMessageExpr, \c CXXConstructExpr, etc.).
  /// Null if the call has no origin expression (e.g. an implicit destructor).
  const Expr *getOriginExpr() const;

  /// Returns the origin expression if it is a \c CallExpr, otherwise null.
  const CallExpr *getCallExpr() const;

  static void Profile(llvm::FoldingSetNodeID &ID, const Expr *Origin);

  static bool classof(const InvalidationCause *C) {
    return C->getKind() == UnmodeledCallKind;
  }

private:
  friend class SymbolManager;
  explicit UnmodeledCall(const Expr *Origin);
};

/// Abstract base for invalidations triggered by an unmodeled statement
/// (atomics, inline asm) or a widened loop.
class UnmodeledStmt : public InvalidationCause {
public:
  static bool classof(const InvalidationCause *C) {
    return C->getKind() >= BEGIN_UNMODELED_STMT &&
           C->getKind() <= END_UNMODELED_STMT;
  }

protected:
  UnmodeledStmt(Kind K, const Stmt *S) : InvalidationCause(K, S) { assert(S); }
};

/// An expression we don't model (e.g. AtomicExpr, GCCAsmStmt).
class UnmodeledExpr final : public UnmodeledStmt {
public:
  static void Profile(llvm::FoldingSetNodeID &ID, const Stmt *S) {
    InvalidationCause::Profile(ID, UnmodeledExprKind, S);
  }

  static bool classof(const InvalidationCause *C) {
    return C->getKind() == UnmodeledExprKind;
  }

private:
  friend class SymbolManager;
  explicit UnmodeledExpr(const Stmt *S) : UnmodeledStmt(UnmodeledExprKind, S) {}
};

/// The widened loop's invalidation event.
class LoopWidening final : public UnmodeledStmt {
public:
  static void Profile(llvm::FoldingSetNodeID &ID, const Stmt *S) {
    InvalidationCause::Profile(ID, LoopWideningKind, S);
  }

  static bool classof(const InvalidationCause *C) {
    return C->getKind() == LoopWideningKind;
  }

private:
  friend class SymbolManager;
  explicit LoopWidening(const Stmt *S) : UnmodeledStmt(LoopWideningKind, S) {}
};

raw_ostream &operator<<(raw_ostream &OS, const InvalidationCause &C);

} // namespace clang::ento

#endif // LLVM_CLANG_STATICANALYZER_CORE_PATHSENSITIVE_INVALIDATIONCAUSE_H
