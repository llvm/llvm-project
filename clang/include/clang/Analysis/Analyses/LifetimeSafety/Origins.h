//===- Origins.h - Origin and Origin Management ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines Origins, which represent the set of possible loans a
// pointer-like object could hold, and the OriginManager, which manages the
// creation, storage, and retrieval of origins for variables and expressions.
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_CLANG_ANALYSIS_ANALYSES_LIFETIMESAFETY_ORIGINS_H
#define LLVM_CLANG_ANALYSIS_ANALYSES_LIFETIMESAFETY_ORIGINS_H

#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/TypeBase.h"
#include "clang/Analysis/Analyses/LifetimeSafety/LifetimeStats.h"
#include "clang/Analysis/Analyses/LifetimeSafety/Utils.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/raw_ostream.h"

namespace clang::lifetimes::internal {

using OriginID = utils::ID<struct OriginTag>;

inline llvm::raw_ostream &operator<<(llvm::raw_ostream &OS, OriginID ID) {
  return OS << ID.Value;
}

/// An Origin is a symbolic identifier that represents the set of possible
/// loans a pointer-like object could hold at any given time.
///
/// Each Origin corresponds to a single level of indirection. For complex types
/// with multiple levels of indirection (e.g., `int**`), multiple Origins are
/// organized into an OriginList structure (see below).
struct Origin {
  OriginID ID;
  /// A pointer to the AST node that this origin represents. This union
  /// distinguishes between origins from declarations (variables or parameters)
  /// and origins from expressions.
  llvm::PointerUnion<const clang::ValueDecl *, const clang::Expr *> Ptr;

  /// The type at this indirection level.
  ///
  /// For `int** pp`:
  ///   Root origin: QT = `int**` (what pp points to)
  ///   Pointee origin: QT = `int*` (what *pp points to)
  ///
  /// Null for synthetic lvalue origins (e.g., outer origin of DeclRefExpr).
  const Type *Ty;

  /// True if this origin only holds a loan to a declaration named in scope, so
  /// it can never hold an expired loan. For example, in
  ///   int s = 42;
  ///   int t = s;
  /// the outer origin of the expression `s` holds a loan to `s`, which is alive
  /// wherever `s` can be named.
  bool NamesDeclStorage;

  Origin(OriginID ID, const clang::ValueDecl *D, const Type *QT,
         bool NamesDeclStorage)
      : ID(ID), Ptr(D), Ty(QT), NamesDeclStorage(NamesDeclStorage) {}
  Origin(OriginID ID, const clang::Expr *E, const Type *QT,
         bool NamesDeclStorage)
      : ID(ID), Ptr(E), Ty(QT), NamesDeclStorage(NamesDeclStorage) {}

  const clang::ValueDecl *getDecl() const {
    return dyn_cast<const clang::ValueDecl *>(Ptr);
  }
  const clang::Expr *getExpr() const {
    return dyn_cast<const clang::Expr *>(Ptr);
  }
};

/// A list of origins representing levels of indirection for pointer-like types.
///
/// Each node in the list contains an OriginID representing a level of
/// indirection. The list structure captures the multi-level nature of
/// pointer and reference types in the lifetime analysis.
///
/// Examples:
///   - For `int& x`, the list has size 2:
///     * Outer: origin for the reference storage itself (the lvalue `x`)
///     * Inner: origin for what `x` refers to
///
///   - For `int* p`, the list has size 2:
///     * Outer: origin for the pointer variable `p`
///     * Inner: origin for what `p` points to
///
///   - For `View v` (where View is gsl::Pointer), the list has size 2:
///     * Outer: origin for the view object itself
///     * Inner: origin for what the view refers to
///
///   - For `int** pp`, the list has size 3:
///     * Outer: origin for `pp` itself
///     * Inner: origin for `*pp` (what `pp` points to)
///     * Inner->Inner: origin for `**pp` (what `*pp` points to)
///
/// The list structure enables the analysis to track how loans flow through
/// different levels of indirection when assignments and dereferences occur.
class OriginList {
public:
  OriginList(OriginID OID) : OuterOID(OID) {}

  OriginList *peelOuterOrigin() const { return InnerList; }
  OriginID getOuterOriginID() const { return OuterOID; }

  void setInnerOriginList(OriginList *Inner) { InnerList = Inner; }

  // Used for assertion checks only (to ensure origin lists have matching
  // lengths).
  size_t getLength() const {
    size_t Length = 1;
    const OriginList *T = this;
    while (T->InnerList) {
      T = T->InnerList;
      Length++;
    }
    return Length;
  }

private:
  OriginID OuterOID;
  OriginList *InnerList = nullptr;
};

/// Calls \p Fn with the origins of \p Dst and \p Src at each level of
/// indirection both have, outermost first.
template <typename FnT>
void forEachOriginPair(const OriginList *Dst, const OriginList *Src, FnT Fn) {
  for (; Dst && Src; Dst = Dst->peelOuterOrigin(), Src = Src->peelOuterOrigin())
    Fn(Dst->getOuterOriginID(), Src->getOuterOriginID());
}

bool doesDeclHaveStorage(const ValueDecl *D);

/// Manages the creation, storage, and retrieval of origins for pointer-like
/// variables and expressions.
class OriginManager {
public:
  OriginManager(const AnalysisDeclContext &AC, llvm::BumpPtrAllocator &Alloc);

  /// Gets or creates the OriginList for a given ValueDecl.
  ///
  /// Creates a list structure mirroring the levels of indirection in the
  /// declaration's type (e.g., `int** p` creates list of size 2).
  ///
  /// \returns The OriginList, or nullptr if the type is not pointer-like.
  OriginList *getOrCreateList(const ValueDecl *D);

  /// Returns the OriginList of \p D if one was created, or nullptr.
  OriginList *getList(const ValueDecl *D) const { return DeclToList.lookup(D); }

  /// Gets or creates the OriginList for a given Expr.
  ///
  /// Creates a list based on the expression's type and value category:
  /// - Lvalues get an implicit reference level (modeling addressability)
  /// - Rvalues of non-pointer type return nullptr (no trackable origin)
  /// - DeclRefExpr may reuse the underlying declaration's list
  ///
  /// \returns The OriginList, or nullptr for non-pointer rvalues.
  OriginList *getOrCreateList(const Expr *E);

  /// Wraps an existing OriginID in a new single-element OriginList, so a fact
  /// can refer to a single level of an existing OriginList.
  OriginList *createSingleOriginList(OriginID OID);

  /// Returns the OriginList for the implicit 'this' parameter if the current
  /// declaration is an instance method.
  std::optional<OriginList *> getThisOrigins() const { return ThisOrigins; }

  const Origin &getOrigin(OriginID ID) const;

  llvm::ArrayRef<Origin> getOrigins() const { return AllOrigins; }

  unsigned getNumOrigins() const { return NextOriginID.Value; }

  /// Determines whether a type can carry lifetime origins.
  ///
  /// \param QT The type to check.
  /// \param IntrinsicOnly If true, only consider types that can intrinsically
  ///        carry origins. If false, also include types that are tracked due to
  ///        context-sensitive annotations (e.g., return types of
  ///        [[clang::lifetimebound]] functions).
  ///
  /// Intrinsic origin types:
  ///   - Pointer types (int*, void*)
  ///   - Reference types (int&, const T&)
  ///   - gsl::Pointer annotated types (std::string_view)
  ///   - Lambdas capturing pointer-like objects
  ///   - Standard callable wrappers (std::function)
  ///
  /// TODO: Expand this list with other origin types such as: user-defined
  /// structs with pointer-like fields.
  ///
  /// Contextual origin types (excluded when IntrinsicOnly=true):
  ///   - Types appearing as return values of functions with
  ///     [[clang::lifetimebound]] parameters, stored in
  ///     LifetimeAnnotatedOriginTypes during function body analysis.
  bool hasOrigins(QualType QT, bool IntrinsicOnly = false) const;
  bool hasOrigins(const Expr *E) const;

  void dump(OriginID OID, llvm::raw_ostream &OS) const;

  /// Collects statistics about expressions that lack associated origins.
  void collectMissingOrigins(Stmt &FunctionBody, LifetimeSafetyStats &LSStats);

private:
  OriginID getNextOriginID() { return NextOriginID++; }

  OriginList *createNode(const ValueDecl *D, QualType QT,
                         bool NamesDeclStorage = false);
  OriginList *createNode(const Expr *E, QualType QT,
                         bool NamesDeclStorage = false);

  template <typename T>
  OriginList *buildListForType(QualType QT, const T *Node,
                               bool NamesDeclStorage = false);

  void initializeThisOrigins(const Decl *D);

  /// Pre-scans the function body (and constructor init lists) to discover
  /// return types of lifetime-annotated calls (currently
  /// [[clang::lifetimebound]]), registering them for origin tracking.
  void collectLifetimeAnnotatedOriginTypes(const AnalysisDeclContext &AC);
  void registerLifetimeAnnotatedOriginType(QualType QT);

  ASTContext &AST;
  OriginID NextOriginID{0};
  /// TODO(opt): Profile and evaluate the usefulness of small buffer
  /// optimisation.
  llvm::SmallVector<Origin> AllOrigins;
  llvm::BumpPtrAllocator &ListAllocator;
  llvm::DenseMap<const clang::ValueDecl *, OriginList *> DeclToList;
  llvm::DenseMap<const clang::Expr *, OriginList *> ExprToList;
  std::optional<OriginList *> ThisOrigins;
  /// Types that are not inherently pointer-like but require origin tracking
  /// because of lifetime annotations (currently [[clang::lifetimebound]]) on
  /// functions that return them.
  llvm::DenseSet<const Type *> LifetimeAnnotatedOriginTypes;
};
} // namespace clang::lifetimes::internal

#endif // LLVM_CLANG_ANALYSIS_ANALYSES_LIFETIMESAFETY_ORIGINS_H
