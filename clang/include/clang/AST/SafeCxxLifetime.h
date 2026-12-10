//===--- SafeCxxLifetime.h - Safe C++ lifetime arguments --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lifetime arguments ('/a', '/static', '/_') and the lifetime parameterization
// of function types ('/(a, b where a : b)') in Safe C++.
//
// A lifetime argument names a lifetime parameter by position, not by
// declaration: a parameter of a function type by its depth (the number of
// function types with lifetime parameters between the use and the binder)
// and index, or a parameter of the innermost enclosing class by index. The
// spelled name is kept for printing only and takes no part in type identity.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_AST_SAFECXXLIFETIME_H
#define LLVM_CLANG_AST_SAFECXXLIFETIME_H

#include "clang/Basic/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/FoldingSet.h"
#include "llvm/Support/TrailingObjects.h"
#include <cassert>
#include <cstdint>

namespace clang {

class IdentifierInfo;

/// A lifetime argument on a borrow or on a class type with lifetime
/// parameters.
class LifetimeArg {
public:
  enum Kind : uint8_t {
    /// No lifetime argument was written. Elision assigns one later.
    Unbound,
    /// '/static'.
    Static,
    /// '/_', a placeholder for an invented lifetime.
    Placeholder,
    /// A lifetime parameter of a function type.
    FunctionParam,
    /// A lifetime parameter of the innermost enclosing class.
    ClassParam,
  };

  static constexpr unsigned MaxDepth = (1u << 8) - 1;
  static constexpr unsigned MaxIndex = (1u << 20) - 1;

private:
  Kind K = Unbound;
  uint8_t Depth = 0;
  unsigned Index = 0;
  const IdentifierInfo *Name = nullptr;

  LifetimeArg(Kind K, unsigned Depth, unsigned Index,
              const IdentifierInfo *Name)
      : K(K), Depth(Depth), Index(Index), Name(Name) {
    assert(Depth <= MaxDepth && Index <= MaxIndex && "lifetime out of range");
  }

public:
  LifetimeArg() = default;

  static LifetimeArg getUnbound() { return LifetimeArg(); }
  static LifetimeArg getStatic() { return LifetimeArg(Static, 0, 0, nullptr); }
  static LifetimeArg getPlaceholder() {
    return LifetimeArg(Placeholder, 0, 0, nullptr);
  }
  static LifetimeArg getFunctionParam(unsigned Depth, unsigned Index,
                                      const IdentifierInfo *Name) {
    return LifetimeArg(FunctionParam, Depth, Index, Name);
  }
  static LifetimeArg getClassParam(unsigned Index,
                                   const IdentifierInfo *Name) {
    return LifetimeArg(ClassParam, 0, Index, Name);
  }

  Kind getKind() const { return K; }
  bool isUnbound() const { return K == Unbound; }
  bool isParam() const { return K == FunctionParam || K == ClassParam; }

  /// For a function lifetime parameter, the number of enclosing function
  /// types with lifetime parameters between the use and the binder.
  unsigned getDepth() const { return Depth; }
  /// For a lifetime parameter, its position in the parameter list.
  unsigned getIndex() const { return Index; }
  /// The spelled name of a lifetime parameter, for printing. Null in
  /// canonical function types.
  const IdentifierInfo *getName() const { return Name; }

  /// The same argument without its spelled name.
  LifetimeArg withoutName() const { return LifetimeArg(K, Depth, Index, nullptr); }

  /// The identity of the argument, without its name, for profiling and
  /// serialization.
  uint32_t getOpaqueValue() const {
    return uint32_t(K) | (uint32_t(Depth) << 4) | (uint32_t(Index) << 12);
  }
  static LifetimeArg fromOpaqueValue(uint32_t V, const IdentifierInfo *Name) {
    return LifetimeArg(Kind(V & 0xf), (V >> 4) & 0xff, V >> 12, Name);
  }

  /// Arguments are equal when they refer to the same lifetime; the spelled
  /// name does not matter.
  friend bool operator==(const LifetimeArg &L, const LifetimeArg &R) {
    return L.getOpaqueValue() == R.getOpaqueValue();
  }
  friend bool operator!=(const LifetimeArg &L, const LifetimeArg &R) {
    return !(L == R);
  }

  /// Print as written: 'static', '_', the parameter's name, or for an
  /// unnamed parameter '#depth.index' (function) or '#class.index'.
  void print(raw_ostream &OS) const;
};

/// An outlives-constraint 'a : b' between two lifetime parameters of the same
/// function type, by index: Longer outlives Shorter. Shorter is Static for
/// 'a : static'.
struct LifetimeConstraint {
  static constexpr unsigned Static = ~0u;

  unsigned Longer;
  unsigned Shorter;

  friend bool operator==(const LifetimeConstraint &L,
                         const LifetimeConstraint &R) {
    return L.Longer == R.Longer && L.Shorter == R.Shorter;
  }
};

/// The lifetime parameterization of a function type: its lifetime
/// parameters, their outlives-constraints, and the lifetime arguments on its
/// return and parameter types.
///
/// The arguments (the "fingerprint") are collected in a fixed order: each
/// parameter type, then the return type, so that deducing a return type only
/// adds entries at the end; within a type, each borrow's own lifetime before
/// its pointee's, and each class type's lifetime arguments in order. Borrows
/// and classes with no written lifetime contribute Unbound entries until
/// lifetime elision binds them, so the position of each entry follows from the
/// canonical types.
///
/// Lifetime parameters invented by elision come after the declared ones and
/// have no name.
/// The fingerprint is what makes 'void/(a, b)(int^/a, int^/b)' and
/// 'void/(a)(int^/a, int^/a)' different types: lifetime arguments are sugar
/// on the parameter types themselves.
///
/// Instances are uniqued by ASTContext. The canonical form is described at
/// ASTContext::getCanonicalFunctionLifetimeInfo.
class FunctionLifetimeInfo final
    : public llvm::FoldingSetNode,
      private llvm::TrailingObjects<FunctionLifetimeInfo,
                                    const IdentifierInfo *, LifetimeConstraint,
                                    LifetimeArg> {
  friend class ASTContext;
  friend TrailingObjects;

  unsigned NumParams;
  unsigned NumConstraints;
  unsigned NumArgs;
  bool HasNames;

  FunctionLifetimeInfo(ArrayRef<const IdentifierInfo *> Names,
                       unsigned NumParams,
                       ArrayRef<LifetimeConstraint> Constraints,
                       ArrayRef<LifetimeArg> Args);

  size_t numTrailingObjects(OverloadToken<const IdentifierInfo *>) const {
    return HasNames ? NumParams : 0;
  }
  size_t numTrailingObjects(OverloadToken<LifetimeConstraint>) const {
    return NumConstraints;
  }

public:
  unsigned getNumParams() const { return NumParams; }

  /// The spelled names of the lifetime parameters, or an empty array for a
  /// canonical instance.
  ArrayRef<const IdentifierInfo *> getParamNames() const {
    return getTrailingObjects<const IdentifierInfo *>(
        HasNames ? NumParams : 0);
  }
  const IdentifierInfo *getParamName(unsigned I) const {
    return HasNames ? getParamNames()[I] : nullptr;
  }

  ArrayRef<LifetimeConstraint> getConstraints() const {
    return getTrailingObjects<LifetimeConstraint>(NumConstraints);
  }

  ArrayRef<LifetimeArg> getArgs() const {
    return getTrailingObjects<LifetimeArg>(NumArgs);
  }

  /// Whether any lifetime argument in the fingerprint refers to a lifetime
  /// parameter of an enclosing function type rather than of this one.
  bool refersToOuterLifetimes() const;

  void Profile(llvm::FoldingSetNodeID &ID) const {
    Profile(ID, getParamNames(), NumParams, getConstraints(), getArgs());
  }
  static void Profile(llvm::FoldingSetNodeID &ID,
                      ArrayRef<const IdentifierInfo *> Names,
                      unsigned NumParams,
                      ArrayRef<LifetimeConstraint> Constraints,
                      ArrayRef<LifetimeArg> Args);

  /// Print '/(a, b where a : b)', or nothing if there are no parameters and
  /// no constraints.
  void printParams(raw_ostream &OS) const;
};

} // namespace clang

#endif // LLVM_CLANG_AST_SAFECXXLIFETIME_H
