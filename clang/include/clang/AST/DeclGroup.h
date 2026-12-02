//===- DeclGroup.h - Classes for representing groups of Decls ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//  This file defines the DeclGroup, DeclGroupRef, and OwningDeclGroup classes.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_AST_DECLGROUP_H
#define LLVM_CLANG_AST_DECLGROUP_H

#include "clang/AST/DeclBase.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/TrailingObjects.h"
#include <cassert>

namespace clang {

class ASTContext;

class DeclGroup final : private llvm::TrailingObjects<DeclGroup, Decl *> {
  // FIXME: Include a TypeSpecifier object.
  unsigned NumDecls = 0;

private:
  DeclGroup() = default;
  DeclGroup(unsigned numdecls, Decl** decls);

public:
  friend TrailingObjects;

  static DeclGroup *Create(ASTContext &C, Decl **Decls, unsigned NumDecls);

  unsigned size() const { return NumDecls; }

  Decl *&operator[](unsigned i) { return getTrailingObjects(NumDecls)[i]; }

  Decl* const& operator[](unsigned i) const {
    return getTrailingObjects(NumDecls)[i];
  }
};

class DeclGroupRef {
  // Declare D using llvm::PointerUnion directly rather than a type alias to an
  // incomplete instantiation: GCC <= 12 does not propagate
  // TYPE_TYPELESS_STORAGE to pre-existing typedef variants, which causes DSE to
  // drop stores to DeclGroupRef before getAddrOfPtr1() reads.
  llvm::PointerUnion<Decl *, DeclGroup *> D;

public:
  DeclGroupRef() = default;
  explicit DeclGroupRef(Decl *d) : D(d) {}
  explicit DeclGroupRef(DeclGroup *dg) : D(dg) {}

  static DeclGroupRef Create(ASTContext &C, Decl **Decls, unsigned NumDecls) {
    if (NumDecls == 0)
      return DeclGroupRef();
    if (NumDecls == 1)
      return DeclGroupRef(Decls[0]);
    return DeclGroupRef(DeclGroup::Create(C, Decls, NumDecls));
  }

  using iterator = Decl **;
  using const_iterator = Decl * const *;

  bool isNull() const { return D.isNull(); }
  bool isSingleDecl() const { return isa<Decl *>(D); }
  bool isDeclGroup() const { return isa<DeclGroup *>(D); }

  Decl *getSingleDecl() {
    assert(isSingleDecl() && "Isn't a single decl");
    return cast<Decl *>(D);
  }
  const Decl *getSingleDecl() const {
    return const_cast<DeclGroupRef *>(this)->getSingleDecl();
  }

  DeclGroup &getDeclGroup() {
    assert(isDeclGroup() && "Isn't a declgroup");
    return *cast<DeclGroup *>(D);
  }
  const DeclGroup &getDeclGroup() const {
    return const_cast<DeclGroupRef *>(this)->getDeclGroup();
  }

  iterator begin() {
    if (isSingleDecl())
      return D ? D.getAddrOfPtr1() : nullptr;
    return &getDeclGroup()[0];
  }

  iterator end() {
    if (isSingleDecl())
      return D ? D.getAddrOfPtr1() + 1 : nullptr;
    DeclGroup &G = getDeclGroup();
    return &G[0] + G.size();
  }

  const_iterator begin() const {
    if (isSingleDecl())
      return D ? D.getAddrOfPtr1() : nullptr;
    return &getDeclGroup()[0];
  }

  const_iterator end() const {
    if (isSingleDecl())
      return D ? D.getAddrOfPtr1() + 1 : nullptr;
    const DeclGroup &G = getDeclGroup();
    return &G[0] + G.size();
  }

  void *getAsOpaquePtr() const { return D.getOpaqueValue(); }
  static DeclGroupRef getFromOpaquePtr(void *Ptr) {
    DeclGroupRef X;
    X.D = llvm::PointerUnion<Decl *, DeclGroup *>::getFromOpaqueValue(Ptr);
    return X;
  }
};

} // namespace clang

namespace llvm {

  // DeclGroupRef is "like a pointer", implement PointerLikeTypeTraits.
  template <typename T>
  struct PointerLikeTypeTraits;
  template <>
  struct PointerLikeTypeTraits<clang::DeclGroupRef> {
    static inline void *getAsVoidPointer(clang::DeclGroupRef P) {
      return P.getAsOpaquePtr();
    }

    static inline clang::DeclGroupRef getFromVoidPointer(void *P) {
      return clang::DeclGroupRef::getFromOpaquePtr(P);
    }

    static constexpr int NumLowBitsAvailable =
        PointerLikeTypeTraits<llvm::PointerUnion<
            clang::Decl *, clang::DeclGroup *>>::NumLowBitsAvailable;
  };

} // namespace llvm

#endif // LLVM_CLANG_AST_DECLGROUP_H
