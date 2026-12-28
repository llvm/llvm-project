//===--- ASTContextSafeCxx.cpp - Safe C++ types and lifetimes -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the parts of ASTContext that Safe C++ adds: borrow and
// slice types, lifetime arguments, elision, variance and the lifetimes of
// classes.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTLambda.h"
#include "clang/AST/Attr.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/Type.h"
#include "clang/AST/TypeLoc.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>

using namespace clang;

/// getBorrowType - Return the uniqued type for a Safe C++ borrow of the
/// specified type. A const-qualified pointee makes a shared borrow.
QualType ASTContext::getBorrowType(QualType T) const {
  llvm::FoldingSetInsertToken Token;
  if (BorrowType *BT = BorrowTypes.lookup(T, Token))
    return QualType(BT, 0);

  QualType Canonical;
  if (!T.isCanonical()) {
    Canonical = getBorrowType(getCanonicalType(T));

    assert(!BorrowTypes.lookup(T, Token) && "Shouldn't be in the map!");
  }
  auto *New = new (*this, alignof(BorrowType)) BorrowType(T, Canonical);
  addType(New);
  BorrowTypes.insert(New, Token);
  return QualType(New, 0);
}

QualType ASTContext::getSafeCxxSliceType(QualType T) const {
  llvm::FoldingSetInsertToken Token;
  if (SafeCxxSliceType *ST = SafeCxxSliceTypes.lookup(T, Token))
    return QualType(ST, 0);

  // As for arrays, the canonical type of a slice of qualified elements is
  // the qualified slice of the unqualified elements, so that
  // 'const [T; dyn]' and '[const T; dyn]' are the same type.
  QualType Canonical;
  if (!T.isCanonical() || T.hasLocalQualifiers()) {
    SplitQualType CanonSplit = getCanonicalType(T).split();
    Canonical = getQualifiedType(
        getSafeCxxSliceType(QualType(CanonSplit.Ty, 0)), CanonSplit.Quals);

    assert(!SafeCxxSliceTypes.lookup(T, Token) && "Shouldn't be in the map!");
  }
  auto *New =
      new (*this, alignof(SafeCxxSliceType)) SafeCxxSliceType(T, Canonical);
  addType(New);
  SafeCxxSliceTypes.insert(New, Token);
  return QualType(New, 0);
}

QualType ASTContext::getSafeCxxSliceElementType(QualType T) const {
  SplitQualType Split = T.getSplitDesugaredType();
  const auto *Slice = cast<SafeCxxSliceType>(Split.Ty);
  return getQualifiedType(Slice->getElementType(), Split.Quals);
}

bool ASTContext::getSafeCxxArrayElements(QualType T, QualType &Element,
                                         uint64_t &Length) const {
  if (const auto *CAT = getAsConstantArrayType(T)) {
    Element = CAT->getElementType();
    Length = CAT->getZExtSize();
    return true;
  }
  const auto *Spec = dyn_cast_if_present<ClassTemplateSpecializationDecl>(
      T->getAsRecordDecl());
  if (!Spec || !isSafeCxxArrayRecord(Spec))
    return false;
  const TemplateArgumentList &Args = Spec->getTemplateArgs();
  if (Args.size() != 2 || Args[0].getKind() != TemplateArgument::Type ||
      Args[1].getKind() != TemplateArgument::Integral)
    return false;
  Element = getQualifiedType(Args[0].getAsType(), T.getQualifiers());
  Length = Args[1].getAsIntegral().getZExtValue();
  return true;
}

QualType ASTContext::getLifetimeBoundType(QualType Underlying,
                                          ArrayRef<LifetimeArg> Args) const {
  assert(!Args.empty() && "lifetime-bound type with no lifetime arguments");
  SplitQualType Split = Underlying.split();
  QualType Unqual(Split.Ty, 0);

  llvm::FoldingSetNodeID ID;
  LifetimeBoundType::Profile(ID, Unqual, Args);
  llvm::FoldingSetInsertToken Token;
  if (LifetimeBoundType *LBT = LifetimeBoundTypes.lookup(ID, Token))
    return getQualifiedType(QualType(LBT, 0), Split.Quals);

  QualType Canon = getCanonicalType(Unqual);
  void *Mem =
      Allocate(LifetimeBoundType::totalSizeToAlloc<LifetimeArg>(Args.size()),
               alignof(LifetimeBoundType));
  auto *New = new (Mem) LifetimeBoundType(Unqual, Canon, Args);
  addType(New);
  LifetimeBoundTypes.insert(New, Token);
  return getQualifiedType(QualType(New, 0), Split.Quals);
}

const FunctionLifetimeInfo *ASTContext::getFunctionLifetimeInfo(
    ArrayRef<const IdentifierInfo *> Names, unsigned NumParams,
    ArrayRef<LifetimeConstraint> Constraints, ArrayRef<LifetimeArg> Args,
    ArrayRef<LifetimeTypeConstraint> TypeConstraints) const {
  assert((Names.empty() || Names.size() == NumParams) &&
         "lifetime parameter names don't match the parameter count");
  llvm::FoldingSetNodeID ID;
  FunctionLifetimeInfo::Profile(ID, Names, NumParams, Constraints,
                                TypeConstraints, Args);
  llvm::FoldingSetInsertToken Token;
  if (FunctionLifetimeInfo *Info = FunctionLifetimeInfos.lookup(ID, Token))
    return Info;

  void *Mem = Allocate(
      FunctionLifetimeInfo::totalSizeToAlloc<
          const IdentifierInfo *, LifetimeConstraint, LifetimeTypeConstraint,
          LifetimeArg>(Names.size(), Constraints.size(), TypeConstraints.size(),
                       Args.size()),
      alignof(FunctionLifetimeInfo));
  auto *New = new (Mem) FunctionLifetimeInfo(Names, NumParams, Constraints,
                                             TypeConstraints, Args);
  FunctionLifetimeInfos.insert(New, Token);
  return New;
}

/// The type at the end of the chain of borrows, pointers, references and
/// arrays that ASTContext::collectLifetimeArgs walks in \p T: the type whose
/// lifetime arguments come last. Unqualified and canonical.
static const Type *getLifetimeLeaf(const ASTContext &Ctx, QualType T,
                                   unsigned *NumBorrows = nullptr) {
  auto CountBorrow = [&] {
    if (NumBorrows)
      ++*NumBorrows;
  };
  while (!T.isNull()) {
    if (const auto *LBT = dyn_cast<LifetimeBoundType>(T.getTypePtr())) {
      QualType Inner = LBT->getUnderlyingType();
      if (const auto *BT = Inner->getAs<BorrowType>()) {
        CountBorrow();
        T = BT->getPointeeType();
        continue;
      }
      T = Inner;
      break;
    }
    QualType Desugared = T.getSingleStepDesugaredType(Ctx);
    if (Desugared != T) {
      T = Desugared;
      continue;
    }
    const Type *Ty = T.getTypePtr();
    if (const auto *PE = dyn_cast<PackExpansionType>(Ty))
      T = PE->getPattern();
    else if (const auto *BT = dyn_cast<BorrowType>(Ty)) {
      CountBorrow();
      T = BT->getPointeeType();
    } else if (const auto *PT = dyn_cast<PointerType>(Ty))
      T = PT->getPointeeType();
    else if (const auto *RT = dyn_cast<ReferenceType>(Ty))
      T = RT->getPointeeType();
    else if (const auto *AT = dyn_cast<ArrayType>(Ty))
      T = AT->getElementType();
    else if (const auto *ST = dyn_cast<SafeCxxSliceType>(Ty))
      T = ST->getElementType();
    else
      break;
  }
  if (T.isNull())
    return nullptr;
  return T.getCanonicalType().getUnqualifiedType().getTypePtr();
}

/// Whether the dependent type \p T names a template type parameter, so that
/// substitution can bring lifetimes into it. A class that is dependent only
/// because it is a member of a class template (the current instantiation)
/// brings its own lifetime parameters, which are elided like any other.
static bool mentionsTemplateTypeParm(QualType T) {
  if (T.isNull())
    return false;
  const Type *Ty = T.getCanonicalType().getTypePtr();
  if (isa<TemplateTypeParmType, SubstTemplateTypeParmPackType,
          DependentNameType, DecltypeType>(Ty))
    return true;
  // A type trait (__add_rvalue_reference(T)) keeps its operand's lifetimes.
  if (const auto *UT = dyn_cast<UnaryTransformType>(Ty))
    return mentionsTemplateTypeParm(UT->getBaseType());
  if (const auto *PE = dyn_cast<PackExpansionType>(Ty))
    return mentionsTemplateTypeParm(PE->getPattern());
  if (const auto *BT = dyn_cast<BorrowType>(Ty))
    return mentionsTemplateTypeParm(BT->getPointeeType());
  if (Ty->isPointerType() || Ty->isReferenceType())
    return mentionsTemplateTypeParm(Ty->getPointeeType());
  if (const auto *AT = dyn_cast<ArrayType>(Ty))
    return mentionsTemplateTypeParm(AT->getElementType());
  if (const auto *ST = dyn_cast<SafeCxxSliceType>(Ty))
    return mentionsTemplateTypeParm(ST->getElementType());
  if (const auto *TST = dyn_cast<TemplateSpecializationType>(Ty)) {
    for (const TemplateArgument &Arg : TST->template_arguments()) {
      if (Arg.getKind() == TemplateArgument::Type &&
          mentionsTemplateTypeParm(Arg.getAsType()))
        return true;
      if (Arg.getKind() == TemplateArgument::Pack)
        for (const TemplateArgument &P : Arg.pack_elements())
          if (P.getKind() == TemplateArgument::Type &&
              mentionsTemplateTypeParm(P.getAsType()))
            return true;
    }
    return false;
  }
  return false;
}

/// Collects into \p Params the template type parameters (canonical) that the
/// dependent type \p T names, looking through the qualifier of a dependent
/// name (`typename impl<I, iterator>::item_type` names I). Returns false if
/// some part of the type can't be looked into.
static bool
collectTemplateTypeParms(const ASTContext &Ctx, QualType T,
                         llvm::SmallPtrSetImpl<const Type *> &Params) {
  if (T.isNull())
    return true;
  const Type *Ty = T.getCanonicalType().getTypePtr();
  if (isa<TemplateTypeParmType>(Ty)) {
    Params.insert(Ty);
    return true;
  }
  if (const auto *DNT = dyn_cast<DependentNameType>(Ty)) {
    NestedNameSpecifier Qualifier = DNT->getQualifier();
    if (Qualifier.getKind() != NestedNameSpecifier::Kind::Type)
      return false;
    return collectTemplateTypeParms(Ctx, QualType(Qualifier.getAsType(), 0),
                                    Params);
  }
  if (const auto *UT = dyn_cast<UnaryTransformType>(Ty))
    return collectTemplateTypeParms(Ctx, UT->getBaseType(), Params);
  if (const auto *PE = dyn_cast<PackExpansionType>(Ty))
    return collectTemplateTypeParms(Ctx, PE->getPattern(), Params);
  if (const auto *BT = dyn_cast<BorrowType>(Ty))
    return collectTemplateTypeParms(Ctx, BT->getPointeeType(), Params);
  if (Ty->isPointerType() || Ty->isReferenceType())
    return collectTemplateTypeParms(Ctx, Ty->getPointeeType(), Params);
  if (const auto *AT = dyn_cast<ArrayType>(Ty))
    return collectTemplateTypeParms(Ctx, AT->getElementType(), Params);
  if (const auto *ST = dyn_cast<SafeCxxSliceType>(Ty))
    return collectTemplateTypeParms(Ctx, ST->getElementType(), Params);
  if (const auto *TST = dyn_cast<TemplateSpecializationType>(Ty)) {
    for (const TemplateArgument &Arg : TST->template_arguments()) {
      if (Arg.getKind() == TemplateArgument::Type) {
        if (!collectTemplateTypeParms(Ctx, Arg.getAsType(), Params))
          return false;
      } else if (Arg.getKind() == TemplateArgument::Pack ||
                 Arg.getKind() == TemplateArgument::Template ||
                 Arg.getKind() == TemplateArgument::TemplateExpansion) {
        if (Arg.getKind() == TemplateArgument::Pack)
          for (const TemplateArgument &P : Arg.pack_elements())
            if (P.getKind() == TemplateArgument::Type &&
                !collectTemplateTypeParms(Ctx, P.getAsType(), Params))
              return false;
      }
    }
    return true;
  }
  return !Ty->isDependentType();
}

/// The one template type parameter (canonical) that the dependent type
/// \p T names, if it names exactly one and nothing in it is opaque. The
/// lifetimes that substitution brings into such a type are that
/// parameter's: the item type of an iterator I has I's lifetimes.
static const Type *getSoleTemplateTypeParm(const ASTContext &Ctx, QualType T) {
  llvm::SmallPtrSet<const Type *, 4> Params;
  if (!collectTemplateTypeParms(Ctx, T, Params) || Params.size() != 1)
    return nullptr;
  return *Params.begin();
}

/// Appends to \p Found where in the lifetimes of \p Whole, which start at
/// \p Base, those of each template argument of the type \p Part begin.
/// Returns how many lifetimes \p Whole has.
static unsigned findArgLifetimes(const ASTContext &Ctx, QualType Whole,
                                 QualType Part, unsigned Base,
                                 llvm::SmallDenseSet<unsigned, 4> &Found) {
  Whole = Whole.getCanonicalType();
  SmallVector<LifetimeArg, 4> Scratch;
  Ctx.collectLifetimeArgs(Whole, Scratch);
  unsigned Size = Scratch.size();
  if (Size == 0)
    return 0;
  if (Ctx.hasSameUnqualifiedType(Whole, Part)) {
    Found.insert(Base);
    return Size;
  }
  if (const auto *BT = Whole->getAs<BorrowType>()) {
    findArgLifetimes(Ctx, BT->getPointeeType(), Part, Base + 1, Found);
    return Size;
  }
  const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
      Whole->getAsCXXRecordDecl());
  if (!Spec)
    return Size;
  unsigned At = Base;
  if (auto Named = Ctx.getClassLifetimeParams(Spec))
    At += Named->size();
  llvm::SmallDenseSet<unsigned, 4> Nested;
  auto Visit = [&](const TemplateArgument &Arg) {
    if (Arg.getKind() == TemplateArgument::Type)
      At += findArgLifetimes(Ctx, Arg.getAsType(), Part, At, Nested);
  };
  for (const TemplateArgument &Arg : Spec->getTemplateArgs().asArray()) {
    if (Arg.getKind() == TemplateArgument::Pack)
      llvm::for_each(Arg.pack_elements(), Visit);
    else
      Visit(Arg);
  }
  // The arguments account for every lifetime the class doesn't declare.
  if (At == Base + Size)
    Found.insert(Nested.begin(), Nested.end());
  return Size;
}

/// Appends to \p Subs, for each lifetime of \p Part, which lifetime of
/// \p Whole it is: those of a type that is a template argument in Whole are
/// that argument's, and those of a class template specialization without
/// lifetimes of its own (a pair) those of its arguments. Returns false if
/// some lifetime can't be told.
static bool mapArgLifetimes(const ASTContext &Ctx, QualType Whole,
                            QualType Part, SmallVectorImpl<unsigned> &Subs) {
  SmallVector<LifetimeArg, 4> Scratch;
  Ctx.collectLifetimeArgs(Part.getCanonicalType(), Scratch);
  if (Scratch.empty())
    return true;
  llvm::SmallDenseSet<unsigned, 4> Found;
  findArgLifetimes(Ctx, Whole, Part, 0, Found);
  if (Found.size() == 1) {
    for (unsigned K = 0; K != Scratch.size(); ++K)
      Subs.push_back(*Found.begin() + K);
    return true;
  }
  const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
      Part.getCanonicalType()->getAsCXXRecordDecl());
  if (!Found.empty() || !Spec || Ctx.getClassLifetimeParams(Spec))
    return false;
  unsigned Begin = Subs.size();
  auto Visit = [&](const TemplateArgument &Arg) {
    return Arg.getKind() != TemplateArgument::Type ||
           mapArgLifetimes(Ctx, Whole, Arg.getAsType(), Subs);
  };
  for (const TemplateArgument &Arg : Spec->getTemplateArgs().asArray())
    if (Arg.getKind() == TemplateArgument::Pack
            ? !llvm::all_of(Arg.pack_elements(), Visit)
            : !Visit(Arg))
      return false;
  return Subs.size() - Begin == Scratch.size();
}

/// A dependent name of the one template parameter \p Sole, \p Old, was
/// substituted with \p New: the item type of an iterator I, say. Which of
/// the lifetimes that \p Sole was substituted with each lifetime of \p New
/// is, as mapArgLifetimes tells (the T of a generator<T> comes after the
/// lifetime that generator declares). Empty when it can't tell: they are
/// then Sole's in order.
static SmallVector<unsigned, 4>
getDependentNameLifetimes(const ASTContext &Ctx, QualType Old, QualType New,
                          const Type *Sole,
                          llvm::function_ref<QualType(QualType)> Subst) {
  if (!Sole || !Subst || Old.isNull() || New.isNull())
    return {};
  Old = Old.getCanonicalType();
  New = New.getCanonicalType();
  while (!isa<DependentNameType>(Old.getTypePtr())) {
    const auto *OldBorrow = dyn_cast<BorrowType>(Old.getTypePtr());
    const auto *NewBorrow = dyn_cast<BorrowType>(New.getTypePtr());
    if (OldBorrow && NewBorrow) {
      Old = OldBorrow->getPointeeType();
      New = NewBorrow->getPointeeType();
    } else if (Old->isPointerOrReferenceType() &&
               New->isPointerOrReferenceType()) {
      Old = Old->getPointeeType();
      New = New->getPointeeType();
    } else {
      return {};
    }
  }
  QualType Whole = Subst(QualType(Sole, 0));
  if (Whole.isNull() || Whole->isDependentType() || New->isDependentType())
    return {};
  SmallVector<unsigned, 4> Subs;
  if (!mapArgLifetimes(Ctx, Whole, New, Subs))
    return {};
  return Subs;
}

/// The canonical form of a template type parameter used as the key of the
/// lifetimes it brings, so that every spelling of it shares them.
static const Type *canonicalLifetimeKey(const ASTContext &Ctx,
                                        const Type *Leaf) {
  return Leaf ? Ctx.getCanonicalType(QualType(Leaf, 0)).getTypePtr() : nullptr;
}

namespace {
/// Where a lifetime that a template argument contributes came from.
struct TemplateArgLifetimeOrigin {
  /// The argument names a template type parameter, so substitution brought
  /// the lifetime in.
  bool FromParam;
  /// When the argument's leaf (under borrows, pointers and arrays) is a
  /// template type parameter, that parameter (canonical) and the lifetime's
  /// index among those it was substituted with, so that it is shared with
  /// every other position the parameter fills. Null otherwise.
  const Type *Param;
  unsigned Sub;
  /// For an element of a pack expansion written in a template argument list
  /// (Args... in (F, (Args...,))), which element it is; ~0u otherwise.
  unsigned PackIndex = ~0u;
};
} // namespace

static void collectTemplateArgsLifetimeOrigins(
    const ASTContext &Ctx, ArrayRef<TemplateArgument> OldArgs,
    ArrayRef<TemplateArgument> NewArgs,
    SmallVectorImpl<TemplateArgLifetimeOrigin> &Origins, bool &Failed,
    llvm::function_ref<QualType(QualType)> SubstTypeParam);

/// The template arguments of the dependent class type \p Leaf, which is a
/// specialization written with arguments or, inside the class template
/// itself, the template's own name (the type of self); in \p NumOwn how
/// many named lifetime parameters that class declares. Returns false if
/// \p Leaf is neither.
static bool getDependentSpecializationArgs(const ASTContext &Ctx,
                                           const Type *Leaf,
                                           ArrayRef<TemplateArgument> &Args,
                                           unsigned &NumOwn) {
  NumOwn = 0;
  if (!Leaf || !Leaf->isDependentType())
    return false;
  const ClassTemplateDecl *CTD = nullptr;
  if (const auto *TST = Leaf->getAs<TemplateSpecializationType>()) {
    Args = TST->template_arguments();
    CTD = dyn_cast_or_null<ClassTemplateDecl>(
        TST->getTemplateName().getAsTemplateDecl());
  } else if (const CXXRecordDecl *RD = Leaf->getAsCXXRecordDecl()) {
    CTD = RD->getDescribedClassTemplate();
    if (!CTD)
      return false;
    Args = const_cast<ClassTemplateDecl *>(CTD)->getInjectedTemplateArgs(Ctx);
  } else {
    return false;
  }
  if (CTD)
    if (auto Named = Ctx.getClassLifetimeParams(CTD->getTemplatedDecl()))
      NumOwn = Named->size();
  return true;
}

/// Appends, for each lifetime the type \p New contributes, where it comes
/// from in \p Old, the dependent type that \p New was substituted from.
/// The lifetimes of a type are, in order: those written on it (borrows),
/// the named lifetime parameters of its leaf class, and those of the leaf's
/// template arguments.
static void collectTypeLifetimeOrigins(
    const ASTContext &Ctx, QualType Old, QualType New,
    SmallVectorImpl<TemplateArgLifetimeOrigin> &Origins, bool &Failed,
    llvm::function_ref<QualType(QualType)> SubstTypeParam) {
  SmallVector<LifetimeArg, 4> NewLifetimes;
  Ctx.collectLifetimeArgs(New.getCanonicalType(), NewLifetimes);
  if (NewLifetimes.empty())
    return;
  unsigned Begin = Origins.size();
  unsigned End = Begin + NewLifetimes.size();

  // The lifetimes written in the old type (the borrow of T^) come first and
  // are elided.
  SmallVector<LifetimeArg, 4> OldLifetimes;
  Ctx.collectLifetimeArgs(Old, OldLifetimes);
  for (unsigned K = 0; K != OldLifetimes.size() && Origins.size() != End; ++K)
    Origins.push_back({false, nullptr, 0});

  unsigned NumBorrows = 0;
  const Type *Leaf = getLifetimeLeaf(Ctx, Old, &NumBorrows);
  // A template parameter's lifetimes came with the substitution and are
  // shared with its other positions.
  if (Leaf && isa<TemplateTypeParmType>(Leaf)) {
    for (unsigned Sub = 0; Origins.size() != End; ++Sub)
      Origins.push_back({true, Leaf, Sub});
    return;
  }

  // A class template named in the signature (View<C> in opt<View<C>>): its
  // own lifetime parameters are elided like those of a class written
  // outside any template argument list; its arguments are looked at in
  // turn.
  unsigned NumOwn = 0;
  ArrayRef<TemplateArgument> OldArgs;
  if (getDependentSpecializationArgs(Ctx, Leaf, OldArgs, NumOwn)) {
    const Type *NewLeaf = getLifetimeLeaf(Ctx, New);
    const auto *NewSpec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
        NewLeaf ? NewLeaf->getAsCXXRecordDecl() : nullptr);
    if (NewSpec) {
      unsigned Mark = Origins.size();
      // Of the class's own lifetimes, those written on it (the /a of
      // View<C>/a) are in OldLifetimes, after the borrows.
      unsigned NumWritten = OldLifetimes.size() > NumBorrows
                                ? OldLifetimes.size() - NumBorrows
                                : 0;
      for (unsigned K = std::min(NumWritten, NumOwn);
           K != NumOwn && Origins.size() != End; ++K)
        Origins.push_back({false, nullptr, 0});
      bool NestedFailed = false;
      collectTemplateArgsLifetimeOrigins(Ctx, OldArgs,
                                         NewSpec->getTemplateArgs().asArray(),
                                         Origins, NestedFailed, SubstTypeParam);
      if (!NestedFailed && Origins.size() == End)
        return;
      Origins.truncate(Mark);
    }
  }

  // Otherwise every remaining lifetime came with the substitution if the
  // old type mentions a template parameter at all; when it mentions just
  // one, they are that parameter's.
  bool FromParam = mentionsTemplateTypeParm(Old);
  const Type *Sole = FromParam ? getSoleTemplateTypeParm(Ctx, Old) : nullptr;
  SmallVector<unsigned, 4> Subs =
      getDependentNameLifetimes(Ctx, Old, New, Sole, SubstTypeParam);
  bool HaveSubs = Subs.size() == End - Origins.size();
  for (unsigned K = 0; Origins.size() < End; ++K)
    Origins.push_back({FromParam, Sole, HaveSubs ? Subs[K] : K});
  if (Origins.size() != End)
    Failed = true;
}

static void collectTemplateArgsLifetimeOrigins(
    const ASTContext &Ctx, ArrayRef<TemplateArgument> OldArgs,
    ArrayRef<TemplateArgument> NewArgs,
    SmallVectorImpl<TemplateArgLifetimeOrigin> &Origins, bool &Failed,
    llvm::function_ref<QualType(QualType)> SubstTypeParam) {
  // A specialization of a variadic class template holds its trailing
  // arguments as one pack, while the written type lists them, one of them
  // perhaps a pack expansion: compare the flattened lists.
  auto Flatten = [](ArrayRef<TemplateArgument> Args,
                    SmallVectorImpl<TemplateArgument> &Out) {
    for (const TemplateArgument &A : Args) {
      if (A.getKind() == TemplateArgument::Pack)
        Out.append(A.pack_begin(), A.pack_end());
      else
        Out.push_back(A);
    }
  };
  SmallVector<TemplateArgument, 8> FlatOld, FlatNew;
  Flatten(OldArgs, FlatOld);
  Flatten(NewArgs, FlatNew);
  auto IsExpansion = [](const TemplateArgument &A) {
    return A.getKind() == TemplateArgument::Type &&
           isa<PackExpansionType>(A.getAsType().getCanonicalType());
  };
  unsigned NumExpansions = llvm::count_if(FlatOld, IsExpansion);
  if (NumExpansions > 1 ||
      (NumExpansions == 0 && FlatOld.size() != FlatNew.size()) ||
      (NumExpansions == 1 && FlatNew.size() + 1 < FlatOld.size())) {
    Failed = true;
    return;
  }
  unsigned NumExpanded =
      NumExpansions ? FlatNew.size() + 1 - FlatOld.size() : 0;
  unsigned NewIndex = 0;
  for (unsigned I = 0; I != FlatOld.size() && !Failed; ++I) {
    const TemplateArgument &Old = FlatOld[I];
    if (IsExpansion(Old)) {
      QualType Pattern =
          cast<PackExpansionType>(Old.getAsType().getCanonicalType())
              ->getPattern();
      for (unsigned K = 0; K != NumExpanded && !Failed; ++K) {
        const TemplateArgument &New = FlatNew[NewIndex++];
        if (New.getKind() != TemplateArgument::Type) {
          Failed = true;
          return;
        }
        unsigned Mark = Origins.size();
        collectTypeLifetimeOrigins(Ctx, Pattern, New.getAsType(), Origins,
                                   Failed, SubstTypeParam);
        for (unsigned J = Mark; J != Origins.size(); ++J)
          Origins[J].PackIndex = K;
      }
      continue;
    }
    const TemplateArgument &New = FlatNew[NewIndex++];
    if (New.getKind() != TemplateArgument::Type)
      continue;
    if (Old.getKind() != TemplateArgument::Type) {
      SmallVector<LifetimeArg, 4> Scratch;
      Ctx.collectLifetimeArgs(New.getAsType().getCanonicalType(), Scratch);
      for (unsigned K = 0; K != Scratch.size(); ++K)
        Origins.push_back({true, nullptr, K});
      continue;
    }
    collectTypeLifetimeOrigins(Ctx, Old.getAsType(), New.getAsType(), Origins,
                               Failed, SubstTypeParam);
  }
}

const FunctionLifetimeInfo *ASTContext::normalizeFunctionLifetimeInfo(
    const FunctionLifetimeInfo *Info, QualType OldResultTy,
    ArrayRef<QualType> OldParamTys, QualType ResultTy,
    ArrayRef<QualType> ParamTys, bool &ReturnElisionFailed,
    bool FirstParamIsSelf, bool SelfIsImplSubject,
    llvm::function_ref<QualType(QualType)> SubstTypeParam,
    const CXXRecordDecl *MemberOf) const {
  ReturnElisionFailed = false;

  // Collect the arguments of each parameter type, then of the return type.
  // Slot I is parameter I; the last slot is the return type.
  SmallVector<LifetimeArg, 8> Args;
  SmallVector<unsigned, 8> SlotBegins;
  for (QualType P : ParamTys) {
    SlotBegins.push_back(Args.size());
    collectLifetimeArgs(P, Args);
  }
  unsigned ReturnBegin = Args.size();
  SlotBegins.push_back(ReturnBegin);
  collectLifetimeArgs(ResultTy, Args);
  SlotBegins.push_back(Args.size());
  unsigned NumSlots = ParamTys.size() + 1;

  // The lifetimes that a template argument brings into an instantiated
  // signature are shared by every position the template parameter fills:
  // position J of the arguments contributed by the leaf type Key (and pack
  // element PackIndex) is lifetime number J of that key.
  struct SharedKey {
    const Type *Leaf;
    unsigned PackIndex;
    unsigned Sub;
  };
  SmallVector<std::optional<SharedKey>, 8> Shared(Args.size());

  // When a function type is rebuilt, align its slots with the old type's.
  // An old parameter that is a pack expansion covers the run of new
  // parameters it expanded to.
  bool Rebuilding = !OldResultTy.isNull();
  if (Rebuilding) {
    SmallVector<unsigned, 8> OldSlotOf(NumSlots);
    SmallVector<unsigned, 8> PackIndexOf(NumSlots, ~0u);
    unsigned NumPacks = llvm::count_if(OldParamTys, [](QualType P) {
      return isa<PackExpansionType>(P.getCanonicalType());
    });
    bool Aligned = true;
    if (NumPacks == 0) {
      Aligned = OldParamTys.size() == ParamTys.size();
      for (unsigned I = 0; Aligned && I != ParamTys.size(); ++I)
        OldSlotOf[I] = I;
    } else if (NumPacks == 1 && ParamTys.size() + 1 >= OldParamTys.size()) {
      unsigned Pack =
          llvm::find_if(OldParamTys,
                        [](QualType P) {
                          return isa<PackExpansionType>(P.getCanonicalType());
                        }) -
          OldParamTys.begin();
      unsigned Expanded = ParamTys.size() + 1 - OldParamTys.size();
      for (unsigned I = 0; I != ParamTys.size(); ++I) {
        if (I < Pack) {
          OldSlotOf[I] = I;
        } else if (I < Pack + Expanded) {
          OldSlotOf[I] = Pack;
          PackIndexOf[I] = I - Pack;
        } else {
          OldSlotOf[I] = I - Expanded + 1;
        }
      }
    } else {
      Aligned = false;
    }
    OldSlotOf[NumSlots - 1] = OldParamTys.size();

    auto OldSlotType = [&](unsigned OldSlot) {
      return OldSlot == OldParamTys.size() ? OldResultTy : OldParamTys[OldSlot];
    };
    SmallVector<unsigned, 8> OldBegins;
    SmallVector<LifetimeArg, 8> Scratch;
    for (unsigned OldSlot = 0; OldSlot != OldParamTys.size() + 1; ++OldSlot) {
      OldBegins.push_back(Scratch.size());
      collectLifetimeArgs(OldSlotType(OldSlot), Scratch);
    }
    OldBegins.push_back(Scratch.size());
    ArrayRef<LifetimeArg> OldArgs;
    if (Info)
      OldArgs = Info->getArgs();
    // Arguments recorded before this signature had any are all unbound.
    bool HaveOldArgs = OldArgs.size() == Scratch.size();

    for (unsigned Slot = 0; Aligned && Slot != NumSlots; ++Slot) {
      unsigned OldSlot = OldSlotOf[Slot];
      unsigned OldBegin = OldBegins[OldSlot];
      unsigned OldLen = OldBegins[OldSlot + 1] - OldBegin;
      unsigned NewBegin = SlotBegins[Slot];
      unsigned NewLen = SlotBegins[Slot + 1] - NewBegin;
      for (unsigned J = 0; J != std::min(OldLen, NewLen); ++J)
        if (HaveOldArgs && !OldArgs[OldBegin + J].isUnbound())
          Args[NewBegin + J] = OldArgs[OldBegin + J];
      // The positions substitution added share the template argument's
      // lifetimes.
      // A class template's own named lifetime parameters come first; they
      // are elided like any other position, not shared.
      const Type *Leaf = getLifetimeLeaf(*this, OldSlotType(OldSlot));
      if (Leaf && Leaf->isDependentType()) {
        unsigned NumOwn = 0;
        const CXXRecordDecl *LeafRD = Leaf->getAsCXXRecordDecl();
        if (!LeafRD)
          if (const auto *TST = Leaf->getAs<TemplateSpecializationType>())
            if (const auto *CTD = dyn_cast_or_null<ClassTemplateDecl>(
                    TST->getTemplateName().getAsTemplateDecl()))
              LeafRD = CTD->getTemplatedDecl();
        if (LeafRD)
          if (auto Named = getClassLifetimeParams(LeafRD))
            NumOwn = Named->size();
        // Of the lifetimes the leaf's template arguments contribute, only
        // those from an argument that names a template parameter came with
        // the substitution; a class written in the signature (opt<ref> in a
        // member of ref's enclosing template) has its lifetimes elided. An
        // argument that is exactly a template parameter (opt<T>) shares its
        // lifetimes with the other positions T fills.
        // Where each lifetime of the new slot came from: written in the
        // signature (and so elided), or brought in by a template argument,
        // in which case it is shared with the parameter's other positions.
        SmallVector<TemplateArgLifetimeOrigin, 4> Origins;
        bool Failed = false;
        collectTypeLifetimeOrigins(*this, OldSlotType(OldSlot),
                                   Slot == NumSlots - 1 ? ResultTy
                                                        : ParamTys[Slot],
                                   Origins, Failed, SubstTypeParam);
        if (Failed || Origins.size() != NewLen)
          Origins.clear();
        for (unsigned J = std::max(OldLen, NumOwn); J < NewLen; ++J) {
          if (Origins.empty()) {
            // A slot that is a dependent name of one template parameter
            // (item_type of I) has that parameter's lifetimes.
            const Type *Sole =
                isa<TemplateTypeParmType>(Leaf)
                    ? nullptr
                    : getSoleTemplateTypeParm(*this, QualType(Leaf, 0));
            Shared[NewBegin + J] =
                Sole ? SharedKey{Sole, PackIndexOf[Slot], J - OldLen}
                     : SharedKey{canonicalLifetimeKey(*this, Leaf),
                                 PackIndexOf[Slot], J - OldLen};
            continue;
          }
          const TemplateArgLifetimeOrigin &O = Origins[J];
          if (!O.FromParam)
            continue;
          unsigned PackIndex =
              O.PackIndex != ~0u ? O.PackIndex : PackIndexOf[Slot];
          Shared[NewBegin + J] =
              O.Param ? SharedKey{canonicalLifetimeKey(*this, O.Param),
                                  PackIndex, O.Sub}
                      : SharedKey{canonicalLifetimeKey(*this, Leaf), PackIndex,
                                  J - OldLen};
        }
      }
    }
  }

  unsigned NumDeclared = Info ? Info->getNumParams() : 0;
  unsigned NumParams = NumDeclared;
  SmallVector<const IdentifierInfo *, 4> Names;
  if (Info)
    Names.append(Info->getParamNames().begin(), Info->getParamNames().end());
  SmallVector<LifetimeConstraint, 4> Constraints;
  ArrayRef<LifetimeTypeConstraint> TypeConstraints;
  if (Info) {
    Constraints.append(Info->getConstraints().begin(),
                       Info->getConstraints().end());
    TypeConstraints = Info->getTypeConstraints();
  }

  // Invented parameters get null names, so a function type written with no
  // lifetime-parameter-list prints without one. A parameterization that
  // already has unnamed parameters (a canonical one) stays unnamed.
  bool KeepNames = !Names.empty() || NumParams == 0;
  auto Invent = [&] {
    if (KeepNames)
      Names.push_back(nullptr);
    return NumParams++;
  };
  struct SharedParam {
    const Type *Leaf;
    unsigned PackIndex;
    unsigned Sub;
    unsigned Param;
  };
  SmallVector<SharedParam, 4> SharedParams;
  auto GetShared = [&](const SharedKey &Key) {
    for (const SharedParam &P : SharedParams)
      if (P.Leaf == Key.Leaf && P.PackIndex == Key.PackIndex &&
          P.Sub == Key.Sub)
        return P.Param;
    unsigned Param = Invent();
    SharedParams.push_back({Key.Leaf, Key.PackIndex, Key.Sub, Param});
    return Param;
  };
  auto NeedsElision = [](LifetimeArg Arg) {
    return Arg.isUnbound() || Arg.getKind() == LifetimeArg::Placeholder;
  };

  llvm::BitVector Assigned(Args.size());
  // A function type with no lifetime parameters binds none, so its depth-0
  // arguments name an enclosing function type's parameters. Inventing
  // parameters makes it a binder, one level further from those.
  auto AdjustBinderDepth = [&] {
    if (NumDeclared != 0 || NumParams == 0)
      return;
    for (unsigned I = 0; I != Args.size(); ++I)
      if (!Assigned.test(I) && Args[I].getKind() == LifetimeArg::FunctionParam)
        Args[I] = LifetimeArg::getFunctionParam(
            Args[I].getDepth() + 1, Args[I].getIndex(), Args[I].getName());
  };
  // In a member of a class template specialization, the lifetimes that the
  // argument for the class's template parameter Ty brings are the invented
  // lifetimes of the class.
  auto ClassLifetimes = [&](const Type *Ty, SmallVectorImpl<unsigned> &Out) {
    const auto *Spec =
        dyn_cast_or_null<ClassTemplateSpecializationDecl>(MemberOf);
    const auto *TTP = Ty->getAs<TemplateTypeParmType>();
    if (!Spec || !TTP || TTP->isParameterPack() || !SubstTypeParam ||
        isSafeCxxImplRecord(Spec))
      return;
    if (TTP->getDepth() !=
        Spec->getSpecializedTemplate()->getTemplateParameters()->getDepth())
      return;
    std::optional<unsigned> Base =
        getInventedClassLifetimeBase(Spec, TTP->getIndex());
    if (!Base)
      return;
    QualType Arg = SubstTypeParam(QualType(Ty, 0));
    if (Arg.isNull() || Arg->isDependentType())
      return;
    SmallVector<LifetimeArg, 4> Scratch;
    collectLifetimeArgs(Arg.getCanonicalType(), Scratch);
    for (unsigned K = 0; K != Scratch.size(); ++K)
      Out.push_back(LifetimeConstraint::forClassParam(*Base + K));
  };
  // The lifetimes that one side of a type-parameter constraint stands for.
  // Only the shorter side can be a lifetime of the class.
  auto ConstraintLifetimes = [&](const Type *Ty, unsigned Index,
                                 bool IsShorter) {
    SmallVector<unsigned, 4> Result;
    if (!Ty) {
      Result.push_back(Index);
      return Result;
    }
    const Type *Leaf =
        Ty->getCanonicalTypeInternal().getUnqualifiedType().getTypePtr();
    for (const SharedParam &P : SharedParams)
      if (P.Leaf == Leaf)
        Result.push_back(P.Param);
    if (IsShorter && Result.empty())
      ClassLifetimes(Ty, Result);
    return Result;
  };

  bool Dependent =
      ResultTy->isDependentType() ||
      llvm::any_of(ParamTys, [](QualType P) { return P->isDependentType(); });
  if (Dependent) {
    // Substituting the parameters of an enclosing template (instantiating a
    // class template with a member template) renumbers the type parameters
    // that remain, and replaces the others: a constraint on one of those is
    // on the lifetimes its argument brought into the signature.
    SmallVector<LifetimeTypeConstraint, 2> NewTypeConstraints;
    if (Rebuilding && SubstTypeParam) {
      struct Side {
        const Type *Ty = nullptr;
        SmallVector<unsigned, 4> Lifetimes;
      };
      auto SubstSide = [&](const Type *Ty, unsigned Index, bool IsShorter) {
        Side Result;
        if (Ty) {
          QualType NewTy = SubstTypeParam(QualType(Ty, 0));
          if (!NewTy.isNull() &&
              !isa<SubstTemplateTypeParmPackType>(NewTy.getTypePtr()) &&
              NewTy->isDependentType()) {
            Result.Ty = NewTy->getAs<TemplateTypeParmType>();
            if (!Result.Ty)
              Result.Ty = getSoleTemplateTypeParm(*this, NewTy);
            if (Result.Ty)
              return Result;
          }
          const Type *Leaf = canonicalLifetimeKey(*this, Ty);
          for (unsigned I = 0; I != Args.size(); ++I) {
            if (!Shared[I] || Shared[I]->Leaf != Leaf || !NeedsElision(Args[I]))
              continue;
            // A lifetime that only the return type has is left to elision.
            if (I >= ReturnBegin &&
                llvm::none_of(SharedParams, [&](const SharedParam &P) {
                  return P.Leaf == Leaf &&
                         P.PackIndex == Shared[I]->PackIndex &&
                         P.Sub == Shared[I]->Sub;
                }))
              continue;
            Args[I] = LifetimeArg::getFunctionParam(0, GetShared(*Shared[I]),
                                                    nullptr);
            Assigned.set(I);
          }
        }
        Result.Lifetimes = ConstraintLifetimes(Ty, Index, IsShorter);
        return Result;
      };
      for (const LifetimeTypeConstraint &C : TypeConstraints) {
        Side Longer = SubstSide(C.LongerType, C.Longer, /*IsShorter=*/false);
        Side Shorter = SubstSide(C.ShorterType, C.Shorter, /*IsShorter=*/true);
        if (Longer.Ty && Shorter.Ty) {
          NewTypeConstraints.push_back({Longer.Ty, 0, Shorter.Ty, 0});
        } else if (Longer.Ty) {
          for (unsigned S : Shorter.Lifetimes)
            NewTypeConstraints.push_back({Longer.Ty, 0, nullptr, S});
        } else if (Shorter.Ty) {
          for (unsigned L : Longer.Lifetimes)
            if (L != LifetimeConstraint::Static)
              NewTypeConstraints.push_back({nullptr, L, Shorter.Ty, 0});
        } else {
          for (unsigned L : Longer.Lifetimes)
            for (unsigned S : Shorter.Lifetimes)
              if (L != LifetimeConstraint::Static && L != S)
                Constraints.push_back({L, S});
        }
      }
      TypeConstraints = NewTypeConstraints;
      AdjustBinderDepth();
    }
    if (NumParams == 0 && Constraints.empty() && TypeConstraints.empty() &&
        llvm::all_of(Args, [](LifetimeArg Arg) { return Arg.isUnbound(); }))
      return nullptr;
    return getFunctionLifetimeInfo(Names, NumParams, Constraints, Args,
                                   TypeConstraints);
  }

  for (unsigned I = 0; I != ReturnBegin; ++I) {
    if (!NeedsElision(Args[I]))
      continue;
    unsigned Param = Shared[I] ? GetShared(*Shared[I]) : Invent();
    Args[I] = LifetimeArg::getFunctionParam(0, Param, nullptr);
    Assigned.set(I);
  }
  unsigned NumParamsBeforeReturn = NumParams;
  // The parameter lifetime an elided return lifetime takes when the function
  // has more than one: self's borrow, or the borrow (or only lifetime) of the
  // one parameter that has lifetimes.
  std::optional<unsigned> ElideFrom;
  auto SlotSize = [&](unsigned Slot) {
    return SlotBegins[Slot + 1] - SlotBegins[Slot];
  };
  // In an impl method, the lifetimes of self's class are the impl's own, as
  // in Rust's `impl<'a> Trait for Vec<&'a T>`. In self's slot, a borrow of
  // self comes first, then the lifetimes of its class: those the class
  // declares, then those its type template arguments bring.
  //  - ElideFromSelfClass: where the class's lifetime is when it has exactly
  //    one in all. A lifetime a template argument brought into the return
  //    type alone is that lifetime.
  //  - The lifetimes a class written in the return type declares itself
  //    are elided from the lifetime self's class declares, when it declares
  //    exactly one, as Rust's `Self`; otherwise, as other functions, from
  //    the borrow of self.
  //  - ReturnsSelfFrom: where the lifetimes of self's type begin, when the
  //    return type is self's type (Rust's `Self`): each of its lifetimes is
  //    self's lifetime in the same position.
  std::optional<unsigned> ElideFromSelfClass;
  std::optional<unsigned> ReturnsSelfFrom;
  if (FirstParamIsSelf && SelfIsImplSubject && !ParamTys.empty()) {
    QualType SelfTy = ParamTys.front();
    bool SelfIsBorrow = false;
    if (const auto *BT = SelfTy->getAs<BorrowType>()) {
      SelfTy = BT->getPointeeType();
      SelfIsBorrow = true;
    }
    unsigned ClassBegin = SlotBegins[0] + (SelfIsBorrow ? 1 : 0);
    unsigned ClassSize = SlotBegins[1] - ClassBegin;
    if (ClassSize == 1)
      ElideFromSelfClass = ClassBegin;
    if (hasSameUnqualifiedType(ResultTy, SelfTy) &&
        Args.size() - ReturnBegin == ClassSize)
      ReturnsSelfFrom = ClassBegin;
    unsigned Declared = 0;
    if (const CXXRecordDecl *RD = SelfTy->getAsCXXRecordDecl())
      if (auto Named = getClassLifetimeParams(RD))
        Declared = Named->size();
    if (Declared == 1 && SlotSize(0) > ClassBegin - SlotBegins[0])
      ElideFrom = ClassBegin;
  }
  if (!ElideFrom && FirstParamIsSelf && !ParamTys.empty() &&
      ParamTys.front()->isBorrowType() && SlotSize(0) != 0) {
    ElideFrom = SlotBegins[0];
  } else if (!ElideFrom && NumParamsBeforeReturn != 1) {
    std::optional<unsigned> Only;
    bool Many = false;
    for (unsigned Slot = 0; Slot != ParamTys.size(); ++Slot) {
      if (SlotSize(Slot) == 0)
        continue;
      Many |= Only.has_value();
      Only = Slot;
    }
    if (Only && !Many &&
        (ParamTys[*Only]->isBorrowType() || SlotSize(*Only) == 1))
      ElideFrom = SlotBegins[*Only];
  }
  // In a member of a class template specialization (not an impl method,
  // whose template parameters are the impl's), a lifetime that a template
  // parameter of the class brought into the return type is the class's
  // invented lifetime for it, where it is in self's slot: the item type of
  // an adaptor that holds an iterator I has I's lifetimes.
  auto FromSelfClass = [&](const SharedKey &Key) -> std::optional<unsigned> {
    if (!FirstParamIsSelf || SelfIsImplSubject || ParamTys.empty() ||
        Key.PackIndex != ~0u)
      return std::nullopt;
    QualType SelfTy = ParamTys.front();
    bool SelfIsBorrow = false;
    if (const auto *BT = SelfTy->getAs<BorrowType>()) {
      SelfTy = BT->getPointeeType();
      SelfIsBorrow = true;
    }
    const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
        SelfTy->getAsCXXRecordDecl());
    const auto *TTP = dyn_cast_or_null<TemplateTypeParmType>(Key.Leaf);
    if (!Spec || !TTP || TTP->isParameterPack())
      return std::nullopt;
    const ClassTemplateDecl *CTD = Spec->getSpecializedTemplate();
    if (TTP->getDepth() != CTD->getTemplateParameters()->getDepth())
      return std::nullopt;
    std::optional<unsigned> Base =
        getInventedClassLifetimeBase(Spec, TTP->getIndex());
    if (!Base)
      return std::nullopt;
    unsigned Pos = SlotBegins[0] + (SelfIsBorrow ? 1 : 0) + *Base + Key.Sub;
    if (Pos >= SlotBegins[1] ||
        Args[Pos].getKind() != LifetimeArg::FunctionParam)
      return std::nullopt;
    return Pos;
  };
  for (unsigned I = ReturnBegin; I != Args.size(); ++I) {
    if (!NeedsElision(Args[I]))
      continue;
    // A lifetime a template argument brought into the return type alone (a
    // dependent name that isn't traced to one template parameter) is shared
    // with no parameter. In an impl method whose self class has one
    // lifetime, it is that lifetime.
    bool SharedWithParam =
        Shared[I] && llvm::any_of(SharedParams, [&](const SharedParam &P) {
          return P.Leaf == Shared[I]->Leaf &&
                 P.PackIndex == Shared[I]->PackIndex && P.Sub == Shared[I]->Sub;
        });
    if (ReturnsSelfFrom &&
        Args[*ReturnsSelfFrom + (I - ReturnBegin)].getKind() ==
            LifetimeArg::FunctionParam) {
      unsigned From = *ReturnsSelfFrom + (I - ReturnBegin);
      Args[I] = Args[From];
      if (Assigned.test(From))
        Assigned.set(I);
    } else if (Args[I].isUnboundStatic() && !Shared[I]) {
      Args[I] = LifetimeArg::getStatic();
    } else if (std::optional<unsigned> From = Shared[I] && !SharedWithParam
                                                  ? FromSelfClass(*Shared[I])
                                                  : std::nullopt) {
      Args[I] = Args[*From];
      if (Assigned.test(*From))
        Assigned.set(I);
    } else if (Shared[I] && !SharedWithParam && ElideFromSelfClass &&
               Args[*ElideFromSelfClass].getKind() ==
                   LifetimeArg::FunctionParam) {
      Args[I] = Args[*ElideFromSelfClass];
      if (Assigned.test(*ElideFromSelfClass))
        Assigned.set(I);
    } else if (Shared[I]) {
      Args[I] =
          LifetimeArg::getFunctionParam(0, GetShared(*Shared[I]), nullptr);
      Assigned.set(I);
    } else if (ElideFrom &&
               Args[*ElideFrom].getKind() == LifetimeArg::FunctionParam) {
      Args[I] = Args[*ElideFrom];
      if (Assigned.test(*ElideFrom))
        Assigned.set(I);
    } else if (NumParamsBeforeReturn == 1) {
      Args[I] = LifetimeArg::getFunctionParam(
          0, 0, Names.empty() ? nullptr : Names.front());
      Assigned.set(I);
    } else {
      Args[I] = LifetimeArg::getUnbound();
      ReturnElisionFailed = true;
    }
  }

  AdjustBinderDepth();

  // Expand each type-parameter constraint over the lifetimes its template
  // argument brought into the signature. A side with no lifetimes drops it.
  for (const LifetimeTypeConstraint &C : TypeConstraints)
    for (unsigned L :
         ConstraintLifetimes(C.LongerType, C.Longer, /*IsShorter=*/false))
      for (unsigned S :
           ConstraintLifetimes(C.ShorterType, C.Shorter, /*IsShorter=*/true))
        if (L != LifetimeConstraint::Static && L != S)
          Constraints.push_back({L, S});

  if (NumParams == 0 && Constraints.empty() &&
      llvm::all_of(Args, [](LifetimeArg Arg) { return Arg.isUnbound(); }))
    return nullptr;
  return getFunctionLifetimeInfo(Names, NumParams, Constraints, Args);
}

/// Whether a function type nested in \p T refers to lifetime parameters
/// outside itself. Walks the types that can hold a function type in a
/// signature: pointers, references, borrows, arrays, member pointers,
/// function types and the type arguments of class template specializations.
static bool hasOuterLifetimeRefs(QualType T,
                                 llvm::SmallPtrSetImpl<const Type *> &Seen) {
  if (T.isNull())
    return false;
  const Type *Ty = T.getCanonicalType().getTypePtr();
  if (!Seen.insert(Ty).second)
    return false;
  if (const auto *PT = dyn_cast<PointerType>(Ty))
    return hasOuterLifetimeRefs(PT->getPointeeType(), Seen);
  if (const auto *RT = dyn_cast<ReferenceType>(Ty))
    return hasOuterLifetimeRefs(RT->getPointeeType(), Seen);
  if (const auto *BT = dyn_cast<BorrowType>(Ty))
    return hasOuterLifetimeRefs(BT->getPointeeType(), Seen);
  if (const auto *AT = dyn_cast<ArrayType>(Ty))
    return hasOuterLifetimeRefs(AT->getElementType(), Seen);
  if (const auto *MPT = dyn_cast<MemberPointerType>(Ty))
    return hasOuterLifetimeRefs(MPT->getPointeeType(), Seen);
  if (const auto *FT = dyn_cast<FunctionType>(Ty)) {
    if (const auto *FPT = dyn_cast<FunctionProtoType>(FT)) {
      // Any reference out of a nested binder is conservatively treated as a
      // reference to the function being canonicalized.
      if (const FunctionLifetimeInfo *Info = FPT->getLifetimeInfo())
        if (Info->refersToOuterLifetimes())
          return true;
      for (QualType P : FPT->getParamTypes())
        if (hasOuterLifetimeRefs(P, Seen))
          return true;
    }
    return hasOuterLifetimeRefs(FT->getReturnType(), Seen);
  }
  if (const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
          Ty->getAsCXXRecordDecl())) {
    for (const TemplateArgument &Arg : Spec->getTemplateArgs().asArray()) {
      if (Arg.getKind() == TemplateArgument::Type &&
          hasOuterLifetimeRefs(Arg.getAsType(), Seen))
        return true;
      if (Arg.getKind() == TemplateArgument::Pack)
        for (const TemplateArgument &P : Arg.pack_elements())
          if (P.getKind() == TemplateArgument::Type &&
              hasOuterLifetimeRefs(P.getAsType(), Seen))
            return true;
    }
  }
  return false;
}

const FunctionLifetimeInfo *ASTContext::getCanonicalFunctionLifetimeInfo(
    const FunctionLifetimeInfo *Info, QualType ResultTy,
    ArrayRef<QualType> ParamTys) const {
  if (!Info)
    return nullptr;

  auto StripNames = [&] {
    SmallVector<LifetimeArg, 8> Args;
    for (LifetimeArg Arg : Info->getArgs())
      Args.push_back(Arg.withoutName());
    auto Canon = [](const Type *Ty) -> const Type * {
      return Ty ? Ty->getCanonicalTypeInternal().getTypePtr() : nullptr;
    };
    SmallVector<LifetimeTypeConstraint, 2> TypeConstraints;
    for (LifetimeTypeConstraint C : Info->getTypeConstraints()) {
      C.LongerType = Canon(C.LongerType);
      C.ShorterType = Canon(C.ShorterType);
      TypeConstraints.push_back(C);
    }
    return getFunctionLifetimeInfo({}, Info->getNumParams(),
                                   Info->getConstraints(), Args,
                                   TypeConstraints);
  };

  unsigned N = Info->getNumParams();
  if (N == 0) {
    // An empty parameter list, '/()', with no lifetime arguments or
    // type-parameter constraints doesn't change the type.
    if (Info->getTypeConstraints().empty() &&
        llvm::all_of(Info->getArgs(),
                     [](LifetimeArg Arg) { return Arg.isUnbound(); }))
      return nullptr;
    return StripNames();
  }
  // Type-parameter constraints only exist on dependent signatures, whose
  // lifetimes aren't elided yet; they are canonicalized once instantiated.
  if (Info->refersToOuterLifetimes() || !Info->getTypeConstraints().empty())
    return StripNames();
  {
    llvm::SmallPtrSet<const Type *, 16> Seen;
    if (hasOuterLifetimeRefs(ResultTy, Seen) ||
        llvm::any_of(ParamTys,
                     [&](QualType P) { return hasOuterLifetimeRefs(P, Seen); }))
      return StripNames();
  }

  // Reachability over the parameters and 'static' (node N): an edge runs
  // from each lifetime to every lifetime it outlives.
  unsigned NumNodes = N + 1;
  std::vector<llvm::BitVector> Reach(NumNodes, llvm::BitVector(NumNodes));
  for (unsigned I = 0; I != NumNodes; ++I)
    Reach[I].set(I);
  for (unsigned I = 0; I != N; ++I)
    Reach[N].set(I);
  for (const LifetimeConstraint &C : Info->getConstraints())
    if (!LifetimeConstraint::isClassParam(C.Shorter))
      Reach[C.Longer].set(C.Shorter == LifetimeConstraint::Static ? N
                                                                  : C.Shorter);
  for (unsigned K = 0; K != NumNodes; ++K)
    for (unsigned I = 0; I != NumNodes; ++I)
      if (Reach[I].test(K))
        Reach[I] |= Reach[K];

  // The representative of each parameter's component is its lowest member.
  auto Component = [&](unsigned I) {
    for (unsigned J = 0; J != NumNodes; ++J)
      if (Reach[I].test(J) && Reach[J].test(I))
        return J;
    llvm_unreachable("a lifetime reaches itself");
  };

  // Number the components in order of first use, mapping the one that holds
  // 'static' to 'static'.
  unsigned StaticComponent = Component(N);
  llvm::SmallDenseMap<unsigned, unsigned, 8> CanonicalIndex;
  SmallVector<unsigned, 8> Used;
  SmallVector<LifetimeArg, 8> Args;
  for (LifetimeArg Arg : Info->getArgs()) {
    if (Arg.getKind() != LifetimeArg::FunctionParam) {
      Args.push_back(Arg.withoutName());
      continue;
    }
    unsigned C = Component(Arg.getIndex());
    if (C == StaticComponent) {
      Args.push_back(LifetimeArg::getStatic());
      continue;
    }
    auto [It, Inserted] = CanonicalIndex.try_emplace(C, Used.size());
    if (Inserted)
      Used.push_back(C);
    Args.push_back(LifetimeArg::getFunctionParam(0, It->second, nullptr));
  }

  // The transitive reduction between the used components: an edge U : V
  // stays unless it follows from U : W and W : V through another used W.
  SmallVector<LifetimeConstraint, 8> Constraints;
  for (unsigned U = 0; U != Used.size(); ++U)
    for (unsigned V = 0; V != Used.size(); ++V) {
      if (U == V || !Reach[Used[U]].test(Used[V]))
        continue;
      bool Implied = false;
      for (unsigned W = 0; W != Used.size() && !Implied; ++W)
        Implied = W != U && W != V && Reach[Used[U]].test(Used[W]) &&
                  Reach[Used[W]].test(Used[V]);
      if (!Implied)
        Constraints.push_back({U, V});
    }
  // A bound by a lifetime of the class stays with the component it bounds.
  for (const LifetimeConstraint &C : Info->getConstraints()) {
    if (!LifetimeConstraint::isClassParam(C.Shorter))
      continue;
    auto It = CanonicalIndex.find(Component(C.Longer));
    if (It == CanonicalIndex.end())
      continue;
    LifetimeConstraint Bound{It->second, C.Shorter};
    if (!llvm::is_contained(Constraints, Bound))
      Constraints.push_back(Bound);
  }

  // A parameterization with no parameters, no constraints and no lifetime
  // arguments doesn't change the type.
  if (Used.empty() &&
      llvm::all_of(Args, [](LifetimeArg Arg) { return Arg.isUnbound(); }))
    return nullptr;
  return getFunctionLifetimeInfo({}, Used.size(), Constraints, Args);
}

void ASTContext::setClassLifetimeParams(
    const CXXRecordDecl *RD, ArrayRef<const IdentifierInfo *> Names) {
  auto *Copy = new (*this) const IdentifierInfo *[Names.size()];
  llvm::copy(Names, Copy);
  SafeCxxClassLifetimeParams[RD->getCanonicalDecl()] =
      ArrayRef<const IdentifierInfo *>(Copy, Names.size());
}

void ASTContext::setClassLifetimeConstraints(
    const CXXRecordDecl *RD, ArrayRef<LifetimeConstraint> Lifetimes,
    ArrayRef<LifetimeTypeConstraint> Types) {
  if (Lifetimes.empty() && Types.empty())
    return;
  SafeCxxClassLifetimeConstraints[RD->getCanonicalDecl()] = {
      Lifetimes.copy(*this), Types.copy(*this)};
}

bool ASTContext::getDeclaredClassLifetimes(
    const CXXRecordDecl *RD, ArrayRef<const IdentifierInfo *> &Names,
    ArrayRef<LifetimeConstraint> &Lifetimes,
    ArrayRef<LifetimeTypeConstraint> &Types) const {
  auto It = SafeCxxClassLifetimeParams.find(RD->getCanonicalDecl());
  if (It == SafeCxxClassLifetimeParams.end())
    return false;
  Names = It->second;
  auto Constraints =
      SafeCxxClassLifetimeConstraints.find(RD->getCanonicalDecl());
  if (Constraints != SafeCxxClassLifetimeConstraints.end()) {
    Lifetimes = Constraints->second.Lifetimes;
    Types = Constraints->second.Types;
  }
  return true;
}

const CXXRecordDecl *
ASTContext::findClassLifetimeDecl(const CXXRecordDecl *RD) const {
  if (SafeCxxClassLifetimeParams.empty())
    return nullptr;
  while (RD) {
    if (SafeCxxClassLifetimeParams.count(RD->getCanonicalDecl()))
      return RD->getCanonicalDecl();
    // A specialization or an instantiated member class has the lifetime
    // parameters of the declaration it was instantiated from.
    if (const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD)) {
      // An explicit specialization declares its own lifetime parameters.
      if (Spec->getSpecializationKind() == TSK_ExplicitSpecialization)
        return nullptr;
      auto From = Spec->getSpecializedTemplateOrPartial();
      if (auto *Partial =
              dyn_cast<ClassTemplatePartialSpecializationDecl *>(From))
        RD = Partial;
      else
        RD = cast<ClassTemplateDecl *>(From)->getTemplatedDecl();
      continue;
    }
    // A member template of a class template specialization has those of the
    // member template of the class template.
    if (const ClassTemplateDecl *CTD = RD->getDescribedClassTemplate()) {
      CTD = CTD->isMemberSpecialization()
                ? nullptr
                : CTD->getInstantiatedFromMemberTemplate();
      RD = CTD ? CTD->getTemplatedDecl() : nullptr;
      continue;
    }
    RD = RD->getInstantiatedFromMemberClass();
  }
  return nullptr;
}

std::optional<ArrayRef<const IdentifierInfo *>>
ASTContext::getClassLifetimeParams(const CXXRecordDecl *RD) const {
  if (const CXXRecordDecl *Decl = findClassLifetimeDecl(RD))
    return SafeCxxClassLifetimeParams.find(Decl)->second;
  return std::nullopt;
}

/// For a decltype type \p T in a member of the class template specialization
/// \p RD whose lifetimes are all elided, the index of the one template
/// argument of \p RD that has lifetimes, if it has as many as \p T;
/// otherwise none.
static std::optional<unsigned>
getDecltypeLifetimeSource(const ASTContext &Ctx, QualType T,
                          const CXXRecordDecl *RD) {
  const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD);
  if (!Spec)
    return std::nullopt;
  SmallVector<LifetimeArg, 4> Own;
  Ctx.collectLifetimeArgs(T.getCanonicalType(), Own);
  if (Own.empty() || !llvm::all_of(Own, [](LifetimeArg A) {
        return A.isUnbound() || A.getKind() == LifetimeArg::Placeholder;
      }))
    return std::nullopt;
  std::optional<unsigned> Found;
  ArrayRef<TemplateArgument> TArgs = Spec->getTemplateArgs().asArray();
  SmallVector<LifetimeArg, 4> Scratch;
  for (unsigned I = 0; I != TArgs.size(); ++I) {
    if (TArgs[I].getKind() == TemplateArgument::Pack)
      return std::nullopt;
    if (TArgs[I].getKind() != TemplateArgument::Type)
      continue;
    Scratch.clear();
    Ctx.collectLifetimeArgs(TArgs[I].getAsType().getCanonicalType(), Scratch);
    if (Scratch.empty())
      continue;
    if (Found || Scratch.size() != Own.size())
      return std::nullopt;
    Found = I;
  }
  return Found;
}

void ASTContext::collectLifetimeArgs(QualType T,
                                     SmallVectorImpl<LifetimeArg> &Args,
                                     const CXXRecordDecl *SubstClass) const {
  // In a closure's captures and the signature of its call operator, a
  // lifetime nothing names is the closure's lifetime parameter.
  if (SubstClass && SubstClass->isLambda()) {
    size_t Start = Args.size();
    collectLifetimeArgs(T, Args);
    if (getNumClassLifetimeParams(SubstClass) == 1)
      for (size_t I = Start; I != Args.size(); ++I)
        if (Args[I].getKind() == LifetimeArg::Unbound ||
            Args[I].getKind() == LifetimeArg::Placeholder)
          Args[I] = LifetimeArg::getClassParam(0, nullptr);
    return;
  }
  while (true) {
    if (T.isNull())
      return;
    // A template parameter of SubstClass, or of a class template
    // specialization SubstClass is nested in, stands for that class's
    // invented lifetime parameters, which SubstClass has too.
    if (const auto *ST = dyn_cast<SubstTemplateTypeParmType>(T.getTypePtr());
        ST && SubstClass) {
      if (const auto *Owner =
              dyn_cast<CXXRecordDecl>(ST->getAssociatedDecl())) {
        std::optional<unsigned> Within =
            getEnclosingInventedLifetimeBase(SubstClass, Owner);
        std::optional<unsigned> InOwner =
            Within ? getInventedClassLifetimeBase(Owner, ST->getIndex(),
                                                  ST->getPackIndex())
                   : std::nullopt;
        if (InOwner) {
          unsigned OwnerNamed = 0;
          if (auto Names = getClassLifetimeParams(Owner))
            OwnerNamed = Names->size();
          unsigned Base = *Within + (*InOwner - OwnerNamed);
          SmallVector<LifetimeArg, 4> Replacement;
          collectLifetimeArgs(ST->getReplacementType().getCanonicalType(),
                              Replacement);
          for (unsigned K = 0; K != Replacement.size(); ++K)
            Args.push_back(LifetimeArg::getClassParam(Base + K, nullptr));
          return;
        }
      }
    }
    // A decltype in a member of a class template specialization, such as
    // the type of f(item) for template arguments F and I: substitution
    // leaves no sugar on it to trace. Its lifetimes are those of the one
    // template argument of SubstClass that has any, when it has as many
    // (Rust's elision gives map's result the item's lifetime). The
    // instantiated bodies are borrow-checked against the result, so a
    // wrong match is an error, not a hole.
    if (isa<DecltypeType>(T.getTypePtr()) && SubstClass) {
      std::optional<unsigned> Source =
          getDecltypeLifetimeSource(*this, T, SubstClass);
      if (std::optional<unsigned> Base =
              Source ? getInventedClassLifetimeBase(SubstClass, *Source)
                     : std::nullopt) {
        SmallVector<LifetimeArg, 4> Own;
        collectLifetimeArgs(T.getCanonicalType(), Own);
        for (unsigned K = 0; K != Own.size(); ++K)
          Args.push_back(LifetimeArg::getClassParam(*Base + K, nullptr));
        return;
      }
    }
    if (const auto *LBT = dyn_cast<LifetimeBoundType>(T.getTypePtr())) {
      QualType Inner = LBT->getUnderlyingType();
      ArrayRef<LifetimeArg> Written = LBT->getLifetimeArgs();
      if (const auto *BT = Inner->getAs<BorrowType>()) {
        // A borrow's own lifetime comes before its pointee's.
        Args.push_back(Written.front());
        T = BT->getPointeeType();
        continue;
      }
      // A class type: its written arguments, then what it has without them
      // for any parameters left unspecified.
      SmallVector<LifetimeArg, 4> Defaults;
      if (const auto *RD = Inner->getAsCXXRecordDecl()) {
        const TemplateSpecializationType *TST =
            findTemplateSpecialization(Inner);
        collectClassLifetimeDefaults(RD, TST, Defaults, SubstClass,
                                     /*WithoutTemplateArgs=*/!TST);
      }
      Args.append(Written.begin(), Written.end());
      for (size_t I = Written.size(); I < Defaults.size(); ++I)
        Args.push_back(Defaults[I]);
      return;
    }
    // A class template specialization as written: lifetimes on its template
    // arguments are hoisted onto its invented lifetime parameters.
    // An alias template specialization is looked through to the type it
    // aliases, whose template arguments are the ones to hoist from.
    if (const auto *TST = dyn_cast<TemplateSpecializationType>(T.getTypePtr());
        TST && !TST->isDependentType() && !TST->isTypeAlias()) {
      if (const auto *RD = TST->getAsCXXRecordDecl())
        collectClassLifetimeDefaults(RD, TST, Args, SubstClass);
      return;
    }
    QualType Desugared = T.getSingleStepDesugaredType(*this);
    if (Desugared != T) {
      T = Desugared;
      continue;
    }
    const Type *Ty = T.getTypePtr();
    if (const auto *BT = dyn_cast<BorrowType>(Ty)) {
      Args.push_back(LifetimeArg::getUnbound());
      T = BT->getPointeeType();
      continue;
    }
    if (const auto *PT = dyn_cast<PointerType>(Ty)) {
      T = PT->getPointeeType();
      continue;
    }
    if (const auto *RT = dyn_cast<ReferenceType>(Ty)) {
      T = RT->getPointeeType();
      continue;
    }
    if (const auto *AT = dyn_cast<ArrayType>(Ty)) {
      T = AT->getElementType();
      continue;
    }
    if (const auto *ST = dyn_cast<SafeCxxSliceType>(Ty)) {
      T = ST->getElementType();
      continue;
    }
    // Each element of an expanded pack has the pattern's lifetimes.
    if (const auto *PE = dyn_cast<PackExpansionType>(Ty)) {
      T = PE->getPattern();
      continue;
    }
    if (const auto *RD = Ty->getAsCXXRecordDecl())
      collectClassLifetimeDefaults(RD, nullptr, Args, SubstClass,
                                   /*WithoutTemplateArgs=*/true);
    // Function types carry their own lifetime parameterization.
    return;
  }
}

unsigned ASTContext::getStaticClassLifetimes(const CXXRecordDecl *RD) const {
  const CXXRecordDecl *Decl = findClassLifetimeDecl(RD);
  const auto *Defaults =
      Decl ? Decl->getAttr<SafeCxxStaticLifetimesAttr>() : nullptr;
  return Defaults ? Defaults->getMask() : 0;
}

void ASTContext::collectMemberLifetimeArgs(QualType T,
                                           SmallVectorImpl<LifetimeArg> &Args,
                                           const CXXRecordDecl *RD) const {
  size_t Start = Args.size();
  collectLifetimeArgs(T, Args, RD);
  for (size_t I = Start; I != Args.size(); ++I)
    if (Args[I].isUnboundStatic())
      Args[I] = LifetimeArg::getStatic();
}

void ASTContext::appendMissingNamedLifetimes(
    const CXXRecordDecl *RD, SmallVectorImpl<LifetimeArg> &Args) const {
  auto Named = getClassLifetimeParams(RD);
  if (!Named)
    return;
  unsigned Defaults = getStaticClassLifetimes(RD);
  for (unsigned I = 0; I != Named->size(); ++I)
    Args.push_back(I < 32 && (Defaults >> I & 1)
                       ? LifetimeArg::getUnboundStatic()
                       : LifetimeArg::getUnbound());
}

void ASTContext::appendMissingInventedLifetimes(
    const CXXRecordDecl *RD, SmallVectorImpl<LifetimeArg> &Args) const {
  unsigned N = getOwnInventedClassLifetimes(RD);
  auto It = SafeCxxInventedLifetimeDefaults.find(RD);
  if (It != SafeCxxInventedLifetimeDefaults.end())
    Args.append(It->second.begin(), It->second.end());
  else
    Args.append(N, LifetimeArg::getUnbound());
}

std::optional<unsigned> ASTContext::getInventedClassLifetimeBase(
    const CXXRecordDecl *RD, unsigned Index, UnsignedOrNone PackIndex) const {
  const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD);
  if (!Spec || isa<ClassTemplatePartialSpecializationDecl>(Spec))
    return std::nullopt;
  // A specialization instantiated from a partial specialization substitutes
  // the partial specialization's parameters. One that is itself an argument
  // of the partial specialization (box<T>, as opposed to box<vector<T>>)
  // stands for the template argument in the same place.
  if (auto *Partial = dyn_cast<ClassTemplatePartialSpecializationDecl *>(
          Spec->getSpecializedTemplateOrPartial())) {
    if (PackIndex)
      return std::nullopt;
    unsigned Depth = Partial->getTemplateParameters()->getDepth();
    ArrayRef<TemplateArgument> Written = Partial->getTemplateArgs().asArray();
    const auto *It = llvm::find_if(Written, [&](const TemplateArgument &Arg) {
      if (Arg.getKind() != TemplateArgument::Type)
        return false;
      QualType T = Arg.getAsType().getCanonicalType();
      const auto *Parm = dyn_cast<TemplateTypeParmType>(T);
      return Parm && !T.hasQualifiers() && !Parm->isParameterPack() &&
             Parm->getDepth() == Depth && Parm->getIndex() == Index;
    });
    if (It == Written.end())
      return std::nullopt;
    Index = It - Written.begin();
  }
  ArrayRef<TemplateArgument> TArgs = Spec->getTemplateArgs().asArray();
  if (Index >= TArgs.size())
    return std::nullopt;
  if (PackIndex ? TArgs[Index].getKind() != TemplateArgument::Pack ||
                      *PackIndex >= TArgs[Index].pack_size()
                : TArgs[Index].getKind() != TemplateArgument::Type)
    return std::nullopt;
  unsigned Base = 0;
  if (auto Named = getClassLifetimeParams(RD))
    Base = Named->size();
  SmallVector<LifetimeArg, 4> Scratch;
  auto Count = [&](const TemplateArgument &Arg) {
    if (Arg.getKind() != TemplateArgument::Type)
      return;
    Scratch.clear();
    collectLifetimeArgs(Arg.getAsType().getCanonicalType(), Scratch);
    Base += Scratch.size();
  };
  for (unsigned I = 0; I != Index; ++I) {
    if (TArgs[I].getKind() == TemplateArgument::Pack)
      for (const TemplateArgument &P : TArgs[I].pack_elements())
        Count(P);
    else
      Count(TArgs[I]);
  }
  // Pack indices count from the last element.
  if (PackIndex)
    for (const TemplateArgument &P :
         TArgs[Index].pack_elements().drop_back(*PackIndex + 1))
      Count(P);
  return Base;
}

void ASTContext::collectLifetimeVariance(QualType T,
                                         SmallVectorImpl<bool> &Inv) const {
  SmallVector<LifetimeArg, 4> Args;
  if (!T.isNull() && !T->isDependentType())
    collectLifetimeArgs(T, Args);
  size_t Start = Inv.size();
  bool Invariant = false;
  T = T.isNull() ? T : T.getCanonicalType();
  while (!T.isNull()) {
    if (const auto *BT = T->getAs<BorrowType>()) {
      Inv.push_back(Invariant);
      T = BT->getPointeeType();
      Invariant |= !T.isConstQualified();
      continue;
    }
    if (T->isPointerType() || T->isReferenceType()) {
      T = T->getPointeeType();
      Invariant |= !T.isConstQualified();
      continue;
    }
    if (const ArrayType *AT = T->getAsArrayTypeUnsafe()) {
      T = AT->getElementType();
      continue;
    }
    if (T->isSafeCxxSliceType()) {
      T = getSafeCxxSliceElementType(T);
      continue;
    }
    if (const auto *RD = T->getAsCXXRecordDecl())
      for (bool ClassInv : getClassLifetimeVariance(RD))
        Inv.push_back(Invariant || ClassInv);
    break;
  }
  if (Inv.size() - Start != Args.size()) {
    Inv.resize(Start);
    Inv.append(Args.size(), true);
  }
}

SmallVector<bool, 2>
ASTContext::getClassLifetimeVariance(const CXXRecordDecl *RD) const {
  unsigned N = getNumClassLifetimeParams(RD);
  SmallVector<bool, 2> AllInvariant(N, true);
  if (N == 0)
    return {};
  // Nothing that takes a 'dyn I' can name the lifetime bound of its object, so
  // it can only be shortened. A mutable borrow makes it invariant as usual.
  if (isSafeCxxDynRecord(RD))
    return SmallVector<bool, 2>(N, false);
  RD = RD->getDefinition();
  if (!RD || !RD->isCompleteDefinition())
    return AllInvariant;
  auto It = SafeCxxClassLifetimeVariance.find(RD);
  if (It != SafeCxxClassLifetimeVariance.end())
    return It->second;
  // A class whose variance depends on its own is invariant.
  SafeCxxClassLifetimeVariance[RD] = AllInvariant;

  SmallVector<bool, 2> Result(N, false);
  bool Fail = false;
  for (const CXXBaseSpecifier &Base : RD->bases()) {
    const CXXRecordDecl *BaseRD = Base.getType()->getAsCXXRecordDecl();
    if (!BaseRD || getNumClassLifetimeParams(BaseRD) != 0)
      Fail = true;
  }
  SmallVector<LifetimeArg, 4> Args;
  SmallVector<bool, 4> Inv;
  std::function<void(const RecordDecl *)> VisitFields =
      [&](const RecordDecl *Owner) {
        for (const FieldDecl *F : Owner->fields()) {
          if (Fail)
            return;
          QualType FT = F->getType();
          if (FT->isDependentType()) {
            Fail = true;
            return;
          }
          // A member class it contains (a choice's storage union, an
          // anonymous struct) uses the class's template arguments directly.
          if (const auto *Nested = FT->getAsRecordDecl();
              Nested &&
              cast<Decl>(Nested->getDeclContext())->getCanonicalDecl() ==
                  RD->getCanonicalDecl()) {
            if (const auto *NestedRD = dyn_cast<CXXRecordDecl>(Nested);
                NestedRD && getNumClassLifetimeParams(NestedRD) == 0) {
              if (!Nested->getDefinition()) {
                Fail = true;
                return;
              }
              VisitFields(Nested->getDefinition());
              continue;
            }
          }
          Args.clear();
          Inv.clear();
          collectMemberLifetimeArgs(FT, Args, RD);
          collectLifetimeVariance(FT, Inv);
          if (Args.size() != Inv.size()) {
            Fail = true;
            return;
          }
          // A mutable member can be written through a shared borrow of the
          // object (unsafe_cell and the cells built on it), so every
          // lifetime in it is invariant, as in Rust's UnsafeCell<T>.
          // Otherwise a shared borrow of a cell of a long borrow could be
          // passed as one of a short borrow and the short borrow stored.
          bool MutableMember = F->isMutable();
          for (size_t K = 0; K != Args.size(); ++K) {
            if (Args[K].getKind() == LifetimeArg::Static)
              continue;
            if (Args[K].getKind() != LifetimeArg::ClassParam ||
                Args[K].getIndex() >= N) {
              Fail = true;
              return;
            }
            Result[Args[K].getIndex()] |= Inv[K] || MutableMember;
          }
        }
      };
  if (!Fail)
    VisitFields(RD);
  if (Fail)
    Result = AllInvariant;
  SafeCxxClassLifetimeVariance[RD] = Result;
  return Result;
}

void ASTContext::collectLifetimeOutlives(
    QualType T, unsigned &Pos, SmallVectorImpl<LifetimeConstraint> &Out) const {
  if (T.isNull())
    return;
  T = T.getCanonicalType();
  while (true) {
    if (const auto *BT = T->getAs<BorrowType>()) {
      unsigned Own = Pos++;
      unsigned Begin = Pos;
      collectLifetimeOutlives(BT->getPointeeType(), Pos, Out);
      for (unsigned K = Begin; K < Pos; ++K)
        Out.push_back({K, Own});
      return;
    }
    if (T->isPointerType() || T->isReferenceType()) {
      T = T->getPointeeType();
      continue;
    }
    if (const ArrayType *AT = T->getAsArrayTypeUnsafe()) {
      T = AT->getElementType();
      continue;
    }
    if (T->isSafeCxxSliceType()) {
      T = getSafeCxxSliceElementType(T);
      continue;
    }
    if (const auto *RD = T->getAsCXXRecordDecl()) {
      unsigned Base = Pos;
      for (LifetimeConstraint C : getClassLifetimeOutlives(RD))
        Out.push_back({Base + C.Longer, C.Shorter == LifetimeConstraint::Static
                                            ? LifetimeConstraint::Static
                                            : Base + C.Shorter});
      Pos += getNumClassLifetimeParams(RD);
    }
    return;
  }
}

SmallVector<LifetimeConstraint, 2>
ASTContext::getClassLifetimeOutlives(const CXXRecordDecl *RD) const {
  unsigned N = getNumClassLifetimeParams(RD);
  if (N == 0)
    return {};
  const CXXRecordDecl *Def = RD->getDefinition();
  const CXXRecordDecl *Key = Def ? Def : RD->getCanonicalDecl();
  auto It = SafeCxxClassLifetimeOutlives.find(Key);
  if (It != SafeCxxClassLifetimeOutlives.end())
    return It->second;

  SmallVector<LifetimeConstraint, 2> Result;
  auto Add = [&](unsigned Longer, unsigned Shorter) {
    if (Longer >= N || Longer == Shorter ||
        (Shorter != LifetimeConstraint::Static && Shorter >= N))
      return;
    LifetimeConstraint C{Longer, Shorter};
    if (!llvm::is_contained(Result, C))
      Result.push_back(C);
  };

  // The constraints the class declares. A type parameter stands for the
  // invented lifetime parameters its template argument fills.
  if (const CXXRecordDecl *Decl = findClassLifetimeDecl(RD)) {
    auto Declared = SafeCxxClassLifetimeConstraints.find(Decl);
    if (Declared != SafeCxxClassLifetimeConstraints.end()) {
      for (const LifetimeConstraint &C : Declared->second.Lifetimes)
        Add(C.Longer, C.Shorter);
      auto Positions = [&](const Type *Ty, unsigned Index,
                           SmallVectorImpl<unsigned> &Out) {
        if (!Ty) {
          Out.push_back(Index);
          return;
        }
        const auto *TTP = Ty->getAs<TemplateTypeParmType>();
        if (!TTP)
          return;
        // The parameter may belong to a class template that encloses the
        // one declared: walk outwards from the declaration and from RD
        // together to find the specialization that has its argument.
        const CXXRecordDecl *Outer = RD;
        const CXXRecordDecl *Pattern = Decl;
        while (Outer && Pattern) {
          const ClassTemplateDecl *CTD = Pattern->getDescribedClassTemplate();
          if (CTD &&
              CTD->getTemplateParameters()->getDepth() == TTP->getDepth())
            break;
          Outer = dyn_cast<CXXRecordDecl>(Outer->getDeclContext());
          Pattern = dyn_cast<CXXRecordDecl>(Pattern->getDeclContext());
        }
        const auto *Spec =
            dyn_cast_or_null<ClassTemplateSpecializationDecl>(Outer);
        if (!Pattern || !Spec ||
            TTP->getIndex() >= Spec->getTemplateArgs().size())
          return;
        std::optional<unsigned> Enclosing =
            getEnclosingInventedLifetimeBase(RD, Outer);
        if (!Enclosing)
          return;
        unsigned OuterNamed = 0;
        if (auto Names = getClassLifetimeParams(Outer))
          OuterNamed = Names->size();
        auto AddArg = [&](const TemplateArgument &Arg,
                          UnsignedOrNone PackIndex) {
          std::optional<unsigned> Base =
              getInventedClassLifetimeBase(Outer, TTP->getIndex(), PackIndex);
          if (!Base || Arg.getKind() != TemplateArgument::Type)
            return;
          SmallVector<LifetimeArg, 4> Scratch;
          collectLifetimeArgs(Arg.getAsType().getCanonicalType(), Scratch);
          for (unsigned K = 0; K != Scratch.size(); ++K)
            Out.push_back(*Enclosing + *Base - OuterNamed + K);
        };
        const TemplateArgument &Arg = Spec->getTemplateArgs()[TTP->getIndex()];
        if (Arg.getKind() != TemplateArgument::Pack) {
          AddArg(Arg, std::nullopt);
          return;
        }
        for (unsigned K = 0; K != Arg.pack_size(); ++K)
          // Pack indices count from the last element.
          AddArg(Arg.pack_elements()[K], Arg.pack_size() - 1 - K);
      };
      for (const LifetimeTypeConstraint &C : Declared->second.Types) {
        SmallVector<unsigned, 4> Longer, Shorter;
        Positions(C.LongerType, C.Longer, Longer);
        Positions(C.ShorterType, C.Shorter, Shorter);
        for (unsigned L : Longer)
          for (unsigned S : Shorter)
            if (L != LifetimeConstraint::Static)
              Add(L, S);
      }
    }
  }
  // A class whose relations depend on its own has the ones it declares.
  // Before the class is complete they are all that is known, and not cached.
  if (!Def || !Def->isCompleteDefinition())
    return Result;
  SafeCxxClassLifetimeOutlives[Key] = Result;

  // Those that the types of its members need, as Rust infers them for a
  // struct's fields.
  {
    SmallVector<LifetimeArg, 4> Args;
    SmallVector<LifetimeConstraint, 4> Local;
    std::function<void(const RecordDecl *)> VisitFields =
        [&](const RecordDecl *Owner) {
          for (const FieldDecl *F : Owner->fields()) {
            QualType FT = F->getType();
            if (FT->isDependentType())
              continue;
            // A member class it contains (a choice's storage union, an
            // anonymous struct) uses the class's lifetimes directly.
            if (const auto *Nested = FT->getAsRecordDecl();
                Nested &&
                cast<Decl>(Nested->getDeclContext())->getCanonicalDecl() ==
                    Def->getCanonicalDecl()) {
              if (const auto *NestedRD = dyn_cast<CXXRecordDecl>(Nested);
                  NestedRD && getNumClassLifetimeParams(NestedRD) == 0) {
                if (const RecordDecl *NestedDef = Nested->getDefinition())
                  VisitFields(NestedDef);
                continue;
              }
            }
            Args.clear();
            Local.clear();
            collectMemberLifetimeArgs(FT, Args, Def);
            unsigned Pos = 0;
            collectLifetimeOutlives(FT, Pos, Local);
            if (Pos != Args.size())
              continue;
            for (const LifetimeConstraint &C : Local) {
              const LifetimeArg &L = Args[C.Longer];
              if (L.getKind() != LifetimeArg::ClassParam)
                continue;
              if (C.Shorter == LifetimeConstraint::Static ||
                  Args[C.Shorter].getKind() == LifetimeArg::Static)
                Add(L.getIndex(), LifetimeConstraint::Static);
              else if (Args[C.Shorter].getKind() == LifetimeArg::ClassParam)
                Add(L.getIndex(), Args[C.Shorter].getIndex());
            }
          }
        };
    VisitFields(Def);
  }
  SafeCxxClassLifetimeOutlives[Key] = Result;
  return Result;
}

/// The class template specialization type that \p T spells, looking through
/// sugar, or null.
static const TemplateSpecializationType *
findTemplateSpecialization(const ASTContext &Ctx, QualType T) {
  while (true) {
    if (const auto *TST = dyn_cast<TemplateSpecializationType>(T.getTypePtr());
        TST && !TST->isTypeAlias())
      return TST;
    QualType Desugared = T.getSingleStepDesugaredType(Ctx);
    if (Desugared == T)
      return nullptr;
    T = Desugared;
  }
}

const TemplateSpecializationType *
ASTContext::findTemplateSpecialization(QualType T) const {
  return ::findTemplateSpecialization(*this, T);
}

/// Whether \p RD has the invented lifetime parameters of the class template
/// specializations it is nested in. A record the compiler makes (a choice's
/// storage union) or an unnamed one (an anonymous struct or union) has not:
/// the class containing it uses the template arguments in it directly.
static bool inheritsEnclosingLifetimes(const CXXRecordDecl *RD) {
  return !RD->isLambda() && !RD->isImplicit() && RD->getIdentifier();
}

bool ASTContext::closureBorrowsReferences(const CXXRecordDecl *RD) const {
  if (!RD->isLambda())
    return false;
  const CXXMethodDecl *Call = RD->getLambdaCallOperator();
  if (!Call || Call->getType().isNull())
    return false;
  const auto *FPT = Call->getType()->getAs<FunctionProtoType>();
  return FPT && FPT->isSafe();
}

unsigned ASTContext::getNumClassLifetimeParams(const CXXRecordDecl *RD) const {
  // Without borrow types or classes with lifetime parameters, no class has
  // lifetime parameters. This keeps ordinary C++ code off the paths below.
  // The closure of a safe lambda has one without either.
  if (BorrowTypes.empty() && SafeCxxClassLifetimeParams.empty() &&
      !(LangOpts.CPlusPlus && RD->isLambda() && RD->isCompleteDefinition() &&
        closureBorrowsReferences(RD)))
    return 0;
  // A closure has one lifetime parameter for the lifetimes of its captures,
  // as a Rust closure's type is generic over them, once its captures are
  // known.
  if (RD->isLambda()) {
    if (!RD->isCompleteDefinition())
      return 0;
    auto It = SafeCxxInventedClassLifetimes.find(RD);
    if (It != SafeCxxInventedClassLifetimes.end())
      return It->second;
    unsigned Num = 0;
    if (closureBorrowsReferences(RD) &&
        llvm::any_of(RD->captures(), [](const LambdaCapture &C) {
          return C.capturesVariable() && C.getCaptureKind() == LCK_ByRef;
        }))
      Num = 1;
    SmallVector<LifetimeArg, 4> Scratch;
    for (const FieldDecl *F : RD->fields()) {
      Scratch.clear();
      if (!F->getType()->isDependentType())
        collectLifetimeArgs(F->getType(), Scratch);
      if (llvm::any_of(Scratch, [](LifetimeArg A) {
            return A.getKind() != LifetimeArg::Static;
          })) {
        Num = 1;
        break;
      }
    }
    SafeCxxInventedClassLifetimes[RD] = Num;
    return Num;
  }
  unsigned Num = 0;
  if (auto Named = getClassLifetimeParams(RD))
    Num = Named->size();
  Num += getOwnInventedClassLifetimes(RD);
  if (!inheritsEnclosingLifetimes(RD))
    return Num;
  for (const DeclContext *DC = RD->getDeclContext();
       const auto *Enclosing = dyn_cast<CXXRecordDecl>(DC);
       DC = DC->getParent())
    Num += getOwnInventedClassLifetimes(Enclosing);
  return Num;
}

std::optional<unsigned> ASTContext::getEnclosingInventedLifetimeBase(
    const CXXRecordDecl *Within, const CXXRecordDecl *Enclosing) const {
  const Decl *Target = Enclosing->getCanonicalDecl();
  unsigned Named = 0;
  if (auto Names = getClassLifetimeParams(Within))
    Named = Names->size();
  if (Within->getCanonicalDecl() == Target)
    return Named;
  if (!inheritsEnclosingLifetimes(Within))
    return std::nullopt;
  unsigned Base = Named + getOwnInventedClassLifetimes(Within);
  for (const DeclContext *DC = Within->getDeclContext();
       const auto *Outer = dyn_cast<CXXRecordDecl>(DC); DC = DC->getParent()) {
    if (Outer->getCanonicalDecl() == Target)
      return Base;
    Base += getOwnInventedClassLifetimes(Outer);
  }
  return std::nullopt;
}

unsigned
ASTContext::getOwnInventedClassLifetimes(const CXXRecordDecl *RD) const {
  const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD);
  if (!Spec)
    return 0;
  auto It = SafeCxxInventedClassLifetimes.find(Spec);
  if (It != SafeCxxInventedClassLifetimes.end())
    return It->second;
  SmallVector<LifetimeArg, 4> Missing;
  auto Count = [&](const TemplateArgument &Arg) {
    if (Arg.getKind() == TemplateArgument::Type)
      collectLifetimeArgs(Arg.getAsType().getCanonicalType(), Missing);
  };
  for (const TemplateArgument &Arg : Spec->getTemplateArgs().asArray()) {
    if (Arg.getKind() == TemplateArgument::Pack)
      for (const TemplateArgument &P : Arg.pack_elements())
        Count(P);
    else
      Count(Arg);
  }
  SafeCxxInventedClassLifetimes[Spec] = Missing.size();
  if (llvm::any_of(Missing, [](LifetimeArg A) { return A.isUnboundStatic(); }))
    SafeCxxInventedLifetimeDefaults[Spec] = {Missing.begin(), Missing.end()};
  return Missing.size();
}

void ASTContext::collectClassLifetimeDefaults(
    const CXXRecordDecl *RD, const TemplateSpecializationType *TST,
    SmallVectorImpl<LifetimeArg> &Args, const CXXRecordDecl *SubstClass,
    bool WithoutTemplateArgs) const {
  // Without written template arguments, or without invented lifetimes to
  // hoist onto, every lifetime is unbound; the count is cached per
  // specialization. Returning here keeps the walk over written arguments,
  // which are sugared and not cached, off ordinary template code: nested
  // specializations would otherwise be visited once per path to them.
  if (RD->isLambda()) {
    Args.append(getNumClassLifetimeParams(RD), LifetimeArg::getUnbound());
    return;
  }
  // Named without template arguments within the class or a class nested
  // in it, the class is its injected class name (which instantiation turns
  // into the specialization's type, without the arguments): the class with
  // its own template arguments, whose invented lifetimes are those that
  // writing the arguments out would give.
  std::optional<unsigned> Self =
      WithoutTemplateArgs && SubstClass
          ? getEnclosingInventedLifetimeBase(SubstClass, RD)
          : std::nullopt;
  if (Self) {
    appendMissingNamedLifetimes(RD, Args);
    for (unsigned K = 0, N = getOwnInventedClassLifetimes(RD); K != N; ++K)
      Args.push_back(LifetimeArg::getClassParam(*Self + K, nullptr));
  } else {
    collectOwnClassLifetimeDefaults(RD, TST, Args, SubstClass);
  }
  if (!inheritsEnclosingLifetimes(RD))
    return;

  // The invented lifetimes of the class template specializations RD is
  // nested in. Named from within one of them (or from a class nested in
  // it), they are that class's own; otherwise they are unbound.
  for (const DeclContext *DC = RD->getDeclContext();
       const auto *Enclosing = dyn_cast<CXXRecordDecl>(DC);
       DC = DC->getParent()) {
    unsigned N = getOwnInventedClassLifetimes(Enclosing);
    if (N == 0)
      continue;
    std::optional<unsigned> Base =
        SubstClass ? getEnclosingInventedLifetimeBase(SubstClass, Enclosing)
                   : std::nullopt;
    if (!Base)
      appendMissingInventedLifetimes(Enclosing, Args);
    else
      for (unsigned K = 0; K != N; ++K)
        Args.push_back(LifetimeArg::getClassParam(*Base + K, nullptr));
  }
}

/// The lifetimes of a class template argument that isn't written but comes
/// from the parameter's default argument. \p Pattern is that default
/// argument (canonical, in terms of the template's parameters at \p Depth),
/// \p Actual the argument it gave and \p ParamLifetimes the lifetimes of the
/// arguments before it. Where the default names a parameter, as less<T>
/// does, its lifetimes are those of the parameter's argument.
///
/// \returns false if the two types can't be matched up.
static bool
collectDefaultArgLifetimes(const ASTContext &Ctx, QualType Pattern,
                           QualType Actual, unsigned Depth,
                           ArrayRef<SmallVector<LifetimeArg, 4>> ParamLifetimes,
                           SmallVectorImpl<LifetimeArg> &Args) {
  if (!Pattern->isDependentType()) {
    Ctx.collectLifetimeArgs(Pattern, Args);
    return true;
  }
  if (const auto *Parm = dyn_cast<TemplateTypeParmType>(Pattern)) {
    if (Parm->getDepth() != Depth || Parm->isParameterPack() ||
        Parm->getIndex() >= ParamLifetimes.size())
      return false;
    Args.append(ParamLifetimes[Parm->getIndex()].begin(),
                ParamLifetimes[Parm->getIndex()].end());
    return true;
  }
  auto Recurse = [&](QualType P, QualType A) {
    return collectDefaultArgLifetimes(Ctx, P, A, Depth, ParamLifetimes, Args);
  };
  if (const auto *P = dyn_cast<BorrowType>(Pattern)) {
    const auto *A = dyn_cast<BorrowType>(Actual);
    if (!A)
      return false;
    Args.push_back(LifetimeArg::getUnbound());
    return Recurse(P->getPointeeType(), A->getPointeeType());
  }
  if (const auto *P = dyn_cast<PointerType>(Pattern)) {
    const auto *A = dyn_cast<PointerType>(Actual);
    return A && Recurse(P->getPointeeType(), A->getPointeeType());
  }
  if (const auto *P = dyn_cast<SafeCxxSliceType>(Pattern)) {
    const auto *A = dyn_cast<SafeCxxSliceType>(Actual);
    return A && Recurse(P->getElementType(), A->getElementType());
  }
  const auto *TST = dyn_cast<TemplateSpecializationType>(Pattern);
  const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
      Actual->getAsCXXRecordDecl());
  if (!TST || !Spec)
    return false;
  const TemplateDecl *Named = TST->getTemplateName().getAsTemplateDecl();
  if (!Named || Named->getCanonicalDecl() !=
                    Spec->getSpecializedTemplate()->getCanonicalDecl())
    return false;
  Ctx.appendMissingNamedLifetimes(Spec, Args);
  ArrayRef<TemplateArgument> Patterns = TST->template_arguments();
  ArrayRef<TemplateArgument> Actuals = Spec->getTemplateArgs().asArray();
  // A pack is one argument in both, expanded in neither only if it is empty.
  if (Patterns.size() != Actuals.size())
    return false;
  for (unsigned I = 0; I != Actuals.size(); ++I) {
    ArrayRef<TemplateArgument> Ps = Patterns[I], As = Actuals[I];
    if (Actuals[I].getKind() == TemplateArgument::Pack) {
      if (Patterns[I].getKind() != TemplateArgument::Pack)
        return false;
      Ps = Patterns[I].pack_elements();
      As = Actuals[I].pack_elements();
      if (Ps.size() != As.size())
        return false;
    }
    for (unsigned K = 0; K != As.size(); ++K) {
      if (As[K].getKind() != TemplateArgument::Type)
        continue;
      if (Ps[K].getKind() != TemplateArgument::Type ||
          !Recurse(Ps[K].getAsType(), As[K].getAsType().getCanonicalType()))
        return false;
    }
  }
  return true;
}

void ASTContext::collectOwnClassLifetimeDefaults(
    const CXXRecordDecl *RD, const TemplateSpecializationType *TST,
    SmallVectorImpl<LifetimeArg> &Args, const CXXRecordDecl *SubstClass) const {
  appendMissingNamedLifetimes(RD, Args);
  const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD);
  if (!TST || !Spec || getOwnInventedClassLifetimes(RD) == 0) {
    appendMissingInventedLifetimes(RD, Args);
    return;
  }

  // The template arguments as written, with packs flattened.
  SmallVector<QualType, 4> WrittenTypes;
  for (const TemplateArgument &Arg : TST->template_arguments()) {
    if (Arg.getKind() == TemplateArgument::Pack) {
      for (const TemplateArgument &P : Arg.pack_elements())
        WrittenTypes.push_back(
            P.getKind() == TemplateArgument::Type ? P.getAsType() : QualType());
    } else {
      WrittenTypes.push_back(Arg.getKind() == TemplateArgument::Type
                                 ? Arg.getAsType()
                                 : QualType());
    }
  }

  unsigned Position = 0;
  SmallVector<LifetimeArg, 4> Canonical, Written;
  // The lifetimes of each template argument, by the parameter's index.
  SmallVector<SmallVector<LifetimeArg, 4>, 4> ParamLifetimes;
  const ClassTemplateDecl *Template = Spec->getSpecializedTemplate();
  const TemplateParameterList *Params = Template->getTemplateParameters();
  auto Add = [&](const TemplateArgument &Arg, unsigned Param) {
    unsigned I = Position++;
    ParamLifetimes.resize(Param + 1);
    if (Arg.getKind() != TemplateArgument::Type)
      return;
    Canonical.clear();
    collectLifetimeArgs(Arg.getAsType().getCanonicalType(), Canonical);
    if (Canonical.empty())
      return;
    Written.clear();
    if (I < WrittenTypes.size()) {
      if (!WrittenTypes[I].isNull())
        collectLifetimeArgs(WrittenTypes[I], Written, SubstClass);
    } else if (Param < Params->size()) {
      const auto *TTP = dyn_cast<TemplateTypeParmDecl>(Params->getParam(Param));
      if (TTP && TTP->hasDefaultArgument() &&
          !collectDefaultArgLifetimes(*this,
                                      TTP->getDefaultArgument()
                                          .getArgument()
                                          .getAsType()
                                          .getCanonicalType(),
                                      Arg.getAsType().getCanonicalType(),
                                      Params->getDepth(), ParamLifetimes,
                                      Written))
        Written.clear();
    }
    const auto &Found =
        Written.size() == Canonical.size() ? Written : Canonical;
    Args.append(Found.begin(), Found.end());
    ParamLifetimes[Param].append(Found.begin(), Found.end());
  };
  ArrayRef<TemplateArgument> TArgs = Spec->getTemplateArgs().asArray();
  for (unsigned Param = 0; Param != TArgs.size(); ++Param) {
    const TemplateArgument &Arg = TArgs[Param];
    if (Arg.getKind() == TemplateArgument::Pack)
      for (const TemplateArgument &P : Arg.pack_elements())
        Add(P, Param);
    else
      Add(Arg, Param);
  }
}

bool ASTContext::hasSafeCxxUserRelocation(QualType T) const {
  T = getBaseElementType(T);
  const auto *RD = T->getAsCXXRecordDecl();
  // An invalid class, which may contain itself, already has its error.
  if (!RD || !RD->hasDefinition() || T->isDependentType() ||
      T.getQualifiers().hasUnsafe() || RD->getDefinition()->isInvalidDecl())
    return false;
  RD = RD->getDefinition();
  DeclarationName Name = DeclarationNames.getCXXOperatorName(OO_Rel);
  for (NamedDecl *ND : RD->lookup(Name)) {
    const auto *FD = dyn_cast<FunctionDecl>(ND);
    if (!FD || FD->isInvalidDecl() || FD->isDeleted())
      continue;
    const auto *SD = FD->getAttr<SafeCxxSpecialDefinitionAttr>();
    if (!SD)
      return true;
    if (SD->getKind() == SafeCxxSpecialDefinitionAttr::Trivial)
      return false;
    break;
  }
  for (const CXXBaseSpecifier &BS : RD->bases())
    if (hasSafeCxxUserRelocation(BS.getType()))
      return true;
  for (const FieldDecl *F : RD->fields())
    if (!F->isSafeCxxStorageless() && hasSafeCxxUserRelocation(F->getType()))
      return true;
  return false;
}
