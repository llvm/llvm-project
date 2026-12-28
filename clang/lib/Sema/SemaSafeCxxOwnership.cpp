//===--- SemaSafeCxxOwnership.cpp - Borrows and relocation ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements semantic analysis for the operators of Safe C++ that
// borrow, relocate, copy and drop objects, and for relocation constructors.
//
//===----------------------------------------------------------------------===//

#include "SafeCxxSemaUtils.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Analysis/Analyses/SafeCxx/MIR.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Sema/Initialization.h"
#include "clang/Sema/Sema.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace clang;
using namespace clang::safecxx;

ExprResult Sema::BuildSafeCxxMutExpr(SourceLocation Loc, Expr *E) {
  // An overload set or a bound member function stays unresolved inside the
  // marker, as inside a parenthesis, so that the call that follows resolves
  // it.
  if (const auto *BT = E->getType()->getAsPlaceholderType();
      BT && BT->getKind() != BuiltinType::Overload &&
      BT->getKind() != BuiltinType::BoundMember) {
    ExprResult R = CheckPlaceholderExpr(E);
    if (R.isInvalid())
      return ExprError();
    E = R.get();
  }
  auto *PE = new (Context) ParenExpr(Loc, E->getEndLoc(), E);
  PE->setSafeCxxMut();
  return PE;
}

ExprResult Sema::BuildSafeCxxAddrOf(SourceLocation OpLoc, Expr *E, bool IsAddr,
                                    bool IsConst) {
  ExprResult R = CreateBuiltinUnaryOp(OpLoc, UO_AddrOf, E);
  if (R.isInvalid())
    return ExprError();
  auto *UO = dyn_cast<UnaryOperator>(R.get());
  if (!UO || UO->getOpcode() != UO_AddrOf)
    return R;
  UO->setSafeCxxAddr(IsAddr);
  UO->setSafeCxxConst(IsConst);
  if (IsConst && !UO->isTypeDependent()) {
    if (const auto *PT = UO->getType()->getAs<PointerType>()) {
      QualType Pointee = PT->getPointeeType();
      Pointee.addConst();
      UO->setType(Context.getPointerType(Pointee));
    }
  }
  return UO;
}

namespace {
/// Why an operand of `rel` or `drp` isn't an owned place. The order matches
/// the %select of note_safecxx_owned_place.
enum class NotOwnedReason {
  Dereference,
  Subscript,
  NonLocal,
  Reference,
  Capture,
  NotLvalue,
  UnionMember,
  Binding,
  Call,
  VirtualBase,
};
} // namespace

/// Whether the record \p RD has a destructor the user wrote, so that its
/// subobjects can't be relocated or dropped one at a time: the destructor
/// expects all of them.
static bool hasUserProvidedDestructor(const CXXRecordDecl *RD) {
  if (!RD || !RD->hasDefinition())
    return false;
  const CXXDestructorDecl *Dtor = RD->getDefinition()->getDestructor();
  return Dtor && Dtor->isUserProvided();
}

/// Whether \p D is the variable a match expression's operand initializes:
/// an implicit decomposition without bindings of its own.
static bool isSafeCxxMatchOperandVar(const ValueDecl *D) {
  const auto *DD = dyn_cast_or_null<DecompositionDecl>(D);
  return DD && DD->isImplicit() && DD->bindings().empty();
}

bool Sema::checkSafeCxxOwnedPlace(const Expr *E, SourceLocation OpLoc,
                                  bool IsDrop) {
  auto NotOwned = [&](NotOwnedReason Why, SourceLocation Loc, auto Arg) {
    Diag(OpLoc, diag::err_safecxx_not_owned_place)
        << IsDrop << E->getSourceRange();
    Diag(Loc, diag::note_safecxx_owned_place) << (unsigned)Why << Arg;
    return false;
  };
  const Expr *Cur = E;
  while (true) {
    Cur = Cur->IgnoreParens();
    if (!Cur->isGLValue())
      return NotOwned(NotOwnedReason::NotLvalue, Cur->getExprLoc(), 0);

    if (const auto *ME = dyn_cast<MemberExpr>(Cur)) {
      const Expr *Base = ME->getBase();
      if (ME->isArrow())
        return NotOwned(NotOwnedReason::Dereference, ME->getOperatorLoc(),
                        Base->getType());
      const ValueDecl *Member = ME->getMemberDecl();
      if (isa<VarDecl>(Member))
        return NotOwned(NotOwnedReason::NonLocal, ME->getMemberLoc(), Member);
      const auto *FD = dyn_cast<FieldDecl>(Member);
      if (!FD)
        return NotOwned(NotOwnedReason::NotLvalue, ME->getMemberLoc(), 0);
      if (FD->getType()->isReferenceType())
        return NotOwned(NotOwnedReason::Reference, ME->getMemberLoc(), FD);
      // A payload is a subobject of its choice, which tracks which payload
      // it holds.
      if (FD->getParent()->isUnion() && !isSafeCxxChoicePayloadField(FD))
        return NotOwned(NotOwnedReason::UnionMember, ME->getMemberLoc(),
                        Context.getCanonicalTagType(FD->getParent()));
      if (const auto *RD = dyn_cast<CXXRecordDecl>(FD->getParent());
          hasUserProvidedDestructor(RD)) {
        Diag(OpLoc, diag::err_safecxx_rel_user_destructor)
            << IsDrop << Context.getCanonicalTagType(RD) << E->getSourceRange();
        return false;
      }
      Cur = Base;
      continue;
    }

    if (const auto *ICE = dyn_cast<ImplicitCastExpr>(Cur)) {
      CastKind CK = ICE->getCastKind();
      if (CK == CK_DerivedToBase || CK == CK_UncheckedDerivedToBase) {
        for (const CXXBaseSpecifier *Step : ICE->path())
          if (Step->isVirtual())
            return NotOwned(NotOwnedReason::VirtualBase, ICE->getExprLoc(),
                            Step->getType());
        if (hasUserProvidedDestructor(
                ICE->getSubExpr()->getType()->getAsCXXRecordDecl())) {
          Diag(OpLoc, diag::err_safecxx_rel_user_destructor)
              << IsDrop << ICE->getSubExpr()->getType().getUnqualifiedType()
              << E->getSourceRange();
          return false;
        }
        Cur = ICE->getSubExpr();
        continue;
      }
      if (CK == CK_NoOp) {
        Cur = ICE->getSubExpr();
        continue;
      }
    }

    if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(Cur)) {
      // An element of an array at a constant index within its bounds is a
      // subobject like a member; any other subscript may name any element.
      if (safecxx::mir::constantArrayIndex(Context, ASE)) {
        Cur = cast<ImplicitCastExpr>(ASE->getBase()->IgnoreParens())
                  ->getSubExpr();
        continue;
      }
      return NotOwned(NotOwnedReason::Subscript, ASE->getExprLoc(),
                      ASE->getBase()->IgnoreParenImpCasts()->getType());
    }

    if (const auto *UO = dyn_cast<UnaryOperator>(Cur);
        UO && UO->getOpcode() == UO_Deref)
      return NotOwned(NotOwnedReason::Dereference, UO->getOperatorLoc(),
                      UO->getSubExpr()->getType());

    // A place that a slice pattern names is part of the array or slice.
    if (const auto *CE = dyn_cast<CallExpr>(Cur);
        CE && safecxx::mir::isSlicePatternPlace(CE)) {
      Cur = CE->getArg(0);
      continue;
    }

    if (isa<CallExpr>(Cur))
      return NotOwned(NotOwnedReason::Call, Cur->getExprLoc(),
                      cast<CallExpr>(Cur)->getCallReturnType(Context));

    if (const auto *DRE = dyn_cast<DeclRefExpr>(Cur)) {
      const ValueDecl *D = DRE->getDecl();
      // A match binding names a payload of the match's operand (unless it
      // is an or-pattern's, which names whichever branch's matched), and
      // the operand variable names the place its initializer does.
      if (const auto *BD = dyn_cast<BindingDecl>(D)) {
        const Expr *Binding = BD->getBinding();
        if (!Binding || !isSafeCxxMatchOperandVar(BD->getDecomposedDecl()) ||
            isa<ConditionalOperator>(Binding))
          return NotOwned(NotOwnedReason::Binding, DRE->getLocation(), D);
        Cur = Binding;
        continue;
      }
      const auto *VD = dyn_cast<VarDecl>(D);
      if (!VD)
        return NotOwned(NotOwnedReason::NotLvalue, DRE->getLocation(), 0);
      if (isSafeCxxMatchOperandVar(VD) && VD->getInit()) {
        // A prvalue operand ('match(rel o)', 'match(f())') is materialized
        // in a temporary that the match owns, as in Circle.
        if (isa<MaterializeTemporaryExpr>(VD->getInit()->IgnoreParens()))
          return true;
        Cur = VD->getInit();
        continue;
      }
      if (VD->getType()->isReferenceType())
        return NotOwned(NotOwnedReason::Reference, DRE->getLocation(), VD);
      if (!VD->hasLocalStorage())
        return NotOwned(NotOwnedReason::NonLocal, VD->getLocation(), VD);
      if (DRE->refersToEnclosingVariableOrCapture())
        return NotOwned(NotOwnedReason::Capture, DRE->getLocation(), VD);
      return true;
    }
    return NotOwned(NotOwnedReason::NotLvalue, Cur->getExprLoc(), 0);
  }
}

bool Sema::markSafeCxxCallerDestroyedParamMove(Expr *E, SourceLocation Loc) {
  // A by-value parameter whose caller destroys it (its class was completed
  // without safety) can't be relocated out of: the caller would destroy it
  // again. CodeGen moves from it instead
  // (CodeGenFunction::getSafeCxxCallerDestroyedParamMove), with the class's
  // move constructor, which is used here.
  const auto *DRE = dyn_cast<DeclRefExpr>(E->IgnoreParens());
  const auto *PVD = DRE ? dyn_cast<ParmVarDecl>(DRE->getDecl()) : nullptr;
  if (!PVD || PVD->getType()->isReferenceType() ||
      PVD->getType()->isDependentType())
    return false;
  auto *RD = PVD->getType()->getAsCXXRecordDecl();
  if (!RD || !RD->hasDefinition())
    return false;
  RD = RD->getDefinition();
  if (RD->isParamDestroyedInCallee() || !RD->hasNonTrivialDestructor() ||
      QualType(Context.getCanonicalTagType(RD))
          .isTriviallyCopyableType(Context))
    return false;
  CXXConstructorDecl *Move = LookupMovingConstructor(RD, 0);
  if (!Move || !Move->isMoveConstructor() || Move->isDeleted() ||
      Move->getNumParams() != 1)
    return false;
  MarkFunctionReferenced(Loc, Move);
  return true;
}

ExprResult Sema::BuildSafeCxxRelocation(SourceLocation OpLoc, Expr *E,
                                        bool IsDrop) {
  UnaryOperatorKind Opc = IsDrop ? UO_Drp : UO_Rel;
  if (E->hasPlaceholderType()) {
    ExprResult R = CheckPlaceholderExpr(E);
    if (R.isInvalid())
      return ExprError();
    E = R.get();
  }
  if (E->isTypeDependent())
    return UnaryOperator::Create(
        Context, E, Opc, IsDrop ? Context.VoidTy : Context.DependentTy,
        VK_PRValue, OK_Ordinary, OpLoc,
        /*CanOverflow=*/false, CurFPFeatureOverrides());
  if (!checkSafeCxxOwnedPlace(E, OpLoc, IsDrop))
    return ExprError();
  bool MovedFrom = markSafeCxxCallerDestroyedParamMove(E, OpLoc);

  QualType T = E->getType();
  if (IsDrop)
    return UnaryOperator::Create(Context, E, Opc, Context.VoidTy, VK_PRValue,
                                 OK_Ordinary, OpLoc, /*CanOverflow=*/false,
                                 CurFPFeatureOverrides());
  if (T->isArrayType())
    return ExprError(Diag(OpLoc, diag::err_safecxx_rel_array)
                     << T << E->getSourceRange());
  const Decl *Pinned = nullptr;
  // A parameter that is moved from with its move constructor is not
  // relocated.
  if (!MovedFrom &&
      getSafeCxxRelocation(T, &Pinned) == SafeCxxRelocation::Deleted) {
    const CXXRecordDecl *Own =
        Context.getBaseElementType(T)->getAsCXXRecordDecl();
    if (Own && Pinned == Own->getDefinition() &&
        isSafeCxxLegacyClassForRelocation(Own->getDefinition())) {
      Diag(OpLoc, diag::err_safecxx_rel_legacy)
          << T.getUnqualifiedType() << E->getSourceRange();
      return ExprError();
    }
    Diag(OpLoc, diag::err_safecxx_rel_pinned)
        << T.getUnqualifiedType() << E->getSourceRange();
    if (const auto *FD = dyn_cast_or_null<FieldDecl>(Pinned)) {
      const CXXRecordDecl *FieldClass =
          Context.getBaseElementType(FD->getType())->getAsCXXRecordDecl();
      bool Legacy =
          FieldClass && FieldClass->hasDefinition() &&
          isSafeCxxLegacyClassForRelocation(FieldClass->getDefinition());
      Diag(FD->getLocation(), diag::note_safecxx_pinned)
          << (Legacy ? 3 : 1) << FD << FD->getType();
    } else if (const auto *RD = dyn_cast_or_null<CXXRecordDecl>(Pinned)) {
      // Point at the base specifier of the relocated class.
      SourceLocation Loc = RD->getLocation();
      if (const auto *Derived =
              Context.getBaseElementType(T)->getAsCXXRecordDecl())
        for (const CXXBaseSpecifier &B : Derived->bases())
          if (B.getType()->getAsCXXRecordDecl() == RD) {
            Loc = B.getBeginLoc();
            break;
          }
      Diag(Loc, diag::note_safecxx_pinned)
          << 2 << RD << Context.getCanonicalTagType(RD);
    } else if (Pinned)
      Diag(Pinned->getLocation(), diag::note_safecxx_pinned) << 0;
    return ExprError();
  }
  Expr *Res = UnaryOperator::Create(
      Context, E, Opc, T.getUnqualifiedType(), VK_PRValue, OK_Ordinary, OpLoc,
      /*CanOverflow=*/false, CurFPFeatureOverrides());
  // The relocated object is a temporary, destroyed at the end of the full
  // expression unless something takes it over.
  return MaybeBindToTemporary(Res);
}

/// Whether the lvalue \p E refers to an object through a reference rather
/// than by naming it: a reference variable (or one the implementation
/// declares, like a range-for's iterators), a call or cast that gives an
/// lvalue reference, or the dereference of a mutable borrow. Binding a
/// mutable reference to these needs no `mut`.
static bool isSafeCxxReferenceLvalue(const Expr *E) {
  E = E->IgnoreParens();
  while (const auto *ICE = dyn_cast<ImplicitCastExpr>(E)) {
    if (!ICE->isGLValue())
      break;
    E = ICE->getSubExpr()->IgnoreParens();
  }
  if (const auto *DRE = dyn_cast<DeclRefExpr>(E)) {
    const ValueDecl *D = DRE->getDecl();
    if (const auto *VD = dyn_cast<VarDecl>(D))
      return VD->getType()->isReferenceType() || VD->isImplicit();
    return !isa<BindingDecl>(D);
  }
  // A call or cast giving a reference, or an object the implementation
  // introduces (a coroutine's awaiter).
  if (isa<CallExpr, ExplicitCastExpr, OpaqueValueExpr>(E))
    return true;
  if (const auto *UO = dyn_cast<UnaryOperator>(E);
      UO && UO->getOpcode() == UO_Deref) {
    if (const auto *BT = UO->getSubExpr()->getType()->getAs<BorrowType>())
      return !BT->isShared();
    // '*this' in a non-const member function, which holds mutable access to
    // its object as a 'self^' parameter would.
    if (isa<CXXThisExpr>(UO->getSubExpr()->IgnoreParenImpCasts()))
      return true;
    // The element a range-for's iterator points to.
    if (const auto *DRE =
            dyn_cast<DeclRefExpr>(UO->getSubExpr()->IgnoreParenImpCasts()))
      if (const auto *VD = dyn_cast<VarDecl>(DRE->getDecl()))
        return VD->isImplicit();
  }
  return false;
}

void Sema::SetSafeCxxTrivial(Decl *D, SourceLocation Loc) {
  auto *FD = dyn_cast_or_null<FunctionDecl>(D);
  if (!FD ||
      !(isa<CXXDestructorDecl>(FD) || FD->getOverloadedOperator() == OO_Rel)) {
    Diag(Loc, diag::err_safecxx_trivial_spec);
    return;
  }
  if (!FD->hasAttr<SafeCxxSpecialDefinitionAttr>())
    FD->addAttr(SafeCxxSpecialDefinitionAttr::CreateImplicit(
        Context, SafeCxxSpecialDefinitionAttr::Trivial, Loc));
  // A trivial destructor is never called, so the members aren't destroyed
  // either; the class becomes trivially destructible when the destructor
  // is selected.
  if (isa<CXXDestructorDecl>(FD)) {
    FD->setTrivial(true);
    FD->setTrivialForCall(true);
  }
}

/// Gives \p FD a noexcept specification when it has none (or only a
/// destructor's implicit one), and the 'safe' specifier when \p Safe is set.
/// A written potentially-throwing specification is an error; a dependent
/// or not yet instantiated one is checked on instantiation.
static void makeSafeCxxNoexcept(Sema &S, FunctionDecl *FD, bool IsDestructor,
                                bool Safe) {
  const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
  if (!FPT)
    return;
  // A member of a class template specialization gets its exception
  // specification instantiated on demand; it is needed now.
  if (FPT->getExceptionSpecType() == EST_Uninstantiated) {
    S.ResolveExceptionSpec(FD->getLocation(), FPT);
    FPT = FD->getType()->getAs<FunctionProtoType>();
  }
  FunctionProtoType::ExtProtoInfo EPI = FPT->getExtProtoInfo();
  switch (EPI.ExceptionSpec.Type) {
  case EST_None:
  case EST_Unevaluated:
    EPI.ExceptionSpec = FunctionProtoType::ExceptionSpecInfo(EST_BasicNoexcept);
    break;
  case EST_Dynamic:
  case EST_MSAny:
  case EST_NoexceptFalse:
    S.Diag(FD->getLocation(), diag::err_safecxx_special_noexcept)
        << IsDestructor;
    FD->setInvalidDecl();
    return;
  case EST_DependentNoexcept:
  case EST_Uninstantiated:
  case EST_Unparsed:
  case EST_DynamicNone:
  case EST_NoThrow:
  case EST_BasicNoexcept:
  case EST_NoexceptTrue:
    if (!Safe || EPI.Safe)
      return;
    break;
  }
  if (Safe)
    EPI.Safe = true;
  FD->setType(S.Context.getFunctionType(FPT->getReturnType(),
                                        FPT->getParamTypes(), EPI));
}

void Sema::CheckSafeCxxSpecialMember(CXXMethodDecl *MD) {
  if (MD->isInvalidDecl() || MD->getParent()->isDependentContext())
    return;
  const auto *SD = MD->getAttr<SafeCxxSpecialDefinitionAttr>();
  bool Trivial = SD && SD->getKind() == SafeCxxSpecialDefinitionAttr::Trivial;
  if (MD->getOverloadedOperator() == OO_Rel)
    makeSafeCxxNoexcept(*this, MD, /*IsDestructor=*/false, Trivial);
  else if (isa<CXXDestructorDecl>(MD) && Trivial)
    makeSafeCxxNoexcept(*this, MD, /*IsDestructor=*/true, /*Safe=*/true);
}

void Sema::CheckSafeCxxSpecialMembers(CXXRecordDecl *Record) {
  if (Record->isDependentContext() || Record->isInvalidDecl())
    return;
  // Members whose exception specification is still unparsed are left as
  // they are here and checked by actOnDelayedExceptionSpecification.
  for (CXXMethodDecl *MD : Record->methods())
    CheckSafeCxxSpecialMember(MD);
}

bool Sema::CheckSafeCxxRelocationConstructor(FunctionDecl *FD) {
  const auto *MD = dyn_cast<CXXMethodDecl>(FD);
  bool Valid = MD && !MD->isStatic() && !MD->isExplicitObjectMemberFunction() &&
               FD->getNumParams() == 1 && !FD->isVariadic() &&
               FD->getReturnType()->isVoidType();
  if (Valid) {
    QualType Param = FD->getParamDecl(0)->getType();
    Valid = Param->isDependentType() ||
            (!Param->isReferenceType() && !Param.hasQualifiers() &&
             Context.hasSameType(Param,
                                 Context.getCanonicalTagType(MD->getParent())));
  }
  if (!Valid) {
    Diag(FD->getLocation(), diag::err_safecxx_operator_rel_decl);
    FD->setInvalidDecl();
    return true;
  }
  return false;
}

bool Sema::isSafeCxxLegacyClassForRelocation(const CXXRecordDecl *RD) const {
  // Closures, and the tuples and arrays the implementation declares, have
  // no definition of their own to be legacy; their members are looked at.
  if (RD->isImplicit() || RD->isLambda() || RD->getLocation().isInvalid())
    return false;
  if (const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD);
      Spec && Spec->getSpecializedTemplate()->isImplicit())
    return false;
  return !isSafeCxxSafetyOn(RD->getLocation()) && !RD->isTriviallyCopyable();
}

Sema::SafeCxxRelocation Sema::getSafeCxxRelocation(QualType T,
                                                   const Decl **Pinned) {
  T = Context.getBaseElementType(T);
  const auto *RD = T->getAsCXXRecordDecl();
  // An 'unsafe'-qualified object is relocated as bytes on its author's word.
  // An invalid class, which may contain itself, already has its error.
  if (!RD || !RD->hasDefinition() || T->isDependentType() ||
      isUnsafeQualified(T) || RD->getDefinition()->isInvalidDecl())
    return SafeCxxRelocation::Trivial;
  RD = RD->getDefinition();
  if (isSafeCxxLegacyClassForRelocation(RD)) {
    if (Pinned)
      *Pinned = RD;
    return SafeCxxRelocation::Deleted;
  }

  // A declared relocation constructor decides, unless it is defaulted.
  DeclarationName Name = Context.DeclarationNames.getCXXOperatorName(OO_Rel);
  for (NamedDecl *ND : RD->lookup(Name)) {
    const auto *FD = dyn_cast<FunctionDecl>(ND);
    if (!FD || FD->isInvalidDecl())
      continue;
    if (FD->isDeleted()) {
      if (Pinned)
        *Pinned = FD;
      return SafeCxxRelocation::Deleted;
    }
    const auto *SD = FD->getAttr<SafeCxxSpecialDefinitionAttr>();
    if (!SD)
      return SafeCxxRelocation::UserDefined;
    if (SD->getKind() == SafeCxxSpecialDefinitionAttr::Trivial)
      return SafeCxxRelocation::Trivial;
    break;
  }

  // A defaulted or implicit relocation constructor relocates the
  // subobjects, so it is deleted when one of them is pinned.
  for (const CXXBaseSpecifier &BS : RD->bases())
    if (getSafeCxxRelocation(BS.getType()) == SafeCxxRelocation::Deleted) {
      if (Pinned)
        *Pinned = BS.getType()->getAsCXXRecordDecl();
      return SafeCxxRelocation::Deleted;
    }
  for (const FieldDecl *F : RD->fields())
    if (!F->isSafeCxxPhantomData() &&
        getSafeCxxRelocation(F->getType()) == SafeCxxRelocation::Deleted) {
      if (Pinned)
        *Pinned = F;
      return SafeCxxRelocation::Deleted;
    }

  // As in Circle 226, everything else is relocated by copying its bytes,
  // whatever its copy and move constructors: no constructor runs, and the
  // source is not destroyed.
  return SafeCxxRelocation::Trivial;
}

bool Sema::hasSafeCxxUserRelocation(QualType T) {
  T = Context.getBaseElementType(T);
  const auto *RD = T->getAsCXXRecordDecl();
  // An invalid class, which may contain itself, already has its error.
  if (!RD || !RD->hasDefinition() || T->isDependentType() ||
      isUnsafeQualified(T) || RD->getDefinition()->isInvalidDecl())
    return false;
  RD = RD->getDefinition();
  DeclarationName Name = Context.DeclarationNames.getCXXOperatorName(OO_Rel);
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

ExprResult Sema::BuildSafeCxxCopy(SourceLocation OpLoc, Expr *E) {
  if (E->hasPlaceholderType()) {
    ExprResult R = CheckPlaceholderExpr(E);
    if (R.isInvalid())
      return ExprError();
    E = R.get();
  }
  Expr *Copy = E;
  if (!E->isTypeDependent()) {
    llvm::SaveAndRestore Allow(SafeCxxAllowImplicitCopy, true);
    ExprResult R =
        PerformCopyInitialization(InitializedEntity::InitializeTemporary(
                                      E->getType().getUnqualifiedType()),
                                  OpLoc, E);
    if (R.isInvalid())
      return ExprError();
    Copy = R.get();
  }
  auto *PE = new (Context) ParenExpr(OpLoc, E->getEndLoc(), Copy);
  PE->setSafeCxxCpy();
  return PE;
}

void Sema::noteSafeCxxAddressForBorrow(const Expr *E, QualType ToType) {
  if (!E || ToType.isNull())
    return;
  const auto *BT = ToType.getNonReferenceType()->getAs<BorrowType>();
  const auto *UO = dyn_cast<UnaryOperator>(E->IgnoreParenImpCasts());
  if (!BT || !UO || UO->getOpcode() != UO_AddrOf ||
      UO->getOperatorLoc().isMacroID())
    return;
  QualType From = UO->getSubExpr()->getType();
  QualType To = BT->getPointeeType();
  if (!Context.hasSameUnqualifiedType(From, To))
    return;
  // A shared borrow is formed from an lvalue implicitly; a mutable one is
  // written '^x' and needs a mutable object.
  bool Mutable = !To.isConstQualified();
  if (Mutable && From.isConstQualified())
    return;
  SourceLocation Op = UO->getOperatorLoc();
  Diag(Op, diag::note_safecxx_address_for_borrow)
      << Mutable
      << (Mutable ? FixItHint::CreateReplacement(Op, "^")
                  : FixItHint::CreateRemoval(Op));
}

void Sema::noteSafeCxxConstOverload(const Expr *E) {
  if (!E || !getLangOpts().CPlusPlus)
    return;
  E = E->IgnoreParenImpCasts();
  // Look through the expressions whose value carries the call's: both arms
  // of a conditional, '&' and '*', and a member of the call's result.
  if (const auto *CO = dyn_cast<AbstractConditionalOperator>(E)) {
    noteSafeCxxConstOverload(CO->getTrueExpr());
    noteSafeCxxConstOverload(CO->getFalseExpr());
    return;
  }
  if (const auto *UO = dyn_cast<UnaryOperator>(E)) {
    if (UO->getOpcode() == UO_AddrOf || UO->getOpcode() == UO_Deref)
      noteSafeCxxConstOverload(UO->getSubExpr());
    return;
  }
  if (const auto *ME = dyn_cast<MemberExpr>(E)) {
    noteSafeCxxConstOverload(ME->getBase());
    return;
  }
  const CXXMethodDecl *MD = nullptr;
  const Expr *Obj = nullptr;
  if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(E)) {
    MD = MCE->getMethodDecl();
    Obj = MCE->getImplicitObjectArgument();
  } else if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(E)) {
    MD = dyn_cast_or_null<CXXMethodDecl>(OCE->getDirectCallee());
    if (OCE->getNumArgs() > 0)
      Obj = OCE->getArg(0);
  }
  if (!MD || !Obj || !MD->isConst() || MD->isExplicitObjectMemberFunction())
    return;
  // 'this' is mutable in a non-const member function without 'mut'.
  if (isa<CXXThisExpr>(Obj->IgnoreParenImpCasts()) ||
      Obj->isInSafeCxxMutContext() ||
      !PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                  E->getExprLoc()))
    return;
  bool HasNonConst = false;
  for (const NamedDecl *ND : MD->getParent()->lookup(MD->getDeclName())) {
    const auto *Other = dyn_cast<CXXMethodDecl>(ND->getUnderlyingDecl());
    if (!Other || Other == MD || Other->isConst() || Other->isStatic() ||
        Other->getNumParams() != MD->getNumParams())
      continue;
    bool SameParams = true;
    for (unsigned I = 0, N = MD->getNumParams(); I != N && SameParams; ++I)
      SameParams = Context.hasSameType(Other->getParamDecl(I)->getType(),
                                       MD->getParamDecl(I)->getType());
    if (SameParams) {
      HasNonConst = true;
      break;
    }
  }
  if (HasNonConst)
    Diag(E->getBeginLoc(), diag::note_safecxx_const_overload)
        << MD << safeCxxPrefixFixIts(E, "mut");
}

SmallVector<FixItHint, 2> Sema::safeCxxPrefixFixIts(const Expr *E,
                                                    StringRef Keyword) {
  SmallVector<FixItHint, 2> Fixes;
  SourceLocation Begin = E->getBeginLoc();
  if (Begin.isInvalid() || !SafeCxxPrefixFixItLocs.insert(Begin).second)
    return Fixes;
  const Expr *Inner = E->IgnoreImplicit()->IgnoreParens();
  bool Infix = isa<BinaryOperator, AbstractConditionalOperator>(Inner);
  if (const auto *Op = dyn_cast<CXXOperatorCallExpr>(Inner))
    Infix = Op->isInfixBinaryOp();
  if (!Infix) {
    Fixes.push_back(FixItHint::CreateInsertion(Begin, (Keyword + " ").str()));
    return Fixes;
  }
  SourceLocation End = Lexer::getLocForEndOfToken(
      E->getEndLoc(), 0, getSourceManager(), getLangOpts());
  if (End.isInvalid())
    return Fixes;
  Fixes.push_back(FixItHint::CreateInsertion(Begin, (Keyword + " (").str()));
  Fixes.push_back(FixItHint::CreateInsertion(End, ")"));
  return Fixes;
}

bool Sema::isSafeCxxImplicitCopyRestricted(const CXXMethodDecl *Fn,
                                           const Expr *Arg,
                                           SourceLocation Loc) {
  if (SafeCxxAllowImplicitCopy || !Fn || !Arg || !Arg->isLValue())
    return false;
  // A copy constructor is 'X(const X&)' or, in Safe C++, 'X(const X^)'.
  auto IsBorrowCopyCtor = [&](const CXXConstructorDecl *C) {
    if (!C->hasOneParamOrDefaultArgs() || C->getPrimaryTemplate() ||
        C->getDescribedFunctionTemplate())
      return false;
    const auto *B = C->getParamDecl(0)->getType()->getAs<BorrowType>();
    return B && Context.hasSameUnqualifiedType(
                    B->getPointeeType(),
                    Context.getCanonicalTagType(C->getParent()));
  };
  const auto *Ctor = dyn_cast<CXXConstructorDecl>(Fn);
  if (Ctor ? !Ctor->isCopyConstructor() && !IsBorrowCopyCtor(Ctor)
           : !Fn->isCopyAssignmentOperator())
    return false;
  if (!PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety, Loc))
    return false;
  // Type traits and overload resolution test copyability without copying,
  // and a copy made during constant evaluation (a template argument) has no
  // run-time object to relocate.
  if (isUnevaluatedContext() || isSFINAEContext() ||
      isConstantEvaluatedContext())
    return false;
  // The members copied by an implicit or defaulted copy constructor or
  // assignment operator are copies the user didn't write.
  if (const auto *FD = dyn_cast_or_null<FunctionDecl>(CurContext);
      FD && (FD->isImplicit() || FD->isDefaulted()))
    return false;
  // [[safety::copy]] makes copies of the type implicit.
  const CXXRecordDecl *RD = Fn->getParent();
  if (RD->hasAttr<SafeCxxCopyAttr>())
    return false;
  return !QualType(Context.getCanonicalTagType(RD))
              .isTriviallyCopyableType(Context);
}

bool Sema::isSafeCxxMutableBindingRestricted(const Expr *E) {
  if (SafeCxxAllowMutableBinding)
    return false;
  if (!getLangOpts().CPlusPlus || !E || !E->isLValue() ||
      E->getType().isConstQualified() || E->getType()->isFunctionType())
    return false;
  if (!PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                  E->getExprLoc()))
    return false;
  if (E->isInSafeCxxMutContext())
    return false;
  return !isSafeCxxReferenceLvalue(E);
}

bool Sema::isSafeCxxMutableObjectRestricted(const Expr *Base, bool IsArrow,
                                            const Expr *MemberExpr,
                                            SourceLocation Loc) {
  if (!getLangOpts().CPlusPlus ||
      !PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety, Loc))
    return false;
  if (MemberExpr && MemberExpr->isInSafeCxxMutContext())
    return false;
  // 'this' holds mutable access to its object in a non-const member
  // function, as a 'self^' parameter would.
  if (!Base || isa<CXXThisExpr>(Base->IgnoreParenImpCasts()))
    return false;
  if (Base->getType()->isBorrowType())
    return false;
  if (IsArrow) {
    if (Base->isInSafeCxxMutContext())
      return false;
    if (const auto *PT = Base->getType()->getAs<PointerType>();
        PT && PT->getPointeeType().isConstQualified())
      return false;
    // An arrow through a mutable borrow already grants mutation.
    if (const auto *ICE = dyn_cast<ImplicitCastExpr>(Base->IgnoreParens());
        ICE && ICE->getSubExpr()->getType()->isBorrowType())
      return false;
    return true;
  }
  return Base->isLValue() && isSafeCxxMutableBindingRestricted(Base);
}

Expr *Sema::getSafeCxxReferenceOperand(Expr *Init, QualType RefTo) {
  if (!getLangOpts().CPlusPlus)
    return nullptr;
  auto *UO = dyn_cast<UnaryOperator>(Init->IgnoreParens());
  if (!UO || UO->getOpcode() != UO_AddrOf || UO->isSafeCxxAddr() ||
      UO->isTypeDependent())
    return nullptr;
  if (UO->isSafeCxxConst() && !RefTo.isConstQualified())
    return nullptr;
  Expr *Operand = UO->getSubExpr();
  if (!Operand->isLValue() || Operand->refersToBitField() ||
      Operand->getType()->isFunctionType())
    return nullptr;
  if (!PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                  UO->getOperatorLoc()))
    return nullptr;
  ExprResult Marked = BuildSafeCxxMutExpr(UO->getOperatorLoc(), Operand);
  return Marked.isUsable() ? Marked.get() : nullptr;
}
