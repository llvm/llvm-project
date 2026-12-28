//===--- SemaSafeCxxMatch.cpp - Choice types and match --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements semantic analysis for the choice types, patterns and
// match expressions of Safe C++.
//
//===----------------------------------------------------------------------===//

#include "SafeCxxSemaUtils.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Sema/Initialization.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Sema.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include <deque>

using namespace clang;
using namespace clang::safecxx;

ChoiceAlternativeDecl *Sema::BuildSafeCxxChoiceAlternative(
    CXXRecordDecl *Choice, SourceLocation DefaultLoc, SourceLocation NameLoc,
    const IdentifierInfo *Name, TypeSourceInfo *Payload,
    SourceLocation RParenLoc, unsigned Index) {
  auto *Alt = ChoiceAlternativeDecl::Create(
      Context, Choice, DefaultLoc, NameLoc, Name,
      Context.getCanonicalTagType(Choice), Payload, RParenLoc, Index);
  Alt->setAccess(AS_public);

  if (!Payload)
    return Alt;
  QualType T = Payload->getType();
  if (T->isDependentType())
    return Alt;

  // The payload is an object, or a reference to one, of complete type.
  int Bad = T->isVoidType()               ? 0
            : T->isFunctionType()         ? 1
            : T->isVariablyModifiedType() ? 2
                                          : -1;
  if (Bad >= 0) {
    Diag(NameLoc, diag::err_safecxx_choice_payload_type) << Alt << Bad << T;
    Alt->setInvalidDecl();
  } else if (!T->isReferenceType() &&
             (RequireCompleteType(NameLoc, T,
                                  diag::err_safecxx_choice_payload_incomplete,
                                  Alt->getDeclName()) ||
              RequireNonAbstractType(NameLoc, T,
                                     diag::err_safecxx_choice_payload_abstract,
                                     Alt->getDeclName())))
    Alt->setInvalidDecl();
  else if (!T->isReferenceType()) {
    // A payload of a class whose definition is invalid has no layout; its
    // error is already reported.
    NamedDecl *Def = nullptr;
    Context.getBaseElementType(T)->isIncompleteType(&Def);
    if (Def && Def->isInvalidDecl())
      Alt->setInvalidDecl();
  }
  return Alt;
}

void Sema::ActOnSafeCxxChoiceAlternative(
    Scope *S, Decl *ChoiceDecl, SourceLocation DefaultLoc,
    SourceLocation NameLoc, IdentifierInfo *Name, TypeResult Payload,
    SourceLocation RParenLoc, const ParsedAttributesView &Attrs) {
  AdjustDeclIfTemplate(ChoiceDecl);
  auto *Choice = cast<CXXRecordDecl>(ChoiceDecl);

  TypeSourceInfo *PayloadTSI = nullptr;
  if (Payload.isUsable())
    GetTypeFromParser(Payload.get(), &PayloadTSI);

  ChoiceAlternativeDecl *PrevDefault = nullptr;
  unsigned Index = 0;
  for (Decl *D : Choice->decls())
    if (auto *Prev = dyn_cast<ChoiceAlternativeDecl>(D)) {
      ++Index;
      if (Prev->isDefault() && !PrevDefault)
        PrevDefault = Prev;
    }

  ChoiceAlternativeDecl *Alt = BuildSafeCxxChoiceAlternative(
      Choice, DefaultLoc, NameLoc, Name, PayloadTSI, RParenLoc, Index);
  if (Payload.isInvalid())
    Alt->setInvalidDecl();

  if (DefaultLoc.isValid()) {
    if (Payload.isUsable() || Payload.isInvalid()) {
      Diag(DefaultLoc, diag::err_safecxx_choice_default_payload);
      Alt->setInvalidDecl();
    } else if (PrevDefault) {
      Diag(DefaultLoc, diag::err_safecxx_choice_multiple_default) << Choice;
      Diag(PrevDefault->getLocation(), diag::note_safecxx_choice_default)
          << PrevDefault;
      Alt->setInvalidDecl();
    }
  }

  // An alternative is a member: its name can't be the choice's or another
  // member's. An alternative that redeclares a name is kept out of lookup.
  bool Hidden = false;
  if (Name == Choice->getIdentifier()) {
    Diag(NameLoc, diag::err_member_name_of_class) << Name;
    Hidden = true;
  } else {
    LookupResult R(*this, Name, NameLoc, LookupOrdinaryName,
                   forRedeclarationInCurContext());
    LookupQualifiedName(R, Choice);
    if (NamedDecl *Prev = R.getAsSingle<NamedDecl>()) {
      Diag(NameLoc, diag::err_redefinition) << Name;
      Diag(Prev->getLocation(), diag::note_previous_definition);
      Hidden = true;
    } else if (!R.empty()) {
      Diag(NameLoc, diag::err_redefinition) << Name;
      Hidden = true;
    }
  }

  ProcessDeclAttributeList(S, Alt, Attrs);
  if (Hidden) {
    Alt->setInvalidDecl();
    Choice->addHiddenDecl(Alt);
  } else {
    PushOnScopeChains(Alt, S);
  }
}

void Sema::ActOnSafeCxxChoiceAlternativesEnd(Decl *ChoiceDecl) {
  AdjustDeclIfTemplate(ChoiceDecl);
  auto *Choice = cast<CXXRecordDecl>(ChoiceDecl);
  if (!Choice->isDependentContext())
    BuildSafeCxxChoiceStorage(Choice);
}

void Sema::BuildSafeCxxChoiceStorage(CXXRecordDecl *Choice) {
  assert(!Choice->isDependentContext() && "dependent choice has no storage");
  SmallVector<ChoiceAlternativeDecl *, 8> Alts;
  for (Decl *D : Choice->decls())
    if (auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D))
      Alts.push_back(Alt);

  SourceLocation Loc = Choice->getLocation();
  auto AddField = [&](RecordDecl *Parent, const IdentifierInfo *Name,
                      QualType T, Expr *Init = nullptr,
                      SourceLocation FieldLoc = SourceLocation()) {
    if (FieldLoc.isInvalid())
      FieldLoc = Loc;
    auto *FD = FieldDecl::Create(Context, Parent, FieldLoc, FieldLoc, Name, T,
                                 Context.getTrivialTypeSourceInfo(T, FieldLoc),
                                 /*BW=*/nullptr, /*Mutable=*/false,
                                 Init ? ICIS_CopyInit : ICIS_NoInit);
    if (Init)
      FD->setInClassInitializer(Init);
    FD->setImplicit();
    // The choice's members are private. The union's members are public, so
    // the choice's special members can reach them; the union itself is
    // private to the choice.
    FD->setAccess(Parent == Choice ? AS_private : AS_public);
    Parent->addDecl(FD);
    return FD;
  };

  // The tag holds the index of the active alternative. The names below
  // contain a '.', so they can't be spelled in source. The default
  // constructor selects the 'default' alternative (a choice without one has
  // a deleted default constructor; see ShouldDeleteSpecialMember).
  size_t N = Alts.size();
  QualType TagTy = N <= 0x100     ? Context.UnsignedCharTy
                   : N <= 0x10000 ? Context.UnsignedShortTy
                                  : Context.UnsignedIntTy;
  Expr *TagInit = nullptr;
  for (ChoiceAlternativeDecl *Alt : Alts)
    if (Alt->isDefault() && !Alt->isInvalidDecl()) {
      llvm::APInt Index(Context.getIntWidth(TagTy), Alt->getIndex());
      TagInit = IntegerLiteral::Create(Context, Index, TagTy, Loc);
      break;
    }

  // As in Circle 226, a choice of one alternative without a payload and one
  // whose payload is a [[safety::niche_zero]] class keeps its tag in the
  // payload's first pointer-sized word, zero for the alternative without a
  // payload. The tag is still a member for Sema and the analyses; it has no
  // storage, and CodeGen maps its loads and stores onto that word.
  bool Niche = false;
  if (N == 2 && llvm::none_of(Alts, [](ChoiceAlternativeDecl *Alt) {
        return Alt->isInvalidDecl();
      })) {
    ChoiceAlternativeDecl *Payload = Alts[0]->hasPayload() ? Alts[0] : Alts[1];
    ChoiceAlternativeDecl *Empty = Payload == Alts[0] ? Alts[1] : Alts[0];
    QualType T = Payload->getPayloadType();
    if (!Empty->hasPayload() && Payload->hasPayload() &&
        !T->isReferenceType() && isCompleteType(Loc, T)) {
      const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
      Niche = RD && RD->hasAttr<SafeCxxNicheZeroAttr>() &&
              Context.getTypeSize(T) >= Context.getTypeSize(Context.VoidPtrTy);
    }
  }
  AddField(Choice, &Context.Idents.get(Niche ? "choice.niche" : "choice.tag"),
           TagTy, TagInit);

  if (llvm::none_of(Alts, [](ChoiceAlternativeDecl *Alt) {
        return Alt->hasPayload() && !Alt->isInvalidDecl();
      }))
    return;

  auto *Storage =
      CXXRecordDecl::Create(Context, TagTypeKind::Union, Choice, Loc, Loc,
                            &Context.Idents.get("choice.union"));
  Storage->setImplicit();
  Storage->setAccess(AS_private);
  Storage->startDefinition();
  Choice->addDecl(Storage);
  SmallVector<Decl *, 8> StorageFields;
  for (ChoiceAlternativeDecl *Alt : Alts) {
    if (!Alt->hasPayload() || Alt->isInvalidDecl())
      continue;
    // A union can't have a reference member; a reference payload is stored
    // as a pointer. The payload's cv-qualifiers belong to the alternative,
    // not to the storage, which the choice's own members initialize.
    QualType T = Alt->getPayloadType();
    if (T->isReferenceType()) {
      T = Context.getPointerType(T.getNonReferenceType());
    } else {
      Qualifiers Quals;
      T = Context.getUnqualifiedArrayType(T, Quals);
    }
    FieldDecl *FD = AddField(Storage, Alt->getIdentifier(), T,
                             /*Init=*/nullptr, Alt->getLocation());
    Alt->setStorageField(FD);
    StorageFields.push_back(FD);
  }
  // ActOnFields declares the union's implicit special members, which
  // CheckCompletedCXXClass needs.
  ActOnFields(/*S=*/nullptr, Loc, Storage, StorageFields, Loc, Loc,
              ParsedAttributesView());
  CheckCompletedCXXClass(/*S=*/nullptr, Storage);

  AddField(Choice, &Context.Idents.get("choice.storage"),
           Context.getCanonicalTagType(Storage));
}

ExprResult
Sema::BuildSafeCxxChoiceExpr(ChoiceAlternativeDecl *Alt, IdentifierInfo *Name,
                             SourceLocation BeginLoc, SourceLocation NameLoc,
                             bool Implicit, SourceLocation LParenLoc,
                             MultiExprArg Args, SourceLocation RParenLoc) {
  if (Alt->isInvalidDecl())
    return ExprError();
  CXXRecordDecl *Choice = Alt->getParent();
  QualType ChoiceTy = Context.getCanonicalTagType(Choice);

  // In a template the payload is initialized when the template is
  // instantiated.
  if (ChoiceTy->isDependentType() || CurContext->isDependentContext() ||
      Expr::hasAnyTypeDependentArguments(Args))
    return SafeCxxChoiceExpr::Create(Context, ChoiceTy, Alt, Name, BeginLoc,
                                     NameLoc, Implicit, LParenLoc, Args,
                                     RParenLoc, /*ArgsAsWritten=*/true);

  if (!Alt->hasPayload()) {
    if (!Args.empty()) {
      Diag(Args.front()->getBeginLoc(), diag::err_safecxx_choice_no_payload)
          << Alt;
      return ExprError();
    }
    return SafeCxxChoiceExpr::Create(Context, ChoiceTy, Alt, Name, BeginLoc,
                                     NameLoc, Implicit, LParenLoc, {},
                                     RParenLoc, /*ArgsAsWritten=*/false);
  }

  // The payload is direct-list-initialized from the arguments, so narrowing
  // is an error and '.a()' value-initializes it. A single '.b(args)'
  // argument is resolved against a choice payload first.
  QualType PayloadTy = Alt->getPayloadType();
  SmallVector<Expr *, 4> Inits(Args.begin(), Args.end());
  if (Inits.size() == 1)
    if (auto *Inner = dyn_cast<SafeCxxChoiceExpr>(Inits[0]->IgnoreParens());
        Inner && !Inner->getAlternative() &&
        Inner->getType()->isPlaceholderType()) {
      ExprResult Resolved =
          ResolveSafeCxxChoiceExpr(Inner, PayloadTy, /*Diagnose=*/true);
      if (Resolved.isInvalid())
        return ExprError();
      Inits[0] = Resolved.get();
    }
  SourceLocation ListBegin = LParenLoc.isValid() ? LParenLoc : NameLoc;
  SourceLocation ListEnd = RParenLoc.isValid() ? RParenLoc : NameLoc;
  Expr *List = new (Context) InitListExpr(Context, ListBegin, Inits, ListEnd,
                                          /*isExplicit=*/true);
  List->setType(Context.VoidTy);
  InitializedEntity Entity = InitializedEntity::InitializeTemporary(
      Context, Context.getTrivialTypeSourceInfo(PayloadTy, NameLoc));
  InitializationKind Kind =
      InitializationKind::CreateDirectList(NameLoc, ListBegin, ListEnd);
  InitializationSequence Seq(*this, Entity, Kind, List);
  ExprResult Payload = Seq.Perform(*this, Entity, Kind, List);
  if (Payload.isInvalid())
    return ExprError();

  Expr *E =
      SafeCxxChoiceExpr::Create(Context, ChoiceTy, Alt, Name, BeginLoc, NameLoc,
                                Implicit, LParenLoc, {Payload.get()}, RParenLoc,
                                /*ArgsAsWritten=*/false);
  return MaybeBindToTemporary(E);
}

ExprResult Sema::ActOnSafeCxxChoiceDotExpr(
    SourceLocation DotLoc, IdentifierInfo *Name, SourceLocation NameLoc,
    SourceLocation LParenLoc, MultiExprArg Args, SourceLocation RParenLoc) {
  // In a template the choice type may be dependent, so the expression is
  // resolved when the template is instantiated.
  QualType Ty = CurContext->isDependentContext() ||
                        Expr::hasAnyTypeDependentArguments(Args)
                    ? Context.DependentTy
                    : Context.SafeCxxChoiceAlternativeTy;
  return SafeCxxChoiceExpr::Create(Context, Ty, /*Alt=*/nullptr, Name, DotLoc,
                                   NameLoc, /*Implicit=*/true, LParenLoc, Args,
                                   RParenLoc, /*ArgsAsWritten=*/true);
}

ExprResult Sema::ResolveSafeCxxChoiceExpr(SafeCxxChoiceExpr *E, QualType Target,
                                          bool Diagnose) {
  assert(!E->getAlternative() && "choice expression already resolved");
  QualType T = Target.getNonReferenceType().getUnqualifiedType();
  CXXRecordDecl *Choice = T->getAsCXXRecordDecl();
  if (!Choice || !Choice->isChoice()) {
    if (Diagnose)
      Diag(E->getNameLoc(), diag::err_safecxx_choice_dot_not_choice)
          << E->getName()->getName() << Target;
    return ExprError();
  }
  if (Diagnose
          ? RequireCompleteType(E->getNameLoc(), T, diag::err_incomplete_type)
          : !isCompleteType(E->getNameLoc(), T))
    return ExprError();

  Choice = Choice->getDefinition();
  ChoiceAlternativeDecl *Alt = nullptr;
  for (Decl *D : Choice->decls())
    if (auto *A = dyn_cast<ChoiceAlternativeDecl>(D);
        A && A->getIdentifier() == E->getName()) {
      Alt = A;
      break;
    }
  if (!Alt) {
    if (Diagnose)
      Diag(E->getNameLoc(), diag::err_safecxx_choice_not_alternative)
          << E->getName() << T;
    return ExprError();
  }

  SmallVector<Expr *, 4> Args(E->getSubExprs());
  return BuildSafeCxxChoiceExpr(Alt, E->getName(), E->getBeginLoc(),
                                E->getNameLoc(), /*Implicit=*/true,
                                E->getLParenLoc(), Args, E->getRParenLoc());
}

void Sema::diagnoseUnresolvedSafeCxxChoiceAlternative(Expr *E) {
  Expr *Inner = E->IgnoreParens();
  if (auto *DRE = dyn_cast<DeclRefExpr>(Inner))
    if (auto *Alt = dyn_cast<ChoiceAlternativeDecl>(DRE->getDecl())) {
      Diag(DRE->getLocation(), diag::err_safecxx_choice_alternative_uncalled)
          << Alt << Context.getCanonicalTagType(Alt->getParent())
          << FixItHint::CreateInsertion(getLocForEndOfToken(DRE->getEndLoc()),
                                        "()");
      return;
    }
  auto *Choice = cast<SafeCxxChoiceExpr>(Inner);
  Diag(Choice->getNameLoc(), diag::err_safecxx_choice_dot_no_type)
      << Choice->getName()->getName();
}

//===----------------------------------------------------------------------===//
// match expressions
//===----------------------------------------------------------------------===//

StmtResult Sema::ActOnSafeCxxMatchOperand(SourceLocation MatchLoc,
                                          Expr *Operand) {
  // The variable's type is dependent until the operand's is known; its
  // initializer is then the operand as written.
  if (Operand->isTypeDependent()) {
    auto *Var = DecompositionDecl::Create(
        Context, CurContext, MatchLoc, MatchLoc, MatchLoc, Context.DependentTy,
        Context.getTrivialTypeSourceInfo(Context.DependentTy, MatchLoc),
        SC_None, {});
    Var->setImplicit();
    Var->setInit(Operand);
    return new (Context) DeclStmt(DeclGroupRef(Var), MatchLoc, MatchLoc);
  }

  ExprResult Checked = CheckPlaceholderExpr(Operand);
  if (Checked.isInvalid())
    return StmtError();
  Operand = Checked.get();
  QualType T = Operand->getType();
  if (T->isVoidType()) {
    Diag(Operand->getExprLoc(), diag::err_reference_to_void)
        << Operand->getSourceRange();
    return StmtError();
  }
  if (T->isPointerType()) {
    Diag(Operand->getExprLoc(), diag::err_safecxx_match_pointer_operand)
        << T << Operand->getSourceRange();
    return StmtError();
  }

  // A bit-field can't be bound to a reference; its value is matched.
  if (Operand->refersToBitField()) {
    Checked = DefaultLvalueConversion(Operand);
    if (Checked.isInvalid())
      return StmtError();
    Operand = Checked.get();
  }

  QualType VarTy;
  if (Operand->isLValue()) {
    // An operand that may be mutated only in the mutable context is bound
    // as if it were in it, and marked at the match: its bindings are then
    // mutable objects that, like variables, are mutated only through
    // 'mut', and its borrow and reference bindings are const
    // (SafeCxxMatchExpr::isOperandImplicitlyConst).
    if (isSafeCxxMutableBindingRestricted(Operand)) {
      ExprResult Marked = BuildSafeCxxMutExpr(MatchLoc, Operand);
      if (Marked.isInvalid())
        return StmtError();
      Operand = Marked.get();
    }
    VarTy = Context.getLValueReferenceType(T);
  } else {
    VarTy = Context.getRValueReferenceType(T);
  }
  auto *Var = DecompositionDecl::Create(
      Context, CurContext, MatchLoc, MatchLoc, MatchLoc, VarTy,
      Context.getTrivialTypeSourceInfo(VarTy, MatchLoc), SC_None, {});
  Var->setImplicit();

  InitializedEntity Entity = InitializedEntity::InitializeVariable(Var);
  InitializationKind Kind =
      InitializationKind::CreateCopy(Operand->getBeginLoc(), SourceLocation());
  InitializationSequence Seq(*this, Entity, Kind, Operand);
  ExprResult Init = Seq.Perform(*this, Entity, Kind, Operand);
  if (Init.isInvalid())
    return StmtError();
  // A temporary operand lives until the end of the full-expression, as in
  // Rust, not as long as the operand variable: binding the reference
  // extended its lifetime, so it is materialized again without that.
  if (auto *MTE = dyn_cast<MaterializeTemporaryExpr>(Init.get());
      MTE && MTE->getExtendingDecl() == Var)
    Init = CreateMaterializeTemporaryExpr(MTE->getType(), MTE->getSubExpr(),
                                          MTE->isBoundToLvalueReference());
  Var->setInit(Init.get());
  return new (Context) DeclStmt(DeclGroupRef(Var), MatchLoc, MatchLoc);
}

SafeCxxPattern *Sema::ActOnSafeCxxWildcardPattern(SourceLocation Loc) {
  return SafeCxxPattern::CreateWildcard(Context, Loc);
}

SafeCxxPattern *Sema::ActOnSafeCxxRestPattern(SourceLocation DotDotLoc) {
  return SafeCxxPattern::CreateRest(Context, DotDotLoc);
}

SafeCxxPattern *
Sema::ActOnSafeCxxBindingPattern(SafeCxxPattern::BindingMode Mode,
                                 SourceLocation ModeLoc, IdentifierInfo *Name,
                                 SourceLocation NameLoc, SourceLocation AtLoc,
                                 SafeCxxPattern *Sub) {
  return SafeCxxPattern::CreateBinding(Context, Mode, ModeLoc, Name, NameLoc,
                                       AtLoc, Sub);
}

SafeCxxPattern *Sema::ActOnSafeCxxAlternativePattern(
    SourceLocation DotLoc, IdentifierInfo *Name, SourceLocation NameLoc,
    SourceLocation LParenLoc, SafeCxxPattern *Sub, SourceLocation RParenLoc) {
  return SafeCxxPattern::CreateAlternative(Context, DotLoc, Name, NameLoc,
                                           LParenLoc, Sub, RParenLoc);
}

SafeCxxPattern *Sema::ActOnSafeCxxValuePattern(Expr *Value) {
  return SafeCxxPattern::CreateValue(Context, Value);
}

SafeCxxPattern *
Sema::ActOnSafeCxxOrPattern(ArrayRef<SafeCxxPattern *> Branches) {
  return SafeCxxPattern::CreateOr(Context, Branches);
}

SafeCxxPattern *
Sema::ActOnSafeCxxAggregatePattern(SourceLocation LSquareLoc,
                                   ArrayRef<SafeCxxPattern *> Elements,
                                   SourceLocation RSquareLoc) {
  return SafeCxxPattern::CreateAggregate(Context, LSquareLoc, Elements,
                                         RSquareLoc);
}

SafeCxxPattern *Sema::ActOnSafeCxxRangePattern(Expr *Lower,
                                               SourceLocation DotDotLoc,
                                               bool Inclusive, Expr *Upper) {
  return SafeCxxPattern::CreateRange(Context, Lower, DotDotLoc, Inclusive,
                                     Upper);
}

SafeCxxPattern *Sema::ActOnSafeCxxTypePattern(
    SourceLocation LBraceLoc, TypeSourceInfo *TInfo, SourceLocation RBraceLoc,
    SourceLocation LParenLoc, SafeCxxPattern *Sub, SourceLocation RParenLoc) {
  return SafeCxxPattern::CreateType(Context, LBraceLoc, TInfo, RBraceLoc,
                                    LParenLoc, Sub, RParenLoc);
}

/// A copy of the pattern \p P as written, unresolved. Value and range
/// expressions are shared with \p P; each copy converts them on its own.
static SafeCxxPattern *cloneSafeCxxPatternAsWritten(ASTContext &Ctx,
                                                    const SafeCxxPattern *P) {
  auto CloneSub = [&]() -> SafeCxxPattern * {
    const SafeCxxPattern *Sub = P->getSubPattern();
    return Sub ? cloneSafeCxxPatternAsWritten(Ctx, Sub) : nullptr;
  };
  auto CloneAll = [&](ArrayRef<SafeCxxPattern *> Ps) {
    SmallVector<SafeCxxPattern *, 4> Out;
    for (const SafeCxxPattern *Q : Ps)
      Out.push_back(cloneSafeCxxPatternAsWritten(Ctx, Q));
    return Out;
  };
  switch (P->getPatternKind()) {
  case SafeCxxPattern::Wildcard:
    return SafeCxxPattern::CreateWildcard(Ctx, P->getBeginLoc());
  case SafeCxxPattern::Rest:
    return SafeCxxPattern::CreateRest(Ctx, P->getBeginLoc());
  case SafeCxxPattern::Binding:
    return SafeCxxPattern::CreateBinding(
        Ctx, P->getBindingMode(),
        P->getBindingMode() == SafeCxxPattern::BindDefault ? SourceLocation()
                                                           : P->getBeginLoc(),
        P->getName(), P->getNameLoc(), P->getAtLoc(), CloneSub());
  case SafeCxxPattern::Alternative:
    return SafeCxxPattern::CreateAlternative(Ctx, P->getDotLoc(), P->getName(),
                                             P->getNameLoc(), P->getLParenLoc(),
                                             CloneSub(), P->getRParenLoc());
  case SafeCxxPattern::Value:
    return SafeCxxPattern::CreateValue(Ctx, P->getValue());
  case SafeCxxPattern::Or:
    return SafeCxxPattern::CreateOr(Ctx, CloneAll(P->getBranches()));
  case SafeCxxPattern::Aggregate:
    return SafeCxxPattern::CreateAggregate(
        Ctx, P->getLParenLoc(), CloneAll(P->getElements()), P->getRParenLoc());
  case SafeCxxPattern::Range:
    return SafeCxxPattern::CreateRange(Ctx, P->getLower(), P->getDotDotLoc(),
                                       P->isInclusive(), P->getUpper());
  case SafeCxxPattern::Type:
    return SafeCxxPattern::CreateType(
        Ctx, P->getBeginLoc(), P->getTypeSourceInfo(), P->getNameLoc(),
        P->getLParenLoc(), CloneSub(), P->getRParenLoc());
  }
  llvm_unreachable("unknown pattern kind");
}

namespace {
/// A part of the class that an aggregate pattern matches: a field (a tuple's
/// element is its field).
struct SafeCxxAggregatePart {
  FieldDecl *Field = nullptr;
  /// The part's type, with the object's cv-qualifiers; a reference field's
  /// is the type it refers to.
  QualType Type;
};

enum class SafeCxxAggregateKind {
  Aggregate,
  NotAggregate,
  HasBase,
  HasAnonymousMember
};
} // namespace

QualType safecxx::getSafeCxxFieldType(ASTContext &Ctx, QualType ObjectTy,
                                      const FieldDecl *FD) {
  QualType T = FD->getType();
  if (T->isReferenceType())
    return T.getNonReferenceType();
  Qualifiers Quals = ObjectTy.getQualifiers();
  if (FD->isMutable())
    Quals.removeConst();
  return Ctx.getQualifiedType(T, Quals);
}

/// The parts an aggregate pattern matches in an object of the complete,
/// non-dependent type \p T, which is not an array: the fields of a tuple or
/// aggregate class.
static SafeCxxAggregateKind
getSafeCxxAggregateParts(ASTContext &Ctx, QualType T,
                         SmallVectorImpl<SafeCxxAggregatePart> &Parts) {
  const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
  if (!RD || !RD->hasDefinition() || RD->isChoice() || RD->isUnion() ||
      RD->isLambda() || !RD->isAggregate())
    return SafeCxxAggregateKind::NotAggregate;
  if (RD->getNumBases())
    return SafeCxxAggregateKind::HasBase;
  for (FieldDecl *FD : RD->fields()) {
    if (FD->isUnnamedBitField() || FD->isSafeCxxPhantomData())
      continue;
    if (FD->isAnonymousStructOrUnion())
      return SafeCxxAggregateKind::HasAnonymousMember;
    Parts.push_back({FD, getSafeCxxFieldType(Ctx, T, FD)});
  }
  return SafeCxxAggregateKind::Aggregate;
}

static ChoiceAlternativeDecl *
findSafeCxxChoiceAlternative(const CXXRecordDecl *Choice,
                             const IdentifierInfo *Name) {
  for (Decl *D : Choice->decls())
    if (auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
        Alt && Alt->getIdentifier() == Name)
      return Alt;
  return nullptr;
}

/// For an lvalue \p Choice of choice type, an lvalue naming the payload of
/// \p Alt, which has the choice's cv-qualifiers unless it is a reference.
static Expr *buildSafeCxxChoicePayload(ASTContext &Ctx, Expr *Choice,
                                       ChoiceAlternativeDecl *Alt,
                                       SourceLocation Loc) {
  FieldDecl *Payload = Alt->getStorageField();
  FieldDecl *Storage = nullptr;
  for (FieldDecl *FD : Alt->getParent()->fields())
    if (FD->getType()->getAsRecordDecl() == Payload->getParent())
      Storage = FD;
  assert(Storage && "choice payload outside the choice's storage");
  Qualifiers Quals = Choice->getType().getQualifiers();
  Expr *E = MemberExpr::CreateImplicit(
      Ctx, Choice, /*IsArrow=*/false, Storage,
      Ctx.getQualifiedType(Storage->getType(), Quals), VK_LValue, OK_Ordinary);
  QualType FieldTy = Ctx.getQualifiedType(Payload->getType(), Quals);
  E = MemberExpr::CreateImplicit(Ctx, E, /*IsArrow=*/false, Payload, FieldTy,
                                 VK_LValue, OK_Ordinary);
  QualType PayloadTy = Alt->getPayloadType();
  // A reference payload is stored as a pointer.
  if (PayloadTy->isReferenceType()) {
    E = ImplicitCastExpr::Create(Ctx, FieldTy.getUnqualifiedType(),
                                 CK_LValueToRValue, E, nullptr, VK_PRValue,
                                 FPOptionsOverride());
    return UnaryOperator::Create(
        Ctx, E, UO_Deref, PayloadTy.getNonReferenceType(), VK_LValue,
        OK_Ordinary, Loc, /*CanOverflow=*/false, FPOptionsOverride());
  }
  return E;
}

/// `Subject Op Value` for an lvalue \p Subject of integral or enumeration
/// type and a comparison \p Op, compared as integers.
static Expr *buildSafeCxxCompare(ASTContext &Ctx, BinaryOperatorKind Op,
                                 Expr *Subject, llvm::APSInt Value,
                                 SourceLocation Loc) {
  QualType T = Subject->getType().getUnqualifiedType();
  QualType IntTy = T;
  if (const auto *ED = T->getAsEnumDecl())
    IntTy = ED->getIntegerType();
  if (Ctx.isPromotableIntegerType(IntTy))
    IntTy = Ctx.getPromotedIntegerType(IntTy);
  Expr *L = ImplicitCastExpr::Create(Ctx, T, CK_LValueToRValue, Subject,
                                     nullptr, VK_PRValue, FPOptionsOverride());
  if (!Ctx.hasSameType(T, IntTy))
    L = ImplicitCastExpr::Create(Ctx, IntTy, CK_IntegralCast, L, nullptr,
                                 VK_PRValue, FPOptionsOverride());
  Value = Value.extOrTrunc(Ctx.getIntWidth(IntTy));
  Expr *R = IntegerLiteral::Create(Ctx, Value, IntTy, Loc);
  return BinaryOperator::Create(Ctx, L, R, Op, Ctx.BoolTy, VK_PRValue,
                                OK_Ordinary, Loc, FPOptionsOverride());
}

/// `Subject == Value`, as buildSafeCxxCompare.
static Expr *buildSafeCxxEquals(ASTContext &Ctx, Expr *Subject,
                                llvm::APSInt Value, SourceLocation Loc) {
  return buildSafeCxxCompare(Ctx, BO_EQ, Subject, std::move(Value), Loc);
}

/// For an lvalue \p Choice of choice type, the test that \p Alt is active.
static Expr *buildSafeCxxChoiceTest(ASTContext &Ctx, Expr *Choice,
                                    ChoiceAlternativeDecl *Alt,
                                    SourceLocation Loc) {
  FieldDecl *Tag = *Alt->getParent()->field_begin();
  Expr *TagRef = MemberExpr::CreateImplicit(
      Ctx, Choice, /*IsArrow=*/false, Tag,
      Ctx.getQualifiedType(Tag->getType(), Choice->getType().getQualifiers()),
      VK_LValue, OK_Ordinary);
  return buildSafeCxxEquals(Ctx, TagRef,
                            llvm::APSInt::getUnsigned(Alt->getIndex()), Loc);
}

Expr *Sema::BuildSafeCxxChoiceTest(Expr *Choice, ChoiceAlternativeDecl *Alt,
                                   SourceLocation Loc) {
  return buildSafeCxxChoiceTest(Context, Choice, Alt, Loc);
}

Expr *Sema::BuildSafeCxxChoicePayload(Expr *Choice, ChoiceAlternativeDecl *Alt,
                                      SourceLocation Loc) {
  return buildSafeCxxChoicePayload(Context, Choice, Alt, Loc);
}

ChoiceAlternativeDecl *
Sema::getSafeCxxUnwrapAlternative(const CXXRecordDecl *Choice) {
  for (Decl *D : Choice->decls())
    if (auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
        Alt && Alt->hasAttr<SafeCxxUnwrapAttr>())
      return Alt;
  return nullptr;
}

namespace {

/// Checks the pattern of a match arm against the match's operand variable
/// and builds the expressions the arm needs: the test of the pattern and the
/// expressions its bindings are bound to.
///
/// A subobject of the operand is named by a path of steps from the operand:
/// into the payload of an alternative, a field of a class or an element of
/// an array. Expressions are built afresh for each use, so no part of the
/// AST is shared.
class SafeCxxPatternChecker {
public:
  /// A step into the payload of Alt, the field Field, or the element Index of
  /// an array or slice; or if IsRest is set, to the slice of those without the
  /// first Index and the last Last.
  struct Step {
    ChoiceAlternativeDecl *Alt = nullptr;
    FieldDecl *Field = nullptr;
    uint64_t Index = 0;
    uint64_t Last = 0;
    /// For an element of a slice: whether Index counts from the end, where 1
    /// is the last element, and the least length the pattern tested for.
    bool FromEnd = false;
    uint64_t MinLength = 0;
    bool IsRest = false;
  };
  using Path = SmallVector<Step, 2>;

private:
  Sema &S;
  ASTContext &Ctx;
  DecompositionDecl *Var;
  bool Dependent;
  /// The operand may be mutated only in the mutable context, so borrow and
  /// reference bindings are const.
  bool ImplicitConst;
  /// The step to what each element of a resolved aggregate pattern matches.
  llvm::DenseMap<const SafeCxxPattern *, SmallVector<Step, 4>> ElementSteps;

  /// How to build the expression a binding is bound to: the subobject at
  /// Subject, or, for a binding of an or-pattern, the binding in the first
  /// branch of Or that matches, each branch's being built from Branches.
  struct BindingSource {
    Path Subject;
    SafeCxxPattern *Or = nullptr;
    std::vector<BindingSource> Branches;
  };
  llvm::DenseMap<BindingDecl *, BindingSource> Sources;

  /// The mode of each binding, and where it is written (the binding's
  /// first token).
  struct ModeInfo {
    SafeCxxPattern::BindingMode Mode = SafeCxxPattern::BindDefault;
    SourceLocation Loc;
  };
  llvm::DenseMap<BindingDecl *, ModeInfo> Modes;
  /// The number of or-patterns being checked that enclose the pattern.
  unsigned OrDepth = 0;

  /// The type of a binding of mode \p Mode to an object of type \p T.
  QualType bindingType(SafeCxxPattern::BindingMode Mode, QualType T) {
    switch (Mode) {
    case SafeCxxPattern::BindDefault:
      return T;
    case SafeCxxPattern::BindReference:
      return Ctx.getLValueReferenceType(ImplicitConst ? T.withConst() : T);
    case SafeCxxPattern::BindBorrow:
      return Ctx.getBorrowType(ImplicitConst ? T.withConst() : T);
    case SafeCxxPattern::BindConstBorrow:
      return Ctx.getBorrowType(T.withConst());
    case SafeCxxPattern::BindCopy:
    case SafeCxxPattern::BindRelocate:
      return T.getUnqualifiedType();
    }
    llvm_unreachable("unknown binding mode");
  }

  /// Binds \p BD to the object \p Subject names: directly, or through a
  /// holding variable initialized from it. Returns true on error.
  bool bind(BindingDecl *BD, Expr *Subject) {
    auto [Mode, Loc] = Modes[BD];
    QualType Ty = BD->getType();
    if (!SafeCxxPattern::hasHoldingVar(Mode)) {
      if (Mode == SafeCxxPattern::BindReference && ImplicitConst &&
          !Subject->getType().isConstQualified())
        Subject = ImplicitCastExpr::Create(Ctx, Subject->getType().withConst(),
                                           CK_NoOp, Subject, nullptr, VK_LValue,
                                           FPOptionsOverride());
      BD->setBinding(Ty, Subject);
      return false;
    }
    ExprResult Init;
    switch (Mode) {
    case SafeCxxPattern::BindBorrow:
    case SafeCxxPattern::BindConstBorrow:
      Init = S.ActOnBorrowExpr(
          Loc, Mode == SafeCxxPattern::BindConstBorrow || ImplicitConst,
          Subject);
      break;
    case SafeCxxPattern::BindCopy:
      Init = S.BuildSafeCxxCopy(Loc, Subject);
      break;
    case SafeCxxPattern::BindRelocate:
      Init = S.BuildSafeCxxRelocation(Loc, Subject, /*IsDrop=*/false);
      break;
    default:
      llvm_unreachable("binding mode without a holding variable");
    }
    if (Init.isInvalid())
      return true;
    SourceLocation NameLoc = BD->getLocation();
    auto *HV =
        VarDecl::Create(Ctx, S.CurContext, Loc, NameLoc, BD->getIdentifier(),
                        Ty, Ctx.getTrivialTypeSourceInfo(Ty, NameLoc), SC_None);
    HV->setImplicit();
    S.AddInitializerToDecl(HV, Init.get(), /*DirectInit=*/false);
    if (HV->isInvalidDecl())
      return true;
    BD->setBinding(Ty, S.BuildDeclRefExpr(HV, Ty, VK_LValue, NameLoc));
    return false;
  }

public:
  SafeCxxPatternChecker(Sema &S, DecompositionDecl *Var)
      : S(S), Ctx(S.Context), Var(Var),
        Dependent(Var->getType()->isDependentType()),
        ImplicitConst(SafeCxxMatchExpr::isOperandImplicitlyConst(Var)) {}

  QualType operandType() const {
    return Dependent ? Ctx.DependentTy : Var->getType().getNonReferenceType();
  }

  /// The type of the payload of \p Alt in a choice of type \p ChoiceTy,
  /// whose cv-qualifiers it shares unless it is a reference.
  QualType payloadType(QualType ChoiceTy, const ChoiceAlternativeDecl *Alt) {
    QualType T = Alt->getPayloadType();
    if (T->isReferenceType())
      return T.getNonReferenceType();
    return Ctx.getQualifiedType(T, ChoiceTy.getQualifiers());
  }

  /// The slice type of elements of type \p ElemTy, which may be qualified.
  QualType sliceOf(QualType ElemTy) {
    return Ctx.getQualifiedType(
        Ctx.getSafeCxxSliceType(ElemTy.getUnqualifiedType()),
        ElemTy.getQualifiers());
  }

  Expr *buildSize(uint64_t Value, SourceLocation Loc) {
    QualType SizeTy = Ctx.getSizeType();
    return IntegerLiteral::Create(
        Ctx, llvm::APInt(Ctx.getTypeSize(SizeTy), Value), SizeTy, Loc);
  }

  /// An lvalue of type \p T naming the part of the array or slice \p Object
  /// that the builtin \p ID with the operands \p Operands names.
  Expr *buildPatternPlace(Builtin::ID ID, Expr *Object,
                          ArrayRef<uint64_t> Operands, QualType T,
                          SourceLocation Loc) {
    std::string Name = Ctx.BuiltinInfo.getName(ID);
    LookupResult R(S, &Ctx.Idents.get(Name), Loc, Sema::LookupOrdinaryName);
    S.LookupName(R, S.TUScope, /*AllowBuiltinCreation=*/true);
    auto *FD = R.getAsSingle<FunctionDecl>();
    assert(FD && "failed to find builtin declaration");
    Expr *Callee = S.BuildDeclRefExpr(FD, Ctx.BuiltinFnTy, VK_PRValue, Loc);
    Callee = S.ImpCastExprToType(Callee, Ctx.getPointerType(FD->getType()),
                                 CK_BuiltinFnToFnPtr)
                 .get();
    SmallVector<Expr *, 4> Args = {Object};
    for (uint64_t Operand : Operands)
      Args.push_back(buildSize(Operand, Loc));
    return CallExpr::Create(Ctx, Callee, Args, T, VK_LValue, Loc,
                            FPOptionsOverride());
  }

  /// An lvalue naming the subobject at \p P.
  Expr *buildSubject(ArrayRef<Step> P, SourceLocation Loc) {
    QualType T = operandType();
    Expr *E = S.BuildDeclRefExpr(Var, T, VK_LValue, Loc);
    for (const Step &St : P) {
      if (FieldDecl *FD = St.Field) {
        QualType FieldTy = getSafeCxxFieldType(Ctx, T, FD);
        E = MemberExpr::CreateImplicit(
            Ctx, E, /*IsArrow=*/false, FD, FieldTy, VK_LValue,
            FD->isBitField() ? OK_BitField : OK_Ordinary);
        T = FieldTy;
        continue;
      }
      if (!St.Alt) {
        // An element of '[T; N]' is an element of its field 'T[N]'.
        if (const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
            RD && isSafeCxxArrayRecord(RD)) {
          FieldDecl *Elems = *RD->field_begin();
          QualType ElemsTy = getSafeCxxFieldType(Ctx, T, Elems);
          E = MemberExpr::CreateImplicit(Ctx, E, /*IsArrow=*/false, Elems,
                                         ElemsTy, VK_LValue, OK_Ordinary);
          T = ElemsTy;
        }
        QualType ElemTy = T->isSafeCxxSliceType()
                              ? Ctx.getSafeCxxSliceElementType(T)
                              : Ctx.getAsArrayType(T)->getElementType();
        if (St.IsRest) {
          T = sliceOf(ElemTy);
          E = buildPatternPlace(Builtin::BI__slice_pattern_rest, E,
                                {St.Index, St.Last}, T, Loc);
          continue;
        }
        if (T->isSafeCxxSliceType()) {
          T = ElemTy;
          E = buildPatternPlace(Builtin::BI__slice_pattern_element, E,
                                {St.Index, St.FromEnd, St.MinLength}, T, Loc);
          continue;
        }
        Expr *Base = ImplicitCastExpr::Create(
            Ctx, Ctx.getPointerType(ElemTy), CK_ArrayToPointerDecay, E, nullptr,
            VK_PRValue, FPOptionsOverride());
        Expr *Index = buildSize(St.Index, Loc);
        E = new (Ctx) ArraySubscriptExpr(Base, Index, ElemTy, VK_LValue,
                                         OK_Ordinary, Loc);
        T = ElemTy;
        continue;
      }
      E = buildSafeCxxChoicePayload(Ctx, E, St.Alt, Loc);
      T = E->getType();
    }
    return E;
  }

  Expr *buildEquals(Expr *Subject, llvm::APSInt Value, SourceLocation Loc) {
    return buildSafeCxxEquals(Ctx, Subject, std::move(Value), Loc);
  }

  /// `L && R` or `L || R`, where a null operand is true.
  Expr *buildLogical(BinaryOperatorKind Op, Expr *L, Expr *R,
                     SourceLocation Loc) {
    return BinaryOperator::Create(Ctx, L, R, Op, Ctx.BoolTy, VK_PRValue,
                                  OK_Ordinary, Loc, FPOptionsOverride());
  }

  /// The test that the slice at \p P has as many elements as the aggregate
  /// pattern \p Pat, or with a rest pattern at least as many as the others;
  /// null if every length passes or the object at \p P isn't a slice.
  Expr *buildLengthTest(SafeCxxPattern *Pat, ArrayRef<Step> P) {
    SourceLocation Loc = Pat->getBeginLoc();
    Expr *Subject = buildSubject(P, Loc);
    if (!Subject->getType()->isSafeCxxSliceType())
      return nullptr;
    ArrayRef<SafeCxxPattern *> Elements = Pat->getElements();
    bool HasRest = llvm::any_of(
        Elements, [](SafeCxxPattern *E) { return E->isRestElement(); });
    uint64_t Length = Elements.size() - HasRest;
    if (HasRest && !Length)
      return nullptr;
    Expr *Actual = UnaryOperator::Create(
        Ctx, Subject, UO_Length, Ctx.getSizeType(), VK_PRValue, OK_Ordinary,
        Loc, /*CanOverflow=*/false, FPOptionsOverride());
    return BinaryOperator::Create(
        Ctx, Actual, buildSize(Length, Loc), HasRest ? BO_GE : BO_EQ,
        Ctx.BoolTy, VK_PRValue, OK_Ordinary, Loc, FPOptionsOverride());
  }

  /// The test that the subobject at \p P matches \p Pat, or null if any
  /// value does. A value pattern that is value-dependent matches anything
  /// until it is instantiated.
  Expr *buildTest(SafeCxxPattern *Pat, Path &P) {
    switch (Pat->getPatternKind()) {
    case SafeCxxPattern::Wildcard:
    case SafeCxxPattern::Rest:
      return nullptr;
    case SafeCxxPattern::Binding:
      if (SafeCxxPattern *Sub = Pat->getSubPattern())
        return buildTest(Sub, P);
      return nullptr;
    case SafeCxxPattern::Alternative: {
      ChoiceAlternativeDecl *Alt = Pat->getAlternative();
      SourceLocation Loc = Pat->getNameLoc();
      Expr *Test = buildSafeCxxChoiceTest(Ctx, buildSubject(P, Loc), Alt, Loc);
      if (SafeCxxPattern *Sub = Pat->getSubPattern()) {
        P.push_back({Alt});
        Expr *SubTest = buildTest(Sub, P);
        P.pop_back();
        if (SubTest)
          Test = buildLogical(BO_LAnd, Test, SubTest, Loc);
      }
      return Test;
    }
    case SafeCxxPattern::Aggregate: {
      // The test of a slice's length, then the element tests in order, as if
      // by '&&'. While the operand is dependent the pattern has no steps and
      // matches anything.
      auto It = ElementSteps.find(Pat);
      if (It == ElementSteps.end())
        return nullptr;
      Expr *Test = buildLengthTest(Pat, P);
      for (auto [Element, ElementStep] :
           llvm::zip(Pat->getElements(), It->second)) {
        P.push_back(ElementStep);
        Expr *ElementTest = buildTest(Element, P);
        P.pop_back();
        if (ElementTest)
          Test = Test ? buildLogical(BO_LAnd, Test, ElementTest,
                                     Element->getBeginLoc())
                      : ElementTest;
      }
      return Test;
    }
    case SafeCxxPattern::Value: {
      Expr *Value = Pat->getValue();
      if (Value->isValueDependent())
        return nullptr;
      return buildEquals(buildSubject(P, Value->getBeginLoc()),
                         Value->EvaluateKnownConstInt(Ctx),
                         Value->getBeginLoc());
    }
    case SafeCxxPattern::Or: {
      Expr *Test = nullptr;
      for (SafeCxxPattern *Branch : Pat->getBranches()) {
        Expr *BranchTest = buildTest(Branch, P);
        if (!BranchTest)
          return nullptr;
        Test =
            Test ? buildLogical(BO_LOr, Test, BranchTest, Branch->getBeginLoc())
                 : BranchTest;
      }
      return Test;
    }
    case SafeCxxPattern::Range: {
      // 'lo <= x && x < hi', or 'x <= hi' when the range is closed.
      Expr *Lower = Pat->getLower(), *Upper = Pat->getUpper();
      if ((Lower && Lower->isValueDependent()) ||
          (Upper && Upper->isValueDependent()))
        return nullptr;
      SourceLocation Loc = Pat->getBeginLoc();
      Expr *Test = nullptr;
      if (Lower)
        Test = buildSafeCxxCompare(Ctx, BO_GE, buildSubject(P, Loc),
                                   Lower->EvaluateKnownConstInt(Ctx), Loc);
      if (Upper) {
        Expr *UpperTest = buildSafeCxxCompare(
            Ctx, Pat->isInclusive() ? BO_LE : BO_LT, buildSubject(P, Loc),
            Upper->EvaluateKnownConstInt(Ctx), Loc);
        Test = Test ? buildLogical(BO_LAnd, Test, UpperTest, Loc) : UpperTest;
      }
      return Test;
    }
    case SafeCxxPattern::Type:
      // Unresolved while its type is dependent.
      if (SafeCxxPattern *Resolved = Pat->getResolvedPattern())
        return buildTest(Resolved, P);
      return nullptr;
    }
    llvm_unreachable("unknown pattern kind");
  }

  Expr *buildBinding(const BindingSource &Source, SourceLocation Loc) {
    if (!Source.Or)
      return buildSubject(Source.Subject, Loc);
    // b0 if branch 0 matches, else b1 if branch 1 matches, ..., else bN.
    ArrayRef<SafeCxxPattern *> Branches = Source.Or->getBranches();
    Path P = Source.Subject;
    Expr *E = nullptr;
    for (size_t I = Branches.size(); I-- > 0;) {
      Expr *Value = buildBinding(Source.Branches[I], Loc);
      Expr *Test = E ? buildTest(Branches[I], P) : nullptr;
      E = Test ? new (Ctx) ConditionalOperator(Test, Loc, Value, Loc, E,
                                               Value->getType(), VK_LValue,
                                               OK_Ordinary)
               : Value;
    }
    return E;
  }

  /// Checks \p Pat against the subobject at \p P, of type \p T, adding the
  /// bindings it declares to \p Bindings. \p IsElement is whether it is an
  /// element of an aggregate pattern, which may be a rest pattern. Returns
  /// true on error.
  bool check(SafeCxxPattern *Pat, Path &P, QualType T,
             SmallVectorImpl<BindingDecl *> &Bindings, bool IsElement = false) {
    switch (Pat->getPatternKind()) {
    case SafeCxxPattern::Wildcard:
      return false;

    case SafeCxxPattern::Rest:
      if (IsElement)
        return false;
      S.Diag(Pat->getBeginLoc(), diag::err_safecxx_match_rest_misplaced);
      return true;

    case SafeCxxPattern::Binding: {
      SafeCxxPattern::BindingMode Mode = Pat->getBindingMode();
      auto *BD = BindingDecl::Create(Ctx, S.CurContext, Pat->getNameLoc(),
                                     Pat->getName(), bindingType(Mode, T));
      BD->setDecomposedDecl(Var);
      Pat->setBindingDecl(BD);
      Modes[BD] = {Mode, Pat->getBeginLoc()};
      if (Mode == SafeCxxPattern::BindBorrow && ImplicitConst &&
          !T.isConstQualified())
        S.SafeCxxSharedMatchBindings.insert(BD);
      Bindings.push_back(BD);
      bool Invalid = false;
      if (!T->isDependentType()) {
        Sources[BD].Subject = P;
        // A binding in an or-pattern is bound by the or-pattern, once its
        // branches agree; until then it names its subobject, and a holding
        // variable is not made for it.
        Expr *Subject = buildSubject(P, Pat->getNameLoc());
        if (!OrDepth)
          Invalid = bind(BD, Subject);
        else if (!SafeCxxPattern::hasHoldingVar(Mode))
          BD->setBinding(BD->getType(), Subject);
      }
      if (SafeCxxPattern *Sub = Pat->getSubPattern())
        Invalid |= check(Sub, P, T, Bindings, IsElement && Sub->isRest());
      return Invalid;
    }

    case SafeCxxPattern::Alternative: {
      SafeCxxPattern *Sub = Pat->getSubPattern();
      if (T->isDependentType())
        return Sub && check(Sub, P, T, Bindings);
      QualType ChoiceTy = T.getUnqualifiedType();
      auto *Choice = ChoiceTy->getAsCXXRecordDecl();
      if (!Choice || !Choice->isChoice()) {
        S.Diag(Pat->getNameLoc(), diag::err_safecxx_match_not_choice)
            << Pat->getName()->getName() << T;
        return true;
      }
      if (S.RequireCompleteType(Pat->getNameLoc(), ChoiceTy,
                                diag::err_incomplete_type))
        return true;
      ChoiceAlternativeDecl *Alt =
          findSafeCxxChoiceAlternative(Choice->getDefinition(), Pat->getName());
      if (!Alt) {
        S.Diag(Pat->getNameLoc(), diag::err_safecxx_choice_not_alternative)
            << Pat->getName() << ChoiceTy;
        return true;
      }
      if (Alt->isInvalidDecl())
        return true;
      Pat->setAlternative(Alt);
      if (!Sub)
        return false;
      if (!Alt->hasPayload()) {
        S.Diag(Sub->getBeginLoc(), diag::err_safecxx_match_no_payload) << Alt;
        return true;
      }
      P.push_back({Alt});
      bool Invalid = check(Sub, P, payloadType(T, Alt), Bindings);
      P.pop_back();
      return Invalid;
    }

    case SafeCxxPattern::Aggregate: {
      ArrayRef<SafeCxxPattern *> Elements = Pat->getElements();
      size_t N = Elements.size();
      std::optional<size_t> RestAt;
      for (size_t I = 0; I != N; ++I) {
        if (!Elements[I]->isRestElement())
          continue;
        if (RestAt) {
          S.Diag(Elements[I]->getEndLoc(), diag::err_safecxx_match_rest_twice);
          return true;
        }
        RestAt = I;
      }
      bool Invalid = false;
      if (T->isDependentType()) {
        for (SafeCxxPattern *Element : Elements)
          Invalid |= check(Element, P, T, Bindings, /*IsElement=*/true);
        return Invalid;
      }
      SourceLocation Loc = Pat->getBeginLoc();
      if (T->isRecordType() &&
          S.RequireCompleteType(Loc, T, diag::err_incomplete_type))
        return true;
      SmallVector<SafeCxxAggregatePart, 4> Parts;
      QualType ElemTy;
      uint64_t Size = 0;
      bool IsSlice = T->isSafeCxxSliceType();
      bool IsArray = !IsSlice && Ctx.getSafeCxxArrayElements(T, ElemTy, Size);
      if (IsSlice) {
        ElemTy = Ctx.getSafeCxxSliceElementType(T);
        if (S.RequireCompleteType(Loc, ElemTy, diag::err_incomplete_type))
          return true;
      }
      switch (IsSlice || IsArray ? SafeCxxAggregateKind::Aggregate
                                 : getSafeCxxAggregateParts(Ctx, T, Parts)) {
      case SafeCxxAggregateKind::Aggregate:
        if (!IsSlice && !IsArray)
          Size = Parts.size();
        break;
      case SafeCxxAggregateKind::NotAggregate:
        S.Diag(Loc, diag::err_safecxx_match_not_aggregate)
            << T << Pat->getSourceRange();
        return true;
      case SafeCxxAggregateKind::HasBase:
      case SafeCxxAggregateKind::HasAnonymousMember:
        S.Diag(Loc, diag::err_safecxx_match_aggregate_member)
            << T
            << (getSafeCxxAggregateParts(Ctx, T, Parts) ==
                SafeCxxAggregateKind::HasAnonymousMember)
            << Pat->getSourceRange();
        return true;
      }
      // The number of elements the pattern names.
      uint64_t Named = N - RestAt.has_value();
      if (!IsSlice && (RestAt ? Size < Named : Size != Named)) {
        S.Diag(Loc, RestAt ? diag::err_safecxx_match_rest_count
                           : diag::err_safecxx_match_aggregate_count)
            << unsigned(Named) << T << unsigned(Size) << Pat->getSourceRange();
        return true;
      }
      SmallVector<Step, 4> Steps;
      for (size_t I = 0; I != N; ++I) {
        SafeCxxPattern *Element = Elements[I];
        Step St;
        QualType Ty = ElemTy;
        if (I == RestAt) {
          St.IsRest = true;
          St.Index = I;
          St.Last = N - 1 - I;
          if (Element->isBinding()) {
            SafeCxxPattern::BindingMode Mode = Element->getBindingMode();
            bool IsRel = Mode == SafeCxxPattern::BindRelocate;
            if (!IsSlice && !IsArray) {
              S.Diag(Element->getEndLoc(), diag::err_safecxx_match_rest_binding)
                  << T << Element->getSourceRange();
              Invalid = true;
            } else if (Mode == SafeCxxPattern::BindCopy || IsRel) {
              S.Diag(Element->getBeginLoc(), diag::err_safecxx_match_rest_mode)
                  << IsRel << Element->getSourceRange();
              Invalid = true;
            }
          }
          // The type is not used for an invalid binding; it is only declared.
          Ty = Invalid ? Ctx.DependentTy
                       : (IsSlice || IsArray ? sliceOf(ElemTy) : T);
        } else {
          // An element after the rest pattern counts from the end.
          bool AfterRest = RestAt && I > *RestAt;
          St.Index = I;
          if (AfterRest && IsSlice) {
            St.FromEnd = true;
            St.Index = N - I;
          } else if (AfterRest) {
            St.Index = Size - (N - I);
          }
          St.MinLength = Named;
          if (!IsSlice && !IsArray) {
            const SafeCxxAggregatePart &Part = Parts[St.Index];
            St.Field = Part.Field;
            Ty = Part.Type;
          }
        }
        P.push_back(St);
        Invalid |= check(Element, P, Ty, Bindings, /*IsElement=*/true);
        P.pop_back();
        Steps.push_back(St);
      }
      if (!Invalid)
        ElementSteps[Pat] = std::move(Steps);
      return Invalid;
    }

    case SafeCxxPattern::Value: {
      if (T->isDependentType())
        return false;
      Expr *Value = Pat->getValue();
      QualType ValueTy = T.getUnqualifiedType();
      if (!ValueTy->isIntegralOrEnumerationType()) {
        S.Diag(Value->getBeginLoc(), diag::err_safecxx_match_value_type)
            << T << Value->getSourceRange();
        return true;
      }
      llvm::APSInt Unused;
      ExprResult Converted = S.CheckConvertedConstantExpression(
          Value, ValueTy, Unused, CCEKind::MatchPattern);
      if (Converted.isInvalid())
        return true;
      Pat->setValue(Converted.get());
      return false;
    }

    case SafeCxxPattern::Range: {
      if (T->isDependentType())
        return false;
      QualType ValueTy = T.getUnqualifiedType();
      if (!ValueTy->isIntegerType() || ValueTy->isBooleanType() ||
          ValueTy->isEnumeralType()) {
        S.Diag(Pat->getBeginLoc(), diag::err_safecxx_match_range_type)
            << T << Pat->getSourceRange();
        return true;
      }
      Expr *Bounds[2] = {Pat->getLower(), Pat->getUpper()};
      for (Expr *&Bound : Bounds) {
        if (!Bound)
          continue;
        llvm::APSInt Unused;
        ExprResult Converted = S.CheckConvertedConstantExpression(
            Bound, ValueTy, Unused, CCEKind::MatchPattern);
        if (Converted.isInvalid())
          return true;
        Bound = Converted.get();
      }
      if (Bounds[0])
        Pat->setLower(Bounds[0]);
      if (Bounds[1])
        Pat->setUpper(Bounds[1]);
      // Without a lower bound the range starts at the type's minimum.
      if ((!Bounds[0] || !Bounds[0]->isValueDependent()) && Bounds[1] &&
          !Bounds[1]->isValueDependent()) {
        llvm::APSInt Lo =
            Bounds[0]
                ? Bounds[0]->EvaluateKnownConstInt(Ctx)
                : llvm::APSInt::getMinValue(Ctx.getIntWidth(ValueTy),
                                            ValueTy->isUnsignedIntegerType());
        llvm::APSInt Hi = Bounds[1]->EvaluateKnownConstInt(Ctx);
        if (Pat->isInclusive() ? Lo > Hi : Lo >= Hi) {
          S.Diag(Pat->getDotDotLoc(), diag::err_safecxx_match_range_empty)
              << toString(Lo, 10) << Pat->isInclusive() << toString(Hi, 10)
              << Pat->getSourceRange();
          return true;
        }
      }
      return false;
    }

    case SafeCxxPattern::Type: {
      QualType PayloadTy = Pat->getTypeSourceInfo()->getType();
      SafeCxxPattern *Sub = Pat->getSubPattern();
      // The alternatives are known once neither type is dependent; until
      // then the sub-pattern as written declares the bindings.
      if (T->isDependentType() || PayloadTy->isDependentType())
        return Sub && check(Sub, P, Ctx.DependentTy, Bindings);
      QualType ChoiceTy = T.getUnqualifiedType();
      auto *Choice = ChoiceTy->getAsCXXRecordDecl();
      if (!Choice || !Choice->isChoice()) {
        S.Diag(Pat->getBeginLoc(), diag::err_safecxx_match_type_not_choice)
            << PayloadTy << T << Pat->getSourceRange();
        return true;
      }
      if (S.RequireCompleteType(Pat->getBeginLoc(), ChoiceTy,
                                diag::err_incomplete_type))
        return true;
      SmallVector<SafeCxxPattern *, 4> Branches;
      for (Decl *D : Choice->getDefinition()->decls()) {
        auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
        if (!Alt || Alt->isInvalidDecl() || !Alt->hasPayload() ||
            !Ctx.hasSameUnqualifiedType(Alt->getPayloadType(), PayloadTy))
          continue;
        Branches.push_back(SafeCxxPattern::CreateAlternative(
            Ctx, Pat->getBeginLoc(), Alt->getIdentifier(), Pat->getBeginLoc(),
            Pat->getLParenLoc(),
            Sub ? cloneSafeCxxPatternAsWritten(Ctx, Sub) : nullptr,
            Pat->getRParenLoc()));
      }
      if (Branches.empty()) {
        S.Diag(Pat->getBeginLoc(), diag::err_safecxx_match_type_no_alternative)
            << ChoiceTy << PayloadTy << Pat->getSourceRange();
        return true;
      }
      SafeCxxPattern *Resolved = SafeCxxPattern::CreateOr(Ctx, Branches);
      Pat->setResolvedPattern(Resolved);
      return check(Resolved, P, T, Bindings);
    }

    case SafeCxxPattern::Or: {
      ArrayRef<SafeCxxPattern *> Branches = Pat->getBranches();
      SmallVector<SmallVector<BindingDecl *, 4>, 4> BranchBindings(
          Branches.size());
      bool Invalid = false;
      ++OrDepth;
      for (unsigned I = 0; I != Branches.size(); ++I)
        Invalid |= check(Branches[I], P, T, BranchBindings[I]);
      --OrDepth;
      if (Invalid)
        return true;

      // Every branch binds the same names, to the same types, the same way.
      auto Find = [](ArrayRef<BindingDecl *> Bs, const IdentifierInfo *Name) {
        auto It = llvm::find_if(
            Bs, [&](BindingDecl *BD) { return BD->getIdentifier() == Name; });
        return It == Bs.end() ? nullptr : *It;
      };
      ArrayRef<BindingDecl *> First = BranchBindings[0];
      for (unsigned I = 1; I != Branches.size(); ++I) {
        for (BindingDecl *BD : First) {
          BindingDecl *Other = Find(BranchBindings[I], BD->getIdentifier());
          if (!Other) {
            S.Diag(Branches[I]->getBeginLoc(),
                   diag::err_safecxx_match_or_bindings)
                << BD->getDeclName();
            return true;
          }
          if (!BD->getType()->isDependentType() &&
              !Other->getType()->isDependentType() &&
              !Ctx.hasSameType(BD->getType(), Other->getType())) {
            S.Diag(Other->getLocation(),
                   diag::err_safecxx_match_or_binding_type)
                << Other->getDeclName() << Other->getType() << BD->getType();
            return true;
          }
          if (Modes[BD].Mode != Modes[Other].Mode) {
            S.Diag(Modes[Other].Loc, diag::err_safecxx_match_or_binding_mode)
                << Other->getDeclName();
            S.Diag(Modes[BD].Loc, diag::note_previous_definition);
            return true;
          }
        }
        for (BindingDecl *BD : BranchBindings[I])
          if (!Find(First, BD->getIdentifier())) {
            S.Diag(BD->getLocation(), diag::err_safecxx_match_or_bindings)
                << BD->getDeclName();
            return true;
          }
      }

      // The first branch's bindings are the ones in scope; each is bound to
      // the binding of the branch that matches.
      for (BindingDecl *BD : First) {
        Bindings.push_back(BD);
        if (T->isDependentType())
          continue;
        BindingSource Source;
        Source.Subject = P;
        Source.Or = Pat;
        for (ArrayRef<BindingDecl *> Bs : BranchBindings)
          Source.Branches.push_back(Sources[Find(Bs, BD->getIdentifier())]);
        Sources[BD] = std::move(Source);
        if (!OrDepth)
          Invalid |= bind(BD, buildBinding(Sources[BD], BD->getLocation()));
      }
      return Invalid;
    }
    }
    llvm_unreachable("unknown pattern kind");
  }
};

} // namespace

bool Sema::ActOnSafeCxxMatchArmPattern(Scope *Sc, Stmt *Operand,
                                       SafeCxxPattern *Pattern, Expr *&Cond) {
  Cond = nullptr;
  // A pattern's values and holding variables are full-expressions of their
  // own, which reset what is known about the one the match is in: that it
  // has temporaries to destroy, those of the operand for one.
  llvm::scope_exit KeepCleanups(
      [this, Before = Cleanup] { Cleanup.mergeFrom(Before); });
  auto *Var = cast<DecompositionDecl>(cast<DeclStmt>(Operand)->getSingleDecl());
  SafeCxxPatternChecker Checker(*this, Var);
  SafeCxxPatternChecker::Path Path;
  SmallVector<BindingDecl *, 4> Bindings;
  bool Invalid = Checker.check(Pattern, Path, Checker.operandType(), Bindings);

  // The bindings are declared even when the pattern is invalid, so the arm's
  // guard and expression don't report them as undeclared.
  llvm::SmallPtrSet<const IdentifierInfo *, 4> Names;
  for (BindingDecl *BD : Bindings) {
    if (!Names.insert(BD->getIdentifier()).second) {
      Diag(BD->getLocation(), diag::err_safecxx_match_binding_redeclared)
          << BD->getDeclName();
      Invalid = true;
      continue;
    }
    if (Invalid && !BD->getBinding())
      BD->setInvalidDecl();
    if (Sc)
      PushOnScopeChains(BD, Sc, /*AddToContext=*/false);
  }
  if (Invalid)
    return true;
  if (!Var->getType()->isDependentType())
    Cond = Checker.buildTest(Pattern, Path);
  return false;
}

namespace {

/// Checks that the arms of a match cover every value of its operand, and
/// finds arms no value reaches. This is the usefulness algorithm of
/// Maranget, "Warnings for pattern matching" (JFP 2007): a pattern vector is
/// useful with respect to a matrix of earlier rows if some value matches it
/// and no row; the match is exhaustive if '_' is not useful after all its
/// unguarded arms. When it is useful the algorithm also builds a witness, a
/// value pattern no row matches, which the diagnostic shows.
///
/// A choice's alternatives, `true` and `false`, and the enumerators of a
/// scoped enumeration (as in Circle) form complete sets of constructors;
/// other integers and unscoped enumerations can only be covered by '_' or
/// a binding. A tuple, array or aggregate class has a single constructor
/// whose fields are its parts. A slice has one constructor for each length;
/// lengths that no pattern tells apart are one constructor (see Lengths).
///
/// A range of integers matches the constructors (values) inside it. It is
/// not split into the values it covers, so ranges alone never cover a type:
/// a match on an integer whose arms are ranges needs '_' or a binding, and
/// an arm whose range earlier ranges cover is not reported as unreachable.
class SafeCxxExhaustivenessChecker {
public:
  /// A pattern reduced to what matters here: anything, a constructor (an
  /// alternative, by index, or a value) with its fields, a range of values
  /// [Value, Hi], a sequence of elements, or a choice.
  struct Pat {
    enum Kind { Wild, Ctor, Or, Range, Seq } K = Wild;
    llvm::APSInt Value, Hi;
    SmallVector<const Pat *, 2> Subs;
    /// Where the rest pattern of a sequence is among Subs, which leave it out.
    std::optional<size_t> RestAt;
  };
  using Row = SmallVector<const Pat *, 4>;

  /// A pattern no row matches, built by the algorithm.
  struct Witness {
    bool IsWild = true;
    llvm::APSInt Value;
    std::vector<Witness> Fields;
    /// Where Fields, those of a sequence, leave out any number of elements.
    std::optional<size_t> RestAt;
  };

  explicit SafeCxxExhaustivenessChecker(ASTContext &Ctx) : Ctx(Ctx) {}

  const Pat *lower(const SafeCxxPattern *P) {
    switch (P->getPatternKind()) {
    case SafeCxxPattern::Wildcard:
    case SafeCxxPattern::Rest:
      return &WildPat;
    case SafeCxxPattern::Binding:
      if (const SafeCxxPattern *Sub = P->getSubPattern())
        return lower(Sub);
      return &WildPat;
    case SafeCxxPattern::Alternative: {
      Pat &New = make(Pat::Ctor);
      const ChoiceAlternativeDecl *Alt = P->getAlternative();
      New.Value = llvm::APSInt::getUnsigned(Alt->getIndex());
      if (Alt->hasPayload()) {
        const SafeCxxPattern *Sub = P->getSubPattern();
        New.Subs.push_back(Sub ? lower(Sub) : &WildPat);
      }
      return &New;
    }
    case SafeCxxPattern::Value: {
      Pat &New = make(Pat::Ctor);
      New.Value = P->getValue()->EvaluateKnownConstInt(Ctx);
      return &New;
    }
    case SafeCxxPattern::Or: {
      Pat &New = make(Pat::Or);
      for (const SafeCxxPattern *Branch : P->getBranches())
        New.Subs.push_back(lower(Branch));
      return &New;
    }
    case SafeCxxPattern::Aggregate: {
      Pat &New = make(Pat::Seq);
      for (const SafeCxxPattern *Element : P->getElements()) {
        if (Element->isRestElement())
          New.RestAt = New.Subs.size();
        else
          New.Subs.push_back(lower(Element));
      }
      return &New;
    }
    case SafeCxxPattern::Range: {
      // The closed interval [Lo, Hi] of the bounds' (converted) type.
      const Expr *Lower = P->getLower(), *Upper = P->getUpper();
      QualType Ty = (Lower ? Lower : Upper)->getType();
      unsigned Width = Ctx.getIntWidth(Ty);
      bool IsUnsigned = Ty->isUnsignedIntegerOrEnumerationType();
      llvm::APSInt Lo = Lower ? Lower->EvaluateKnownConstInt(Ctx)
                              : llvm::APSInt::getMinValue(Width, IsUnsigned);
      llvm::APSInt Hi = Upper ? Upper->EvaluateKnownConstInt(Ctx)
                              : llvm::APSInt::getMaxValue(Width, IsUnsigned);
      if (Upper && !P->isInclusive())
        --Hi;
      if (Lo == Hi) {
        Pat &New = make(Pat::Ctor);
        New.Value = Lo;
        return &New;
      }
      Pat &New = make(Pat::Range);
      New.Value = Lo;
      New.Hi = Hi;
      return &New;
    }
    case SafeCxxPattern::Type:
      if (const SafeCxxPattern *Resolved = P->getResolvedPattern())
        return lower(Resolved);
      return &WildPat;
    }
    llvm_unreachable("unknown pattern kind");
  }

  const Pat *wild() const { return &WildPat; }

  /// Whether \p Q is useful with respect to \p Rows, whose columns have the
  /// types \p Types; if so, the witness for each column.
  std::optional<SmallVector<Witness, 4>>
  useful(ArrayRef<Row> Rows, const Row &Q, ArrayRef<QualType> Types) {
    if (Q.empty()) {
      if (!Rows.empty())
        return std::nullopt;
      return SmallVector<Witness, 4>();
    }

    SmallVector<Row, 8> Expanded;
    for (const Row &R : Rows)
      expandOr(R, Expanded);

    const Pat *Head = Q.front();
    QualType Ty = Types.front();
    if (Head->K == Pat::Or) {
      for (const Pat *Branch : Head->Subs) {
        Row Q2(Q);
        Q2.front() = Branch;
        if (auto W = useful(Expanded, Q2, Types))
          return W;
      }
      return std::nullopt;
    }
    if (Head->K == Pat::Ctor)
      return usefulCtor(Expanded, Q, Types, Head->Value);

    // A sequence, or '_' where earlier rows have one: each length it matches.
    if (std::optional<Sequence> S = sequenceOf(Ty);
        S && (Head->K == Pat::Seq || llvm::any_of(Expanded, [](const Row &R) {
                return R.front()->K == Pat::Seq;
              }))) {
      Lengths L = lengthsOf(*S, Expanded, Head);
      for (uint64_t N = L.Min; N <= L.Max; ++N)
        if (matchesLength(Head, N))
          if (auto W = usefulLength(Expanded, Q, Types, *S, L, N))
            return W;
      return std::nullopt;
    }

    // '_', or a range: with a complete set of constructors, each (in the
    // range) must be checked; otherwise the rows that match anything here
    // decide.
    bool HeadIsRange = Head->K == Pat::Range;
    SmallVector<llvm::APSInt, 8> Seen;
    SmallVector<const Pat *, 4> Ranges;
    for (const Row &R : Expanded) {
      if (R.front()->K == Pat::Range)
        Ranges.push_back(R.front());
      if (R.front()->K == Pat::Ctor &&
          llvm::none_of(Seen, [&](const llvm::APSInt &V) {
            return llvm::APSInt::isSameValue(V, R.front()->Value);
          }))
        Seen.push_back(R.front()->Value);
    }
    std::optional<SmallVector<llvm::APSInt, 8>> All = allCtors(Ty);
    // An integer type whose every value is listed is complete too.
    bool IsInteger = Ty->isIntegerType() && !Ty->isEnumeralType();
    if (!All && IsInteger && Ctx.getIntWidth(Ty) < 32 &&
        Seen.size() == uint64_t(1) << Ctx.getIntWidth(Ty))
      All = Seen;
    auto IsSeen = [&](const llvm::APSInt &V) {
      return llvm::any_of(Seen, [&](const llvm::APSInt &S) {
        return llvm::APSInt::isSameValue(S, V);
      });
    };
    if (All && llvm::all_of(*All, IsSeen)) {
      for (const llvm::APSInt &C : *All)
        if (!HeadIsRange || inRange(Head, C))
          if (auto W = usefulCtor(Expanded, Q, Types, C))
            return W;
      return std::nullopt;
    }

    // Rows of a range are left out: they may not match the values here.
    SmallVector<Row, 8> Default;
    for (const Row &R : Expanded)
      if (R.front()->K == Pat::Wild)
        Default.push_back(Row(R.begin() + 1, R.end()));
    auto W = useful(Default, Row(Q.begin() + 1, Q.end()), Types.drop_front());
    if (!W)
      return std::nullopt;
    Witness First;
    if (!HeadIsRange && IsInteger && !All && !Ranges.empty()) {
      // Some value no row matches, counting up from 0 and skipping the
      // ranges, or '_' if there is none up to the type's maximum.
      llvm::APSInt V(Ctx.getIntWidth(Ty), Ty->isUnsignedIntegerType());
      llvm::APSInt Max =
          llvm::APSInt::getMaxValue(V.getBitWidth(), V.isUnsigned());
      for (size_t I = 0, E = Seen.size() + Ranges.size(); I <= E; ++I) {
        const Pat *Covering = nullptr;
        for (const Pat *R : Ranges)
          if (inRange(R, V))
            Covering = R;
        if (!Covering && !IsSeen(V)) {
          First.IsWild = false;
          First.Value = V;
          break;
        }
        llvm::APSInt Last = Covering ? Covering->Hi : V;
        if (Last == Max)
          break;
        V = Last + 1;
      }
    } else if (!HeadIsRange && !Seen.empty()) {
      if (All) {
        for (const llvm::APSInt &C : *All)
          if (!IsSeen(C)) {
            First.IsWild = false;
            First.Value = C;
            First.Fields.resize(arity(Ty, C));
            break;
          }
      } else if (IsInteger) {
        // Some value not matched by any row, counting up from 0. Stops on
        // wrapping round, when every value of the type is listed; the
        // witness is then '_'. An unscoped enumeration's witness is always
        // '_', as a number may be outside its range of values.
        llvm::APSInt V(Ctx.getIntWidth(Ty), Ty->isUnsignedIntegerType());
        for (size_t I = 0; I <= Seen.size(); ++I, ++V) {
          if (I && V.isZero())
            break;
          if (!IsSeen(V)) {
            First.IsWild = false;
            First.Value = V;
            break;
          }
        }
      }
    }
    W->insert(W->begin(), std::move(First));
    return W;
  }

  /// Spells \p W, a witness for a value of type \p Ty, as a pattern.
  std::string spell(const Witness &W, QualType Ty) {
    if (W.IsWild)
      return "_";
    Ty = Ty.getNonReferenceType().getUnqualifiedType();
    if (const ChoiceAlternativeDecl *Alt = alternative(Ty, W.Value)) {
      std::string S = "." + Alt->getName().str();
      if (Alt->hasPayload())
        S += "(" + spell(W.Fields.front(), fieldTypes(Ty, W.Value)[0]) + ")";
      return S;
    }
    if (std::optional<Sequence> Seq = sequenceOf(Ty)) {
      SmallVector<std::string, 4> Elements;
      for (size_t I = 0; I != W.Fields.size(); ++I)
        Elements.push_back(spell(W.Fields[I], Seq->elementType(I)));
      if (W.RestAt)
        Elements.insert(Elements.begin() + *W.RestAt, "..");
      return "[" + llvm::join(Elements, ", ") + "]";
    }
    if (Ty->isBooleanType())
      return W.Value.getBoolValue() ? "true" : "false";
    if (const auto *ED = Ty->getAsEnumDecl())
      for (const EnumConstantDecl *ECD : ED->enumerators())
        if (llvm::APSInt::isSameValue(ECD->getInitVal(), W.Value))
          return "(" + ECD->getQualifiedNameAsString() + ")";
    return toString(W.Value, 10);
  }

private:
  ASTContext &Ctx;
  std::deque<Pat> Arena;
  Pat WildPat;

  Pat &make(Pat::Kind K) {
    Arena.emplace_back();
    Arena.back().K = K;
    return Arena.back();
  }

  /// Whether the range \p R includes the value \p V.
  static bool inRange(const Pat *R, const llvm::APSInt &V) {
    return llvm::APSInt::compareValues(R->Value, V) <= 0 &&
           llvm::APSInt::compareValues(V, R->Hi) <= 0;
  }

  /// Replaces a row whose first pattern is an or-pattern by one row per
  /// branch.
  void expandOr(const Row &R, SmallVectorImpl<Row> &Out) {
    if (R.empty() || R.front()->K != Pat::Or) {
      Out.push_back(R);
      return;
    }
    for (const Pat *Branch : R.front()->Subs) {
      Row R2(R);
      R2.front() = Branch;
      expandOr(R2, Out);
    }
  }

  static const CXXRecordDecl *choiceOf(QualType Ty) {
    const auto *RD = Ty->getAsCXXRecordDecl();
    return RD && RD->isChoice() ? RD->getDefinition() : nullptr;
  }

  const ChoiceAlternativeDecl *alternative(QualType Ty,
                                           const llvm::APSInt &Index) {
    if (const CXXRecordDecl *Choice = choiceOf(Ty))
      for (const Decl *D : Choice->decls())
        if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
            Alt && llvm::APSInt::isSameValue(
                       llvm::APSInt::getUnsigned(Alt->getIndex()), Index))
          return Alt;
    return nullptr;
  }

  /// A type matched by aggregate patterns: a slice of elements of type Elem,
  /// an array of Size of them, or a tuple or class with the parts Parts.
  struct Sequence {
    enum Kind { Slice, Array, Record } K = Slice;
    uint64_t Size = 0;
    QualType Elem;
    SmallVector<SafeCxxAggregatePart, 4> Parts;

    QualType elementType(size_t I) const {
      return (K == Record ? Parts[I].Type : Elem).getUnqualifiedType();
    }
  };

  std::optional<Sequence> sequenceOf(QualType Ty) {
    Sequence S;
    if (Ty->isSafeCxxSliceType()) {
      S.Elem = Ctx.getSafeCxxSliceElementType(Ty);
      return S;
    }
    if (Ctx.getSafeCxxArrayElements(Ty, S.Elem, S.Size)) {
      S.K = Sequence::Array;
      return S;
    }
    if ((Ty->isRecordType() && !Ty->getAsCXXRecordDecl()->hasDefinition()) ||
        getSafeCxxAggregateParts(Ctx, Ty, S.Parts) !=
            SafeCxxAggregateKind::Aggregate)
      return std::nullopt;
    S.K = Sequence::Record;
    S.Size = S.Parts.size();
    return S;
  }

  /// The lengths of a sequence to tell apart: Min to Max. If Open is set, Max
  /// stands for itself and every greater length the sequence can have, of
  /// which no pattern looks at the elements between the first Prefix and the
  /// last Max - Prefix.
  struct Lengths {
    uint64_t Min, Max;
    bool Open = false;
    uint64_t Prefix = 0;
  };

  Lengths lengthsOf(const Sequence &S, ArrayRef<Row> Rows, const Pat *Head) {
    if (S.K == Sequence::Record)
      return {S.Size, S.Size};
    // Longer than any pattern without a rest pattern, and long enough for the
    // start and end of those with one not to overlap.
    uint64_t Prefix = 0, Suffix = 0, Fixed = 0;
    auto Add = [&](const Pat *P) {
      if (P->K != Pat::Seq)
        return;
      if (P->RestAt) {
        Prefix = std::max<uint64_t>(Prefix, *P->RestAt);
        Suffix = std::max<uint64_t>(Suffix, P->Subs.size() - *P->RestAt);
      } else {
        Fixed = std::max<uint64_t>(Fixed, P->Subs.size() + 1);
      }
    };
    Add(Head);
    for (const Row &R : Rows)
      Add(R.front());
    uint64_t Max = std::max(Prefix + Suffix, Fixed);
    Prefix = Max - Suffix;
    if (S.K == Sequence::Slice)
      return {0, Max, /*Open=*/true, Prefix};
    if (Max >= S.Size)
      return {S.Size, S.Size};
    return {Max, Max, /*Open=*/true, Prefix};
  }

  /// Whether \p P, a sequence pattern or '_', matches some sequence of length
  /// \p N.
  static bool matchesLength(const Pat *P, uint64_t N) {
    return P->K != Pat::Seq ||
           (P->RestAt ? P->Subs.size() <= N : P->Subs.size() == N);
  }

  unsigned arity(QualType Ty, const llvm::APSInt &C) {
    return fieldTypes(Ty, C).size();
  }

  /// The types of the fields of constructor \p C of \p Ty.
  SmallVector<QualType, 4> fieldTypes(QualType Ty, const llvm::APSInt &C) {
    SmallVector<QualType, 4> Types;
    if (choiceOf(Ty)) {
      const ChoiceAlternativeDecl *Alt = alternative(Ty, C);
      if (Alt && Alt->hasPayload())
        Types.push_back(
            Alt->getPayloadType().getNonReferenceType().getUnqualifiedType());
      return Types;
    }
    return Types;
  }

  /// The constructors of \p Ty if they form a complete set.
  std::optional<SmallVector<llvm::APSInt, 8>> allCtors(QualType Ty) {
    SmallVector<llvm::APSInt, 8> All;
    if (const CXXRecordDecl *Choice = choiceOf(Ty)) {
      for (const Decl *D : Choice->decls())
        if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D))
          All.push_back(llvm::APSInt::getUnsigned(Alt->getIndex()));
      return All;
    }
    if (Ty->isBooleanType()) {
      All.push_back(llvm::APSInt(llvm::APInt(1, 0), /*isUnsigned=*/true));
      All.push_back(llvm::APSInt(llvm::APInt(1, 1), /*isUnsigned=*/true));
      return All;
    }
    if (const auto *ED = Ty->getAsEnumDecl();
        ED && ED->isScoped() && ED->getDefinition()) {
      for (const EnumConstantDecl *ECD : ED->getDefinition()->enumerators())
        All.push_back(ECD->getInitVal());
      return All;
    }
    return std::nullopt;
  }

  /// Usefulness of \p Q, whose first pattern is the constructor \p C (or
  /// '_' standing for it), among the rows that can match \p C.
  std::optional<SmallVector<Witness, 4>> usefulCtor(ArrayRef<Row> Rows,
                                                    const Row &Q,
                                                    ArrayRef<QualType> Types,
                                                    const llvm::APSInt &C) {
    QualType Ty = Types.front();
    unsigned N = arity(Ty, C);
    auto Specialize = [&](const Row &R, Row &Out) {
      const Pat *Head = R.front();
      if (Head->K == Pat::Ctor) {
        if (!llvm::APSInt::isSameValue(Head->Value, C))
          return false;
        Out.append(Head->Subs.begin(), Head->Subs.end());
      } else if (Head->K == Pat::Range) {
        if (!inRange(Head, C))
          return false;
        Out.append(N, &WildPat);
      } else {
        Out.append(N, &WildPat);
      }
      Out.append(R.begin() + 1, R.end());
      return true;
    };
    Witness Head;
    Head.IsWild = false;
    Head.Value = C;
    return usefulFields(Rows, Q, Types, fieldTypes(Ty, C), Specialize,
                        std::move(Head));
  }

  /// As usefulCtor, for the sequences of the type \p S that have the length
  /// \p N of \p L.
  std::optional<SmallVector<Witness, 4>>
  usefulLength(ArrayRef<Row> Rows, const Row &Q, ArrayRef<QualType> Types,
               const Sequence &S, const Lengths &L, uint64_t N) {
    auto Specialize = [&](const Row &R, Row &Out) {
      const Pat *Head = R.front();
      if (!matchesLength(Head, N))
        return false;
      if (Head->K == Pat::Seq) {
        size_t First = Head->RestAt.value_or(Head->Subs.size());
        Out.append(Head->Subs.begin(), Head->Subs.begin() + First);
        Out.append(N - Head->Subs.size(), &WildPat);
        Out.append(Head->Subs.begin() + First, Head->Subs.end());
      } else {
        Out.append(N, &WildPat);
      }
      Out.append(R.begin() + 1, R.end());
      return true;
    };
    SmallVector<QualType, 4> Fields;
    for (uint64_t I = 0; I != N; ++I)
      Fields.push_back(S.elementType(I));
    Witness Head;
    Head.IsWild = false;
    if (L.Open && N == L.Max)
      Head.RestAt = L.Prefix;
    return usefulFields(Rows, Q, Types, std::move(Fields), Specialize,
                        std::move(Head));
  }

  /// Usefulness of \p Q among \p Rows with the first pattern of each replaced
  /// by the patterns of its fields, of types \p Fields, by \p Specialize, which
  /// returns false for a row to leave out. \p Head is the witness for the first
  /// pattern, without its fields.
  std::optional<SmallVector<Witness, 4>>
  usefulFields(ArrayRef<Row> Rows, const Row &Q, ArrayRef<QualType> Types,
               SmallVector<QualType, 4> Fields,
               llvm::function_ref<bool(const Row &, Row &)> Specialize,
               Witness Head) {
    size_t N = Fields.size();
    SmallVector<Row, 8> Specialized;
    for (const Row &R : Rows) {
      Row Out;
      if (Specialize(R, Out))
        Specialized.push_back(std::move(Out));
    }
    Row Q2;
    Specialize(Q, Q2);
    Fields.append(Types.begin() + 1, Types.end());

    auto W = useful(Specialized, Q2, Fields);
    if (!W)
      return std::nullopt;
    Head.Fields.assign(std::make_move_iterator(W->begin()),
                       std::make_move_iterator(W->begin() + N));
    // An empty erase would move each witness onto itself.
    if (N)
      W->erase(W->begin(), W->begin() + N);
    W->insert(W->begin(), std::move(Head));
    return W;
  }
};

} // namespace

/// Whether \p P contains a value or range pattern whose value is not known
/// yet, or a type pattern not resolved yet.
static bool hasDependentSafeCxxPatternValue(const SafeCxxPattern *P) {
  if (P->hasExprChildren())
    return llvm::any_of(P->children(), [](const Stmt *Child) {
      return cast<Expr>(Child)->isValueDependent();
    });
  if (P->isType()) {
    const SafeCxxPattern *Resolved = P->getResolvedPattern();
    return !Resolved || hasDependentSafeCxxPatternValue(Resolved);
  }
  return llvm::any_of(P->children(), [](const Stmt *Child) {
    return hasDependentSafeCxxPatternValue(cast<SafeCxxPattern>(Child));
  });
}

/// Diagnoses a match that doesn't cover every value of its operand, and
/// warns about arms that no value reaches. Returns true on error.
static bool checkSafeCxxMatchExhaustive(Sema &S, SourceLocation MatchLoc,
                                        DecompositionDecl *Var,
                                        ArrayRef<SafeCxxMatchExpr::Arm> Arms) {
  using Checker = SafeCxxExhaustivenessChecker;
  Checker C(S.Context);
  QualType Ty = Var->getType().getNonReferenceType().getUnqualifiedType();
  SmallVector<Checker::Row, 8> Covering, All;
  for (const SafeCxxMatchExpr::Arm &A : Arms) {
    Checker::Row R = {C.lower(A.Pattern)};
    // Another instantiation of a template may reach the arm.
    if (!S.inTemplateInstantiation() && !C.useful(Covering, R, Ty))
      S.Diag(A.Pattern->getBeginLoc(), diag::warn_safecxx_match_unreachable_arm)
          << A.Pattern->getSourceRange();
    All.push_back(R);
    if (!A.Guard)
      Covering.push_back(R);
  }

  Checker::Row AnyValue = {C.wild()};
  auto W = C.useful(Covering, AnyValue, Ty);
  if (!W)
    return false;
  S.Diag(MatchLoc, diag::err_safecxx_match_not_exhaustive)
      << C.spell(W->front(), Ty);
  // Say so if the guarded arms would have covered it.
  if (!C.useful(All, AnyValue, Ty))
    for (const SafeCxxMatchExpr::Arm &A : Arms)
      if (A.Guard) {
        S.Diag(A.Guard->getBeginLoc(), diag::note_safecxx_match_guarded_arms)
            << A.Guard->getSourceRange();
        break;
      }
  return true;
}

ExprResult Sema::ActOnSafeCxxMatchGuard(Expr *Guard) {
  return CheckBooleanCondition(Guard->getBeginLoc(), Guard);
}

ExprResult
Sema::BuildSafeCxxMatchExpr(SourceLocation MatchLoc, SourceLocation LParenLoc,
                            Stmt *Operand, SourceLocation RParenLoc,
                            SourceLocation ArrowLoc, TypeSourceInfo *ResultType,
                            SourceLocation LBraceLoc,
                            MutableArrayRef<SafeCxxMatchExpr::Arm> Arms,
                            bool Concise, SourceLocation RBraceLoc) {
  // The temporaries of a guard and of an arm's expression end with it, as in
  // Rust: whether they exist depends on the arm that was chosen. An arm that
  // doesn't complete has none left to end.
  auto EndTemporaries = [&](Expr *&E) {
    if (E && Cleanup.exprNeedsCleanups() && !E->isTypeDependent() &&
        !isa<ExprWithCleanups>(E) && !SafeCxxMatchExpr::armDiverges(E))
      E = ExprWithCleanups::Create(Context, E,
                                   Cleanup.cleanupsHaveSideEffects(), {});
  };
  auto Create = [&](QualType Ty, ExprValueKind VK) {
    for (SafeCxxMatchExpr::Arm &A : Arms) {
      EndTemporaries(A.Guard);
      EndTemporaries(A.Body);
    }
    return SafeCxxMatchExpr::Create(Context, Ty, VK, MatchLoc, LParenLoc,
                                    Operand, RParenLoc, ArrowLoc, ResultType,
                                    LBraceLoc, Arms, Concise, RBraceLoc);
  };
  if (Concise)
    return Create(Context.BoolTy, VK_PRValue);

  // The arms cover every value of the operand. A dependent operand or value
  // is checked when the template is instantiated.
  auto *Var = cast<DecompositionDecl>(cast<DeclStmt>(Operand)->getSingleDecl());
  if (!Var->getType()->isDependentType() &&
      llvm::none_of(Arms,
                    [](const SafeCxxMatchExpr::Arm &A) {
                      return hasDependentSafeCxxPatternValue(A.Pattern);
                    }) &&
      checkSafeCxxMatchExhaustive(*this, MatchLoc, Var, Arms))
    return ExprError();

  // An arm that doesn't complete (a throw, a call to a [[noreturn]]
  // function such as std2::panic, a return, break or continue, or a block
  // that ends in one) has no value; it takes no part in the result type, as
  // in Circle.
  auto IsThrow = [](const Expr *Body) {
    return SafeCxxMatchExpr::armDiverges(Body);
  };

  if (ResultType) {
    QualType RT = ResultType->getType();
    ExprValueKind VK = VK_PRValue;
    if (const auto *Ref = RT->getAs<ReferenceType>())
      VK = isa<LValueReferenceType>(Ref) ||
                   Ref->getPointeeType()->isFunctionType()
               ? VK_LValue
               : VK_XValue;
    QualType Ty = RT.getNonReferenceType();
    if (RT->isDependentType() || RT->isVoidType())
      return Create(Ty, VK);
    // Each arm initializes the result as a cast to the result type would.
    InitializedEntity Entity =
        InitializedEntity::InitializeTemporary(Context, ResultType);
    for (SafeCxxMatchExpr::Arm &A : Arms) {
      if (A.Body->isTypeDependent() || IsThrow(A.Body))
        continue;
      ExprResult Converted =
          PerformCopyInitialization(Entity, SourceLocation(), A.Body);
      if (Converted.isInvalid())
        return ExprError();
      A.Body = Converted.get();
    }
    if (VK == VK_PRValue && Ty->isSafeCxxUnsizedType() &&
        RequireCompleteType(MatchLoc, Ty, diag::err_incomplete_type))
      return ExprError();
    return Create(Ty, VK);
  }

  if (llvm::any_of(Arms, [](const SafeCxxMatchExpr::Arm &A) {
        return A.Body->isTypeDependent();
      }))
    return Create(Context.DependentTy, VK_PRValue);

  // Without a result type, the arms' expressions have the same type after
  // decay, which is the result type, or are all void.
  std::optional<QualType> Common;
  const Expr *CommonArm = nullptr;
  bool Invalid = false;
  for (SafeCxxMatchExpr::Arm &A : Arms) {
    if (IsThrow(A.Body))
      continue;
    QualType ArmTy = Context.VoidTy;
    if (!A.Body->getType()->isVoidType()) {
      ExprResult Decayed = DefaultFunctionArrayLvalueConversion(A.Body);
      if (Decayed.isInvalid())
        return ExprError();
      A.Body = Decayed.get();
      ArmTy = A.Body->getType().getUnqualifiedType();
    }
    if (!Common) {
      Common = ArmTy;
      CommonArm = A.Body;
      continue;
    }
    if (!Context.hasSameType(ArmTy, *Common)) {
      Diag(A.Body->getBeginLoc(), diag::err_safecxx_match_arm_type)
          << ArmTy << *Common << A.Body->getSourceRange();
      Diag(CommonArm->getBeginLoc(), diag::note_safecxx_match_arm_type)
          << *Common << CommonArm->getSourceRange();
      Invalid = true;
    }
  }
  if (Invalid)
    return ExprError();
  QualType Ty = Common ? *Common : Context.VoidTy;

  // A slice has no size, so it can't be a value.
  if (Ty->isSafeCxxUnsizedType() &&
      RequireCompleteType(CommonArm->getBeginLoc(), Ty,
                          diag::err_incomplete_type))
    return ExprError();

  // A class result is initialized from each arm, copying an lvalue.
  if (Ty->isRecordType()) {
    InitializedEntity Entity = InitializedEntity::InitializeTemporary(Ty);
    for (SafeCxxMatchExpr::Arm &A : Arms) {
      if (IsThrow(A.Body))
        continue;
      ExprResult Converted =
          PerformCopyInitialization(Entity, SourceLocation(), A.Body);
      if (Converted.isInvalid())
        return ExprError();
      A.Body = Converted.get();
    }
  }
  return Create(Ty, VK_PRValue);
}

bool safecxx::isSafeCxxChoicePayloadField(const FieldDecl *FD) {
  const RecordDecl *Union = FD->getParent();
  const auto *Choice = dyn_cast<CXXRecordDecl>(Union->getDeclContext());
  return Union->isUnion() && Union->isImplicit() && Choice &&
         Choice->isChoice();
}

/// Whether \p FD is one of the members BuildSafeCxxChoiceStorage adds.
static bool isSafeCxxChoiceStorageField(const FieldDecl *FD) {
  return FD->isImplicit() && FD->getIdentifier() &&
         FD->getName().starts_with("choice.");
}

void Sema::CheckSafeCxxChoiceMembers(CXXRecordDecl *Choice) {
  // An instantiation's members were checked in its template.
  if (Choice->getTemplateInstantiationPattern())
    return;
  for (Decl *D : Choice->decls()) {
    if (auto *FTD = dyn_cast<FunctionTemplateDecl>(D))
      D = FTD->getTemplatedDecl();
    int Kind = -1;
    if (auto *FD = dyn_cast<FieldDecl>(D)) {
      if (!isSafeCxxChoiceStorageField(FD))
        Kind = 0;
    } else if (auto *Ctor = dyn_cast<CXXConstructorDecl>(D)) {
      if (!Ctor->isImplicit())
        Kind = 1;
    } else if (auto *MD = dyn_cast<CXXMethodDecl>(D)) {
      if (MD->isVirtualAsWritten())
        Kind = 2;
    }
    if (Kind >= 0) {
      Diag(D->getLocation(), diag::err_safecxx_choice_member) << Kind;
      D->setInvalidDecl();
    }
  }
}
