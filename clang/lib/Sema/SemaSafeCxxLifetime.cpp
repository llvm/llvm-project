//===--- SemaSafeCxxLifetime.cpp - Lifetime parameters --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements semantic analysis for the lifetime parameters and
// arguments of Safe C++.
//
//===----------------------------------------------------------------------===//

#include "SafeCxxSemaUtils.h"
#include "TypeLocBuilder.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Sema/Sema.h"
#include "llvm/ADT/BitVector.h"

using namespace clang;
using namespace clang::safecxx;

static std::optional<unsigned>
findLifetimeParam(ArrayRef<const IdentifierInfo *> Names,
                  const IdentifierInfo *Name) {
  auto It = llvm::find(Names, Name);
  if (It == Names.end())
    return std::nullopt;
  return It - Names.begin();
}

std::optional<unsigned>
Sema::findSafeCxxClassLifetime(const IdentifierInfo *Name) const {
  const auto *RD = dyn_cast<CXXRecordDecl>(CurContext);
  if (!RD)
    return std::nullopt;
  auto Params = Context.getClassLifetimeParams(RD);
  return Params ? findLifetimeParam(*Params, Name) : std::nullopt;
}

void Sema::SafeCxxLifetimeScopeRAII::recordUnused(
    const ParsedLifetimeParams &Params, SourceLocation FunctionLoc) {
  assert(Active && "no lifetime scope entered");
  if (!Params.EndLoc.isValid())
    return;
  // A lifetime in an outlives-constraint is used, as in Rust.
  llvm::SmallBitVector Used = S.SafeCxxLifetimeScopes.back().Used;
  unsigned N = Params.Names.size();
  auto Mark = [&](unsigned Index) {
    if (Index < N)
      Used.set(Index);
  };
  for (const LifetimeConstraint &C : Params.Constraints) {
    Mark(C.Longer);
    Mark(C.Shorter);
  }
  for (const LifetimeTypeConstraint &C : Params.TypeConstraints) {
    if (!C.LongerType)
      Mark(C.Longer);
    if (!C.ShorterType)
      Mark(C.Shorter);
  }
  unsigned NumUnused = N - Used.count();
  for (unsigned I = 0; I != N; ++I) {
    if (Used.test(I))
      continue;
    // Remove the name with a comma next to it, or the whole list with its
    // only name.
    CharSourceRange Remove;
    if (N == 1 && Params.TypeConstraints.empty())
      Remove = CharSourceRange::getTokenRange(Params.Loc, Params.EndLoc);
    else if (NumUnused == 1 && I != 0)
      Remove = CharSourceRange::getTokenRange(
          S.getLocForEndOfToken(Params.NameLocs[I - 1]), Params.NameLocs[I]);
    else if (NumUnused == 1 && N > 1)
      Remove =
          CharSourceRange::getCharRange(Params.NameLocs[0], Params.NameLocs[1]);
    if (Params.Loc.isMacroID())
      Remove = CharSourceRange();
    // A type has no body that could use it, nor a location of its own.
    if (FunctionLoc.isInvalid())
      FunctionLoc = Params.NameLocs[I];
    S.SafeCxxUnusedLifetimes.insert(
        {{FunctionLoc, I}, {Params.Names[I], Params.NameLocs[I], Remove}});
  }
}

void Sema::DiagnoseUnusedSafeCxxLifetimes() {
  for (const auto &[Key, Unused] : SafeCxxUnusedLifetimes) {
    auto D = Diag(Unused.Loc, diag::warn_unused_lifetime_param)
             << Unused.Name->getName();
    if (Unused.Remove.isValid())
      D << FixItHint::CreateRemoval(Unused.Remove);
  }
  SafeCxxUnusedLifetimes.clear();
}

std::optional<LifetimeArg> Sema::ActOnLifetimeArg(const IdentifierInfo *Name,
                                                  SourceLocation Loc) {
  if (Name->isStr("_"))
    return LifetimeArg::getPlaceholder();

  // Lifetime parameter lists of declarators still being parsed. Each one is a
  // function type that binds lifetimes, so each adds a level of depth.
  unsigned Depth = 0;
  for (SafeCxxLifetimeScope &Scope : llvm::reverse(SafeCxxLifetimeScopes)) {
    if (auto Index = findLifetimeParam(Scope.Names, Name)) {
      Scope.Used.set(*Index);
      return LifetimeArg::getFunctionParam(Depth, *Index, Name);
    }
    ++Depth;
  }

  // The lifetime parameters of enclosing functions, then of the innermost
  // enclosing class.
  for (const DeclContext *DC = CurContext; DC; DC = DC->getParent()) {
    if (const auto *FD = dyn_cast<FunctionDecl>(DC)) {
      // A lambda's call operator has no type while its declarator is parsed;
      // its lifetime parameters are in SafeCxxLifetimeScopes then.
      if (FD->getType().isNull())
        continue;
      const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
      const FunctionLifetimeInfo *Info = FPT ? FPT->getLifetimeInfo() : nullptr;
      if (Info && Info->getNumParams()) {
        if (auto Index = findLifetimeParam(Info->getParamNames(), Name)) {
          SafeCxxUnusedLifetimes.erase({FD->getLocation(), *Index});
          return LifetimeArg::getFunctionParam(Depth, *Index, Name);
        }
        ++Depth;
      }
      continue;
    }
    if (const auto *RD = dyn_cast<CXXRecordDecl>(DC)) {
      // A closure sees the lifetimes of the function it is in, as a Rust
      // closure does.
      if (RD->isLambda())
        continue;
      if (auto Params = Context.getClassLifetimeParams(RD))
        if (auto Index = findLifetimeParam(*Params, Name))
          return LifetimeArg::getClassParam(*Index, Name);
      break;
    }
    if (!isa<BlockDecl, CapturedDecl>(DC))
      break;
  }

  Diag(Loc, diag::err_lifetime_undeclared) << Name->getName();
  return std::nullopt;
}

void Sema::ActOnClassLifetimeParams(Decl *TagD,
                                    const ParsedLifetimeParams &Params) {
  if (!TagD)
    return;
  if (auto *Template = dyn_cast<ClassTemplateDecl>(TagD))
    TagD = Template->getTemplatedDecl();
  auto *RD = dyn_cast<CXXRecordDecl>(TagD);
  if (!RD)
    return;

  // Every declaration of the class repeats its lifetime parameters.
  if (auto Previous = Context.getClassLifetimeParams(RD)) {
    if (!llvm::equal(*Previous, Params.Names) ||
        Context.getStaticClassLifetimes(RD) != Params.StaticDefaults) {
      Diag(Params.Loc, diag::err_class_lifetime_params_mismatch) << RD;
      if (const CXXRecordDecl *Prev = RD->getPreviousDecl())
        Diag(Prev->getLocation(), diag::note_previous_lifetime_params);
    }
    return;
  }
  Context.setClassLifetimeParams(RD, Params.Names);
  if (Params.StaticDefaults)
    RD->getCanonicalDecl()->addAttr(SafeCxxStaticLifetimesAttr::CreateImplicit(
        Context, Params.StaticDefaults, Params.Loc));
  Context.setClassLifetimeConstraints(RD, Params.Constraints,
                                      Params.TypeConstraints);
}

QualType Sema::BuildLifetimeBoundType(QualType T,
                                      ArrayRef<ParsedLifetimeArg> Args) {
  if (Args.empty() || T.isNull())
    return T;
  SourceLocation Loc = Args.front().SlashLoc;
  SmallVector<LifetimeArg, 2> Resolved;
  for (const ParsedLifetimeArg &Arg : Args)
    Resolved.push_back(Arg.Arg);

  if (!T->isDependentType()) {
    if (T->isBorrowType()) {
      if (Args.size() > 1) {
        Diag(Args[1].SlashLoc, diag::err_lifetime_args_too_many)
            << /*borrow*/ 0 << T << 1;
        return T;
      }
    } else {
      // A class has its named lifetime parameters and, if it is a class
      // template specialization, the ones it invents for its template
      // arguments.
      const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
      bool Declared = RD && Context.getClassLifetimeParams(RD);
      unsigned NumParams = RD ? Context.getNumClassLifetimeParams(RD) : 0;
      if (!Declared && NumParams == 0) {
        Diag(Loc, diag::err_lifetime_args_on_type) << T;
        return T;
      }
      if (Args.size() > NumParams) {
        Diag(Args[NumParams].SlashLoc, diag::err_lifetime_args_too_many)
            << /*class*/ 1 << T << NumParams;
        return T;
      }
    }
  }
  return Context.getLifetimeBoundType(T, Resolved);
}

bool Sema::ActOnSafeCxxNestedNameSpecifierLifetimes(
    CXXScopeSpec &SS, ParsedType Ty, ArrayRef<ParsedLifetimeArg> Args,
    SourceLocation ColonColonLoc) {
  TypeSourceInfo *TSI = nullptr;
  QualType T = GetTypeFromParser(Ty, &TSI);
  if (T.isNull() || Args.empty())
    return true;
  if (!T->isDependentType() && !T->isRecordType()) {
    Diag(Args.front().SlashLoc, diag::err_expected_class_or_namespace)
        << T << getLangOpts().CPlusPlus;
    return true;
  }
  TypeLocBuilder TLB;
  if (TSI)
    TLB.pushFullCopy(TSI->getTypeLoc());
  else
    TLB.pushTrivial(Context, T, Args.front().SlashLoc);
  QualType Bound = BuildLifetimeBoundType(T, Args);
  if (isa<LifetimeBoundType>(Bound) && Bound != T) {
    auto TL = TLB.push<LifetimeBoundTypeLoc>(Bound);
    TL.setSlashLoc(Args.front().SlashLoc);
    TL.setEndLoc(Args.back().NameLoc);
  }
  SS = CXXScopeSpec();
  SS.Make(Context, TLB.getTypeLocInContext(Context, Bound), ColonColonLoc);
  return false;
}

bool Sema::isSafeCxxDeferredInit(const VarDecl *Var) const {
  QualType T = Var->getType();
  if (!Var->isLocalVarDecl() || !Var->hasLocalStorage() ||
      Var->isExceptionVariable() || Var->isConstexpr() ||
      T.isConstQualified() || T.isVolatileQualified() || !T->isRecordType())
    return false;
  const auto *FD = dyn_cast<FunctionDecl>(Var->getDeclContext());
  return FD && isSafeFunctionType(FD->getType()->getAs<FunctionProtoType>());
}

void Sema::noteSafeCxxSharedMatchBinding(const Expr *E) {
  if (!E)
    return;
  const auto *DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
  const auto *BD = DRE ? dyn_cast<BindingDecl>(DRE->getDecl()) : nullptr;
  if (BD && SafeCxxSharedMatchBindings.contains(BD))
    Diag(BD->getLocation(), diag::note_safecxx_match_shared_binding)
        << BD->getName();
}

const FunctionLifetimeInfo *Sema::BuildFunctionLifetimeInfo(
    const ParsedLifetimeParams *Params, QualType ResultType,
    ArrayRef<QualType> ParamTypes, SourceLocation Loc, bool FirstParamIsSelf,
    ArrayRef<FixItHint> ElisionFixes) {
  const FunctionLifetimeInfo *Declared = nullptr;
  if (Params)
    Declared = Context.getFunctionLifetimeInfo(
        Params->Names, Params->Names.size(), Params->Constraints, {},
        Params->TypeConstraints);
  bool ReturnElisionFailed;
  const FunctionLifetimeInfo *Info = Context.normalizeFunctionLifetimeInfo(
      Declared, QualType(), {}, ResultType, ParamTypes, ReturnElisionFailed,
      FirstParamIsSelf,
      /*SelfIsImplSubject=*/isSafeCxxImplRecord(dyn_cast<Decl>(CurContext)));
  if (ReturnElisionFailed)
    DiagnoseReturnLifetimeElision(Info, Loc, ElisionFixes);
  return Info;
}

void Sema::addMissingLifetimeFixIts(TypeLoc TL, StringRef Name,
                                    SmallVectorImpl<FixItHint> &Out) {
  std::string Arg = ("/" + Name).str();
  auto InsertAfter = [&](SourceLocation Loc) {
    SourceLocation End = getLocForEndOfToken(Loc);
    if (End.isValid())
      Out.push_back(FixItHint::CreateInsertion(End, Arg));
  };
  // Whether the type being looked at has a lifetime argument.
  bool Annotated = false;
  while (!TL.isNull()) {
    if (auto LB = TL.getAs<LifetimeBoundTypeLoc>()) {
      Annotated = true;
      TL = LB.getInnerLoc();
      continue;
    }
    if (auto Q = TL.getAs<QualifiedTypeLoc>()) {
      TL = Q.getUnqualifiedLoc();
      continue;
    }
    if (auto P = TL.getAs<ParenTypeLoc>()) {
      TL = P.getInnerLoc();
      continue;
    }
    if (auto B = TL.getAs<BorrowTypeLoc>()) {
      if (!Annotated)
        InsertAfter(B.getCaretLoc());
      Annotated = false;
      TL = B.getPointeeLoc();
      continue;
    }
    if (auto P = TL.getAs<PointerTypeLoc>()) {
      Annotated = false;
      TL = P.getPointeeLoc();
      continue;
    }
    break;
  }
  if (TL.isNull() || Annotated || TL.getType()->isDependentType())
    return;
  if (const CXXRecordDecl *RD = TL.getType()->getAsCXXRecordDecl())
    if (RD->hasDefinition() && Context.getNumClassLifetimeParams(RD) == 1)
      InsertAfter(TL.getEndLoc());
}

void Sema::CheckClassLifetimeParamsUsed(const CXXRecordDecl *RD) {
  // Only the declaration that has the lifetime-parameter-list is checked;
  // instantiations repeat the pattern's members.
  if (RD->isInvalidDecl() || RD->getTemplateInstantiationPattern())
    return;
  std::optional<ArrayRef<const IdentifierInfo *>> Names =
      Context.getClassLifetimeParams(RD);
  if (!Names && !isSafeCxxSafetyOn(RD->getLocation()))
    return;
  unsigned NumNames = Names ? Names->size() : 0;

  llvm::BitVector Used(NumNames);
  SmallVector<LifetimeArg, 8> Args;
  auto Mark = [&](ArrayRef<LifetimeArg> Uses) {
    for (LifetimeArg Arg : Uses)
      if (Arg.getKind() == LifetimeArg::ClassParam && Arg.getIndex() < NumNames)
        Used.set(Arg.getIndex());
  };
  // A choice's members are its alternatives' payloads, not its storage union.
  SmallVector<const ValueDecl *, 8> Members;
  if (RD->isChoice()) {
    for (const Decl *D : RD->decls())
      if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
          Alt && Alt->hasPayload())
        Members.push_back(Alt);
  } else {
    for (const FieldDecl *Field : RD->fields())
      Members.push_back(Field);
  }
  // A class with no lifetime parameters is offered Rust's suggestion: a
  // lifetime parameter 'a, named on each member that needs it. The parameter
  // is inserted with the first such member's fix.
  bool CanIntroduce = NumNames == 0 && RD->getIdentifier() &&
                      !isa<ClassTemplateSpecializationDecl>(RD) &&
                      RD->getLocation().isValid() &&
                      !RD->getLocation().isMacroID();
  bool Introduced = false;
  for (const ValueDecl *Member : Members) {
    QualType FieldType =
        isa<ChoiceAlternativeDecl>(Member)
            ? cast<ChoiceAlternativeDecl>(Member)->getPayloadType()
            : Member->getType();
    Args.clear();
    Context.collectMemberLifetimeArgs(FieldType, Args, RD);
    // As in Rust ("missing lifetime specifier"), every lifetime a member
    // holds is named: a lifetime parameter of the class, or 'static'. An
    // unnamed one would let a borrow escape into the object unchecked.
    if (llvm::any_of(Args, [](LifetimeArg Arg) {
          return Arg.getKind() == LifetimeArg::Unbound ||
                 Arg.getKind() == LifetimeArg::Placeholder;
        })) {
      Diag(Member->getLocation(), diag::err_class_member_lifetime_missing)
          << isa<ChoiceAlternativeDecl>(Member) << Member << FieldType;
      const auto *Field = dyn_cast<FieldDecl>(Member);
      if (CanIntroduce && Field && Field->getTypeSourceInfo()) {
        SmallVector<FixItHint, 2> Fixes;
        addMissingLifetimeFixIts(Field->getTypeSourceInfo()->getTypeLoc(), "a",
                                 Fixes);
        SourceLocation NameEnd = getLocForEndOfToken(RD->getLocation());
        if (!Fixes.empty() && NameEnd.isValid()) {
          auto Note = Diag(Fixes.front().RemoveRange.getBegin(),
                           diag::note_lifetime_introduce_named)
                      << "a";
          if (!Introduced)
            Note << FixItHint::CreateInsertion(NameEnd, "/(a)");
          Introduced = true;
          for (const FixItHint &Fix : Fixes)
            Note << Fix;
        }
      }
    }
    Mark(Args);
    // A pointer to a function whose signature names the class's lifetimes.
    QualType Pointee = FieldType;
    while (const Type *Ptr = Pointee->getAs<PointerType>())
      Pointee = Ptr->getPointeeType();
    if (const auto *FPT = Pointee->getAs<FunctionProtoType>())
      if (const FunctionLifetimeInfo *Info = FPT->getLifetimeInfo())
        Mark(Info->getArgs());
  }

  for (unsigned I = 0; I != NumNames; ++I)
    if (!Used.test(I))
      Diag(RD->getLocation(), diag::err_class_lifetime_unused)
          << (*Names)[I]->getName() << RD;
}

void Sema::DiagnoseReturnLifetimeElision(const FunctionLifetimeInfo *Info,
                                         SourceLocation Loc,
                                         ArrayRef<FixItHint> Fixes) {
  unsigned NumParams = Info ? Info->getNumParams() : 0;
  Diag(Loc, diag::err_lifetime_return_elision) << (NumParams != 0) << NumParams;
  if (!Fixes.empty()) {
    auto Note = Diag(Fixes.front().RemoveRange.getBegin(),
                     diag::note_lifetime_introduce_named)
                << "a";
    for (const FixItHint &Fix : Fixes)
      Note << Fix;
  }
}
