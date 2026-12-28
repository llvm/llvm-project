//===--- SemaSafeCxxInterface.cpp - Interfaces and impls ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements semantic analysis for the interfaces of Safe C++: impls,
// dyn types, send and sync, and the uses of the interfaces of std2.
//
//===----------------------------------------------------------------------===//

#include "SafeCxxSemaUtils.h"
#include "TypeLocBuilder.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Analysis/Analyses/SafeCxx/MIR.h"
#include "clang/Analysis/Analyses/SafeCxx/RegionInference.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Sema/EnterExpressionEvaluationContext.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/ScopeInfo.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/Template.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/ConvertUTF.h"

using namespace clang;
using namespace clang::safecxx;

/// The template template parameter `template <class> class Interface` at
/// position \p Position of an implicit class template.
static TemplateTemplateParmDecl *
createSafeCxxInterfaceParam(ASTContext &Context, unsigned Position) {
  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  auto *InnerParam = TemplateTypeParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/1, /*P=*/0,
      /*Id=*/nullptr, /*Typename=*/false, /*ParameterPack=*/false);
  InnerParam->setImplicit();
  NamedDecl *InnerParamDecls[] = {InnerParam};
  auto *InnerParams = TemplateParameterList::Create(
      Context, SourceLocation(), SourceLocation(), InnerParamDecls,
      SourceLocation(), /*RequiresClause=*/nullptr);
  auto *InterfaceParam = TemplateTemplateParmDecl::Create(
      Context, TU, SourceLocation(), /*D=*/0, Position,
      /*ParameterPack=*/false, &Context.Idents.get("Interface"),
      TNK_Type_template, /*Typename=*/false, InnerParams);
  InterfaceParam->setImplicit();
  // Its context becomes the pattern record, where a declaration needs an
  // access specifier.
  InterfaceParam->setAccess(AS_public);
  return InterfaceParam;
}

ClassTemplateDecl *Sema::getSafeCxxDynTemplate() {
  if (SafeCxxDynTemplate)
    return SafeCxxDynTemplate;

  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  IdentifierInfo *II = &Context.Idents.get(SafeCxxDynTemplateName);
  for (NamedDecl *D : TU->lookup(II))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D); isSafeCxxDynTemplate(TD))
      return SafeCxxDynTemplate = TD;

  // template <template <class> class Interface, bool Send, bool Sync>
  // struct __safecxx_dyn/(b = static);
  auto MarkerParam = [&](unsigned Position, StringRef Name) {
    auto *Param = NonTypeTemplateParmDecl::Create(
        Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, Position,
        &Context.Idents.get(Name), Context.BoolTy, /*ParameterPack=*/false,
        Context.getTrivialTypeSourceInfo(Context.BoolTy));
    Param->setImplicit();
    return Param;
  };
  NamedDecl *ParamDecls[] = {createSafeCxxInterfaceParam(Context, 0),
                             MarkerParam(1, "Send"), MarkerParam(2, "Sync")};
  auto *Params = TemplateParameterList::Create(
      Context, SourceLocation(), SourceLocation(), ParamDecls, SourceLocation(),
      /*RequiresClause=*/nullptr);
  auto *Pattern = CXXRecordDecl::Create(Context, TagTypeKind::Struct, TU,
                                        SourceLocation(), SourceLocation(), II);
  Pattern->setImplicit();
  auto *TD = ClassTemplateDecl::Create(Context, TU, SourceLocation(),
                                       DeclarationName(II), Params, Pattern);
  TD->setImplicit();
  Pattern->setDescribedClassTemplate(TD);
  // What the object borrows outlives b.
  Context.setClassLifetimeParams(Pattern, {&Context.Idents.get("b")});
  Pattern->addAttr(SafeCxxStaticLifetimesAttr::CreateImplicit(
      Context, /*Mask=*/1, SourceLocation()));
  attachSafeCxxImplicitTemplateToGlobalModule(TD);
  TU->addDecl(TD);
  return SafeCxxDynTemplate = TD;
}

TypeResult Sema::ActOnSafeCxxDynType(SourceLocation DynLoc,
                                     TemplateName Interface,
                                     SourceLocation InterfaceLoc, bool Send,
                                     bool Sync, SourceLocation EndLoc) {
  // An interface that isn't defined yet is checked where the type is used.
  auto *TD = dyn_cast_or_null<ClassTemplateDecl>(Interface.getAsTemplateDecl());
  const CXXRecordDecl *Definition = nullptr;
  for (ClassTemplateDecl *Pattern = TD; Pattern && !Definition;
       Pattern = Pattern->getInstantiatedFromMemberTemplate())
    Definition = Pattern->getTemplatedDecl()->getDefinition();
  if (Definition && !Definition->isBeingDefined() &&
      !checkSafeCxxDynInterface(TD, InterfaceLoc, /*Diagnose=*/true))
    return true;

  TemplateArgumentListInfo Args(DynLoc, EndLoc);
  Args.addArgument(getSafeCxxInterfaceArgument(Interface, InterfaceLoc));
  for (bool Marker : {Send, Sync}) {
    auto *Lit =
        CXXBoolLiteralExpr::Create(Context, Marker, Context.BoolTy, EndLoc);
    Args.addArgument(
        TemplateArgumentLoc(TemplateArgument(Lit, /*IsCanonical=*/false), Lit));
  }
  QualType Dyn = CheckTemplateIdType(ElaboratedTypeKeyword::None,
                                     TemplateName(getSafeCxxDynTemplate()),
                                     DynLoc, Args, /*Scope=*/nullptr,
                                     /*ForNestedNameSpecifier=*/false);
  if (Dyn.isNull())
    return true;

  TypeLocBuilder TLB;
  TLB.push<TemplateSpecializationTypeLoc>(Dyn).set(
      SourceLocation(), NestedNameSpecifierLoc(), SourceLocation(), DynLoc,
      Args);
  return CreateParsedType(Dyn, TLB.getTypeSourceInfo(Context, Dyn));
}

ClassTemplateDecl *Sema::getSafeCxxImplTemplate() {
  if (SafeCxxImplTemplate)
    return SafeCxxImplTemplate;

  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  IdentifierInfo *II = &Context.Idents.get(SafeCxxImplTemplateName);
  for (NamedDecl *D : TU->lookup(II))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D); isSafeCxxImplTemplate(TD))
      return SafeCxxImplTemplate = TD;

  // template <class Self, template <class> class Interface>
  // struct __safecxx_impl;
  auto *SelfParam = TemplateTypeParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, /*P=*/0,
      &Context.Idents.get("Self"), /*Typename=*/false,
      /*ParameterPack=*/false);
  SelfParam->setImplicit();
  NamedDecl *ParamDecls[] = {SelfParam,
                             createSafeCxxInterfaceParam(Context, 1)};
  auto *Params = TemplateParameterList::Create(
      Context, SourceLocation(), SourceLocation(), ParamDecls, SourceLocation(),
      /*RequiresClause=*/nullptr);
  auto *Pattern = CXXRecordDecl::Create(Context, TagTypeKind::Struct, TU,
                                        SourceLocation(), SourceLocation(), II);
  Pattern->setImplicit();
  auto *TD = ClassTemplateDecl::Create(Context, TU, SourceLocation(),
                                       DeclarationName(II), Params, Pattern);
  TD->setImplicit();
  Pattern->setDescribedClassTemplate(TD);
  attachSafeCxxImplicitTemplateToGlobalModule(TD);
  TU->addDecl(TD);
  return SafeCxxImplTemplate = TD;
}

TemplateArgumentLoc Sema::getSafeCxxInterfaceArgument(TemplateName Interface,
                                                      SourceLocation Loc) {
  // Only a dependent name has a qualifier; a resolved one is the template.
  NestedNameSpecifierLocBuilder Qualifier;
  if (const DependentTemplateName *DTN = Interface.getAsDependentTemplateName())
    Qualifier.MakeTrivial(Context, DTN->getQualifier(), Loc);
  return TemplateArgumentLoc(Context, TemplateArgument(Interface),
                             /*TemplateKWLoc=*/SourceLocation(),
                             Qualifier.getWithLocInContext(Context), Loc);
}

/// The type `impl<Self, Interface>`, or null on error.
static QualType buildSafeCxxImplType(Sema &S, QualType Self,
                                     TemplateName Interface,
                                     SourceLocation Loc) {
  ASTContext &Context = S.Context;
  TemplateArgumentListInfo Args(Loc, Loc);
  Args.addArgument(TemplateArgumentLoc(
      TemplateArgument(Self), Context.getTrivialTypeSourceInfo(Self, Loc)));
  Args.addArgument(S.getSafeCxxInterfaceArgument(Interface, Loc));
  return S.CheckTemplateIdType(ElaboratedTypeKeyword::None,
                               TemplateName(S.getSafeCxxImplTemplate()), Loc,
                               Args, /*Scope=*/nullptr,
                               /*ForNestedNameSpecifier=*/false);
}

QualType Sema::getSafeCxxSelfType(CXXRecordDecl *RD) {
  if (isSafeCxxInterface(RD))
    if (ClassTemplateDecl *TD = RD->getDescribedClassTemplate()) {
      auto *Param =
          cast<TemplateTypeParmDecl>(TD->getTemplateParameters()->getParam(0));
      return Context.getTemplateTypeParmType(Param->getDepth(),
                                             Param->getIndex(),
                                             /*ParameterPack=*/false, Param);
    }
  if (isSafeCxxImplRecord(RD)) {
    if (auto *PS = dyn_cast<ClassTemplatePartialSpecializationDecl>(RD)) {
      if (const ASTTemplateArgumentListInfo *Written =
              PS->getTemplateArgsAsWritten();
          Written && Written->NumTemplateArgs == 2)
        return Written->arguments()[0].getArgument().getAsType();
    } else {
      const TemplateArgumentList &Args =
          cast<ClassTemplateSpecializationDecl>(RD)->getTemplateArgs();
      if (Args.size() == 2 && Args[0].getKind() == TemplateArgument::Type)
        return Args[0].getAsType();
    }
  }
  return Context.getCanonicalTagType(RD);
}

NamedDecl *Sema::ActOnSafeCxxInterfaceSelfParameter(Scope *S,
                                                    SourceLocation Loc,
                                                    unsigned Depth) {
  NamedDecl *Param = ActOnTypeParameter(
      S, /*Typename=*/false, /*EllipsisLoc=*/SourceLocation(), Loc,
      &Context.Idents.get("self_type"), Loc, Depth, /*Position=*/0,
      /*EqualLoc=*/SourceLocation(), /*DefaultArg=*/nullptr,
      /*HasTypeConstraint=*/false);
  // Not marked implicit: an implicit type parameter is an invented one, which
  // prints as 'auto'.
  return Param;
}

Decl *Sema::ActOnSafeCxxAssociatedType(Scope *S, AccessSpecifier AS,
                                       SourceLocation TypenameLoc,
                                       IdentifierInfo *Name,
                                       SourceLocation NameLoc) {
  auto *RD = dyn_cast<CXXRecordDecl>(CurContext);
  ClassTemplateDecl *Interface = RD ? RD->getDescribedClassTemplate() : nullptr;
  if (!Interface || !isSafeCxxInterface(RD))
    return nullptr;

  // using Name = typename impl<self_type, I>::Name;
  QualType Impl = buildSafeCxxImplType(*this, getSafeCxxSelfType(RD),
                                       TemplateName(Interface), NameLoc);
  if (Impl.isNull())
    return nullptr;
  QualType T = Context.getDependentNameType(
      ElaboratedTypeKeyword::Typename, NestedNameSpecifier(Impl.getTypePtr()),
      Name);
  auto *Alias =
      TypeAliasDecl::Create(Context, CurContext, TypenameLoc, NameLoc, Name,
                            Context.getTrivialTypeSourceInfo(T, NameLoc));
  Alias->setAccess(AS);
  Alias->addAttr(SafeCxxAssociatedTypeAttr::CreateImplicit(Context, NameLoc));

  LookupResult Previous(*this, Name, NameLoc, LookupOrdinaryName,
                        forRedeclarationInCurContext());
  LookupName(Previous, S);
  FilterLookupForScope(Previous, CurContext, S, /*ConsiderLinkage=*/false,
                       /*AllowInlineNamespace=*/false);
  if (!Previous.empty()) {
    NamedDecl *Old = Previous.getRepresentativeDecl();
    Diag(NameLoc, diag::err_redefinition) << Name;
    Diag(Old->getLocation(), diag::note_previous_definition);
    Alias->setInvalidDecl();
  }
  PushOnScopeChains(Alias, S);
  return Alias;
}

TemplateName Sema::getSafeCxxInterfaceOfType(QualType T, SourceLocation Loc) {
  if (T.isNull())
    return TemplateName();
  const TemplateDecl *Template = nullptr;
  if (const auto *RD = T->getAsCXXRecordDecl()) {
    if (const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD))
      Template = Spec->getSpecializedTemplate();
    else
      Template = RD->getDescribedClassTemplate();
  } else if (const auto *TST =
                 dyn_cast<TemplateSpecializationType>(T.getCanonicalType())) {
    Template = TST->getTemplateName().getAsTemplateDecl();
  }
  if (!isSafeCxxInterfaceTemplate(Template))
    return TemplateName();

  DeclContext *DC = computeDeclContext(T);
  if (!DC)
    return Context.getDependentTemplateName(
        {NestedNameSpecifier(T.getTypePtr()),
         &Context.Idents.get(SafeCxxInterfaceMemberName),
         /*HasTemplateKeyword=*/false});
  if (!T->isDependentType() &&
      RequireCompleteType(Loc, T, diag::err_incomplete_type))
    return TemplateName();
  return TemplateName(getSafeCxxMemberInterface(cast<CXXRecordDecl>(DC)));
}

TemplateName Sema::ActOnSafeCxxInterfaceTemplateId(const CXXScopeSpec &SS,
                                                   SourceLocation NameLoc) {
  if (SS.isInvalid())
    return TemplateName();
  NestedNameSpecifier NNS = SS.getScopeRep();
  if (NNS.getKind() != NestedNameSpecifier::Kind::Type)
    return TemplateName();
  QualType T(NNS.getAsType(), 0);
  TemplateName Interface = getSafeCxxInterfaceOfType(T, NameLoc);
  if (Interface.isNull())
    Diag(NameLoc, diag::err_safecxx_impl_not_interface) << T;
  return Interface;
}

TemplateName Sema::ActOnSafeCxxImplInterfaceName(Scope *S, CXXScopeSpec &SS,
                                                 IdentifierInfo *Name,
                                                 SourceLocation NameLoc) {
  // An interface that is a member of a dependent class ('from<T>::conv' in
  // a template impl) is found when the impl is matched against a type.
  if (SS.isSet() && !SS.isInvalid() && isDependentScopeSpecifier(SS))
    return Context.getDependentTemplateName(
        {SS.getScopeRep(), Name, /*HasTemplateKeyword=*/false});

  LookupResult R(*this, Name, NameLoc, LookupOrdinaryName);
  LookupParsedName(R, S, &SS, /*ObjectType=*/QualType());
  if (R.isAmbiguous())
    return TemplateName();
  if (R.empty()) {
    Diag(NameLoc, diag::err_undeclared_var_use) << Name;
    return TemplateName();
  }
  // An alias of `from<int>`, or the name of an interface template in its own
  // body, where it is the interface being defined.
  if (auto *Type = R.getAsSingle<TypeDecl>()) {
    QualType T = Context.getTypeDeclType(Type);
    if (TemplateName Interface = getSafeCxxInterfaceOfType(T, NameLoc);
        !Interface.isNull()) {
      SS.clear();
      SS.Make(Context,
              Context.getTrivialTypeSourceInfo(T, NameLoc)->getTypeLoc(),
              NameLoc);
      return Interface;
    }
  }
  auto *TD = R.getAsSingle<ClassTemplateDecl>();
  if (!TD || !isSafeCxxInterface(TD)) {
    if (isSafeCxxInterfaceTemplate(TD)) {
      diagnoseMissingTemplateArguments(TemplateName(TD), NameLoc);
      return TemplateName();
    }
    Diag(NameLoc, diag::err_safecxx_impl_not_interface) << Name;
    return TemplateName();
  }
  return TemplateName(TD);
}

bool Sema::isSafeCxxContextualKeyword(Scope *S, IdentifierInfo *II,
                                      SourceLocation Loc) {
  if (!isSafeCxxSafetyOn(Loc))
    return false;
  LookupResult R(*this, II, Loc, LookupOrdinaryName);
  R.suppressDiagnostics();
  LookupName(R, S);
  return R.empty();
}

void Sema::CheckSafeCxxInterfaceMembers(CXXRecordDecl *RD) {
  if (RD->getNumBases())
    Diag(RD->bases_begin()->getBeginLoc(), diag::err_safecxx_interface_base);
  for (Decl *D : RD->decls()) {
    if (D->isImplicit() || isa<AccessSpecDecl, StaticAssertDecl>(D))
      continue;
    if (isa<TypedefNameDecl>(D))
      continue;
    if (FunctionDecl *FD = D->getAsFunction();
        FD && isa<CXXMethodDecl>(FD) &&
        !isa<CXXConstructorDecl, CXXDestructorDecl, CXXConversionDecl>(FD))
      continue;
    Diag(D->getLocation(), diag::err_safecxx_interface_member);
    // A nested class is complete by now, and a complete definition can't be
    // marked invalid; the error above is enough.
    if (!isa<TagDecl>(D))
      D->setInvalidDecl();
  }
}

/// The interface I of the impl \p Impl, a specialization `impl<X, I>`, and
/// in \p Self its implementing type X; null if \p Impl is not one.
static ClassTemplateDecl *getSafeCxxImplInterface(const CXXRecordDecl *Impl,
                                                  QualType &Self) {
  const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(Impl);
  if (!Spec || !isSafeCxxImplRecord(Spec))
    return nullptr;
  const TemplateArgumentList &Args = Spec->getTemplateArgs();
  if (Args.size() != 2 || Args[0].getKind() != TemplateArgument::Type ||
      Args[1].getKind() != TemplateArgument::Template)
    return nullptr;
  auto *Interface = dyn_cast_or_null<ClassTemplateDecl>(
      Args[1].getAsTemplate().getAsTemplateDecl());
  if (!Interface || !isSafeCxxInterface(Interface))
    return nullptr;
  Self = Args[0].getAsType();
  return Interface;
}

/// The type `I<Self>`, the interface \p Interface instantiated for the
/// implementing type \p Self, or null on error.
static QualType buildSafeCxxInterfaceType(Sema &S, ClassTemplateDecl *Interface,
                                          QualType Self, SourceLocation Loc) {
  TemplateArgumentListInfo Args(Loc, Loc);
  Args.addArgument(TemplateArgumentLoc(
      TemplateArgument(Self), S.Context.getTrivialTypeSourceInfo(Self, Loc)));
  return S.CheckTemplateIdType(ElaboratedTypeKeyword::None,
                               TemplateName(Interface), Loc, Args,
                               /*Scope=*/nullptr,
                               /*ForNestedNameSpecifier=*/false);
}

/// The declaration in the interface of the member \p IM of an interface
/// instantiated for some type.
static const FunctionDecl *getSafeCxxInterfacePattern(const FunctionDecl *IM) {
  if (const FunctionDecl *Pattern = IM->getTemplateInstantiationPattern())
    return Pattern;
  if (const FunctionTemplateDecl *FTD = IM->getDescribedFunctionTemplate())
    if (const FunctionTemplateDecl *From =
            FTD->getInstantiatedFromMemberTemplate())
      return From->getTemplatedDecl();
  return IM;
}

/// Whether the member \p IM of an interface instantiated for some type is a
/// default method: the interface defines it.
static bool isSafeCxxInterfaceDefault(const FunctionDecl *IM) {
  const FunctionDecl *Pattern = getSafeCxxInterfacePattern(IM);
  return Pattern->isDefined() || Pattern->hasSkippedBody() ||
         Pattern->isLateTemplateParsed() ||
         Pattern->doesThisDeclarationHaveABody();
}

/// Completes the classes in the parameter and return types of \p FD, through
/// borrows, pointers, references, arrays and slices. Whether there were any to
/// complete.
static bool completeSafeCxxSignature(Sema &S, const FunctionDecl *FD,
                                     SourceLocation Loc) {
  bool Completed = false;
  auto Complete = [&](QualType T) {
    T = T.getCanonicalType();
    while (true) {
      if (T->isBorrowType() || T->isPointerType() || T->isReferenceType())
        T = T->getPointeeType();
      else if (const ArrayType *AT = T->getAsArrayTypeUnsafe())
        T = AT->getElementType();
      else if (T->isSafeCxxSliceType())
        T = S.Context.getSafeCxxSliceElementType(T);
      else
        break;
    }
    if (T->isRecordType() && T->isIncompleteType())
      Completed |= S.isCompleteType(Loc, T);
  };
  Complete(FD->getReturnType());
  for (const ParmVarDecl *P : FD->parameters())
    Complete(P->getType());
  return Completed;
}

void Sema::CheckSafeCxxImpl(ClassTemplateSpecializationDecl *Impl) {
  if (Impl->isInvalidDecl())
    return;
  QualType Self;
  ClassTemplateDecl *Interface = getSafeCxxImplInterface(Impl, Self);
  if (!Interface)
    return;
  // An interface declared in a class template is defined in that template;
  // its member template in a specialization of the class has no definition
  // of its own until it is instantiated for a type.
  CXXRecordDecl *Pattern = nullptr;
  for (ClassTemplateDecl *TD = Interface; TD && !Pattern;
       TD = TD->getInstantiatedFromMemberTemplate())
    Pattern = TD->getTemplatedDecl()->getDefinition();
  // An impl instantiated from a template impl is diagnosed at the template,
  // under the instantiation's context notes.
  SourceLocation Loc = Impl->getLocation();
  if (Loc.isInvalid())
    if (auto *Partial = dyn_cast<ClassTemplatePartialSpecializationDecl *>(
            Impl->getSpecializedTemplateOrPartial()))
      Loc = Partial->getLocation();
  if (Loc.isInvalid())
    Loc = Impl->getPointOfInstantiation();
  if (!Pattern) {
    Diag(Loc, diag::err_incomplete_type)
        << Context.getCanonicalTagType(Interface->getTemplatedDecl());
    return;
  }

  // Members are named 'I::name' and 'impl<X, I>::name' in diagnostics.
  auto InterfaceMember = [&](const NamedDecl *M) {
    std::string Name;
    llvm::raw_string_ostream OS(Name);
    OS << *Interface << "::" << M->getName();
    return Name;
  };
  std::string ImplName;
  {
    llvm::raw_string_ostream OS(ImplName);
    Impl->getNameForDiagnostic(OS, getPrintingPolicy(), /*Qualified=*/false);
  }
  auto ImplMember = [&](const NamedDecl *M) {
    return ImplName + "::" + M->getNameAsString();
  };

  // Each associated type must be declared before the interface's member
  // declarations, which name them, can be instantiated for Self.
  bool Missing = false;
  for (Decl *D : Pattern->decls()) {
    auto *Alias = dyn_cast<TypedefNameDecl>(D);
    if (!Alias || !Alias->hasAttr<SafeCxxAssociatedTypeAttr>())
      continue;
    if (llvm::any_of(Impl->lookup(Alias->getDeclName()),
                     [](NamedDecl *ND) { return isa<TypeDecl>(ND); }))
      continue;
    Diag(Loc, diag::err_safecxx_impl_missing_associated_type)
        << InterfaceMember(Alias) << Impl;
    Diag(Alias->getLocation(), diag::note_safecxx_interface_member_here)
        << InterfaceMember(Alias);
    Missing = true;
  }
  if (Missing)
    return;

  QualType InterfaceType =
      buildSafeCxxInterfaceType(*this, Interface, Self, Loc);
  if (InterfaceType.isNull() ||
      RequireCompleteType(Loc, InterfaceType, diag::err_incomplete_type))
    return;
  auto *InterfaceRD = InterfaceType->getAsCXXRecordDecl();

  llvm::SmallPtrSet<const CXXMethodDecl *, 8> Implementing;
  for (Decl *D : InterfaceRD->decls()) {
    auto *IM = dyn_cast<CXXMethodDecl>(D);
    if (!IM || IM->isImplicit() || isa<CXXConstructorDecl>(IM) ||
        isa<CXXDestructorDecl>(IM))
      continue;
    CXXMethodDecl *Match = nullptr;
    for (NamedDecl *ND : Impl->lookup(IM->getDeclName()))
      if (auto *M = dyn_cast<CXXMethodDecl>(ND);
          M && isSafeCxxSameSignature(Context, M, IM)) {
        Match = M;
        break;
      }
    const FunctionDecl *IMPattern = getSafeCxxInterfacePattern(IM);
    if (Match) {
      Implementing.insert(Match);
      if (!Match->hasAttr<OverrideAttr>()) {
        Diag(Match->getLocation(), diag::err_safecxx_impl_missing_override)
            << ImplMember(Match) << InterfaceMember(IM);
        Diag(IMPattern->getLocation(), diag::note_safecxx_interface_member_here)
            << InterfaceMember(IM);
      }
      // A call through the interface is compiled as if it never returned.
      if (IMPattern->isNoReturn() && !Match->isNoReturn()) {
        Diag(Match->getLocation(), diag::err_safecxx_impl_not_noreturn)
            << ImplMember(Match) << InterfaceMember(IM);
        Diag(IMPattern->getLocation(), diag::note_safecxx_interface_member_here)
            << InterfaceMember(IM);
      }
      // Code that only knows the interface relies on its declaration: the
      // impl promises at least as much and requires no more.
      if (isSafeFunctionType(IM->getType()->getAs<FunctionProtoType>()) &&
          !isSafeFunctionType(Match->getType()->getAs<FunctionProtoType>())) {
        Diag(Match->getLocation(), diag::err_safecxx_impl_not_safe)
            << ImplMember(Match) << InterfaceMember(IM);
        SourceLocation Insert = getSafeSpecifierInsertLoc(*this, Match);
        if (Insert.isValid())
          Diag(Match->getLocation(), diag::note_safecxx_declare_override_safe)
              << FixItHint::CreateInsertion(Insert, " safe");
        Diag(IMPattern->getLocation(), diag::note_safecxx_interface_member_here)
            << InterfaceMember(IM);
      }
      std::optional<safecxx::mir::UnpromisedOutlives> Needed =
          safecxx::mir::findUnpromisedOutlives(Context, Match, IM);
      // The lifetimes of an incomplete class count as invariant, which can
      // only add relations.
      if (Needed && completeSafeCxxSignature(*this, IM, Match->getLocation()))
        Needed = safecxx::mir::findUnpromisedOutlives(Context, Match, IM);
      if (Needed) {
        Diag(Match->getLocation(), diag::err_safecxx_impl_lifetimes)
            << ImplMember(Match) << Needed->Longer << Needed->ShorterIsStatic
            << Needed->Shorter << InterfaceMember(IM);
        Diag(IMPattern->getLocation(), diag::note_safecxx_interface_member_here)
            << InterfaceMember(IM);
      }
      continue;
    }
    // A method the interface defines is a default for impls that don't.
    if (isSafeCxxInterfaceDefault(IM))
      continue;
    Diag(Loc, diag::err_safecxx_impl_missing_method)
        << InterfaceMember(IM) << Impl;
    Diag(IMPattern->getLocation(), diag::note_safecxx_interface_member_here)
        << InterfaceMember(IM);
  }

  for (Decl *D : Impl->decls()) {
    auto *M = dyn_cast<CXXMethodDecl>(D);
    if (!M || !M->hasAttr<OverrideAttr>() || Implementing.count(M))
      continue;
    Diag(M->getLocation(), diag::err_safecxx_impl_overrides_nothing)
        << ImplMember(M) << Interface;
    Diag(Interface->getLocation(), diag::note_safecxx_interface_declared_here)
        << Interface;
  }
}

/// Whether \p Interface is std2::send or std2::sync, which every type whose
/// subobjects allow it implements; \p Sync says which.
static bool isSafeCxxSendSyncInterface(const ClassTemplateDecl *Interface,
                                       bool &Sync) {
  const IdentifierInfo *II = Interface->getIdentifier();
  if (!II || !(II->isStr("send") || II->isStr("sync")))
    return false;
  const auto *NS =
      dyn_cast<NamespaceDecl>(Interface->getDeclContext()->getRedeclContext());
  if (!NS || !NS->getIdentifier() || !NS->getIdentifier()->isStr("std2") ||
      !NS->getDeclContext()->getRedeclContext()->isTranslationUnit())
    return false;
  Sync = II->isStr("sync");
  return true;
}

bool Sema::ActOnSafeCxxDynMarker(TemplateName Marker, SourceLocation Loc,
                                 bool &Send, bool &Sync) {
  auto *Interface =
      dyn_cast_or_null<ClassTemplateDecl>(Marker.getAsTemplateDecl());
  bool IsSync = false;
  if (!Interface || !isSafeCxxSendSyncInterface(Interface, IsSync)) {
    Diag(Loc, diag::err_safecxx_dyn_marker) << Marker;
    return false;
  }
  (IsSync ? Sync : Send) = true;
  return true;
}

bool Sema::checkSafeCxxDynInterface(ClassTemplateDecl *Interface,
                                    SourceLocation Loc, bool Diagnose) {
  CXXRecordDecl *Pattern = nullptr;
  for (ClassTemplateDecl *TD = Interface; TD && !Pattern;
       TD = TD->getInstantiatedFromMemberTemplate())
    Pattern = TD->getTemplatedDecl()->getDefinition();
  if (!Pattern || Pattern->isBeingDefined())
    return false;

  // In the order of err_safecxx_dyn_interface's select.
  enum Reason {
    AssociatedType,
    Static,
    Template,
    NoSelfBorrow,
    UsesSelfType,
    DeducedReturn,
    Variadic,
    TypeLifetimes
  };
  auto Reject = [&](const NamedDecl *Member, Reason R) {
    if (Diagnose) {
      std::string Name;
      llvm::raw_string_ostream OS(Name);
      OS << *Interface << "::" << *Member;
      Diag(Loc, diag::err_safecxx_dyn_interface)
          << Interface << R << "'" + Name + "'";
      Diag(Member->getLocation(), diag::note_safecxx_interface_member_here)
          << Name;
    }
    return false;
  };

  // The type of a 'dyn' object has no place for the lifetimes of the
  // interface's own arguments, so a call couldn't tell what they are.
  for (const DeclContext *DC = Interface->getDeclContext(); DC;
       DC = DC->getParent()) {
    const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(DC);
    if (!Spec)
      continue;
    for (const TemplateArgument &Arg : Spec->getTemplateArgs().asArray()) {
      if (Arg.getKind() != TemplateArgument::Type ||
          Arg.getAsType()->isDependentType())
        continue;
      SmallVector<LifetimeArg, 4> Lifetimes;
      Context.collectLifetimeArgs(Arg.getAsType(), Lifetimes);
      if (Lifetimes.empty())
        continue;
      if (Diagnose)
        Diag(Loc, diag::err_safecxx_dyn_interface)
            << Interface << TypeLifetimes << Arg.getAsType();
      return false;
    }
  }

  QualType SelfType = getSafeCxxSelfType(Pattern);
  unsigned Depth = SelfType->castAs<TemplateTypeParmType>()->getDepth();
  auto UsesSelf = [&](QualType T) {
    llvm::SmallBitVector Used(1);
    MarkUsedTemplateParameters(TemplateArgument(T.getCanonicalType()),
                               /*OnlyDeduced=*/false, Depth, Used);
    return Used.test(0);
  };
  for (Decl *D : Pattern->decls()) {
    if (auto *Alias = dyn_cast<TypedefNameDecl>(D);
        Alias && Alias->hasAttr<SafeCxxAssociatedTypeAttr>())
      return Reject(Alias, AssociatedType);
    if (auto *FTD = dyn_cast<FunctionTemplateDecl>(D))
      return Reject(FTD, Template);
    auto *M = dyn_cast<CXXMethodDecl>(D);
    if (!M || M->isImplicit() || M->isInvalidDecl())
      continue;
    if (M->isStatic())
      return Reject(M, Static);
    const auto *Self = M->isExplicitObjectMemberFunction()
                           ? M->getParamDecl(0)->getType()->getAs<BorrowType>()
                           : nullptr;
    if (!Self ||
        !Context.hasSameUnqualifiedType(Self->getPointeeType(), SelfType))
      return Reject(M, NoSelfBorrow);
    if (M->getReturnType()->getContainedDeducedType())
      return Reject(M, DeducedReturn);
    if (M->isVariadic())
      return Reject(M, Variadic);
    if (UsesSelf(M->getReturnType()))
      return Reject(M, UsesSelfType);
    for (const ParmVarDecl *P : M->parameters().drop_front())
      if (UsesSelf(P->getType()))
        return Reject(M, UsesSelfType);
  }
  return true;
}

bool Sema::defineSafeCxxDynImpl(ClassTemplateSpecializationDecl *Impl,
                                QualType Dyn, ClassTemplateDecl *Interface,
                                SourceLocation Loc) {
  if (Impl->getDefinition())
    return !Impl->isInvalidDecl();
  if (!checkSafeCxxDynInterface(Interface, Loc, /*Diagnose=*/false))
    return false;
  QualType InterfaceType =
      buildSafeCxxInterfaceType(*this, Interface, Dyn, Loc);
  if (InterfaceType.isNull() || !isCompleteType(Loc, InterfaceType))
    return false;
  SmallVector<CXXMethodDecl *, 8> Methods;
  getSafeCxxInterfaceMethods(
      InterfaceType->getAsCXXRecordDecl()->getDefinition(), Methods);

  Impl->setSpecializationKind(TSK_ImplicitInstantiation);
  Impl->setPointOfInstantiation(Loc);
  Impl->setImplicit();
  Impl->startDefinition();
  for (unsigned Index = 0; Index != Methods.size(); ++Index) {
    CXXMethodDecl *IM = Methods[Index];
    // Located at the interface's declaration, wherever it is first used.
    SourceLocation MethodLoc = IM->getLocation();
    auto *M = CXXMethodDecl::Create(
        Context, Impl, MethodLoc,
        DeclarationNameInfo(IM->getDeclName(), MethodLoc), IM->getType(),
        Context.getTrivialTypeSourceInfo(IM->getType(), MethodLoc), SC_None,
        /*UsesFPIntrin=*/false, /*isInline=*/true,
        ConstexprSpecKind::Unspecified, MethodLoc);
    SmallVector<ParmVarDecl *, 4> Params;
    for (const ParmVarDecl *P : IM->parameters()) {
      auto *NewP = ParmVarDecl::Create(
          Context, M, P->getLocation(), P->getLocation(), P->getIdentifier(),
          P->getType(),
          Context.getTrivialTypeSourceInfo(P->getType(), P->getLocation()),
          SC_None, /*DefArg=*/nullptr);
      NewP->setScopeInfo(/*scopeDepth=*/0, Params.size());
      if (Params.empty())
        NewP->setExplicitObjectParameterLoc(MethodLoc);
      Params.push_back(NewP);
    }
    M->setParams(Params);
    M->setAccess(AS_public);
    M->setImplicit();
    if (IM->hasAttr<CXX11NoReturnAttr>())
      M->addAttr(CXX11NoReturnAttr::CreateImplicit(Context, MethodLoc));
    // CodeGen emits the call through the method table for this empty body.
    M->addAttr(SafeCxxDynMethodAttr::CreateImplicit(Context, Index, MethodLoc));
    M->setBody(CompoundStmt::Create(Context, {}, FPOptionsOverride(), MethodLoc,
                                    MethodLoc));
    Impl->addDecl(M);
  }
  Impl->completeDefinition();
  return true;
}

/// The type that \p T points to or borrows, or null; \p IsBorrow says which.
static QualType getSafeCxxPointerOrBorrowPointee(QualType T, bool &IsBorrow) {
  if (const auto *P = T->getAs<PointerType>()) {
    IsBorrow = false;
    return P->getPointeeType();
  }
  if (const auto *B = T->getAs<BorrowType>()) {
    IsBorrow = true;
    return B->getPointeeType();
  }
  return QualType();
}

/// Whether the type `dyn I` that \p Dyn declares has `+ send`, or `+ sync` if
/// \p Sync is set.
static bool hasSafeCxxDynMarker(const CXXRecordDecl *Dyn, bool Sync) {
  const TemplateArgument &Arg = cast<ClassTemplateSpecializationDecl>(Dyn)
                                    ->getTemplateArgs()[Sync ? 2 : 1];
  return Arg.getKind() == TemplateArgument::Integral &&
         Arg.getAsIntegral().getBoolValue();
}

QualType Sema::getSafeCxxDynConversion(QualType FromType, QualType ToType,
                                       SourceLocation Loc) {
  // Only like converts to like: a pointer to a pointer, a borrow to a borrow.
  bool ToBorrow = false, FromBorrow = false;
  QualType ToPointee = getSafeCxxPointerOrBorrowPointee(ToType, ToBorrow);
  if (ToPointee.isNull() || !ToPointee->isSafeCxxDynType())
    return QualType();
  QualType FromPointee = getSafeCxxPointerOrBorrowPointee(FromType, FromBorrow);
  if (FromPointee.isNull() || FromBorrow != ToBorrow ||
      FromPointee->isDependentType() ||
      Context.hasSameUnqualifiedType(FromPointee, ToPointee))
    return QualType();
  const CXXRecordDecl *Dyn = ToPointee->getAsCXXRecordDecl();
  ClassTemplateDecl *Interface = getSafeCxxDynInterface(Dyn);
  if (!Interface)
    return QualType();

  if (FromPointee->isSafeCxxDynType()) {
    // 'dyn I + send' converts to 'dyn I', with the same table.
    const CXXRecordDecl *FromDyn = FromPointee->getAsCXXRecordDecl();
    const ClassTemplateDecl *FromInterface = getSafeCxxDynInterface(FromDyn);
    if (!FromInterface ||
        FromInterface->getCanonicalDecl() != Interface->getCanonicalDecl())
      return QualType();
    for (bool Sync : {false, true})
      if (hasSafeCxxDynMarker(Dyn, Sync) && !hasSafeCxxDynMarker(FromDyn, Sync))
        return QualType();
  } else {
    // The table gives a size, so a slice has none to give.
    QualType T = FromPointee.getUnqualifiedType();
    if (T->isSafeCxxSliceType() || T->isArrayType() || !T->isObjectType() ||
        !isCompleteType(Loc, T) ||
        !checkSafeCxxDynInterface(Interface, Loc, /*Diagnose=*/false) ||
        !isSafeCxxImplemented(T, Interface, Loc))
      return QualType();
    // A borrow may refer to an object of a class derived from T, whose other
    // members T doesn't show: then only the borrow says whether it is send.
    QualType Shown = ToBorrow ? Context.getBorrowType(T) : T;
    for (bool Sync : {false, true})
      if (hasSafeCxxDynMarker(Dyn, Sync) &&
          !isSafeCxxSendOrSync(Loc, Shown, Sync))
        return QualType();
  }

  QualType Pointee = Context.getQualifiedType(ToPointee.getUnqualifiedType(),
                                              FromPointee.getQualifiers());
  return ToBorrow ? Context.getBorrowType(Pointee)
                  : Context.getPointerType(Pointee);
}

void Sema::markSafeCxxDynTableReferenced(SourceLocation Loc, QualType FromType,
                                         QualType ToType) {
  bool IsBorrow = false;
  QualType T = getSafeCxxPointerOrBorrowPointee(FromType, IsBorrow);
  if (T->isSafeCxxDynType())
    return;
  SmallVector<CXXMethodDecl *, 8> Methods;
  getSafeCxxDynTableMethods(
      Context, T,
      getSafeCxxPointerOrBorrowPointee(ToType, IsBorrow)->getAsCXXRecordDecl(),
      Methods);
  for (CXXMethodDecl *M : Methods)
    MarkFunctionReferenced(Loc, M);
  // The table can destroy the object, for the owners of a 'dyn I'.
  if (const auto *RD = T->getAsCXXRecordDecl();
      RD && !RD->hasTrivialDestructor())
    if (CXXDestructorDecl *Dtor = LookupDestructor(RD->getDefinition());
        Dtor && !Dtor->isDeleted())
      MarkFunctionReferenced(Loc, Dtor);
}

namespace {
/// Derives whether a type is send or sync from its structure.
class SafeCxxSendSync {
  Sema &S;
  SourceLocation Loc;
  /// The classes being asked about, and whether for sync; a class reached
  /// again from itself is assumed to have the property. Shared with the
  /// queries that an attribute's condition starts.
  llvm::SmallPtrSet<const void *, 8> &InProgress;

  /// The value of the condition \p Cond of an unsafe::send or unsafe::sync
  /// attribute on \p RD, a class instantiated from a template, where the
  /// condition is still written in terms of the template's parameters.
  bool evaluateDependentCondition(const CXXRecordDecl *RD, const Expr *Cond) {
    auto *Entity = const_cast<CXXRecordDecl *>(RD);
    Sema::InstantiatingTemplate Inst(S, Loc, Entity);
    if (Inst.isInvalid())
      return false;
    MultiLevelTemplateArgumentList Args =
        S.getTemplateInstantiationArgs(Entity);
    ExprResult Result;
    {
      Sema::ContextRAII SwitchContext(S, Entity);
      EnterExpressionEvaluationContext ConstantEvaluated(
          S, Sema::ExpressionEvaluationContext::ConstantEvaluated);
      Result = S.SubstExpr(const_cast<Expr *>(Cond), Args);
      if (Result.isUsable() && !Result.get()->isTypeDependent())
        Result = S.PerformContextuallyConvertToBool(Result.get());
    }
    bool Value = false;
    return Result.isUsable() && !Result.get()->isValueDependent() &&
           Result.get()->EvaluateAsBooleanCondition(Value, S.Context) && Value;
  }

public:
  SafeCxxSendSync(Sema &S, SourceLocation Loc)
      : S(S), Loc(Loc), InProgress(S.SafeCxxSendSyncInProgress) {}

  /// Whether an object seen through a borrow of the class \p T may be of a
  /// derived class that isn't send, or sync if \p Sync, while T doesn't say
  /// that they all are: virtual functions reach the derived class's members.
  bool mayHideDerived(QualType T, bool Sync) {
    const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
    if (!RD || !S.isCompleteType(Loc, T))
      return false;
    RD = RD->getDefinition();
    if (!RD->isPolymorphic() || RD->isEffectivelyFinal())
      return false;
    return !(Sync ? RD->hasAttr<SafeCxxSyncAttr>()
                  : RD->hasAttr<SafeCxxSendAttr>());
  }

  bool get(QualType T, bool Sync) {
    ASTContext &Context = S.Context;
    T = Context.getCanonicalType(T);
    if (T->isDependentType())
      return false;
    // A borrow may be shared if what it borrows may be shared. A shared borrow
    // may be sent if what it borrows may be shared, a mutable borrow if what
    // it borrows may be sent.
    if (const auto *BT = T->getAs<BorrowType>()) {
      QualType Pointee = BT->getPointeeType();
      Sync |= Pointee.isConstQualified();
      return !mayHideDerived(Pointee, Sync) && get(Pointee, Sync);
    }
    if (T->isPointerType() || T->isReferenceType())
      return T->getPointeeType()->isFunctionType();
    if (T->isMemberPointerType() || T->isBlockPointerType())
      return false;
    if (const ArrayType *AT = Context.getAsArrayType(T))
      return get(AT->getElementType(), Sync);
    if (const auto *Slice = T->getAs<SafeCxxSliceType>())
      return get(Slice->getElementType(), Sync);
    if (const auto *AT = T->getAs<AtomicType>())
      return get(AT->getValueType(), Sync);
    if (T->isFunctionType() || T->isBuiltinType() || T->isEnumeralType() ||
        T->isVectorType() || T->isAnyComplexType() || T->isBitIntType())
      return true;
    // A dyn type hides what the object is, so it says so itself.
    if (T->isSafeCxxDynType())
      return hasSafeCxxDynMarker(T->getAsCXXRecordDecl(), Sync);
    if (!T->isRecordType() || !S.isCompleteType(Loc, T))
      return false;

    const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
    if (!RD || !RD->hasDefinition())
      return false;
    RD = RD->getDefinition();
    const Expr *Cond = nullptr;
    bool HasAttr = false;
    if (Sync) {
      if (const auto *A = RD->getAttr<SafeCxxSyncAttr>()) {
        HasAttr = true;
        Cond = A->getCond();
      }
    } else if (const auto *A = RD->getAttr<SafeCxxSendAttr>()) {
      HasAttr = true;
      Cond = A->getCond();
    }
    const void *Key =
        llvm::PointerIntPair<const CXXRecordDecl *, 1, bool>(RD, Sync)
            .getOpaqueValue();
    if (HasAttr) {
      if (!Cond)
        return true;
      if (!Cond->isValueDependent()) {
        bool Value = false;
        return Cond->EvaluateAsBooleanCondition(Value, Context) && Value;
      }
      if (RD->isDependentContext())
        return false;
      if (!InProgress.insert(Key).second)
        return true;
      bool Result = evaluateDependentCondition(RD, Cond);
      InProgress.erase(Key);
      return Result;
    }

    if (!InProgress.insert(Key).second)
      return true;
    bool Result = llvm::all_of(RD->bases(),
                               [&](const CXXBaseSpecifier &B) {
                                 return get(B.getType(), Sync);
                               }) &&
                  llvm::all_of(RD->fields(), [&](const FieldDecl *F) {
                    return get(F->getType(), Sync);
                  });
    InProgress.erase(Key);
    return Result;
  }
};
} // namespace

bool Sema::isSafeCxxConstructorSelf(Scope *S, SourceLocation Loc) {
  if (!isSafeCxxSafetyOn(Loc))
    return false;
  // Inside a lambda in the constructor, 'self' still names the object, as
  // 'this' does.
  const FunctionDecl *FD = getCurFunctionDecl(/*AllowLambda=*/false);
  if (!isa_and_nonnull<CXXConstructorDecl, CXXDestructorDecl>(FD))
    return false;
  LookupResult R(*this, &Context.Idents.get("self"), Loc, LookupOrdinaryName);
  LookupName(R, S);
  return R.empty();
}

ExprResult Sema::BuildSafeCxxConstructorSelf(SourceLocation Loc) {
  ExprResult This = ActOnCXXThis(Loc);
  if (This.isInvalid())
    return ExprError();
  return CreateBuiltinUnaryOp(Loc, UO_Deref, This.get());
}

bool Sema::isSafeCxxSendOrSync(SourceLocation Loc, QualType T, bool Sync) {
  return SafeCxxSendSync(*this, Loc).get(T, Sync);
}

ExprResult Sema::ActOnSafeCxxTypeTraitSuffix(SourceLocation Loc, ParsedType T,
                                             IdentifierInfo *Trait,
                                             SourceLocation EndLoc) {
  TypeSourceInfo *TSI = nullptr;
  QualType Ty = GetTypeFromParser(T, &TSI);
  if (Ty.isNull())
    return ExprError();
  if (!TSI)
    TSI = Context.getTrivialTypeSourceInfo(Ty, Loc);

  if (Trait->isStr("string"))
    return BuildSafeCxxTypeName(TSI, SourceRange(Loc, EndLoc));

  // Circle's value traits 'T~is_xxx' mean 'std::is_xxx_v<T>'. They are built
  // on Clang's unary type traits, so no standard header is needed.
  std::optional<TypeTrait> Kind =
      llvm::StringSwitch<std::optional<TypeTrait>>(Trait->getName())
          .Case("is_send", UTT_IsSafeCxxSend)
          .Case("is_sync", UTT_IsSafeCxxSync)
          .Case("is_abstract", UTT_IsAbstract)
          .Case("is_aggregate", UTT_IsAggregate)
          .Case("is_arithmetic", UTT_IsArithmetic)
          .Case("is_array", UTT_IsArray)
          .Case("is_class", UTT_IsClass)
          .Case("is_compound", UTT_IsCompound)
          .Case("is_const", UTT_IsConst)
          .Case("is_empty", UTT_IsEmpty)
          .Case("is_enum", UTT_IsEnum)
          .Case("is_final", UTT_IsFinal)
          .Case("is_floating_point", UTT_IsFloatingPoint)
          .Case("is_function", UTT_IsFunction)
          .Case("is_fundamental", UTT_IsFundamental)
          .Case("is_integral", UTT_IsIntegral)
          .Case("is_lvalue_reference", UTT_IsLvalueReference)
          .Case("is_member_pointer", UTT_IsMemberPointer)
          .Case("is_object", UTT_IsObject)
          .Case("is_pointer", UTT_IsPointer)
          .Case("is_polymorphic", UTT_IsPolymorphic)
          .Case("is_reference", UTT_IsReference)
          .Case("is_rvalue_reference", UTT_IsRvalueReference)
          .Case("is_scalar", UTT_IsScalar)
          .Case("is_signed", UTT_IsSigned)
          .Case("is_standard_layout", UTT_IsStandardLayout)
          .Case("is_trivial", UTT_IsTrivial)
          .Case("is_trivially_copyable", UTT_IsTriviallyCopyable)
          .Case("is_trivially_destructible", UTT_IsTriviallyDestructible)
          .Case("is_union", UTT_IsUnion)
          .Case("is_unsigned", UTT_IsUnsigned)
          .Case("is_void", UTT_IsVoid)
          .Case("is_volatile", UTT_IsVolatile)
          .Default(std::nullopt);
  if (!Kind) {
    Diag(EndLoc, diag::err_safecxx_unknown_type_trait) << Trait;
    return ExprError();
  }
  return BuildTypeTrait(*Kind, Loc, {TSI}, EndLoc);
}

/// An ordinary (or UTF-8, \p UTF8) string literal with the text \p Text,
/// located at \p Loc.
static StringLiteral *buildSafeCxxStringLiteral(ASTContext &Context,
                                                StringRef Text, bool UTF8,
                                                SourceLocation Loc) {
  QualType CharTy =
      UTF8 && Context.getLangOpts().Char8 ? Context.Char8Ty : Context.CharTy;
  QualType Ty = Context.getStringLiteralArrayType(CharTy, Text.size());
  return StringLiteral::Create(Context, Text,
                               UTF8 ? StringLiteralKind::UTF8
                                    : StringLiteralKind::Ordinary,
                               /*Pascal=*/false, Ty, Loc);
}

ExprResult Sema::BuildSafeCxxTypeName(TypeSourceInfo *T, SourceRange Range) {
  QualType Ty = T->getType();
  if (Ty->isDependentType() || Ty->containsUnexpandedParameterPack())
    return SafeCxxFormatExpr::CreateTypeName(Context, T, Range);
  // Circle prints the canonical type with its scopes and without a tag
  // keyword: 'ns::pair<int, unsigned long>', 'const int *' for an alias.
  PrintingPolicy Policy(Context.getPrintingPolicy());
  Policy.SuppressTagKeyword = true;
  Policy.FullyQualifiedName = true;
  Policy.PrintAsCanonical = true;
  std::string Name = Ty.getCanonicalType().getAsString(Policy);
  return buildSafeCxxStringLiteral(Context, Name, /*UTF8=*/false,
                                   Range.getBegin());
}

ExprResult Sema::BuildSafeCxxFormat(StringLiteral *Format, MultiExprArg Args,
                                    SourceRange Range) {
  for (Expr *Arg : Args)
    if (Arg->isTypeDependent() || Arg->isValueDependent() ||
        Arg->containsUnexpandedParameterPack())
      return SafeCxxFormatExpr::CreateFormat(Context, Format, Args, Range);

  if (!Format->isOrdinary() && !Format->isUTF8()) {
    Diag(Format->getBeginLoc(), diag::err_safecxx_format_string_kind)
        << Format->getSourceRange();
    return ExprError();
  }

  // The text of each argument.
  SmallVector<std::string, 4> Values;
  bool Invalid = false;
  for (Expr *Arg : Args) {
    if (const auto *Lit = dyn_cast<StringLiteral>(Arg->IgnoreParens());
        Lit && (Lit->isOrdinary() || Lit->isUTF8())) {
      Values.push_back(Lit->getString().str());
      continue;
    }
    QualType ArgTy = Arg->getType();
    if (!ArgTy->isIntegralOrUnscopedEnumerationType()) {
      Diag(Arg->getBeginLoc(), diag::err_safecxx_format_arg_type)
          << ArgTy << Arg->getSourceRange();
      Invalid = true;
      Values.emplace_back();
      continue;
    }
    llvm::APSInt Value;
    if (VerifyIntegerConstantExpression(Arg, &Value).isInvalid()) {
      Invalid = true;
      Values.emplace_back();
      continue;
    }
    if (ArgTy->isBooleanType())
      Values.push_back(Value.getBoolValue() ? "true" : "false");
    else
      Values.push_back(toString(Value, 10));
  }
  if (Invalid)
    return ExprError();

  // Replace the fields: '{}' takes the next argument, '{N}' the Nth; '{{'
  // and '}}' are literal braces.
  StringRef Text = Format->getString();
  std::string Result;
  unsigned NextArg = 0;
  SourceLocation Loc = Format->getBeginLoc();
  for (size_t I = 0, E = Text.size(); I != E; ++I) {
    char C = Text[I];
    if (C == '}') {
      if (I + 1 == E || Text[I + 1] != '}') {
        Diag(Loc, diag::err_safecxx_format_unmatched_brace) << "}";
        return ExprError();
      }
      Result += '}';
      ++I;
      continue;
    }
    if (C != '{') {
      Result += C;
      continue;
    }
    if (I + 1 != E && Text[I + 1] == '{') {
      Result += '{';
      ++I;
      continue;
    }
    size_t Close = Text.find('}', I + 1);
    if (Close == StringRef::npos) {
      Diag(Loc, diag::err_safecxx_format_unmatched_brace) << "{";
      return ExprError();
    }
    StringRef Field = Text.slice(I + 1, Close);
    unsigned Index = NextArg;
    if (Field.empty())
      ++NextArg;
    else if (Field.getAsInteger(10, Index)) {
      Diag(Loc, diag::err_safecxx_format_field) << Text.slice(I, Close + 1);
      return ExprError();
    }
    if (Index >= Values.size()) {
      Diag(Loc, diag::err_safecxx_format_missing_arg)
          << Index << unsigned(Values.size());
      return ExprError();
    }
    Result += Values[Index];
    I = Close;
  }
  return buildSafeCxxStringLiteral(Context, Result, Format->isUTF8(), Loc);
}

bool Sema::isSafeCxxImplDefined(SourceLocation Loc, QualType T) {
  const auto *RD = T->getAsCXXRecordDecl();
  if (!RD || !isSafeCxxImplRecord(RD))
    return false;
  // Every type whose structure allows it implements std2::send and
  // std2::sync.
  QualType Self;
  bool Sync;
  if (ClassTemplateDecl *Interface = getSafeCxxImplInterface(RD, Self);
      Interface && isSafeCxxSendSyncInterface(Interface, Sync) &&
      isSafeCxxSendOrSync(Loc, Self, Sync))
    return true;
  else if (Interface && Self->isSafeCxxDynType()) {
    // 'dyn I' implements I.
    const ClassTemplateDecl *Own =
        getSafeCxxDynInterface(Self->getAsCXXRecordDecl());
    if (Own && Own->getCanonicalDecl() == Interface->getCanonicalDecl())
      return defineSafeCxxDynImpl(
          cast<ClassTemplateSpecializationDecl>(T->getAsCXXRecordDecl()), Self,
          Interface, Loc);
  }
  // Instantiates a partial specialization that matches, without diagnosing
  // the primary template's missing definition.
  return isCompleteType(Loc, T) && !RD->isInvalidDecl();
}

ExprResult Sema::ActOnSafeCxxImplExpr(SourceLocation Loc, ParsedType Impl,
                                      SourceLocation EndLoc) {
  TypeSourceInfo *TSI = nullptr;
  QualType T = GetTypeFromParser(Impl, &TSI);
  if (T.isNull())
    return ExprError();
  if (!TSI)
    TSI = Context.getTrivialTypeSourceInfo(T, Loc);
  return BuildTypeTrait(UTT_IsSafeCxxImpl, Loc, {TSI}, EndLoc);
}

/// Makes \p SS the nested-name-specifier `ImplType::`.
static void makeSafeCxxImplQualifier(Sema &S, CXXScopeSpec &SS,
                                     QualType ImplType, SourceLocation NameLoc,
                                     SourceLocation CCLoc) {
  SS.Make(S.Context,
          S.Context.getTrivialTypeSourceInfo(ImplType, NameLoc)->getTypeLoc(),
          CCLoc);
}

ClassTemplateDecl *Sema::getSafeCxxStd2Interface(StringRef Name) {
  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  for (NamedDecl *D : TU->lookup(&Context.Idents.get("std2"))) {
    auto *NS = dyn_cast<NamespaceDecl>(D);
    if (!NS)
      continue;
    for (NamedDecl *M : NS->lookup(&Context.Idents.get(Name)))
      if (auto *TD = dyn_cast<ClassTemplateDecl>(M);
          TD && isSafeCxxInterface(TD))
        return TD;
  }
  return nullptr;
}

bool Sema::isSafeCxxImplemented(QualType Self, ClassTemplateDecl *Interface,
                                SourceLocation Loc) {
  QualType ImplType =
      buildSafeCxxImplType(*this, Self, TemplateName(Interface), Loc);
  return !ImplType.isNull() && isSafeCxxImplDefined(Loc, ImplType);
}

ExprResult Sema::BuildSafeCxxImplCall(QualType Self,
                                      ClassTemplateDecl *Interface,
                                      StringRef Name, MultiExprArg Args,
                                      SourceLocation Loc) {
  QualType ImplType =
      buildSafeCxxImplType(*this, Self, TemplateName(Interface), Loc);
  if (ImplType.isNull())
    return ExprError();
  if (!isSafeCxxImplDefined(Loc, ImplType)) {
    Diag(Loc, diag::err_safecxx_not_implemented) << Self << Interface;
    return ExprError();
  }
  CXXScopeSpec SS;
  makeSafeCxxImplQualifier(*this, SS, ImplType, Loc, Loc);
  DeclarationNameInfo NameInfo(&Context.Idents.get(Name), Loc);
  ExprResult Fn = BuildQualifiedDeclarationNameExpr(
      SS, NameInfo, /*IsAddressOfOperand=*/false);
  if (Fn.isInvalid())
    return ExprError();
  return BuildCallExpr(/*Scope=*/nullptr, Fn.get(), Loc, Args, Loc);
}

bool Sema::isSafeCxxIteratorForRange(const CXXForRangeStmt *S) {
  const DeclStmt *Begin = S->getBeginStmt();
  const auto *Var = Begin && Begin->isSingleDecl()
                        ? dyn_cast<VarDecl>(Begin->getSingleDecl())
                        : nullptr;
  return Var && Var->getIdentifier() && Var->getName().starts_with("__iter");
}

bool Sema::BuildSafeCxxInterfaceQualifier(Scope *S, IdentifierInfo *Name,
                                          SourceLocation NameLoc,
                                          SourceLocation CCLoc,
                                          QualType ObjectType,
                                          CXXScopeSpec &SS) {
  // The interface is found by ordinary lookup where the member access is
  // written; at instantiation the qualifier is already the impl.
  if (!S || !isSafeCxxSafetyOn(NameLoc))
    return false;
  // '.' on a borrow accesses the borrowed object.
  if (ObjectType->isBorrowType())
    ObjectType = ObjectType->getPointeeType();

  // A qualified name ('x.ns::I::f') is looked up in its namespace.
  // Otherwise a member of the object's class with that name hides the
  // interface.
  DeclContext *QualifierDC = nullptr;
  if (SS.isSet()) {
    QualifierDC = computeDeclContext(SS);
    // With a dependent object, 'ns::' is a dependent name, since it might
    // name a member of the object's class; it names the namespace found
    // where the member access is written.
    NestedNameSpecifier NNS = SS.getScopeRep();
    if (!QualifierDC && NNS.getKind() == NestedNameSpecifier::Kind::Type)
      if (const auto *DNT = dyn_cast<DependentNameType>(NNS.getAsType());
          DNT && !DNT->getQualifier()) {
        LookupResult NS(*this, DNT->getIdentifier(), NameLoc,
                        LookupNamespaceName);
        NS.suppressDiagnostics();
        LookupName(NS, S);
        QualifierDC = NS.getAsSingle<NamespaceDecl>();
      }
    if (!QualifierDC || !QualifierDC->isFileContext())
      return false;
  } else if (auto *RD = ObjectType->getAsCXXRecordDecl();
             RD && RD->hasDefinition() && !RD->isDependentContext()) {
    LookupResult Member(*this, Name, NameLoc, LookupNestedNameSpecifierName);
    Member.suppressDiagnostics();
    LookupQualifiedName(Member, RD);
    if (!Member.empty())
      return false;
  }

  LookupResult R(*this, Name, NameLoc, LookupOrdinaryName);
  R.suppressDiagnostics();
  if (QualifierDC)
    LookupQualifiedName(R, QualifierDC);
  else
    LookupName(R, S);
  auto *Interface = R.getAsSingle<ClassTemplateDecl>();
  if (!Interface || !isSafeCxxInterface(Interface))
    return false;

  QualType ImplType = buildSafeCxxImplType(
      *this, ObjectType.getUnqualifiedType(), TemplateName(Interface), NameLoc);
  if (ImplType.isNull())
    return false;
  SS.clear();
  makeSafeCxxImplQualifier(*this, SS, ImplType, NameLoc, CCLoc);
  return true;
}

void Sema::ActOnSafeCxxInterfaceTemplateQualifier(CXXScopeSpec &SS,
                                                  QualType ObjectType,
                                                  SourceLocation NameLoc,
                                                  SourceLocation CCLoc) {
  NestedNameSpecifier NNS = SS.getScopeRep();
  if (SS.isInvalid() || NNS.getKind() != NestedNameSpecifier::Kind::Type)
    return;
  TemplateName Interface =
      getSafeCxxInterfaceOfType(QualType(NNS.getAsType(), 0), NameLoc);
  if (Interface.isNull())
    return;
  // '.' on a borrow accesses the borrowed object.
  if (ObjectType->isBorrowType())
    ObjectType = ObjectType->getPointeeType();
  QualType ImplType = buildSafeCxxImplType(
      *this, ObjectType.getUnqualifiedType(), Interface, NameLoc);
  if (ImplType.isNull())
    return;
  SS.clear();
  makeSafeCxxImplQualifier(*this, SS, ImplType, NameLoc, CCLoc);
}

ExprResult Sema::BuildSafeCxxInterfaceConstraint(TemplateTypeParmDecl *Param,
                                                 TemplateName Interface,
                                                 SourceLocation Loc) {
  if (TemplateDecl *TD = Interface.getAsTemplateDecl();
      TD && !isSafeCxxInterface(TD))
    return ExprError();
  QualType Self = Context.getTemplateTypeParmType(
      Param->getDepth(), Param->getIndex(), Param->isParameterPack(), Param);
  QualType ImplType = buildSafeCxxImplType(*this, Self, Interface, Loc);
  if (ImplType.isNull())
    return ExprError();
  ExprResult Trait =
      BuildTypeTrait(UTT_IsSafeCxxImpl, Loc,
                     {Context.getTrivialTypeSourceInfo(ImplType, Loc)}, Loc);
  // Every type of a pack implements the interface: '(impl<Ts, I> && ...)'.
  if (Trait.isUsable() && Param->isParameterPack())
    return BuildCXXFoldExpr(/*Callee=*/nullptr, Loc, Trait.get(), BO_LAnd, Loc,
                            /*RHS=*/nullptr, Loc,
                            /*NumExpansions=*/std::nullopt);
  return Trait;
}

bool Sema::RequireSafeCxxImplDefined(SourceLocation Loc, const Decl *D,
                                     SourceRange Range) {
  const auto *Impl = dyn_cast_or_null<CXXRecordDecl>(D);
  QualType Self;
  ClassTemplateDecl *Interface =
      Impl ? getSafeCxxImplInterface(Impl, Self) : nullptr;
  if (!Interface || Impl->isDependentContext() ||
      isSafeCxxImplDefined(Loc, Context.getCanonicalTagType(Impl)))
    return false;
  Diag(Loc, diag::err_safecxx_not_implemented) << Self << Interface << Range;
  return true;
}

CXXRecordDecl *Sema::getSafeCxxImplQualifier(const CXXScopeSpec &SS) {
  if (!SS.isSet() || SS.isInvalid() || isDependentScopeSpecifier(SS))
    return nullptr;
  auto *RD = dyn_cast_or_null<CXXRecordDecl>(computeDeclContext(SS));
  return RD && isSafeCxxImplRecord(RD) ? RD : nullptr;
}

ExprResult Sema::BuildSafeCxxImplMemberReference(
    Expr *Base, SourceLocation OpLoc, bool IsArrow, CXXScopeSpec &SS,
    SourceLocation TemplateKWLoc, CXXRecordDecl *Impl,
    const DeclarationNameInfo &NameInfo,
    const TemplateArgumentListInfo *TemplateArgs, const Scope *S) {
  QualType BaseType = Base->getType();
  if (IsArrow) {
    if (!BaseType->isPointerType() && !BaseType->isBorrowType()) {
      Diag(OpLoc, diag::err_typecheck_member_reference_arrow)
          << BaseType << Base->getSourceRange();
      return ExprError();
    }
    // The base of an arrow is the pointer's value.
    ExprResult Converted = DefaultFunctionArrayLvalueConversion(Base);
    if (Converted.isInvalid())
      return ExprError();
    Base = Converted.get();
  }

  if (RequireSafeCxxImplDefined(NameInfo.getLoc(), Impl, SS.getRange()))
    return ExprError();

  LookupResult R(*this, NameInfo, LookupMemberName);
  LookupQualifiedName(R, Impl);
  if (R.isAmbiguous())
    return ExprError();
  if (R.empty()) {
    Diag(NameInfo.getLoc(), diag::err_no_member)
        << NameInfo.getName() << Impl << SS.getRange();
    return ExprError();
  }
  return BuildMemberReferenceExpr(
      Base, BaseType, OpLoc, IsArrow, SS, TemplateKWLoc,
      /*FirstQualifierInScope=*/nullptr, R, TemplateArgs, S,
      /*SuppressQualifierCheck=*/true);
}

ExprResult Sema::BuildSafeCxxSelfInterfaceMemberReference(
    Expr *Base, SourceLocation OpLoc, bool IsArrow,
    SourceLocation TemplateKWLoc, const DeclarationNameInfo &NameInfo,
    const TemplateArgumentListInfo *TemplateArgs, const Scope *S) {
  QualType ObjectType = Base->getType();
  if (IsArrow)
    ObjectType = ObjectType->getPointeeType();
  if (ObjectType.isNull())
    return ExprEmpty();
  // The members of 'dyn I' are I's methods, everywhere.
  bool IsDyn = ObjectType->isSafeCxxDynType();
  QualType Self;
  ClassTemplateDecl *Interface = nullptr;
  if (IsDyn) {
    Self = ObjectType.getUnqualifiedType();
    Interface = getSafeCxxDynInterface(ObjectType->getAsCXXRecordDecl());
    if (!Interface)
      return ExprEmpty();
  } else {
    // Only in a method of an interface instantiated for X, on an object of
    // type X.
    auto *Method = dyn_cast_or_null<CXXMethodDecl>(
        getCurFunctionDecl(/*AllowLambda=*/true));
    auto *Spec =
        Method ? dyn_cast<ClassTemplateSpecializationDecl>(Method->getParent())
               : nullptr;
    if (!Spec || !isSafeCxxInterface(Spec->getSpecializedTemplate()))
      return ExprEmpty();
    const TemplateArgumentList &Args = Spec->getTemplateArgs();
    if (Args.size() != 1 || Args[0].getKind() != TemplateArgument::Type)
      return ExprEmpty();
    Self = Args[0].getAsType();
    if (!Context.hasSameUnqualifiedType(ObjectType, Self))
      return ExprEmpty();
    Interface = Spec->getSpecializedTemplate();
  }

  SourceLocation Loc = NameInfo.getLoc();
  // In a template, a destructor call on a type parameter can name one.
  if (IsDyn &&
      NameInfo.getName().getNameKind() == DeclarationName::CXXDestructorName) {
    RequireCompleteType(Loc, ObjectType, diag::err_incomplete_member_access);
    return ExprError();
  }
  QualType ImplType =
      buildSafeCxxImplType(*this, Self, TemplateName(Interface), Loc);
  if (ImplType.isNull() || !isSafeCxxImplDefined(Loc, ImplType)) {
    if (!IsDyn)
      return ExprEmpty();
    // The interface was incomplete, or not usable, where the type was named.
    if (checkSafeCxxDynInterface(Interface, Loc, /*Diagnose=*/true))
      Diag(Loc, diag::err_safecxx_not_implemented) << Self << Interface;
    return ExprError();
  }
  auto *Impl = ImplType->getAsCXXRecordDecl();
  LookupResult R(*this, NameInfo, LookupMemberName);
  LookupQualifiedName(R, Impl);
  if (R.isAmbiguous())
    return ExprEmpty();
  if (R.empty()) {
    if (!IsDyn)
      return ExprEmpty();
    Diag(Loc, diag::err_no_member) << NameInfo.getName() << ObjectType;
    return ExprError();
  }
  CXXScopeSpec SS;
  makeSafeCxxImplQualifier(*this, SS, ImplType, Loc, Loc);
  if (IsArrow) {
    ExprResult Converted = DefaultFunctionArrayLvalueConversion(Base);
    if (Converted.isInvalid())
      return ExprError();
    Base = Converted.get();
  }
  return BuildMemberReferenceExpr(
      Base, Base->getType(), OpLoc, IsArrow, SS, TemplateKWLoc,
      /*FirstQualifierInScope=*/nullptr, R, TemplateArgs, S,
      /*SuppressQualifierCheck=*/true);
}

bool Sema::LookupSafeCxxInterfaceDefault(LookupResult &R, CXXRecordDecl *Impl) {
  QualType Self;
  ClassTemplateDecl *Interface = getSafeCxxImplInterface(Impl, Self);
  if (!Interface || Impl->isDependentContext() ||
      !Impl->isCompleteDefinition() || Impl->isBeingDefined())
    return false;
  // Only methods have defaults; an associated type the impl lacks is not
  // looked for in the interface, whose alias names the impl's.
  if (R.getLookupKind() != LookupOrdinaryName &&
      R.getLookupKind() != LookupMemberName)
    return false;

  SourceLocation Loc = R.getNameLoc();
  QualType InterfaceType =
      buildSafeCxxInterfaceType(*this, Interface, Self, Loc);
  if (InterfaceType.isNull() || !isCompleteType(Loc, InterfaceType))
    return false;
  auto *InterfaceRD = InterfaceType->getAsCXXRecordDecl();
  for (NamedDecl *ND : InterfaceRD->lookup(R.getLookupName())) {
    if (!ND->isInIdentifierNamespace(R.getIdentifierNamespace()))
      continue;
    if (const FunctionDecl *FD = ND->getAsFunction();
        FD && isa<CXXMethodDecl>(FD) && isSafeCxxInterfaceDefault(FD))
      R.addDecl(ND);
  }
  if (R.empty())
    return false;
  R.resolveKind();
  R.setNamingClass(InterfaceRD);
  return true;
}
