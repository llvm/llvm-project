//===--- DeclSafeCxx.cpp - Safe C++ declarations --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the declarations that Safe C++ adds: the alternatives of
// a choice, and the implicit templates of tuples, arrays, dyn types and impls.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/TemplateBase.h"
#include "clang/AST/Type.h"

using namespace clang;

/// Whether \p TD is the implicit class template named \p Name in the
/// translation unit.
static bool isSafeCxxImplicitTemplate(const TemplateDecl *TD, StringRef Name) {
  if (!TD || !TD->isImplicit() || !isa<ClassTemplateDecl>(TD) ||
      !TD->getDeclContext()->isTranslationUnit())
    return false;
  const IdentifierInfo *II = TD->getIdentifier();
  return II && II->getName() == Name;
}

static const ClassTemplateSpecializationDecl *
getSafeCxxSpecialization(const Decl *D) {
  const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(D);
  if (!Spec || isa<ClassTemplatePartialSpecializationDecl>(Spec))
    return nullptr;
  return Spec;
}

bool clang::isSafeCxxTupleTemplate(const TemplateDecl *TD) {
  return isSafeCxxImplicitTemplate(TD, SafeCxxTupleTemplateName);
}

bool clang::isSafeCxxTupleRecord(const Decl *D) {
  const auto *Spec = getSafeCxxSpecialization(D);
  return Spec && isSafeCxxTupleTemplate(Spec->getSpecializedTemplate());
}

bool clang::isSafeCxxArrayTemplate(const TemplateDecl *TD) {
  return isSafeCxxImplicitTemplate(TD, SafeCxxArrayTemplateName);
}

bool clang::isSafeCxxArrayRecord(const Decl *D) {
  const auto *Spec = getSafeCxxSpecialization(D);
  return Spec && isSafeCxxArrayTemplate(Spec->getSpecializedTemplate());
}

bool clang::isSafeCxxImplTemplate(const TemplateDecl *TD) {
  return isSafeCxxImplicitTemplate(TD, SafeCxxImplTemplateName);
}

bool clang::isSafeCxxImplRecord(const Decl *D) {
  const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(D);
  return Spec && isSafeCxxImplTemplate(Spec->getSpecializedTemplate());
}

bool clang::isSafeCxxDynTemplate(const TemplateDecl *TD) {
  return isSafeCxxImplicitTemplate(TD, SafeCxxDynTemplateName);
}

bool clang::isSafeCxxDynRecord(const Decl *D) {
  const auto *Spec = getSafeCxxSpecialization(D);
  return Spec && isSafeCxxDynTemplate(Spec->getSpecializedTemplate());
}

ClassTemplateDecl *clang::getSafeCxxDynInterface(const Decl *Dyn) {
  if (!isSafeCxxDynRecord(Dyn))
    return nullptr;
  const TemplateArgumentList &Args =
      cast<ClassTemplateSpecializationDecl>(Dyn)->getTemplateArgs();
  if (Args.size() != 3 || Args[0].getKind() != TemplateArgument::Template)
    return nullptr;
  return dyn_cast_or_null<ClassTemplateDecl>(
      Args[0].getAsTemplate().getAsTemplateDecl());
}

bool clang::isSafeCxxSameSignature(const ASTContext &Context,
                                   const CXXMethodDecl *M,
                                   const CXXMethodDecl *IM) {
  const auto *A = M->getType()->getAs<FunctionProtoType>();
  const auto *B = IM->getType()->getAs<FunctionProtoType>();
  if (!A || !B || A->getNumParams() != B->getNumParams() ||
      A->isVariadic() != B->isVariadic() ||
      M->isExplicitObjectMemberFunction() !=
          IM->isExplicitObjectMemberFunction() ||
      M->isStatic() != IM->isStatic())
    return false;
  if (!Context.hasSameType(A->getReturnType(), B->getReturnType()))
    return false;
  for (unsigned I = 0, N = A->getNumParams(); I != N; ++I)
    if (!Context.hasSameType(A->getParamType(I), B->getParamType(I)))
      return false;
  return true;
}

void clang::getSafeCxxInterfaceMethods(
    const CXXRecordDecl *Interface, SmallVectorImpl<CXXMethodDecl *> &Methods) {
  for (Decl *D : Interface->decls())
    if (auto *M = dyn_cast<CXXMethodDecl>(D);
        M && !M->isImplicit() && !isa<CXXConstructorDecl, CXXDestructorDecl>(M))
      Methods.push_back(M);
}

CXXRecordDecl *
clang::getSafeCxxDynTableMethods(const ASTContext &Context, QualType T,
                                 const CXXRecordDecl *Dyn,
                                 SmallVectorImpl<CXXMethodDecl *> &Methods) {
  ClassTemplateDecl *Interface = getSafeCxxDynInterface(Dyn);
  if (!Interface)
    return nullptr;
  TemplateArgument Self(T.getCanonicalType().getUnqualifiedType());
  llvm::FoldingSetInsertToken InsertPos;
  ClassTemplateSpecializationDecl *InterfaceRD =
      Interface->findSpecialization({Self}, InsertPos);

  const TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  ClassTemplateSpecializationDecl *Impl = nullptr;
  for (NamedDecl *D : TU->lookup(&Context.Idents.get(SafeCxxImplTemplateName)))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D);
        TD && isSafeCxxImplTemplate(TD)) {
      TemplateArgument Args[] = {
          Self, TemplateArgument(
                    Context.getCanonicalTemplateName(TemplateName(Interface)))};
      llvm::FoldingSetInsertToken ImplPos;
      if ((Impl = TD->findSpecialization(Args, ImplPos)))
        break;
    }
  if (!InterfaceRD || !Impl || !InterfaceRD->getDefinition() ||
      !Impl->getDefinition())
    return nullptr;

  size_t Start = Methods.size();
  getSafeCxxInterfaceMethods(InterfaceRD->getDefinition(), Methods);
  CXXRecordDecl *ImplDef = Impl->getDefinition();
  for (size_t I = Start; I != Methods.size(); ++I)
    for (NamedDecl *ND : ImplDef->lookup(Methods[I]->getDeclName()))
      if (auto *M = dyn_cast<CXXMethodDecl>(ND);
          M && isSafeCxxSameSignature(Context, M, Methods[I])) {
        Methods[I] = M;
        break;
      }
  return ImplDef;
}

bool clang::isSafeCxxInterface(const Decl *D) {
  const auto *TD = dyn_cast_or_null<ClassTemplateDecl>(D);
  if (const auto *RD = dyn_cast_or_null<CXXRecordDecl>(D)) {
    if (RD->hasAttr<SafeCxxInterfaceAttr>())
      return true;
    if (const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD))
      TD = Spec->getSpecializedTemplate();
    else
      TD = RD->getDescribedClassTemplate();
  }
  // An interface declared in a class template is a member template of each
  // specialization of that class; the attribute is on the declaration it was
  // instantiated from.
  for (; TD; TD = TD->getInstantiatedFromMemberTemplate())
    if (TD->getTemplatedDecl()->hasAttr<SafeCxxInterfaceAttr>())
      return true;
  return false;
}

ClassTemplateDecl *clang::getSafeCxxMemberInterface(const CXXRecordDecl *RD) {
  IdentifierInfo *II =
      &RD->getASTContext().Idents.get(SafeCxxInterfaceMemberName);
  for (NamedDecl *D : RD->lookup(II))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D); TD && isSafeCxxInterface(TD))
      return TD;
  return nullptr;
}

bool clang::isSafeCxxInterfaceTemplate(const TemplateDecl *D) {
  for (const auto *TD = dyn_cast_or_null<ClassTemplateDecl>(D); TD;
       TD = TD->getInstantiatedFromMemberTemplate()) {
    const CXXRecordDecl *RD = TD->getTemplatedDecl();
    if (const CXXRecordDecl *Def = RD->getDefinition())
      return getSafeCxxMemberInterface(Def);
  }
  return false;
}

const CXXRecordDecl *clang::getSafeCxxInterfaceTemplateRecord(const Decl *D) {
  const auto *TD = dyn_cast_or_null<ClassTemplateDecl>(D);
  if (!TD || !TD->getIdentifier() ||
      TD->getName() != SafeCxxInterfaceMemberName || !isSafeCxxInterface(TD))
    return nullptr;
  const auto *RD = dyn_cast<CXXRecordDecl>(TD->getDeclContext());
  if (RD && (isa<ClassTemplateSpecializationDecl>(RD) ||
             RD->getDescribedClassTemplate()))
    return RD;
  return nullptr;
}

void ClassTemplateDecl::printName(raw_ostream &OS,
                                  const PrintingPolicy &Policy) const {
  if (const CXXRecordDecl *RD = getSafeCxxInterfaceTemplateRecord(this))
    RD->getNameForDiagnostic(OS, Policy, /*Qualified=*/false);
  else
    RedeclarableTemplateDecl::printName(OS, Policy);
}

void ChoiceAlternativeDecl::anchor() {}

ChoiceAlternativeDecl *ChoiceAlternativeDecl::Create(
    ASTContext &C, CXXRecordDecl *Choice, SourceLocation DefaultLoc,
    SourceLocation NameLoc, const IdentifierInfo *Id, QualType T,
    TypeSourceInfo *PayloadTInfo, SourceLocation RParenLoc, unsigned Index) {
  return new (C, Choice) ChoiceAlternativeDecl(
      Choice, DefaultLoc, NameLoc, Id, T, PayloadTInfo, RParenLoc, Index);
}

ChoiceAlternativeDecl *
ChoiceAlternativeDecl::CreateDeserialized(ASTContext &C, GlobalDeclID ID) {
  return new (C, ID)
      ChoiceAlternativeDecl(nullptr, SourceLocation(), SourceLocation(),
                            nullptr, QualType(), nullptr, SourceLocation(), 0);
}

bool FieldDecl::isSafeCxxPhantomData() const {
  const IdentifierInfo *II = getIdentifier();
  return II && !isBitField() && II->isStr("__phantom_data");
}

bool FieldDecl::isSafeCxxChoiceNiche() const {
  const IdentifierInfo *II = getIdentifier();
  return II && isImplicit() && II->isStr("choice.niche");
}

bool clang::allTypeArguments(ArrayRef<TemplateArgument> Args,
                             llvm::function_ref<bool(QualType)> Fn) {
  return llvm::all_of(Args, [&](const TemplateArgument &Arg) {
    if (Arg.getKind() == TemplateArgument::Pack)
      return allTypeArguments(Arg.pack_elements(), Fn);
    return Arg.getKind() != TemplateArgument::Type || Fn(Arg.getAsType());
  });
}

void clang::forEachTypeArgument(ArrayRef<TemplateArgument> Args,
                                llvm::function_ref<void(QualType)> Fn) {
  allTypeArguments(Args, [&](QualType T) {
    Fn(T);
    return true;
  });
}
