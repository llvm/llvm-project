//===- SemaSYCL.cpp - Semantic Analysis for SYCL constructs ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// This implements Semantic Analysis for SYCL constructs.
//===----------------------------------------------------------------------===//

#include "clang/Sema/SemaSYCL.h"
#include "TreeTransform.h"
#include "clang/AST/Mangle.h"
#include "clang/AST/SYCLKernelInfo.h"
#include "clang/AST/StmtSYCL.h"
#include "clang/AST/SubobjectVisitor.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Sema/Attr.h"
#include "clang/Sema/ParsedAttr.h"
#include "clang/Sema/Sema.h"
#include <variant>

using namespace clang;

// -----------------------------------------------------------------------------
// SYCL device specific diagnostics implementation
// -----------------------------------------------------------------------------

SemaSYCL::SemaSYCL(Sema &S) : SemaBase(S) {}

Sema::SemaDiagnosticBuilder SemaSYCL::DiagIfDeviceCode(SourceLocation Loc,
                                                       unsigned DiagID) {
  assert(getLangOpts().SYCLIsDevice &&
         "Device diagnostics Should only be issued during device compilation");
  SemaDiagnosticBuilder::Kind DiagKind = SemaDiagnosticBuilder::K_Nop;
  FunctionDecl *FD = SemaRef.getCurFunctionDecl(/*AllowLambda=*/true);
  if (FD) {
    Sema::FunctionEmissionStatus FES = SemaRef.getEmissionStatus(FD);
    switch (FES) {
    case Sema::FunctionEmissionStatus::Emitted:
      DiagKind = SemaDiagnosticBuilder::K_ImmediateWithCallStack;
      break;
    case Sema::FunctionEmissionStatus::Unknown:
    case Sema::FunctionEmissionStatus::TemplateDiscarded:
      DiagKind = SemaDiagnosticBuilder::K_Deferred;
      break;
    case Sema::FunctionEmissionStatus::OMPDiscarded:
      llvm_unreachable("OMPDiscarded unexpected in SYCL device compilation");
    case Sema::FunctionEmissionStatus::CUDADiscarded:
      llvm_unreachable("CUDADiscarded unexpected in SYCL device compilation");
    }
  }
  return SemaDiagnosticBuilder(DiagKind, Loc, DiagID, FD, SemaRef);
}

// Returns true if Ty is an array type with at least one zero length dimension.
static bool isZeroSizedArray(ASTContext &Ctx, QualType Ty) {
  while (const auto *CAT = Ctx.getAsConstantArrayType(Ty)) {
    if (CAT->isZeroSize())
      return true;
    Ty = CAT->getElementType();
  }
  return false;
}

void SemaSYCL::deepTypeCheckForDevice(SourceLocation UsedAt,
                                      llvm::DenseSet<QualType> Visited,
                                      ValueDecl *DeclToCheck) {
  assert(getLangOpts().SYCLIsDevice &&
         "Should only be called during SYCL compilation");
  // Emit notes only for the first discovered declaration of unsupported type
  // to avoid mess of notes. This flag is to track that error already happened.
  bool NeedToEmitNotes = true;

  auto Check = [&](QualType TypeToCheck, const ValueDecl *D) {
    bool ErrorFound = false;
    if (isZeroSizedArray(this->getASTContext(), TypeToCheck)) {
      DiagIfDeviceCode(UsedAt, diag::err_typecheck_zero_array_size) << 1;
      ErrorFound = true;
    }
    // Checks for other types can also be done here.
    if (ErrorFound) {
      if (NeedToEmitNotes) {
        if (auto *FD = dyn_cast<FieldDecl>(D))
          DiagIfDeviceCode(FD->getLocation(),
                           diag::note_illegal_field_declared_here)
              << FD->getType()->isPointerType() << FD->getType();
        else
          DiagIfDeviceCode(D->getLocation(), diag::note_declared_at);
      }
    }

    return ErrorFound;
  };

  // In case we have a Record used do the DFS for a bad field.
  SmallVector<const ValueDecl *, 4> StackForRecursion;
  StackForRecursion.push_back(DeclToCheck);

  // While doing DFS save how we get there to emit a nice set of notes.
  SmallVector<const FieldDecl *, 4> History;
  History.push_back(nullptr);

  do {
    const ValueDecl *Next = StackForRecursion.pop_back_val();
    if (!Next) {
      assert(!History.empty());
      // Found a marker, we have gone up a level.
      History.pop_back();
      continue;
    }
    QualType NextTy = Next->getType();

    if (!Visited.insert(NextTy).second)
      continue;

    auto EmitHistory = [&]() {
      // The first element is always nullptr.
      for (uint64_t Index = 1; Index < History.size(); ++Index) {
        DiagIfDeviceCode(History[Index]->getLocation(),
                         diag::note_within_field_of_type)
            << History[Index]->getType();
      }
    };

    if (Check(NextTy, Next)) {
      if (NeedToEmitNotes)
        EmitHistory();
      NeedToEmitNotes = false;
    }

    // In case pointer/array/reference type is met get pointee type, then
    // proceed with that type.
    while (NextTy->isAnyPointerType() || NextTy->isArrayType() ||
           NextTy->isReferenceType()) {
      if (NextTy->isArrayType())
        NextTy = QualType{NextTy->getArrayElementTypeNoTypeQual(), 0};
      else
        NextTy = NextTy->getPointeeType();
      if (Check(NextTy, Next)) {
        if (NeedToEmitNotes)
          EmitHistory();
        NeedToEmitNotes = false;
      }
    }

    if (const auto *RecDecl = NextTy->getAsRecordDecl()) {
      if (auto *NextFD = dyn_cast<FieldDecl>(Next))
        History.push_back(NextFD);
      // When nullptr is discovered, this means we've gone back up a level, so
      // the history should be cleaned.
      StackForRecursion.push_back(nullptr);
      append_range(StackForRecursion, RecDecl->fields());
    }
  } while (!StackForRecursion.empty());
}

ExprResult SemaSYCL::BuildUniqueStableNameExpr(SourceLocation OpLoc,
                                               SourceLocation LParen,
                                               SourceLocation RParen,
                                               TypeSourceInfo *TSI) {
  return SYCLUniqueStableNameExpr::Create(getASTContext(), OpLoc, LParen,
                                          RParen, TSI);
}

ExprResult SemaSYCL::ActOnUniqueStableNameExpr(SourceLocation OpLoc,
                                               SourceLocation LParen,
                                               SourceLocation RParen,
                                               ParsedType ParsedTy) {
  TypeSourceInfo *TSI = nullptr;
  QualType Ty = SemaRef.GetTypeFromParser(ParsedTy, &TSI);

  if (Ty.isNull())
    return ExprError();
  if (!TSI)
    TSI = getASTContext().getTrivialTypeSourceInfo(Ty, LParen);

  return BuildUniqueStableNameExpr(OpLoc, LParen, RParen, TSI);
}

void SemaSYCL::handleKernelAttr(Decl *D, const ParsedAttr &AL) {
  // The 'sycl_kernel' attribute applies only to function templates.
  const auto *FD = cast<FunctionDecl>(D);
  const FunctionTemplateDecl *FT = FD->getDescribedFunctionTemplate();
  assert(FT && "Function template is expected");

  // Function template must have at least two template parameters.
  const TemplateParameterList *TL = FT->getTemplateParameters();
  if (TL->size() < 2) {
    Diag(FT->getLocation(), diag::warn_sycl_kernel_num_of_template_params);
    return;
  }

  // Template parameters must be typenames.
  for (unsigned I = 0; I < 2; ++I) {
    const NamedDecl *TParam = TL->getParam(I);
    if (isa<NonTypeTemplateParmDecl>(TParam)) {
      Diag(FT->getLocation(),
           diag::warn_sycl_kernel_invalid_template_param_type);
      return;
    }
  }

  // Function must have at least one argument.
  if (getFunctionOrMethodNumParams(D) != 1) {
    Diag(FT->getLocation(), diag::warn_sycl_kernel_num_of_function_params);
    return;
  }

  // Function must return void.
  QualType RetTy = getFunctionOrMethodResultType(D);
  if (!RetTy->isVoidType()) {
    Diag(FT->getLocation(), diag::warn_sycl_kernel_return_type);
    return;
  }

  handleSimpleAttribute<SYCLKernelAttr>(*this, D, AL);
}

void SemaSYCL::handleKernelEntryPointAttr(Decl *D, const ParsedAttr &AL) {
  ParsedType PT = AL.getTypeArg();
  TypeSourceInfo *TSI = nullptr;
  (void)SemaRef.GetTypeFromParser(PT, &TSI);
  assert(TSI && "no type source info for attribute argument");
  D->addAttr(::new (SemaRef.Context)
                 SYCLKernelEntryPointAttr(SemaRef.Context, AL, TSI));
}

void SemaSYCL::CheckDeviceUseOfDecl(NamedDecl *ND, SourceLocation Loc) {
  assert(getLangOpts().SYCLIsDevice &&
         "Should only be called during SYCL device compilation");

  // Function declarations with the sycl_kernel_entry_point attribute cannot
  // be ODR-used in a potentially evaluated context.
  if (FunctionDecl *FD = dyn_cast<FunctionDecl>(ND)) {
    if (const auto *SKEPAttr = FD->getAttr<SYCLKernelEntryPointAttr>()) {
      if (SemaRef.currentEvaluationContext().isPotentiallyEvaluated()) {
        DiagIfDeviceCode(Loc, diag::err_sycl_entry_point_device_use)
            << FD << SKEPAttr;
        DiagIfDeviceCode(SKEPAttr->getLocation(), diag::note_attribute) << FD;
      }
    }
  }
}

// Given a potentially qualified type, SourceLocationForUserDeclaredType()
// returns the source location of the canonical declaration of the unqualified
// desugared user declared type, if any. For non-user declared types, an
// invalid source location is returned. The intended usage of this function
// is to identify an appropriate source location, if any, for a
// "entity declared here" diagnostic note.
static SourceLocation SourceLocationForUserDeclaredType(QualType QT) {
  SourceLocation Loc;
  const Type *T = QT->getUnqualifiedDesugaredType();
  if (const TagType *TT = dyn_cast<TagType>(T))
    Loc = TT->getDecl()->getLocation();
  else if (const auto *ObjCIT = dyn_cast<ObjCInterfaceType>(T))
    Loc = ObjCIT->getDecl()->getLocation();
  return Loc;
}

static bool CheckSYCLKernelName(Sema &S, SourceLocation Loc,
                                QualType KernelName) {
  assert(!KernelName->isDependentType());

  if (!KernelName->isStructureOrClassType()) {
    // SYCL 2020 section 5.2, "Naming of kernels", only requires that the
    // kernel name be a C++ typename. However, the definition of "kernel name"
    // in the glossary states that a kernel name is a class type. Neither
    // section explicitly states whether the kernel name type can be
    // cv-qualified. For now, kernel name types are required to be class types
    // and that they may be cv-qualified. The following issue requests
    // clarification from the SYCL WG.
    //   https://github.com/KhronosGroup/SYCL-Docs/issues/568
    S.Diag(Loc, diag::warn_sycl_kernel_name_not_a_class_type) << KernelName;
    SourceLocation DeclTypeLoc = SourceLocationForUserDeclaredType(KernelName);
    if (DeclTypeLoc.isValid())
      S.Diag(DeclTypeLoc, diag::note_entity_declared_at) << KernelName;
    return true;
  }

  return false;
}

void SemaSYCL::handleSYCLExternalAttr(Decl *D, const ParsedAttr &AL) {
  // SYCL 2020 section 5.4 prohibits calling a variadic function from device
  // code, so the attribute cannot be honored; declaring one is not prohibited,
  // so ignore the attribute rather than reject the declaration.
  if (cast<FunctionDecl>(D)->isVariadic()) {
    Diag(AL.getLoc(), diag::warn_sycl_external_ignored_variadic_function) << AL;
    return;
  }

  handleSimpleAttribute<SYCLExternalAttr>(*this, D, AL);
}

bool SemaSYCL::isDynamicLocalMemoryDecl(const VarDecl *VD) {
  QualType T = VD->getType();
  return T.getAddressSpace() == LangAS::sycl_local &&
         VD->hasExternalStorage() && T->isIncompleteArrayType();
}

void SemaSYCL::CheckDynamicLocalMemoryDecl(VarDecl *VD) {
  if (!VD->isInvalidDecl() && !VD->getType()->isDependentType() &&
      isDynamicLocalMemoryDecl(VD))
    Diag(VD->getLocation(), diag::warn_sycl_dynamic_local_memory_decl)
        << Qualifiers::getAddrSpaceAsString(LangAS::sycl_local);
}

void SemaSYCL::CheckSYCLExternalFunctionDecl(FunctionDecl *FD) {
  const auto *SEAttr = FD->getAttr<SYCLExternalAttr>();
  assert(SEAttr && "Missing sycl_external attribute");
  if (!FD->isInvalidDecl() && !FD->isTemplated()) {
    if (!FD->isExternallyVisible())
      if (!FD->isFunctionTemplateSpecialization() ||
          FD->getTemplateSpecializationInfo()->isExplicitSpecialization())
        Diag(SEAttr->getLocation(), diag::err_sycl_external_invalid_linkage)
            << SEAttr;
  }
  if (FD->isDeletedAsWritten()) {
    Diag(SEAttr->getLocation(),
         diag::err_sycl_external_invalid_deleted_function)
        << SEAttr;
  }
}

void SemaSYCL::CheckSYCLEntryPointFunctionDecl(FunctionDecl *FD) {
  // Ensure that all attributes present on the declaration are consistent
  // and warn about any redundant ones.
  SYCLKernelEntryPointAttr *SKEPAttr = nullptr;
  for (auto *SAI : FD->specific_attrs<SYCLKernelEntryPointAttr>()) {
    if (!SKEPAttr) {
      SKEPAttr = SAI;
      continue;
    }
    if (!getASTContext().hasSameType(SAI->getKernelName(),
                                     SKEPAttr->getKernelName())) {
      Diag(SAI->getLocation(), diag::err_sycl_entry_point_invalid_redeclaration)
          << SKEPAttr << SAI->getKernelName() << SKEPAttr->getKernelName();
      Diag(SKEPAttr->getLocation(), diag::note_previous_attribute);
      SAI->setInvalidAttr();
    } else {
      Diag(SAI->getLocation(),
           diag::warn_sycl_entry_point_redundant_declaration)
          << SAI;
      Diag(SKEPAttr->getLocation(), diag::note_previous_attribute);
    }
  }
  assert(SKEPAttr && "Missing sycl_kernel_entry_point attribute");

  // Ensure the kernel name type is valid.
  if (!SKEPAttr->getKernelName()->isDependentType() &&
      CheckSYCLKernelName(SemaRef, SKEPAttr->getLocation(),
                          SKEPAttr->getKernelName()))
    SKEPAttr->setInvalidAttr();

  // Ensure that an attribute present on the previous declaration
  // matches the one on this declaration.
  FunctionDecl *PrevFD = FD->getPreviousDecl();
  if (PrevFD && !PrevFD->isInvalidDecl()) {
    const auto *PrevSKEPAttr = PrevFD->getAttr<SYCLKernelEntryPointAttr>();
    if (PrevSKEPAttr && !PrevSKEPAttr->isInvalidAttr()) {
      if (!getASTContext().hasSameType(SKEPAttr->getKernelName(),
                                       PrevSKEPAttr->getKernelName())) {
        Diag(SKEPAttr->getLocation(),
             diag::err_sycl_entry_point_invalid_redeclaration)
            << SKEPAttr << SKEPAttr->getKernelName()
            << PrevSKEPAttr->getKernelName();
        Diag(PrevSKEPAttr->getLocation(), diag::note_previous_decl) << PrevFD;
        SKEPAttr->setInvalidAttr();
      }
    }
  }

  if (isa<CXXConstructorDecl>(FD)) {
    Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_invalid)
        << SKEPAttr << diag::InvalidSKEPReason::Constructor;
    SKEPAttr->setInvalidAttr();
  }
  if (isa<CXXDestructorDecl>(FD)) {
    Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_invalid)
        << SKEPAttr << diag::InvalidSKEPReason::Destructor;
    SKEPAttr->setInvalidAttr();
  }
  if (const auto *MD = dyn_cast<CXXMethodDecl>(FD)) {
    if (MD->isExplicitObjectMemberFunction()) {
      Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_invalid)
          << SKEPAttr << diag::InvalidSKEPReason::ExplicitObjectFn;
      SKEPAttr->setInvalidAttr();
    }
  }

  if (FD->isVariadic()) {
    Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_invalid)
        << SKEPAttr << diag::InvalidSKEPReason::VariadicFn;
    SKEPAttr->setInvalidAttr();
  }

  if (FD->isDefaulted()) {
    Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_invalid)
        << SKEPAttr << diag::InvalidSKEPReason::DefaultedFn;
    SKEPAttr->setInvalidAttr();
  } else if (FD->isDeleted()) {
    Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_invalid)
        << SKEPAttr << diag::InvalidSKEPReason::DeletedFn;
    SKEPAttr->setInvalidAttr();
  }

  if (FD->isConsteval()) {
    Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_invalid)
        << SKEPAttr << diag::InvalidSKEPReason::ConstevalFn;
    SKEPAttr->setInvalidAttr();
  } else if (FD->isConstexpr()) {
    Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_invalid)
        << SKEPAttr << diag::InvalidSKEPReason::ConstexprFn;
    SKEPAttr->setInvalidAttr();
  }

  if (FD->isNoReturn()) {
    Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_invalid)
        << SKEPAttr << diag::InvalidSKEPReason::NoreturnFn;
    SKEPAttr->setInvalidAttr();
  }

  if (FD->getReturnType()->isUndeducedType()) {
    Diag(SKEPAttr->getLocation(),
         diag::err_sycl_entry_point_deduced_return_type)
        << SKEPAttr;
    SKEPAttr->setInvalidAttr();
  } else if (!FD->getReturnType()->isDependentType() &&
             !FD->getReturnType()->isVoidType()) {
    Diag(SKEPAttr->getLocation(), diag::err_sycl_entry_point_return_type)
        << SKEPAttr;
    SKEPAttr->setInvalidAttr();
  }

  for (ParmVarDecl *PVD : FD->parameters()) {
    QualType ParamType = PVD->getType();
    if (ParamType->isReferenceType()) {
      QualType NonRefParamType = ParamType.getNonReferenceType();
      if (NonRefParamType->isArrayType() || NonRefParamType->isFunctionType()) {
        Diag(PVD->getLocation(),
             diag::err_sycl_entry_point_invalid_parameter_type)
            << ParamType;
        SKEPAttr->setInvalidAttr();
      }
    }
  }

  if (!FD->isInvalidDecl() && !FD->isTemplated() &&
      !SKEPAttr->isInvalidAttr()) {
    const SYCLKernelInfo *SKI =
        getASTContext().findSYCLKernelInfo(SKEPAttr->getKernelName());
    if (SKI) {
      if (!declaresSameEntity(FD, SKI->getKernelEntryPointDecl())) {
        // FIXME: This diagnostic should include the origin of the kernel
        // FIXME: names; not just the locations of the conflicting declarations.
        Diag(FD->getLocation(), diag::err_sycl_kernel_name_conflict)
            << SKEPAttr;
        Diag(SKI->getKernelEntryPointDecl()->getLocation(),
             diag::note_previous_declaration);
        SKEPAttr->setInvalidAttr();
      }
    } else {
      getASTContext().registerSYCLEntryPointFunction(FD);
    }
  }
}

ClassTemplateDecl *SemaSYCL::GetSYCLKernelInfoClassTemplate() {
  if (!SYCLKernelInfoClassTemplate) {
    ASTContext &Ctx = getASTContext();
    SourceLocation Loc;

    // The class template is implicitly declared in the translation unit
    // declaration context.
    DeclContext *DC = Ctx.getTranslationUnitDecl();

    // Build a reserved identifier for the name of the class template. The
    // name is formally unspecified.
    IdentifierInfo *KernelInfoID =
        &Ctx.Idents.get("__sycl_kernel_info", tok::TokenKind::identifier);

    // Build a template parameter list consisting of a single type template
    // parameter corresponding to a SYCL kernel name type. A reserved
    // identifier is used for the formally unspecified name of the template
    // parameter.
    IdentifierInfo *KernelNameID =
        &Ctx.Idents.get("__sycl_kernel_name", tok::TokenKind::identifier);
    TemplateTypeParmDecl *KernelNameParam = TemplateTypeParmDecl::Create(
        Ctx, DC, /*KeyLoc*/ Loc, /*NameLoc*/ Loc, 0, 0, KernelNameID,
        /*Typename*/ true, /*ParameterPack*/ false);
    TemplateParameterList *ParamList = TemplateParameterList::Create(
        Ctx, /*TemplateLoc*/ Loc, /*LAngleLoc*/ Loc, KernelNameParam,
        /*RAngleLoc*/ Loc, /*RequiresClause*/ nullptr);

    // Build the class template and add it to its declaration context.
    CXXRecordDecl *KernelInfoDecl =
        CXXRecordDecl::Create(Ctx, TagTypeKind::Class, DC, /*StartLoc*/ Loc,
                              /*IdLoc*/ Loc, KernelInfoID);
    SYCLKernelInfoClassTemplate = ClassTemplateDecl::Create(
        Ctx, DC, /*L*/ Loc, DeclarationName(KernelInfoID), ParamList,
        KernelInfoDecl);
    KernelInfoDecl->setDescribedClassTemplate(SYCLKernelInfoClassTemplate);
    SYCLKernelInfoClassTemplate->setImplicit();
    DC->addDecl(SYCLKernelInfoClassTemplate);
    SemaRef.addSynthesizedTopLevelDecl(SYCLKernelInfoClassTemplate);
  }
  return SYCLKernelInfoClassTemplate;
}

QualType SemaSYCL::GetSYCLKernelInfoClassSpecializationType(QualType KNT) {
  ASTContext &Ctx = getASTContext();

  // Retrieve the class template for which a specialization is requested.
  ClassTemplateDecl *KernelInfoTemplateDecl = GetSYCLKernelInfoClassTemplate();

  // Build the template argument for the requested specialization.
  TemplateArgument KNTA = TemplateArgument(KNT);

  // If KNT is a dependent type, then a canonical type without an underlying
  // type is returned. Otherwise, an explicit specialization declaration for
  // a canonical underlying type is found or created and a canonical type
  // returned for it.
  QualType UnderlyingKernelInfoType;
  if (!KNT->isDependentType()) {
    // KNT is not a dependent type, check for a previously synthesized explicit
    // specialization declaration.
    CanQualType CanonicalKNT = Ctx.getCanonicalType(KNT);
    TemplateArgument CanonicalKNTA = TemplateArgument(CanonicalKNT);
    llvm::FoldingSetInsertToken InsertToken;
    ClassTemplateSpecializationDecl *KernelInfoDecl =
        KernelInfoTemplateDecl->findSpecialization(CanonicalKNTA, InsertToken);
    if (!KernelInfoDecl) {
      // No previous explicit specialization declaration found. Declare one,
      // register it with the class template, and add it to the corresponding
      // DeclContext.
      DeclContext *DC = KernelInfoTemplateDecl->getDeclContext();
      SourceLocation Loc;
      KernelInfoDecl = ClassTemplateSpecializationDecl::Create(
          Ctx, KernelInfoTemplateDecl->getTemplatedDecl()->getTagKind(), DC,
          /*StartLoc*/ Loc, /*IdLoc*/ Loc, KernelInfoTemplateDecl,
          CanonicalKNTA, /*StrictPackMatch*/ false, /*PrevDecl*/ nullptr);
      KernelInfoDecl->setImplicit();
      KernelInfoDecl->setSpecializationKind(TSK_ExplicitSpecialization);
      KernelInfoTemplateDecl->AddSpecialization(KernelInfoDecl, InsertToken);
      DC->addDecl(KernelInfoDecl);
      SemaRef.addSynthesizedTopLevelDecl(KernelInfoDecl);
    }

    // Validate that a specialization that is not an explicit specialization
    // wasn't somehow created and found.
    assert(
        KernelInfoDecl->isExplicitSpecialization() &&
        "__sycl_kernel_info specialization is not an explicit specialization");

    // Retrieve the canonical underlying type to use for the returned
    // specialization type.
    UnderlyingKernelInfoType = Ctx.getCanonicalTagType(KernelInfoDecl);
  }

  QualType KernelInfoType = Ctx.getTemplateSpecializationType(
      ElaboratedTypeKeyword::None, TemplateName(KernelInfoTemplateDecl), KNTA,
      /*CanonicalArgs*/ {}, UnderlyingKernelInfoType);

  return KernelInfoType;
}

namespace {

/// BuildSYCLKernelInfoClassSpecializationDefn builds an explicit
/// specialization definition for the SYCL kernel info class template
/// specialized for 'KNT'. 'KNT' cannot be a dependent type. The
/// synthesized definition has the following structure where
/// '<kernel-name>' represents the generated name of the offload
/// kernel entry point function.
///
/// template<>
/// struct  __sycl_kernel_info<KNT> {
///   using kernel_name = KNT;
///   static constexpr const char kernel_entry_point_name[] = "<kernel-name>";
/// };
void BuildSYCLKernelInfoClassSpecializationDefn(Sema &SemaRef, QualType KNT) {
  assert(!KNT->isDependentType());

  ASTContext &Ctx = SemaRef.getASTContext();

  // Retrieve the class template to be specialized.
  ClassTemplateDecl *KernelInfoTemplateDecl =
      SemaRef.SYCL().GetSYCLKernelInfoClassTemplate();

  // Retrieve the specialization declaration that should have already been
  // generated and validate that it corresponds to an explicit specialization
  // as opposed to a somehow instantiated implicit specialization.
  TemplateArgument KNTA = TemplateArgument(KNT);
  llvm::FoldingSetInsertToken InsertToken;
  ClassTemplateSpecializationDecl *KernelInfoDecl =
      KernelInfoTemplateDecl->findSpecialization(KNTA, InsertToken);
  assert(KernelInfoDecl != nullptr &&
         "__sycl_kernel_info specialization unexpectedly not found");
  assert(KernelInfoDecl->getSpecializationKind() == TSK_ExplicitSpecialization);

  // Start defining the specialization.
  KernelInfoDecl->startDefinition();

  // An injected class declaration would normally be declared for an explicit
  // specialization, but isn't needed, so is skipped.

  // Build the kernel_name type alias member.
  SourceLocation Loc;
  TypeSourceInfo *TSI = Ctx.getTrivialTypeSourceInfo(KNT, Loc);
  IdentifierInfo &KernelNameTypeAliasID =
      Ctx.Idents.get("kernel_name", tok::TokenKind::identifier);
  TypeAliasDecl *KernelNameTypeAliasDecl = TypeAliasDecl::Create(
      Ctx, KernelInfoDecl, Loc, Loc, &KernelNameTypeAliasID, TSI);
  KernelNameTypeAliasDecl->setImplicit();
  KernelNameTypeAliasDecl->setAccess(AS_public);
  KernelInfoDecl->addDecl(KernelNameTypeAliasDecl);

  // Build the kernel_entry_point_name static data member with its initializer.
  const SYCLKernelInfo &SKI = Ctx.getSYCLKernelInfo(KNT);
  const std::string &KernelName = SKI.GetKernelName();
  QualType KernelNameCharTy = Ctx.CharTy;
  QualType KernelNameArrayTy =
      Ctx.getStringLiteralArrayType(KernelNameCharTy, KernelName.size());
  IdentifierInfo &KernelEntryPointNameID =
      Ctx.Idents.get("kernel_entry_point_name", tok::TokenKind::identifier);
  VarDecl *KernelEntryPointNameDecl = VarDecl::Create(
      Ctx, KernelInfoDecl, Loc, Loc, &KernelEntryPointNameID, KernelNameArrayTy,
      Ctx.getTrivialTypeSourceInfo(KernelNameArrayTy, Loc), SC_Static);
  Expr *KernelNameExpr =
      StringLiteral::Create(Ctx, KernelName, StringLiteralKind::Ordinary,
                            /*Pascal*/ false, KernelNameArrayTy, Loc);
  KernelEntryPointNameDecl->setImplicit();
  KernelEntryPointNameDecl->setConstexpr(true);
  KernelEntryPointNameDecl->setImplicitlyInline();
  KernelEntryPointNameDecl->setAccess(AS_public);
  KernelEntryPointNameDecl->setInitStyle(VarDecl::CInit);
  SemaRef.AddInitializerToDecl(KernelEntryPointNameDecl, KernelNameExpr,
                               /*DirectInit*/ false);
  KernelInfoDecl->addDecl(KernelEntryPointNameDecl);

  // Complete the definition of the specialization.
  KernelInfoDecl->completeDefinition();
}

/// BuildSYCLKernelLaunchIdExpr performs lookup for a 'sycl_kernel_launch'
/// template with 'KIT' used as an explicit type template argument. If
/// lookup fails, a diagnostic is issued and an error expression returned.
/// Otherwise, an expression for the (probably unresolved) lookup result is
/// returned. The resulting expression is intended to be passed as the
/// 'IdExpr' argument to BuildSYCLKernelLaunchCallStmt() after the function
/// body has been parsed.
///
/// 'FD' must be a function declared with a valid sycl_kernel_entry_point
/// attribute and the current Sema context must match 'FD' so that scopes
/// are properly in place such that lookup is performed as if from the first
/// statement of the function body.
///
/// 'KIT' is the SYCL kernel info type to be used for lookup and it may
/// be a dependent type.
ExprResult BuildSYCLKernelLaunchIdExpr(Sema &SemaRef, FunctionDecl *FD,
                                       QualType KIT) {
  // The current context must be the function definition context to ensure
  // that name lookup is performed within the correct scope.
  assert(SemaRef.CurContext == FD && "The current declaration context does not "
                                     "match the requested function context");

  // An appropriate source location is required to emit diagnostics if
  // lookup fails to produce an overload set. The desired location is the
  // start of the function body, but that is not yet available since the
  // body of the function has not yet been set when this function is called.
  // The general location of the function is used instead.
  SourceLocation Loc = FD->getLocation();

  ASTContext &Ctx = SemaRef.getASTContext();
  IdentifierInfo &SYCLKernelLaunchID =
      Ctx.Idents.get("sycl_kernel_launch", tok::TokenKind::identifier);

  // Establish a code synthesis context for the implicit name lookup of
  // a template named 'sycl_kernel_launch'. In the event of an error, this
  // ensures an appropriate diagnostic note is issued to explain why the
  // lookup was performed.
  Sema::CodeSynthesisContext CSC;
  CSC.Kind = Sema::CodeSynthesisContext::SYCLKernelLaunchLookup;
  CSC.Entity = FD;
  Sema::ScopedCodeSynthesisContext ScopedCSC(SemaRef, CSC);

  // Perform ordinary name lookup for a function or variable template that
  // accepts a single type template argument.
  LookupResult Result(SemaRef, &SYCLKernelLaunchID, Loc,
                      Sema::LookupOrdinaryName);
  CXXScopeSpec EmptySS;
  if (SemaRef.LookupTemplateName(Result, SemaRef.getCurScope(), EmptySS,
                                 /*ObjectType*/ QualType(),
                                 /*EnteringContext*/ false,
                                 Sema::TemplateNameIsRequired))
    return ExprError();
  if (Result.isAmbiguous())
    return ExprError();

  TemplateArgumentListInfo TALI{Loc, Loc};
  TemplateArgument KITA = TemplateArgument(KIT);
  TemplateArgumentLoc TAL =
      SemaRef.getTrivialTemplateArgumentLoc(KITA, QualType(), Loc);
  TALI.addArgument(TAL);

  ExprResult IdExpr;
  if (SemaRef.isPotentialImplicitMemberAccess(EmptySS, Result,
                                              /*IsAddressOfOperand*/ false)) {
    // The lookup result allows for a possible implicit member access that
    // would require an implicit or explicit 'this' argument.
    IdExpr = SemaRef.BuildPossibleImplicitMemberExpr(
        EmptySS, SourceLocation(), Result, &TALI, SemaRef.getCurScope());
  } else {
    IdExpr = SemaRef.BuildTemplateIdExpr(EmptySS, SourceLocation(), Result,
                                         /*RequiresADL*/ true, &TALI);
  }

  // The resulting expression may be invalid if, for example, 'FD' is a
  // non-static member function and sycl_kernel_launch lookup selects a
  // member function (which would require a 'this' argument which is
  // not available).
  if (IdExpr.isInvalid())
    return ExprError();

  return IdExpr;
}

/// BuildSYCLReifyKernelParamsIdExpr performs lookup for a
/// 'sycl_reify_kernel_parameters' template with 'KIT' used as an explicit
/// type template argument. If lookup fails, no diagnostic is issued, but
/// an error expression is returned. Otherwise, an UnresolvedLookupExpr,
/// UnresolvedMemberExpr, DeclRefExpr, or MemberExpr will be returned.
/// The resulting expression is intended to be passed as the 'IdExpr'
/// argument to BuildSYCLReifyKernelParamsCallStmt() after the function
/// body has been parsed.
///
/// 'FD' must be a function declared with a valid sycl_kernel_entry_point
/// attribute and the current Sema context must match 'FD' so that scopes
/// are properly in place such that lookup is performed as if from the first
/// statement of the function body.
///
/// 'KIT' is the SYCL kernel info type to be used for lookup and it may
/// be a dependent type.
ExprResult BuildSYCLReifyKernelParamsIdExpr(Sema &SemaRef, FunctionDecl *FD,
                                            QualType KIT) {
  // The current context must be the function definition context to ensure
  // that name lookup is performed within the correct scope.
  assert(SemaRef.CurContext == FD && "The current declaration context does not "
                                     "match the requested function context");

  // An appropriate source location is required to emit diagnostics if
  // lookup fails to produce an overload set. The desired location is the
  // start of the function body, but that is not yet available since the
  // body of the function has not yet been set when this function is called.
  // The general location of the function is used instead.
  SourceLocation Loc = FD->getLocation();

  ASTContext &Ctx = SemaRef.getASTContext();
  IdentifierInfo &SYCLReifyKernelParamsID = Ctx.Idents.get(
      "sycl_reify_kernel_parameters", tok::TokenKind::identifier);

  // Establish a code synthesis context for the implicit name lookup of
  // a template named 'sycl_reify_kernel_parameters'. In the event of an error,
  // this ensures an appropriate diagnostic note is issued to explain why the
  // lookup was performed.
  Sema::CodeSynthesisContext CSC;
  CSC.Kind = Sema::CodeSynthesisContext::SYCLReifyKernelParamsLookup;
  CSC.Entity = FD;
  Sema::ScopedCodeSynthesisContext ScopedCSC(SemaRef, CSC);

  // Perform ordinary name lookup for a function or variable template that
  // accepts a single type template argument.
  LookupResult Result(SemaRef, &SYCLReifyKernelParamsID, Loc,
                      Sema::LookupOrdinaryName);
  CXXScopeSpec EmptySS;
  if (SemaRef.LookupTemplateName(Result, SemaRef.getCurScope(), EmptySS,
                                 /*ObjectType*/ QualType(),
                                 /*EnteringContext*/ false,
                                 Sema::TemplateNameIsRequired))
    return ExprError();
  if (Result.isAmbiguous())
    return ExprError();

  TemplateArgumentListInfo TALI{Loc, Loc};
  TemplateArgument KITA = TemplateArgument(KIT);
  TemplateArgumentLoc TAL =
      SemaRef.getTrivialTemplateArgumentLoc(KITA, QualType(), Loc);
  TALI.addArgument(TAL);

  ExprResult IdExpr;
  if (SemaRef.isPotentialImplicitMemberAccess(EmptySS, Result,
                                              /*IsAddressOfOperand*/ false)) {
    // The lookup result allows for a possible implicit member access that
    // would require an implicit or explicit 'this' argument.
    IdExpr = SemaRef.BuildPossibleImplicitMemberExpr(
        EmptySS, SourceLocation(), Result, &TALI, SemaRef.getCurScope());
  } else {
    IdExpr = SemaRef.BuildTemplateIdExpr(EmptySS, SourceLocation(), Result,
                                         /*RequiresADL*/ true, &TALI);
  }

  // The resulting expression may be invalid if, for example, 'FD' is a
  // non-static member function and name lookup selects a member function
  // (which would require a 'this' argument which is not available).
  if (IdExpr.isInvalid())
    return ExprError();

  return IdExpr;
}

// Constructs the arguments to be passed for the SYCL kernel launch call.
// Returns true on error and false otherwise.
bool BuildSYCLKernelParamsForwardingArgs(Sema &SemaRef, FunctionDecl *FD,
                                         SourceLocation Loc,
                                         SmallVectorImpl<Expr *> &Args,
                                         SmallVectorImpl<Expr *> &SRKPExprs) {
  // The current context must be the function definition context to ensure
  // that parameter references occur within the correct scope.
  assert(SemaRef.CurContext == FD && "The current declaration context does not "
                                     "match the requested function context");

  // Forward all parameters of 'FD' to the SYCL kernel launch function as if
  // by std::move().
  for (ParmVarDecl *PVD : FD->parameters()) {
    QualType ParamType = PVD->getOriginalType().getNonReferenceType();
    ExprResult E = SemaRef.BuildDeclRefExpr(PVD, ParamType, VK_LValue, Loc);
    if (E.isInvalid())
      return true;
    if (SRKPExprs.empty()) {
      // If no kernel parameters require reification, then by-value parameters
      // can be forwarded as xvalues. Otherwise, lvalues are required so that
      // they can be captured by reference by the callback lambda which will
      // then be called with lvalues referencing subobjects that require
      // reification.
      if (!PVD->getType()->isLValueReferenceType())
        E = ImplicitCastExpr::Create(SemaRef.Context, E.get()->getType(),
                                     CK_NoOp, E.get(), nullptr, VK_XValue,
                                     FPOptionsOverride());
      if (E.isInvalid())
        return true;
    }
    Args.push_back(E.get());
  }

  return false;
}

// Constructs the SYCL kernel launch call.
StmtResult BuildSYCLKernelLaunchCallStmt(Sema &SemaRef, FunctionDecl *FD,
                                         SourceLocation Loc, Expr *IdExpr,
                                         SmallVectorImpl<Expr *> &SRKPExprs) {
  SmallVector<Stmt *> Stmts;
  // IdExpr may be null if name lookup failed.
  if (IdExpr) {
    SmallVector<Expr *, 12> Args;

    // Establish a code synthesis context for construction of the arguments
    // for the implicit call to 'sycl_kernel_launch'.
    {
      Sema::CodeSynthesisContext CSC;
      CSC.Kind = Sema::CodeSynthesisContext::SYCLKernelLaunchLookup;
      CSC.Entity = FD;
      Sema::ScopedCodeSynthesisContext ScopedCSC(SemaRef, CSC);

      DiagnosticErrorTrap DiagTrap(SemaRef.getDiagnostics());
      if (BuildSYCLKernelParamsForwardingArgs(SemaRef, FD, Loc, Args,
                                              SRKPExprs))
        return StmtError();
      if (DiagTrap.hasErrorOccurred())
        return StmtError();
    }

    // Establish a code synthesis context for the implicit call to
    // 'sycl_kernel_launch'.
    ExprResult CallResult;
    {
      Sema::CodeSynthesisContext CSC;
      CSC.Kind = Sema::CodeSynthesisContext::SYCLKernelLaunchOverloadResolution;
      CSC.Entity = FD;
      CSC.CallArgs = Args.data();
      CSC.NumCallArgs = Args.size();
      Sema::ScopedCodeSynthesisContext ScopedCSC(SemaRef, CSC);

      DiagnosticErrorTrap DiagTrap(SemaRef.getDiagnostics());
      CallResult =
          SemaRef.BuildCallExpr(SemaRef.getCurScope(), IdExpr, Loc, Args, Loc);
      if (CallResult.isInvalid() || DiagTrap.hasErrorOccurred())
        return StmtError();
    }

    // If kernel parameter reification is required or if 'sycl_kernel_launch'
    // doesn't return void, establish a code synthesis context for the implicit
    // call to the returned callable.
    if (!SRKPExprs.empty() || !CallResult.get()->getType()->isVoidType()) {
      Sema::CodeSynthesisContext CSC;
      CSC.Kind = Sema::CodeSynthesisContext::
          SYCLKernelLaunchCallbackOverloadResolution;
      CSC.Entity = FD;
      CSC.CallArgs = SRKPExprs.data();
      CSC.NumCallArgs = SRKPExprs.size();
      Sema::ScopedCodeSynthesisContext ScopedCSC(SemaRef, CSC);

      DiagnosticErrorTrap DiagTrap(SemaRef.getDiagnostics());
      CallResult = SemaRef.BuildCallExpr(SemaRef.getCurScope(),
                                         CallResult.get(), Loc, SRKPExprs, Loc);
      if (CallResult.isInvalid() || DiagTrap.hasErrorOccurred())
        return StmtError();

      QualType ResultType = CallResult.get()->getType();
      if (!ResultType->isDependentType() && !ResultType->isVoidType()) {
        SemaRef.Diag(Loc, diag::err_sycl_runtime_callable_return_type)
            << "sycl_kernel_launch" << ResultType;
        return StmtError();
      }
    }

    Stmts.push_back(SemaRef.MaybeCreateExprWithCleanups(CallResult).get());
  }

  return CompoundStmt::Create(SemaRef.getASTContext(), Stmts,
                              FPOptionsOverride(), Loc, Loc);
}

// Constructs the SYCL reify kernel parameters call.
StmtResult
BuildSYCLReifyKernelParamsCallStmt(Sema &SemaRef, FunctionDecl *FD,
                                   SourceLocation Loc, Expr *IdExpr,
                                   SmallVectorImpl<Expr *> &SRKPExprs) {
  assert(!SRKPExprs.empty() &&
         "sycl_reify_kernel_parameters called with no SRKP expressions");
  SmallVector<Stmt *> Stmts;
  // IdExpr may be null if name lookup failed.
  if (IdExpr) {
    SmallVector<Expr *, 12> Args;

    // Establish a code synthesis context for construction of the arguments
    // for the implicit call to 'sycl_reify_kernel_parameters'.
    {
      Sema::CodeSynthesisContext CSC;
      CSC.Kind = Sema::CodeSynthesisContext::SYCLReifyKernelParamsLookup;
      CSC.Entity = FD;
      Sema::ScopedCodeSynthesisContext ScopedCSC(SemaRef, CSC);

      DiagnosticErrorTrap DiagTrap(SemaRef.getDiagnostics());
      if (BuildSYCLKernelParamsForwardingArgs(SemaRef, FD, Loc, Args,
                                              SRKPExprs))
        return StmtError();
      if (DiagTrap.hasErrorOccurred())
        return StmtError();
    }

    // Establish a code synthesis context for the implicit call to
    // 'sycl_reify_kernel_parameters'.
    ExprResult CallResult;
    {
      Sema::CodeSynthesisContext CSC;
      CSC.Kind =
          Sema::CodeSynthesisContext::SYCLReifyKernelParamsOverloadResolution;
      CSC.Entity = FD;
      CSC.CallArgs = Args.data();
      CSC.NumCallArgs = Args.size();
      Sema::ScopedCodeSynthesisContext ScopedCSC(SemaRef, CSC);

      DiagnosticErrorTrap DiagTrap(SemaRef.getDiagnostics());
      CallResult =
          SemaRef.BuildCallExpr(SemaRef.getCurScope(), IdExpr, Loc, Args, Loc);
      if (CallResult.isInvalid() || DiagTrap.hasErrorOccurred())
        return StmtError();

      // If the call is to a non-static member function (but not to a function
      // call operator for a function object), issue a diagnostic since 'this'
      // is not available for use in the offload kernel entry point function.
      // Ignore cases where an Expr kind other than one derived from CallExpr
      // is returned; those correspond to cases that should already be
      // diagnosed.
      const auto *CE = dyn_cast<CallExpr>(CallResult.get()->IgnoreImplicit());
      const auto *MD =
          CE ? dyn_cast_or_null<CXXMethodDecl>(CE->getDirectCallee()) : nullptr;
      if (MD && !MD->isStatic() && !isa<CXXOperatorCallExpr>(CE)) {
        SemaRef.Diag(Loc, diag::err_sycl_runtime_non_static_member)
            << "sycl_reify_kernel_parameters";
        SemaRef.Diag(MD->getLocation(), diag::note_member_declared_here) << MD;
        return StmtError();
      }
    }

    // Establish a code synthesis context for the implicit call to the returned
    // callable.
    {
      Sema::CodeSynthesisContext CSC;
      CSC.Kind = Sema::CodeSynthesisContext::
          SYCLReifyKernelParamsCallbackOverloadResolution;
      CSC.Entity = FD;
      CSC.CallArgs = SRKPExprs.data();
      CSC.NumCallArgs = SRKPExprs.size();
      Sema::ScopedCodeSynthesisContext ScopedCSC(SemaRef, CSC);

      DiagnosticErrorTrap DiagTrap(SemaRef.getDiagnostics());
      CallResult = SemaRef.BuildCallExpr(SemaRef.getCurScope(),
                                         CallResult.get(), Loc, SRKPExprs, Loc);
      if (CallResult.isInvalid() || DiagTrap.hasErrorOccurred())
        return StmtError();

      QualType ResultType = CallResult.get()->getType();
      if (!ResultType->isDependentType() && !ResultType->isVoidType())
        SemaRef.Diag(Loc, diag::err_sycl_runtime_callable_return_type)
            << "sycl_reify_kernel_parameters" << ResultType;
    }

    Stmts.push_back(SemaRef.MaybeCreateExprWithCleanups(CallResult).get());
  }

  return CompoundStmt::Create(SemaRef.getASTContext(), Stmts,
                              FPOptionsOverride(), Loc, Loc);
}

// The body of a function declared with the [[sycl_kernel_entry_point]]
// attribute is cloned and transformed to substitute references to the original
// function parameters with references to replacement variables that stand in
// for SYCL kernel parameters or local variables that reconstitute a decomposed
// SYCL kernel argument.
class OutlinedFunctionDeclBodyInstantiator
    : public TreeTransform<OutlinedFunctionDeclBodyInstantiator> {
public:
  using ParmDeclMap = llvm::DenseMap<ParmVarDecl *, VarDecl *>;

  OutlinedFunctionDeclBodyInstantiator(Sema &S, ParmDeclMap &M,
                                       FunctionDecl *FD)
      : TreeTransform<OutlinedFunctionDeclBodyInstantiator>(S), SemaRef(S),
        MapRef(M), FD(FD) {}

  // A new set of AST nodes is always required.
  bool AlwaysRebuild() { return true; }

  // Transform ParmVarDecl references to the supplied replacement variables.
  ExprResult TransformDeclRefExpr(DeclRefExpr *DRE) {
    const ParmVarDecl *PVD = dyn_cast<ParmVarDecl>(DRE->getDecl());
    if (PVD) {
      ParmDeclMap::iterator I = MapRef.find(PVD);
      if (I != MapRef.end()) {
        VarDecl *VD = I->second;
        assert(SemaRef.getASTContext().hasSameUnqualifiedType(
            PVD->getType().getNonReferenceType(), VD->getType()));
        assert(!VD->getType().isMoreQualifiedThan(
            PVD->getType().getNonReferenceType(), SemaRef.getASTContext()));
        VD->setIsUsed();
        return DeclRefExpr::Create(
            SemaRef.getASTContext(), DRE->getQualifierLoc(),
            DRE->getTemplateKeywordLoc(), VD, false, DRE->getNameInfo(),
            DRE->getType(), DRE->getValueKind());
      }
    }
    return DRE;
  }

  // Diagnose CXXThisExpr in a potentially evaluated expression.
  ExprResult TransformCXXThisExpr(CXXThisExpr *CTE) {
    if (SemaRef.currentEvaluationContext().isPotentiallyEvaluated()) {
      SemaRef.Diag(CTE->getExprLoc(), diag::err_sycl_entry_point_invalid_this)
          << (CTE->isImplicitCXXThis() ? /* implicit */ 1 : /* empty */ 0)
          << FD->getAttr<SYCLKernelEntryPointAttr>();
    }
    return CTE;
  }

private:
  Sema &SemaRef;
  ParmDeclMap &MapRef;
  FunctionDecl *FD;
};

DeclResult BuildSYCLKernelEntryPointOutline(Sema &SemaRef, FunctionDecl *FD,
                                            SourceLocation Loc,
                                            Expr *ReifyKernelParamsIdExpr,
                                            SmallVectorImpl<Expr *> &SRKPExprs,
                                            CompoundStmt *Body) {
  // If any of the kernel parameter types have a subobject type that requires
  // reification, then a call to sycl_reify_kernel_parameters() is synthesized
  // to provide the SYCL RT an opportunity to update them.
  if (!SRKPExprs.empty()) {
    StmtResult ReifyParamsResult = BuildSYCLReifyKernelParamsCallStmt(
        SemaRef, FD, Loc, ReifyKernelParamsIdExpr, SRKPExprs);
    if (ReifyParamsResult.isInvalid())
      return DeclResult(true);

    SmallVector<Stmt *> Stmts;
    Stmts.push_back(ReifyParamsResult.get());
    Stmts.push_back(Body);
    Body = CompoundStmt::Create(SemaRef.getASTContext(), Stmts,
                                FPOptionsOverride(), Loc, Loc);
  }

  OutlinedFunctionDecl *OFD = OutlinedFunctionDecl::Create(
      SemaRef.getASTContext(), FD, FD->getNumParams());

  // Create a map from the function parameters to the replacement set of
  // implicit parameters that will substitute for them in the outlined function
  // declaration.
  OutlinedFunctionDeclBodyInstantiator::ParmDeclMap ParmMap;
  unsigned i = 0;
  for (ParmVarDecl *PVD : FD->parameters()) {
    ImplicitParamDecl *IPD = ImplicitParamDecl::Create(
        SemaRef.getASTContext(), OFD, SourceLocation(), PVD->getIdentifier(),
        PVD->getType().getNonReferenceType(), ImplicitParamKind::Other);
    OFD->setParam(i, IPD);
    ParmMap[PVD] = IPD;
    ++i;
  }

  OutlinedFunctionDeclBodyInstantiator OFDBodyInstantiator(SemaRef, ParmMap,
                                                           FD);
  Stmt *OFDBody = OFDBodyInstantiator.TransformStmt(Body).get();
  OFD->setBody(OFDBody);
  OFD->setNothrow();

  return OFD;
}

// Checks if a type or array element type is a class type declared with the
// sycl_reified_kernel_parameter attribute.
bool isReifiedKernelParameterType(ASTContext &Ctx, QualType Ty) {
  while (const auto *CAT = Ctx.getAsConstantArrayType(Ty))
    Ty = CAT->getElementType();
  if (const auto *RT = Ty->getAsRecordDecl())
    return RT->getMostRecentDecl()->hasAttr<SYCLReifiedKernelParameterAttr>();
  return false;
}

// SubobjectArrayIndex is used to store an index into an array for the purpose
// of constructing an expression that accesses a subobject of an array element.
struct SubobjectArrayIndex {
  uint64_t Size;
  uint64_t Index;

  // std::variant requires comparison operators.
  friend bool operator==(const SubobjectArrayIndex &sai1,
                         const SubobjectArrayIndex &sai2) {
    return sai1.Size == sai2.Size && sai1.Index == sai2.Index;
  }
  friend bool operator!=(const SubobjectArrayIndex &sai1,
                         const SubobjectArrayIndex &sai2) {
    return !(sai1 == sai2);
  }
};

// SubobjectAccessNode is used to track a single step in an access path from a
// kernel parameter to one of its subobjects.
using SubobjectAccessNode =
    std::variant<const ParmVarDecl *, const CXXBaseSpecifier *,
                 const FieldDecl *, SubobjectArrayIndex>;

// SRKPSubobjectAccessMap stores a structural representation of all subobjects
// with a type declared with the sycl_reified_kernel_parameter (SRKP) attribute
// that are reachable from a set of kernel parameters.
class SRKPSubobjectAccessMap {
  // The Node type forms a vertex in a DAG that maps access from kernel
  // parameters through intervening subobjects to particular subobjects of
  // interest; those with a type declared with the sycl_reified_kernel_parameter
  // attribute. The root of the graph is a vector which contains nodes
  // corresponding to kernel parameters through which an SRKP subobject is
  // reachable. The NodeList type forms the edges in the DAG; each edge
  // connects to a subobject directly accessible from the node (a base class,
  // data member, or array element). std::vector is used instead of the LLVM
  // SmallVector because it supports incomplete types; this allows Node to
  // have a data member that holds other instances of Node; SmallVector
  // doesn't allow for that. The leaves of the graph correspond to SRKP
  // subobjects.
  struct Node;
  using NodeList = std::vector<Node>;
  struct Node {
    SubobjectAccessNode Object;
    NodeList EdgeList;
  };

  SemaSYCL &SemaSYCLRef;
  ASTContext &Ctx;
  SourceLocation Loc;
  NodeList Root;

  // Given a node, determine if it is already present in the list of edges
  // contained in NL and append it (with an empty edge list) if it is not.
  NodeList *mergeSubobjectAccessNode(NodeList *NL,
                                     const SubobjectAccessNode &SAN) {
    auto it =
        llvm::find_if(*NL, [&](const Node &N) { return N.Object == SAN; });
    if (it == NL->end()) {
      // The node was not previously merged; add it and assign NL to its
      // (empty) edge list.
      NL->push_back(Node{SAN, {}});
      NL = &NL->back().EdgeList;
      // If the node is for a data member of array type, add array index nodes
      // for each array dimension and assign NL to the last one added.
      if (auto *FD = std::get_if<const FieldDecl *>(&SAN)) {
        if (const auto *CAT = Ctx.getAsConstantArrayType((*FD)->getType()))
          do {
            NL->push_back(Node{SubobjectArrayIndex{CAT->getZExtSize(), 0}, {}});
            NL = &NL->back().EdgeList;
          } while ((CAT = Ctx.getAsConstantArrayType(CAT->getElementType())));
      }
    } else {
      // The node was previously merged; assign NL to its edge list.
      NL = &it->EdgeList;
      // If the node is for a data member of array type, traverse the previously
      // added edges for each array dimension and assign NL to the last one.
      if (auto *FD = std::get_if<const FieldDecl *>(&SAN)) {
        if (const auto *CAT = Ctx.getAsConstantArrayType((*FD)->getType()))
          do {
            assert(NL->size() == 1);
            assert(
                std::holds_alternative<SubobjectArrayIndex>(NL->back().Object));
            NL = &NL->back().EdgeList;
          } while ((CAT = Ctx.getAsConstantArrayType(CAT->getElementType())));
      }
    }
    return NL;
  }

  // Build a DeclRefExpr for the specified parameter.
  Expr *BuildParmVarDeclAccessExpr(const ParmVarDecl *PVD) const {
    QualType Ty = PVD->getType().getNonReferenceType();
    return SemaSYCLRef.SemaRef.BuildDeclRefExpr(const_cast<ParmVarDecl *>(PVD),
                                                Ty, VK_LValue, Loc);
  }

  // Given expression E and base specifier BS, build a derived-to-base cast
  // expression to the specified base class while maintaining cv-qualifiers
  // from E. Access permissions are ignored.
  Expr *BuildDerivedToBaseCastExpr(Expr *E, const CXXBaseSpecifier *BS) const {
    QualType BaseTy = BS->getType();
    BaseTy = BaseTy.withCVRQualifiers(E->getType().getCVRQualifiers());
    TypeSourceInfo *TSI =
        Ctx.getTrivialTypeSourceInfo(Ctx.getLValueReferenceType(BaseTy));
    CXXCastPath BasePath = {const_cast<CXXBaseSpecifier *>(BS)};
    auto *ICE =
        ImplicitCastExpr::Create(Ctx, BaseTy, CK_DerivedToBase, E, &BasePath,
                                 VK_LValue, FPOptionsOverride());
    ICE->setIsPartOfExplicitCast(true);
    auto *SCE = CXXStaticCastExpr::Create(Ctx, BaseTy, VK_LValue, CK_NoOp, ICE,
                                          /*Path*/ nullptr, TSI,
                                          FPOptionsOverride(), Loc, Loc, Loc);
    return SCE;
  }

  // Given expression E and data member declaration FD, build a member access
  // expression of the form E.FD while maintaining cv-qualifiers from E.
  // Access permissions are ignored.
  Expr *BuildFieldDeclAccessExpr(Expr *E, const FieldDecl *FD) const {
    DeclAccessPair DAP =
        DeclAccessPair::make(const_cast<FieldDecl *>(FD), AS_none);
    ExprResult ER = SemaSYCLRef.SemaRef.BuildFieldReferenceExpr(
        E, /*IsArrow*/ false, Loc, CXXScopeSpec(), const_cast<FieldDecl *>(FD),
        DAP, DeclarationNameInfo(FD->getDeclName(), Loc));
    assert(ER.isUsable() && "Unexpected invalid member access expression");
    return ER.get();
  }

  // Given expression E and array index SAI, build an array subscript expression
  // using the current value of SAI.Index as the subscript value.
  Expr *BuildArraySubscriptExpr(Expr *E, const SubobjectArrayIndex &SAI) const {
    Expr *Idx = IntegerLiteral::Create(
        Ctx, llvm::APInt(Ctx.getTypeSize(Ctx.getSizeType()), SAI.Index),
        Ctx.getSizeType(), Loc);
    ExprResult ER =
        SemaSYCLRef.SemaRef.CreateBuiltinArraySubscriptExpr(E, Loc, Idx, Loc);
    assert(ER.isUsable() && "Unexpected invalid array subscript expression");
    return ER.get();
  }

  // Given a subobject access path, build and return an expression that
  // traverses the sequence of parameters, base classes, data members, and
  // array elements to reach the final subobject in the sequence.
  Expr *BuildSRKPObjectAccessExpr(
      ArrayRef<SubobjectAccessNode> SubobjectAccessPath) const {
    Expr *E = nullptr;
    for (auto &SAN : SubobjectAccessPath) {
      if (auto *PVD = std::get_if<const ParmVarDecl *>(&SAN)) {
        assert(!E && "No base expression should exist yet");
        E = BuildParmVarDeclAccessExpr(*PVD);
      } else if (auto *BS = std::get_if<const CXXBaseSpecifier *>(&SAN)) {
        assert(E && "A base expression should already exist");
        E = BuildDerivedToBaseCastExpr(E, *BS);
      } else if (auto *FD = std::get_if<const FieldDecl *>(&SAN)) {
        assert(E && "A base expression should already exist");
        E = BuildFieldDeclAccessExpr(E, *FD);
      } else {
        assert(E && "A base expression should already exist");
        assert(std::holds_alternative<SubobjectArrayIndex>(SAN));
        auto &SAI = std::get<SubobjectArrayIndex>(SAN);
        E = BuildArraySubscriptExpr(E, SAI);
      }
    }
    return E;
  }

public:
  SRKPSubobjectAccessMap(SemaSYCL &SemaSYCLRef, SourceLocation Loc)
      : SemaSYCLRef(SemaSYCLRef), Ctx(SemaSYCLRef.getASTContext()), Loc(Loc) {}

  void clear() { Root.clear(); }

  // Given a subobject access path, add the nodes of the path to the stored
  // map.
  void
  mergeSubobjectAccessPath(ArrayRef<SubobjectAccessNode> SubobjectAccessPath) {
    NodeList *CurNodeList = &Root;
    for (const auto &SAN : SubobjectAccessPath) {
      // Array index access nodes are not used in subobject access paths as
      // they are implicitly reflected in FieldDecl types. Array index nodes
      // are implicitly added as the map is constructed.
      assert(!std::holds_alternative<SubobjectArrayIndex>(SAN));
      CurNodeList = mergeSubobjectAccessNode(CurNodeList, SAN);
    }
  }

  // Build a sequence of expressions; one for each SRKP subobject in the
  // subobject map. For array subobjects that directly or indirectly contain
  // an SRKP subobject, expressions are constructed for each array index for
  // each array dimension. SRKPExprs must be empty on entry.
  void buildObjectAccessExprs(SmallVectorImpl<Expr *> &SRKPExprs) const {
    assert(SRKPExprs.empty());
    SmallVector<SubobjectAccessNode, 4> SubobjectAccessPath;
    struct Position {
      const NodeList *CurNode;
      NodeList::const_iterator CurEdge;
    };
    SmallVector<Position, 8> CurPosition;
    const NodeList *CurNode = &Root;
    auto CurEdge = CurNode->begin();

    // Step to the next edge in the current edge list or, if the edge is to an
    // array subobject that has not been fully traversed, the next array
    // element.
    auto StepNext = [&] {
      ++CurEdge;
      if (CurEdge == CurNode->end()) {
        if (!SubobjectAccessPath.empty() &&
            std::holds_alternative<SubobjectArrayIndex>(
                SubobjectAccessPath.back())) {
          auto &SAI = std::get<SubobjectArrayIndex>(SubobjectAccessPath.back());
          if (++SAI.Index < SAI.Size)
            CurEdge = CurNode->begin();
        }
      }
    };

    // Step into a subobject of the current subobject.
    auto StepIn = [&] {
      CurPosition.push_back({CurNode, CurEdge});
      SubobjectAccessPath.push_back(CurEdge->Object);
      CurNode = &CurEdge->EdgeList;
      CurEdge = CurNode->begin();
      if (auto *SAI =
              std::get_if<SubobjectArrayIndex>(&SubobjectAccessPath.back())) {
        SAI->Index = 0;
      }
    };

    // Step out from a subobject to its enclosing object.
    auto StepOut = [&] {
      if (CurPosition.empty()) {
        assert(SubobjectAccessPath.empty());
        CurNode = nullptr;
      } else {
        CurNode = CurPosition.back().CurNode;
        CurEdge = CurPosition.back().CurEdge;
        CurPosition.pop_back();
        SubobjectAccessPath.pop_back();
        StepNext();
      }
    };

    // Traverse the subobject map in depth first order.
    while (CurNode != nullptr) {
      if (CurEdge == CurNode->end()) {
        StepOut();
      } else if (!CurEdge->EdgeList.empty()) {
        StepIn();
      } else {
        // An empty edge list implies that the current object is a SRKP
        // object. Process it, but don't step into it since SRKP objects
        // cannot have nested SRKP objects.
        SubobjectAccessPath.push_back(CurEdge->Object);
        if (auto *SAI =
                std::get_if<SubobjectArrayIndex>(&SubobjectAccessPath.back())) {
          for (SAI->Index = 0; SAI->Index < SAI->Size; ++SAI->Index) {
            Expr *E = BuildSRKPObjectAccessExpr(SubobjectAccessPath);
            SRKPExprs.push_back(E);
          }
        } else {
          Expr *E = BuildSRKPObjectAccessExpr(SubobjectAccessPath);
          SRKPExprs.push_back(E);
        }
        SubobjectAccessPath.pop_back();
        StepNext();
      }
    }
  }
};

class KernelParamsChecker : public ConstSubobjectVisitor<KernelParamsChecker> {
  friend SubobjectVisitorAccess;

  SemaSYCL &SemaSYCLRef;
  SourceLocation Loc;
  SmallVector<SubobjectAccessNode, 4> SubobjectAccessPath;
  unsigned UnionAccessCount = 0;
  SRKPSubobjectAccessMap SRKPMap;
  SmallVectorImpl<Expr *> &SRKPExprs;
  bool IsValid = true;

  bool visitBaseSpecifierPre(const CXXBaseSpecifier *BS) {
    SubobjectAccessPath.push_back(BS);
    return checkType(BS->getType());
  }
  void visitBaseSpecifierPost(const CXXBaseSpecifier *BS) {
    SubobjectAccessPath.pop_back();
  }

  bool visitFieldDeclPre(const FieldDecl *FD) {
    SubobjectAccessPath.push_back(FD);
    if (auto *RD = FD->getParent(); RD && RD->isUnion())
      ++UnionAccessCount;
    return checkType(FD->getType());
  }
  void visitFieldDeclPost(const FieldDecl *FD) {
    SubobjectAccessPath.pop_back();
    if (auto *RD = FD->getParent(); RD && RD->isUnion())
      --UnionAccessCount;
  }

  // Checks whether the specified type is permitted for the type of a kernel
  // parameter or a subobject of one. Returns true if subobjects should be
  // visited and false otherwise.
  bool checkType(QualType Ty);

  void checkSRKPUnionMember(QualType Ty);

  // Helper function that emits diagnostic notes elucidating the access path
  // from a kernel parameter to a subobject for which a diagnostic was issued.
  void emitSubobjectAccessPathNotes() const;

  void checkParameter(const ParmVarDecl *PVD);

public:
  KernelParamsChecker(SemaSYCL &SR, SourceLocation Loc,
                      SmallVectorImpl<Expr *> &SRKPExprs)
      : ConstSubobjectVisitor<KernelParamsChecker>(SR.getASTContext()),
        SemaSYCLRef(SR), Loc(Loc), SRKPMap(SR, Loc), SRKPExprs(SRKPExprs) {}

  // Checks parameters and issues diagnostics for any subobjects that have
  // a type that is not permitted. Returns true if parameter validation was
  // successful and false if any diagnostics were issued.
  bool checkParameters(ArrayRef<ParmVarDecl *> Params);
};

bool KernelParamsChecker::checkType(QualType Ty) {
  // Ignore zero length arrays as they contain no actual subobjects.
  if (isZeroSizedArray(SemaSYCLRef.getASTContext(), Ty))
    return false;

  if (isReifiedKernelParameterType(SemaSYCLRef.getASTContext(), Ty)) {
    checkSRKPUnionMember(Ty);
    SRKPMap.mergeSubobjectAccessPath(SubobjectAccessPath);
    // Don't visit subobjects of SRKP types; the SYCL RT takes full
    // responsibility for them.
    return false;
  }

  // A kernel parameter is permitted to have a reference type only because it
  // is adjusted to a value type when the offload kernel entry point function
  // is generated. This is accounted for in checkParameter(). Kernel parameters
  // are not permitted to contain a reference; those are diagnosed here.
  if (Ty->isReferenceType()) {
    auto &DirectParent = SubobjectAccessPath.back();
    assert(std::holds_alternative<const FieldDecl *>(DirectParent));
    auto *DirectFieldParent = std::get<const FieldDecl *>(DirectParent);
    SemaSYCLRef.Diag(DirectFieldParent->getLocation(),
                     diag::err_bad_kernel_param_type)
        << DirectFieldParent->getType();
    emitSubobjectAccessPathNotes();

    // Don't visit the type of the reference since any further invalid
    // kernel parameter types contained within the referenced type
    // might not be relevant once the programmer addresses the
    // invalid use of a reference.
    IsValid = false;
    return false;
  }
  return true;
}

// Diagnose SRKP subobjects that are contained within a union.
void KernelParamsChecker::checkSRKPUnionMember(QualType Ty) {
  if (UnionAccessCount) {
    assert(isReifiedKernelParameterType(SemaSYCLRef.getASTContext(), Ty));
    // Find the enclosing union.
    const RecordDecl *UD = nullptr;
    for (auto &SAN : llvm::reverse(SubobjectAccessPath)) {
      if (auto *PVD = std::get_if<const ParmVarDecl *>(&SAN)) {
        if ((*PVD)->getType()->isUnionType()) {
          UD = (*PVD)->getType()->getAsRecordDecl();
          break;
        }
      } else if (auto *FD = std::get_if<const FieldDecl *>(&SAN)) {
        if (auto *RD = (*FD)->getParent(); RD && RD->isUnion()) {
          UD = RD;
          break;
        }
      }
    }
    assert(UD && "Expected union type not found");
    SemaSYCLRef.Diag(UD->getLocation(), diag::err_sycl_reified_type_in_union)
        << UD << Ty;
    emitSubobjectAccessPathNotes();
    IsValid = false;
  }
}

void KernelParamsChecker::checkParameter(const ParmVarDecl *PVD) {
  assert(SubobjectAccessPath.empty());
  assert(!UnionAccessCount);

  // Kernel parameters are checked when generating the offload kernel entry
  // point function. At that point, all parameter types must be complete types,
  // including parameters of reference type.
  QualType ParamTy = PVD->getType();
  if (PVD->isInvalidDecl() ||
      (ParamTy->isReferenceType() &&
       SemaSYCLRef.SemaRef.RequireCompleteType(
           PVD->getLocation(), ParamTy.getNonReferenceType(),
           diag::err_typecheck_decl_incomplete_type))) {
    IsValid = false;
    return;
  }

  // If the parameter has a reference type, treat it like a value type with
  // the same qualification. Reference parameter types are replaced by value
  // parameter types when the kernel entry point is generated.
  ParamTy = ParamTy.getNonReferenceType();

  SubobjectAccessPath.push_back(PVD);
  if (checkType(ParamTy)) {
    // Visit subobjects if type checking wasn't short circuited.
    if (PVD->getType()->isUnionType())
      ++UnionAccessCount;
    visit(ParamTy);
    if (PVD->getType()->isUnionType())
      --UnionAccessCount;
  }
  SubobjectAccessPath.pop_back();

  assert(SubobjectAccessPath.empty());
}

bool KernelParamsChecker::checkParameters(ArrayRef<ParmVarDecl *> Params) {
  SRKPMap.clear();
  SRKPExprs.clear();
  IsValid = true;
  for (auto *P : Params)
    checkParameter(P);
  SRKPMap.buildObjectAccessExprs(SRKPExprs);
  return IsValid;
}

void KernelParamsChecker::emitSubobjectAccessPathNotes() const {
  for (auto &SAN : reverse(SubobjectAccessPath)) {
    if (auto *PD = std::get_if<const ParmVarDecl *>(&SAN)) {
      SemaSYCLRef.Diag((*PD)->getBeginLoc(), diag::note_within_param_of_type)
          << (*PD) << (*PD)->getType();
    } else if (auto *BS = std::get_if<const CXXBaseSpecifier *>(&SAN)) {
      CXXRecordDecl *RD = (*BS)->getType()->getAsCXXRecordDecl();
      assert(RD);
      SemaSYCLRef.Diag((*BS)->getBeginLoc(), diag::note_within_base_of_type)
          << RD;
    } else if (auto *FD = std::get_if<const FieldDecl *>(&SAN)) {
      const CXXRecordDecl *ParentRD = cast<CXXRecordDecl>((*FD)->getParent());
      if (ParentRD->isLambda()) {
        SemaSYCLRef.Diag(ParentRD->getLocation(), diag::note_within_capture)
            << ParentRD->getCapture((*FD)->getFieldIndex())->getCapturedVar();
      } else {
        SemaSYCLRef.Diag(ParentRD->getLocation(),
                         diag::note_within_field_of_type)
            << ParentRD;
      }
    } else {
      assert(std::holds_alternative<SubobjectArrayIndex>(SAN));
      // Don't emit a diagnostic note for array indices; the presence of an
      // array index is implicit in the note for a field declaration.
    }
  }
}

/// BuildResolvedSYCLKernelCallStmt builds a SYCLKernelCallStmt to serve as
/// the body of 'FD'. If construction fails, a diagnostic is issued and an
/// error statement is returned.
///
/// 'FD' must be a function declared with a valid sycl_kernel_entry_point
/// attribute and must not have had its body assigned yet.
///
/// 'Body' is the parsed compound statement body of 'FD' to be wrapped by
/// the new SYCLKernelCallStmt.
///
/// 'ASTFragments' contains the AST fragments previously returned by a call
/// to BuildSYCLKernelCallStmtASTFragments() for 'FD'.
StmtResult BuildResolvedSYCLKernelCallStmt(
    Sema &SemaRef, FunctionDecl *FD, CompoundStmt *Body,
    const SemaSYCL::SYCLKernelCallStmtASTFragments &ASTFragments) {
  assert(!FD->isInvalidDecl());
  assert(!FD->isTemplated());
  assert(FD->hasPrototype());

  ASTContext &Ctx = SemaRef.getASTContext();

  const auto *SKEPAttr = FD->getAttr<SYCLKernelEntryPointAttr>();
  assert(SKEPAttr && "Missing sycl_kernel_entry_point attribute");
  assert(!SKEPAttr->isInvalidAttr() &&
         "sycl_kernel_entry_point attribute is invalid");

  // Ensure that the kernel name was previously registered and that the
  // stored declaration matches.
  const SYCLKernelInfo &SKI = Ctx.getSYCLKernelInfo(SKEPAttr->getKernelName());
  assert(declaresSameEntity(SKI.getKernelEntryPointDecl(), FD) &&
         "SYCL kernel name conflict");

  // Check the function parameters for invalid parameter types and types that
  // require special handling.
  SmallVector<Expr *, 12> SRKPObjectAccessExprs;
  KernelParamsChecker KPC(SemaRef.SYCL(), FD->getLocation(),
                          SRKPObjectAccessExprs);
  if (!KPC.checkParameters(FD->parameters()))
    return StmtError();

  // Inject an explicit specialization definition for a specialization
  // of __sycl_kernel_info parameterized by the kernel name type.
  BuildSYCLKernelInfoClassSpecializationDefn(SemaRef, SKI.getKernelNameType());

  // Build the host kernel launch statement. An appropriate source location
  // is required to emit diagnostics.
  SourceLocation Loc = Body->getLBracLoc();
  StmtResult LaunchResult = BuildSYCLKernelLaunchCallStmt(
      SemaRef, FD, Loc, ASTFragments.KernelLaunchIdExpr, SRKPObjectAccessExprs);
  if (LaunchResult.isInvalid())
    return StmtError();

  // Build the outline of the synthesized device entry point function.
  DeclResult OFD = BuildSYCLKernelEntryPointOutline(
      SemaRef, FD, Loc, ASTFragments.ReifyKernelParamsIdExpr,
      SRKPObjectAccessExprs, Body);
  if (OFD.isInvalid())
    return StmtError();

  Stmt *NewBody = new (Ctx) SYCLKernelCallStmt(
      Body, LaunchResult.get(), cast<OutlinedFunctionDecl>(OFD.get()));

  return NewBody;
}

/// BuildUnresolvedSYCLKernelCallStmt constructs a UnresolvedSYCLKernelCallStmt
/// to serve as the body of a function in a dependent context.
///
/// 'Body' is the parsed compound statement body to be wrapped by the new
/// UnresolvedSYCLKernelCallStmt.
///
/// 'ASTFragments' contains the AST fragments previously returned by a call
/// to BuildSYCLKernelCallStmtASTFragments() for the function.
StmtResult BuildUnresolvedSYCLKernelCallStmt(
    Sema &SemaRef, CompoundStmt *Body,
    const SemaSYCL::SYCLKernelCallStmtASTFragments &ASTFragments) {
  return UnresolvedSYCLKernelCallStmt::Create(
      SemaRef.getASTContext(), Body, ASTFragments.KernelLaunchIdExpr,
      ASTFragments.ReifyKernelParamsIdExpr);
}

} // unnamed namespace

std::optional<SemaSYCL::SYCLKernelCallStmtASTFragments>
SemaSYCL::BuildSYCLKernelCallStmtASTFragments(FunctionDecl *FD) {
  const auto *SKEPAttr = FD->getAttr<SYCLKernelEntryPointAttr>();
  assert(SKEPAttr && "FD doesn't have a sycl_kernel_entry_point attribute");
  assert(!SKEPAttr->isInvalidAttr() &&
         "FD has an invalid sycl_kernel_entry_point attribute");
  QualType KernelName = SKEPAttr->getKernelName();

  // Retrieve or build the kernel info class template specialization type
  // needed for lookup of SYCL runtime declared templates.
  QualType KernelInfoType =
      GetSYCLKernelInfoClassSpecializationType(KernelName);
  assert(!KernelInfoType.isNull());

  // Perform lookup for the sycl_kernel_launch template.
  ExprResult KernelLaunchIdER =
      BuildSYCLKernelLaunchIdExpr(SemaRef, FD, KernelInfoType);
  if (KernelLaunchIdER.isInvalid())
    return {};

  // Perform lookup for the sycl_reify_kernel_parameters template. This
  // lookup is not required to succeed.
  ExprResult ReifyKernelParamsIdER =
      BuildSYCLReifyKernelParamsIdExpr(SemaRef, FD, KernelInfoType);

  return SemaSYCL::SYCLKernelCallStmtASTFragments{KernelLaunchIdER.get(),
                                                  ReifyKernelParamsIdER.get()};
}

StmtResult SemaSYCL::BuildSYCLKernelCallStmt(
    FunctionDecl *FD, CompoundStmt *Body,
    const SemaSYCL::SYCLKernelCallStmtASTFragments &ASTFragments) {
  // The current context must be the function definition context to ensure
  // that name lookup and parameter and local variable creation are performed
  // within the correct scope.
  assert(SemaRef.CurContext == FD && "The current declaration context does not "
                                     "match the requested function context");

  if (FD->isTemplated())
    return BuildUnresolvedSYCLKernelCallStmt(SemaRef, Body, ASTFragments);
  else
    return BuildResolvedSYCLKernelCallStmt(SemaRef, FD, Body, ASTFragments);
}
