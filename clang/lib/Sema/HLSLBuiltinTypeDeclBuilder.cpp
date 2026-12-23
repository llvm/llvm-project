//===--- HLSLBuiltinTypeDeclBuilder.cpp - HLSL Builtin Type Decl Builder --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Helper classes for creating HLSL builtin class types. Used by external HLSL
// sema source.
//
//===----------------------------------------------------------------------===//

#include "HLSLBuiltinTypeDeclBuilder.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclFriend.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Expr.h"
#include "clang/AST/HLSLResource.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/Type.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/Specifiers.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/SemaHLSL.h"
#include "llvm/ADT/SmallVector.h"

using namespace llvm::hlsl;

namespace clang {

namespace hlsl {

namespace {

static FunctionDecl *lookupBuiltinFunction(Sema &S, StringRef Name) {
  IdentifierInfo &II =
      S.getASTContext().Idents.get(Name, tok::TokenKind::identifier);
  DeclarationNameInfo NameInfo =
      DeclarationNameInfo(DeclarationName(&II), SourceLocation());
  LookupResult R(S, NameInfo, Sema::LookupOrdinaryName);
  // AllowBuiltinCreation is false but LookupDirect will create
  // the builtin when searching the global scope anyways...
  S.LookupName(R, S.getCurScope());
  // FIXME: If the builtin function was user-declared in global scope,
  // this assert *will* fail. Should this call LookupBuiltin instead?
  assert(R.isSingleResult() &&
         "Since this is a builtin it should always resolve!");
  return cast<FunctionDecl>(R.getFoundDecl());
}

static NamespaceDecl *lookupBuiltinNamespace(Sema &S, StringRef Name,
                                             DeclContext *DC) {
  IdentifierInfo &II =
      S.getASTContext().Idents.get(Name, tok::TokenKind::identifier);
  LookupResult Result(S, &II, SourceLocation(), Sema::LookupNamespaceName);
  S.LookupQualifiedName(Result, DC);
  assert(!Result.empty() && "Builtin namespace not found");
  return Result.getAsSingle<NamespaceDecl>();
}

static QualType lookupBuiltinType(Sema &S, StringRef Name, DeclContext *DC) {
  IdentifierInfo &II =
      S.getASTContext().Idents.get(Name, tok::TokenKind::identifier);
  LookupResult Result(S, &II, SourceLocation(), Sema::LookupTagName);
  S.LookupQualifiedName(Result, DC);
  assert(!Result.empty() && "Builtin type not found");
  QualType Ty =
      S.getASTContext().getTypeDeclType(Result.getAsSingle<TypeDecl>());
  S.RequireCompleteType(SourceLocation(), Ty,
                        diag::err_tentative_def_incomplete_type);
  return Ty;
}

CXXConstructorDecl *lookupCopyConstructor(QualType ResTy) {
  assert(ResTy->isRecordType() && "not a CXXRecord type");
  for (auto *CD : ResTy->getAsCXXRecordDecl()->ctors())
    if (CD->isCopyConstructor())
      return CD;
  return nullptr;
}

ParameterABI
convertParamModifierToParamABI(HLSLParamModifierAttr::Spelling Modifier) {
  assert(Modifier != HLSLParamModifierAttr::Spelling::Keyword_in &&
         "HLSL 'in' parameters modifier cannot be converted to ParameterABI");
  switch (Modifier) {
  case HLSLParamModifierAttr::Spelling::Keyword_out:
    return ParameterABI::HLSLOut;
  case HLSLParamModifierAttr::Spelling::Keyword_inout:
    return ParameterABI::HLSLInOut;
  default:
    llvm_unreachable("Invalid HLSL parameter modifier");
  }
}

QualType getVectorOrScalarType(ASTContext &AST, QualType Ty,
                               uint32_t NumElements) {
  assert(NumElements > 0 && "Cannot create a zero-element type");
  return NumElements > 1 ? AST.getExtVectorType(Ty, NumElements) : Ty;
}

QualType getInoutParameterType(ASTContext &AST, QualType Ty) {
  assert(!Ty->isReferenceType() &&
         "Pointer and reference types cannot be inout or out parameters");
  Ty = AST.getLValueReferenceType(Ty);
  Ty.addRestrict();
  return Ty;
}

// Attaches availability attributes to a method that requires implicit
// derivatives. Implicit derivatives are always available in pixel
// shaders. Shader Model 6.6 made derivatives available in compute, mesh and
// amplification shaders as well. All other shader stages do not support
// derivatives.
void addDerivativeAvailabilityAttrs(ASTContext &AST, FunctionDecl *FD) {
  struct DerivativeShaderStage {
    StringRef Environment;
    VersionTuple Introduced;
  };
  const DerivativeShaderStage Stages[] = {
      {"pixel", VersionTuple(6, 0)},
      {"compute", VersionTuple(6, 6)},
      {"mesh", VersionTuple(6, 6)},
      {"amplification", VersionTuple(6, 6)},
  };

  const IdentifierInfo *Platform = &AST.Idents.get("shadermodel");
  for (const DerivativeShaderStage &Stage : Stages)
    FD->addAttr(AvailabilityAttr::CreateImplicit(
        AST, Platform, Stage.Introduced, /*Deprecated=*/VersionTuple(),
        /*Obsoleted=*/VersionTuple(), /*Unavailable=*/false, /*Message=*/"",
        /*Strict=*/false, /*Replacement=*/"", Sema::AP_Explicit,
        &AST.Idents.get(Stage.Environment), /*InferredAttr=*/nullptr));
}

// Ray tracing methods require shader model 6.5.
void addRayTracingAvailabilityAttr(ASTContext &AST, FunctionDecl *FD) {
  FD->addAttr(AvailabilityAttr::CreateImplicit(
      AST, &AST.Idents.get("shadermodel"), VersionTuple(6, 5),
      /*Deprecated=*/VersionTuple(), /*Obsoleted=*/VersionTuple(),
      /*Unavailable=*/false, /*Message=*/"", /*Strict=*/false,
      /*Replacement=*/"", Sema::AP_Explicit, /*Environment=*/nullptr,
      /*InferredAttr=*/nullptr));
}

} // namespace

// Builder for template arguments of builtin types. Used internally
// by BuiltinTypeDeclBuilder.
struct TemplateParameterListBuilder {
  BuiltinTypeDeclBuilder &Builder;
  llvm::SmallVector<NamedDecl *> Params;

  TemplateParameterListBuilder(BuiltinTypeDeclBuilder &RB) : Builder(RB) {}
  ~TemplateParameterListBuilder();

  TemplateParameterListBuilder &
  addTypeParameter(StringRef Name, QualType DefaultValue = QualType());

  TemplateParameterListBuilder &
  addNonTypeParameter(StringRef Name, QualType Ty,
                      Expr *DefaultValue = nullptr);

  ConceptSpecializationExpr *
  constructConceptSpecializationExpr(Sema &S, ConceptDecl *CD);

  BuiltinTypeDeclBuilder &finalizeTemplateArgs(ConceptDecl *CD = nullptr);
};

// Builder for methods or constructors of builtin types. Allows creating methods
// or constructors of builtin types using the builder pattern like this:
//
//   BuiltinTypeMethodBuilder(RecordBuilder, "MethodName", ReturnType)
//       .addParam("param_name", Type, InOutModifier)
//       .callBuiltin("builtin_name", BuiltinParams...)
//       .finalize();
//
// The builder needs to have all of the parameters before it can create
// a CXXMethodDecl or CXXConstructorDecl. It collects them in addParam calls and
// when a first method that builds the body is called or when access to 'this`
// is needed it creates the CXXMethodDecl/CXXConstructorDecl and ParmVarDecls
// instances. These can then be referenced from the body building methods.
// Destructor or an explicit call to finalize() will complete the method
// definition.
//
// The callBuiltin helper method accepts constants via `Expr *` or placeholder
// value arguments to indicate which function arguments to forward to the
// builtin.
//
// If the method that is being built has a non-void return type the
// finalize() will create a return statement with the value of the last
// statement (unless the last statement is already a ReturnStmt or the return
// value is void).
struct BuiltinTypeMethodBuilder {
private:
  struct Param {
    const IdentifierInfo &NameII;
    QualType Ty;
    HLSLParamModifierAttr::Spelling Modifier;
    Param(const IdentifierInfo &NameII, QualType Ty,
          HLSLParamModifierAttr::Spelling Modifier)
        : NameII(NameII), Ty(Ty), Modifier(Modifier) {}
  };

  struct LocalVar {
    StringRef Name;
    QualType Ty;
    VarDecl *Decl;
    LocalVar(StringRef Name, QualType Ty) : Name(Name), Ty(Ty), Decl(nullptr) {}
  };

  BuiltinTypeDeclBuilder &DeclBuilder;
  DeclarationName Name;
  QualType ReturnTy;
  // method or constructor declaration
  // (CXXConstructorDecl derives from CXXMethodDecl)
  CXXMethodDecl *Method;
  bool IsConst;
  bool IsCtor;
  StorageClass SC;
  llvm::SmallVector<Param> Params;
  llvm::SmallVector<Stmt *> StmtsList;
  TemplateParameterList *TemplateParams = nullptr;
  llvm::SmallVector<NamedDecl *> TemplateParamDecls;

  // Argument placeholders, inspired by std::placeholder. These are the indices
  // of arguments to forward to `callBuiltin` and other method builder methods.
  // Additional special values are:
  //   Handle   - refers to the resource handle.
  //   LastStmt - refers to the last statement in the method body; referencing
  //              LastStmt will remove the statement from the method body since
  //              it will be linked from the new expression being constructed.
  enum class PlaceHolder {
    _0,
    _1,
    _2,
    _3,
    _4,
    _5,
    Handle = 128,
    CounterHandle,
    This,
    LastStmt
  };

  Expr *convertPlaceholder(PlaceHolder PH);
  Expr *convertPlaceholder(LocalVar &Var);
  Expr *convertPlaceholder(Expr *E) { return E; }
  // Converts a QualType to an Expr that carries type information to builtins.
  Expr *convertPlaceholder(QualType Ty);

public:
  friend BuiltinTypeDeclBuilder;

  BuiltinTypeMethodBuilder(BuiltinTypeDeclBuilder &DB, DeclarationName &Name,
                           QualType ReturnTy, bool IsConst = false,
                           bool IsCtor = false, StorageClass SC = SC_None)
      : DeclBuilder(DB), Name(Name), ReturnTy(ReturnTy), Method(nullptr),
        IsConst(IsConst), IsCtor(IsCtor), SC(SC) {}

  BuiltinTypeMethodBuilder(BuiltinTypeDeclBuilder &DB, StringRef NameStr,
                           QualType ReturnTy, bool IsConst = false,
                           bool IsCtor = false, StorageClass SC = SC_None);
  BuiltinTypeMethodBuilder(const BuiltinTypeMethodBuilder &Other) = delete;

  ~BuiltinTypeMethodBuilder() { finalize(); }

  BuiltinTypeMethodBuilder &
  operator=(const BuiltinTypeMethodBuilder &Other) = delete;

  BuiltinTypeMethodBuilder &addParam(StringRef Name, QualType Ty,
                                     HLSLParamModifierAttr::Spelling Modifier =
                                         HLSLParamModifierAttr::Keyword_in);
  QualType addTemplateTypeParam(StringRef Name);
  BuiltinTypeMethodBuilder &declareLocalVar(LocalVar &Var);
  template <typename... Ts>
  BuiltinTypeMethodBuilder &callBuiltin(StringRef BuiltinName,
                                        QualType ReturnType, Ts &&...ArgSpecs);
  template <typename TLHS, typename TRHS>
  BuiltinTypeMethodBuilder &assign(TLHS LHS, TRHS RHS);
  template <typename T> BuiltinTypeMethodBuilder &dereference(T Ptr);
  template <typename V, typename S>
  BuiltinTypeMethodBuilder &concat(V Vec, S Scalar, QualType ResultTy);

  template <typename T>
  BuiltinTypeMethodBuilder &accessHandleFieldOnResource(T ResourceRecord);
  template <typename T>
  BuiltinTypeMethodBuilder &accessFieldOnResource(T ResourceRecord,
                                                  FieldDecl *Field);
  template <typename ValueT>
  BuiltinTypeMethodBuilder &setHandleFieldOnResource(LocalVar &ResourceRecord,
                                                     ValueT HandleValue);
  template <typename ResourceT, typename ValueT>
  BuiltinTypeMethodBuilder &setFieldOnResource(ResourceT ResourceRecord,
                                               ValueT HandleValue,
                                               FieldDecl *HandleField);
  void setMipsHandleField(LocalVar &ResourceRecord);
  template <typename T>
  BuiltinTypeMethodBuilder &
  accessCounterHandleFieldOnResource(T ResourceRecord);
  template <typename ResourceT, typename ValueT>
  BuiltinTypeMethodBuilder &
  setCounterHandleFieldOnResource(ResourceT ResourceRecord, ValueT HandleValue);
  template <typename T> BuiltinTypeMethodBuilder &returnValue(T ReturnValue);
  BuiltinTypeMethodBuilder &returnThis();
  BuiltinTypeDeclBuilder &
  finalize(AccessSpecifier Access = AccessSpecifier::AS_public);
  Expr *getResourceHandleExpr();
  Expr *getResourceCounterHandleExpr();

  template <typename T> MemberExpr *createMemberExpr(T Base, FieldDecl *Field);
  CXXThisExpr *createThisExpr();

private:
  void createDecl();

  // Makes sure the declaration is created; should be called before any
  // statement added to the body or when access to 'this' is needed.
  void ensureCompleteDecl() {
    if (!Method)
      createDecl();
  }

  ASTContext &getASTContext() { return DeclBuilder.SemaRef.getASTContext(); }
};

TemplateParameterListBuilder::~TemplateParameterListBuilder() {
  finalizeTemplateArgs();
}

TemplateParameterListBuilder &
TemplateParameterListBuilder::addTypeParameter(StringRef Name,
                                               QualType DefaultValue) {
  assert(!Builder.Record->isCompleteDefinition() &&
         "record is already complete");
  ASTContext &AST = Builder.SemaRef.getASTContext();
  unsigned Position = static_cast<unsigned>(Params.size());
  auto *Decl = TemplateTypeParmDecl::Create(
      AST, Builder.Record->getDeclContext(), SourceLocation(), SourceLocation(),
      /* TemplateDepth */ 0, Position,
      &AST.Idents.get(Name, tok::TokenKind::identifier),
      /* Typename */ true,
      /* ParameterPack */ false,
      /* HasTypeConstraint*/ false);
  if (!DefaultValue.isNull())
    Decl->setDefaultArgument(AST,
                             Builder.SemaRef.getTrivialTemplateArgumentLoc(
                                 DefaultValue, QualType(), SourceLocation()));

  Params.emplace_back(Decl);
  return *this;
}

TemplateParameterListBuilder &
TemplateParameterListBuilder::addNonTypeParameter(StringRef Name, QualType Ty,
                                                  Expr *DefaultValue) {
  assert(!Builder.Record->isCompleteDefinition() &&
         "record is already complete");
  ASTContext &AST = Builder.SemaRef.getASTContext();
  unsigned Position = static_cast<unsigned>(Params.size());
  auto *Decl = NonTypeTemplateParmDecl::Create(
      AST, Builder.Record->getDeclContext(), SourceLocation(), SourceLocation(),
      /* TemplateDepth */ 0, Position,
      &AST.Idents.get(Name, tok::TokenKind::identifier), Ty,
      /* ParameterPack */ false, AST.getTrivialTypeSourceInfo(Ty));
  if (DefaultValue)
    Decl->setDefaultArgument(
        AST, Builder.SemaRef.getTrivialTemplateArgumentLoc(
                 TemplateArgument(DefaultValue, /*IsCanonical=*/false), Ty,
                 SourceLocation()));

  Params.emplace_back(Decl);
  return *this;
}

// The concept specialization expression (CSE) constructed in
// constructConceptSpecializationExpr is constructed so that it
// matches the CSE that is constructed when parsing the below C++ code:
//
// template<typename T>
// concept is_typed_resource_element_compatible =
// __builtin_hlsl_typed_resource_element_compatible<T>
//
// template<typename element_type> requires
// is_typed_resource_element_compatible<element_type>
// struct RWBuffer {
//     element_type Val;
// };
//
// int fn() {
//     RWBuffer<int> Buf;
// }
//
// When dumping the AST and filtering for "RWBuffer", the resulting AST
// structure is what we're trying to construct below, specifically the
// CSE portion.
ConceptSpecializationExpr *
TemplateParameterListBuilder::constructConceptSpecializationExpr(
    Sema &S, ConceptDecl *CD) {
  ASTContext &Context = S.getASTContext();
  SourceLocation Loc = Builder.Record->getBeginLoc();
  DeclarationNameInfo DNI(CD->getDeclName(), Loc);
  NestedNameSpecifierLoc NNSLoc;
  DeclContext *DC = Builder.Record->getDeclContext();
  TemplateArgumentListInfo TALI(Loc, Loc);

  // Assume that the concept decl has just one template parameter
  // This parameter should have been added when CD was constructed
  // in getTypedBufferConceptDecl
  assert(CD->getTemplateParameters()->size() == 1 &&
         "unexpected concept decl parameter count");
  TemplateTypeParmDecl *ConceptTTPD =
      dyn_cast<TemplateTypeParmDecl>(CD->getTemplateParameters()->getParam(0));

  // this TemplateTypeParmDecl is the template for the resource, and is
  // used to construct a template argumentthat will be used
  // to construct the ImplicitConceptSpecializationDecl
  TemplateTypeParmDecl *T = TemplateTypeParmDecl::Create(
      Context,                          // AST context
      Builder.Record->getDeclContext(), // DeclContext
      SourceLocation(), SourceLocation(),
      /*D=*/0,                    // Depth in the template parameter list
      /*P=*/0,                    // Position in the template parameter list
      /*Id=*/nullptr,             // Identifier for 'T'
      /*Typename=*/true,          // Indicates this is a 'typename' or 'class'
      /*ParameterPack=*/false,    // Not a parameter pack
      /*HasTypeConstraint=*/false // Has no type constraint
  );

  T->setDeclContext(DC);

  QualType ConceptTType = Context.getTypeDeclType(ConceptTTPD);

  // this is the 2nd template argument node, on which
  // the concept constraint is actually being applied: 'element_type'
  TemplateArgument ConceptTA = TemplateArgument(ConceptTType);

  QualType CSETType = Context.getTypeDeclType(T);

  // this is the 1st template argument node, which represents
  // the abstract type that a concept would refer to: 'T'
  TemplateArgument CSETA = TemplateArgument(CSETType);

  ImplicitConceptSpecializationDecl *ImplicitCSEDecl =
      ImplicitConceptSpecializationDecl::Create(
          Context, Builder.Record->getDeclContext(), Loc, {CSETA});

  // Constraint satisfaction is used to construct the
  // ConceptSpecailizationExpr, and represents the 2nd Template Argument,
  // located at the bottom of the sample AST above.
  ConstraintSatisfaction CS;
  TemplateArgumentLoc TAL =
      S.getTrivialTemplateArgumentLoc(ConceptTA, QualType(), SourceLocation());

  TALI.addArgument(TAL);
  const ASTTemplateArgumentListInfo *ATALI =
      ASTTemplateArgumentListInfo::Create(Context, TALI);

  // In the concept reference, ATALI is what adds the extra
  // TemplateArgument node underneath CSE
  ConceptReference *CR = ConceptReference::Create(Context, NNSLoc, Loc, DNI, CD,
                                                  TemplateName(CD), ATALI);

  ConceptSpecializationExpr *CSE =
      ConceptSpecializationExpr::Create(Context, CR, ImplicitCSEDecl, &CS);

  return CSE;
}

BuiltinTypeDeclBuilder &
TemplateParameterListBuilder::finalizeTemplateArgs(ConceptDecl *CD) {
  if (Params.empty())
    return Builder;

  ASTContext &AST = Builder.SemaRef.Context;
  ConceptSpecializationExpr *CSE =
      CD ? constructConceptSpecializationExpr(Builder.SemaRef, CD) : nullptr;
  auto *ParamList = TemplateParameterList::Create(
      AST, SourceLocation(), SourceLocation(), Params, SourceLocation(), CSE);
  Builder.Template = ClassTemplateDecl::Create(
      AST, Builder.Record->getDeclContext(), SourceLocation(),
      DeclarationName(Builder.Record->getIdentifier()), ParamList,
      Builder.Record);

  Builder.Record->setDescribedClassTemplate(Builder.Template);
  Builder.Template->setImplicit(true);
  Builder.Template->setLexicalDeclContext(Builder.Record->getDeclContext());

  // NOTE: setPreviousDecl before addDecl so new decl replace old decl when
  // make visible.
  Builder.Template->setPreviousDecl(Builder.PrevTemplate);
  Builder.Record->getDeclContext()->addDecl(Builder.Template);
  Params.clear();

  return Builder;
}

Expr *BuiltinTypeMethodBuilder::convertPlaceholder(PlaceHolder PH) {
  if (PH == PlaceHolder::Handle)
    return getResourceHandleExpr();
  if (PH == PlaceHolder::CounterHandle)
    return getResourceCounterHandleExpr();
  if (PH == PlaceHolder::This)
    return createThisExpr();

  if (PH == PlaceHolder::LastStmt) {
    assert(!StmtsList.empty() && "no statements in the list");
    Stmt *LastStmt = StmtsList.pop_back_val();
    assert(isa<ValueStmt>(LastStmt) && "last statement does not have a value");
    return cast<ValueStmt>(LastStmt)->getExprStmt();
  }

  // All other placeholders are parameters (_N), and can be loaded as an
  // LValue. It needs to be an LValue if the result expression will be used as
  // the actual parameter for an out parameter. The dimension builtins are an
  // example where this happens.
  ParmVarDecl *ParamDecl = Method->getParamDecl(static_cast<unsigned>(PH));
  return DeclRefExpr::Create(
      getASTContext(), NestedNameSpecifierLoc(), SourceLocation(), ParamDecl,
      false, DeclarationNameInfo(ParamDecl->getDeclName(), SourceLocation()),
      ParamDecl->getType().getNonReferenceType(), VK_LValue);
}

Expr *BuiltinTypeMethodBuilder::convertPlaceholder(LocalVar &Var) {
  VarDecl *VD = Var.Decl;
  assert(VD && "local variable is not declared");
  return DeclRefExpr::Create(
      VD->getASTContext(), NestedNameSpecifierLoc(), SourceLocation(), VD,
      false, DeclarationNameInfo(VD->getDeclName(), SourceLocation()),
      VD->getType(), VK_LValue);
}

Expr *BuiltinTypeMethodBuilder::convertPlaceholder(QualType Ty) {
  ASTContext &AST = getASTContext();
  QualType PtrTy = AST.getPointerType(Ty);
  // Creates a value-initialized null pointer of type Ty*.
  return new (AST) CXXScalarValueInitExpr(
      PtrTy, AST.getTrivialTypeSourceInfo(PtrTy, SourceLocation()),
      SourceLocation());
}

BuiltinTypeMethodBuilder::BuiltinTypeMethodBuilder(BuiltinTypeDeclBuilder &DB,
                                                   StringRef NameStr,
                                                   QualType ReturnTy,
                                                   bool IsConst, bool IsCtor,
                                                   StorageClass SC)
    : DeclBuilder(DB), ReturnTy(ReturnTy), Method(nullptr), IsConst(IsConst),
      IsCtor(IsCtor), SC(SC) {

  assert((!NameStr.empty() || IsCtor) && "method needs a name");
  assert(((IsCtor && !IsConst) || !IsCtor) && "constructor cannot be const");

  ASTContext &AST = getASTContext();
  if (IsCtor) {
    Name = AST.DeclarationNames.getCXXConstructorName(
        AST.getCanonicalTagType(DB.Record));
  } else {
    const IdentifierInfo &II =
        AST.Idents.get(NameStr, tok::TokenKind::identifier);
    Name = DeclarationName(&II);
  }
}

BuiltinTypeMethodBuilder &
BuiltinTypeMethodBuilder::addParam(StringRef Name, QualType Ty,
                                   HLSLParamModifierAttr::Spelling Modifier) {
  assert(Method == nullptr && "Cannot add param, method already created");
  const IdentifierInfo &II =
      getASTContext().Idents.get(Name, tok::TokenKind::identifier);
  Params.emplace_back(II, Ty, Modifier);
  return *this;
}
QualType BuiltinTypeMethodBuilder::addTemplateTypeParam(StringRef Name) {
  assert(Method == nullptr &&
         "Cannot add template param, method already created");
  ASTContext &AST = getASTContext();
  unsigned Position = static_cast<unsigned>(TemplateParamDecls.size());
  auto *Decl = TemplateTypeParmDecl::Create(
      AST, DeclBuilder.Record, SourceLocation(), SourceLocation(),
      /* TemplateDepth */ 0, Position,
      &AST.Idents.get(Name, tok::TokenKind::identifier),
      /* Typename */ true,
      /* ParameterPack */ false,
      /* HasTypeConstraint*/ false);
  TemplateParamDecls.push_back(Decl);

  return QualType(Decl->getTypeForDecl(), 0);
}

void BuiltinTypeMethodBuilder::createDecl() {
  assert(Method == nullptr && "Method or constructor is already created");

  // create function prototype
  ASTContext &AST = getASTContext();
  SmallVector<QualType> ParamTypes;
  SmallVector<FunctionType::ExtParameterInfo> ParamExtInfos(Params.size());
  uint32_t ArgIndex = 0;

  // Create function prototype.
  bool UseParamExtInfo = false;
  for (Param &MP : Params) {
    if (MP.Modifier != HLSLParamModifierAttr::Keyword_in) {
      UseParamExtInfo = true;
      FunctionType::ExtParameterInfo &PI = ParamExtInfos[ArgIndex];
      ParamExtInfos[ArgIndex] =
          PI.withABI(convertParamModifierToParamABI(MP.Modifier));
      if (!MP.Ty->isDependentType())
        MP.Ty = getInoutParameterType(AST, MP.Ty);
    }
    ParamTypes.emplace_back(MP.Ty);
    ++ArgIndex;
  }

  FunctionProtoType::ExtProtoInfo ExtInfo;
  if (UseParamExtInfo)
    ExtInfo.ExtParameterInfos = ParamExtInfos.data();
  if (IsConst)
    ExtInfo.TypeQuals.addConst();

  QualType FuncTy = AST.getFunctionType(ReturnTy, ParamTypes, ExtInfo);

  // Create method or constructor declaration.
  auto *TSInfo = AST.getTrivialTypeSourceInfo(FuncTy, SourceLocation());
  DeclarationNameInfo NameInfo = DeclarationNameInfo(Name, SourceLocation());
  if (IsCtor)
    Method = CXXConstructorDecl::Create(
        AST, DeclBuilder.Record, SourceLocation(), NameInfo, FuncTy, TSInfo,
        ExplicitSpecifier(), false, /*IsInline=*/true, false,
        ConstexprSpecKind::Unspecified);
  else if (Name.getNameKind() == DeclarationName::CXXConversionFunctionName)
    Method = CXXConversionDecl::Create(
        AST, DeclBuilder.Record, SourceLocation(), NameInfo, FuncTy, TSInfo,
        false, /*isInline=*/true, ExplicitSpecifier(),
        ConstexprSpecKind::Unspecified, SourceLocation());
  else
    Method = CXXMethodDecl::Create(
        AST, DeclBuilder.Record, SourceLocation(), NameInfo, FuncTy, TSInfo, SC,
        false, true, ConstexprSpecKind::Unspecified, SourceLocation());

  // Create params & set them to the method/constructor and function prototype.
  SmallVector<ParmVarDecl *> ParmDecls;
  unsigned CurScopeDepth = DeclBuilder.SemaRef.getCurScope()->getDepth();
  auto FnProtoLoc =
      Method->getTypeSourceInfo()->getTypeLoc().getAs<FunctionProtoTypeLoc>();
  for (int I = 0, E = Params.size(); I != E; I++) {
    Param &MP = Params[I];
    ParmVarDecl *Parm = ParmVarDecl::Create(
        AST, Method, SourceLocation(), SourceLocation(), &MP.NameII, MP.Ty,
        AST.getTrivialTypeSourceInfo(MP.Ty, SourceLocation()), SC_None,
        nullptr);
    if (MP.Modifier != HLSLParamModifierAttr::Keyword_in) {
      auto *Mod =
          HLSLParamModifierAttr::Create(AST, SourceRange(), MP.Modifier);
      Parm->addAttr(Mod);
    }
    Parm->setScopeInfo(CurScopeDepth, I);
    ParmDecls.push_back(Parm);
    FnProtoLoc.setParam(I, Parm);
  }
  Method->setParams({ParmDecls});
}

Expr *BuiltinTypeMethodBuilder::getResourceHandleExpr() {
  ensureCompleteDecl();
  FieldDecl *HandleField = DeclBuilder.getResourceHandleField();
  return createMemberExpr(createThisExpr(), HandleField);
}

Expr *BuiltinTypeMethodBuilder::getResourceCounterHandleExpr() {
  ensureCompleteDecl();
  FieldDecl *HandleField = DeclBuilder.getResourceCounterHandleField();
  return createMemberExpr(createThisExpr(), HandleField);
}

template <typename T>
MemberExpr *BuiltinTypeMethodBuilder::createMemberExpr(T Base,
                                                       FieldDecl *Member) {
  ensureCompleteDecl();
  Expr *BaseExpr = convertPlaceholder(Base);
  return MemberExpr::CreateImplicit(getASTContext(), BaseExpr, false, Member,
                                    Member->getType(), VK_LValue, OK_Ordinary);
}

CXXThisExpr *BuiltinTypeMethodBuilder::createThisExpr() {
  CXXThisExpr *This =
      CXXThisExpr::Create(getASTContext(), SourceLocation(),
                          Method->getFunctionObjectParameterType(), true);
  return This;
}

BuiltinTypeMethodBuilder &
BuiltinTypeMethodBuilder::declareLocalVar(LocalVar &Var) {
  ensureCompleteDecl();

  assert(Var.Decl == nullptr && "local variable is already declared");

  ASTContext &AST = getASTContext();
  Var.Decl = VarDecl::Create(
      AST, Method, SourceLocation(), SourceLocation(),
      &AST.Idents.get(Var.Name, tok::TokenKind::identifier), Var.Ty,
      AST.getTrivialTypeSourceInfo(Var.Ty, SourceLocation()), SC_None);
  DeclStmt *DS = new (AST) clang::DeclStmt(DeclGroupRef(Var.Decl),
                                           SourceLocation(), SourceLocation());
  StmtsList.push_back(DS);
  return *this;
}

template <typename V, typename S>
BuiltinTypeMethodBuilder &BuiltinTypeMethodBuilder::concat(V Vec, S Scalar,
                                                           QualType ResultTy) {
  assert(ResultTy->isVectorType() && "The result type must be a vector type.");
  Expr *VecExpr = convertPlaceholder(Vec);
  Expr *ScalarExpr = convertPlaceholder(Scalar);

  ASTContext &AST = getASTContext();
  SmallVector<Expr *, 4> Elts;
  if (const auto *VecTy = VecExpr->getType()->getAs<VectorType>()) {
    // Save the vector to a local variable to avoid evaluating the placeholder
    // multiple times or sharing the AST node.
    LocalVar VecVar("vec_tmp", VecTy->desugar());
    declareLocalVar(VecVar);
    assign(VecVar, VecExpr);

    QualType EltTy = VecTy->getElementType();
    unsigned NumElts = VecTy->getNumElements();

    for (unsigned I = 0; I < NumElts; ++I) {
      Elts.push_back(new (AST) ArraySubscriptExpr(
          convertPlaceholder(VecVar), DeclBuilder.getConstantIntExpr(I), EltTy,
          VK_PRValue, OK_Ordinary, SourceLocation()));
    }
  } else {
    Elts.push_back(VecExpr);
  }
  Elts.push_back(ScalarExpr);
  assert(ResultTy->castAs<VectorType>()->getNumElements() == Elts.size() &&
         "The result type must have one element per concatenated value.");

  auto *InitList = new (AST) InitListExpr(
      AST, SourceLocation(), Elts, SourceLocation(), /*isExplicit=*/false);
  InitList->setType(ResultTy);

  ExprResult Cast = DeclBuilder.SemaRef.BuildCStyleCastExpr(
      SourceLocation(), AST.getTrivialTypeSourceInfo(ResultTy),
      SourceLocation(), InitList);
  assert(!Cast.isInvalid() && "Cast cannot fail!");
  StmtsList.push_back(Cast.get());

  return *this;
}

BuiltinTypeMethodBuilder &BuiltinTypeMethodBuilder::returnThis() {
  StmtsList.push_back(createThisExpr());
  return *this;
}

template <typename... Ts>
BuiltinTypeMethodBuilder &
BuiltinTypeMethodBuilder::callBuiltin(StringRef BuiltinName,
                                      QualType ReturnType, Ts &&...ArgSpecs) {
  ensureCompleteDecl();

  std::array<Expr *, sizeof...(ArgSpecs)> Args{
      convertPlaceholder(std::forward<Ts>(ArgSpecs))...};

  ASTContext &AST = getASTContext();
  FunctionDecl *FD = lookupBuiltinFunction(DeclBuilder.SemaRef, BuiltinName);
  DeclRefExpr *DRE = DeclRefExpr::Create(
      AST, NestedNameSpecifierLoc(), SourceLocation(), FD, false,
      FD->getNameInfo(), AST.BuiltinFnTy, VK_PRValue);

  ExprResult Call = DeclBuilder.SemaRef.BuildCallExpr(
      /*Scope=*/nullptr, DRE, SourceLocation(),
      MultiExprArg(Args.data(), Args.size()), SourceLocation());
  assert(!Call.isInvalid() && "Call to builtin cannot fail!");
  Expr *E = Call.get();

  if (!ReturnType.isNull() &&
      !AST.hasSameUnqualifiedType(ReturnType, E->getType())) {
    ExprResult CastResult = DeclBuilder.SemaRef.BuildCStyleCastExpr(
        SourceLocation(), AST.getTrivialTypeSourceInfo(ReturnType),
        SourceLocation(), E);
    assert(!CastResult.isInvalid() && "Cast cannot fail!");
    E = CastResult.get();
  }

  StmtsList.push_back(E);
  return *this;
}

template <typename TLHS, typename TRHS>
BuiltinTypeMethodBuilder &BuiltinTypeMethodBuilder::assign(TLHS LHS, TRHS RHS) {
  Expr *LHSExpr = convertPlaceholder(LHS);
  Expr *RHSExpr = convertPlaceholder(RHS);
  Stmt *AssignStmt = BinaryOperator::Create(
      getASTContext(), LHSExpr, RHSExpr, BO_Assign, LHSExpr->getType(),
      ExprValueKind::VK_PRValue, ExprObjectKind::OK_Ordinary, SourceLocation(),
      FPOptionsOverride());
  StmtsList.push_back(AssignStmt);
  return *this;
}

template <typename T>
BuiltinTypeMethodBuilder &BuiltinTypeMethodBuilder::dereference(T Ptr) {
  Expr *PtrExpr = convertPlaceholder(Ptr);
  Expr *Deref = UnaryOperator::Create(
      getASTContext(), PtrExpr, UO_Deref, PtrExpr->getType()->getPointeeType(),
      VK_LValue, OK_Ordinary, SourceLocation(),
      /*CanOverflow=*/false, FPOptionsOverride());
  StmtsList.push_back(Deref);
  return *this;
}

template <typename T>
BuiltinTypeMethodBuilder &
BuiltinTypeMethodBuilder::accessHandleFieldOnResource(T ResourceRecord) {
  ensureCompleteDecl();

  Expr *ResourceExpr = convertPlaceholder(ResourceRecord);
  auto *ResourceTypeDecl = ResourceExpr->getType()->getAsCXXRecordDecl();

  ASTContext &AST = getASTContext();
  FieldDecl *HandleField = nullptr;

  if (ResourceTypeDecl == DeclBuilder.Record)
    HandleField = DeclBuilder.getResourceHandleField();
  else {
    IdentifierInfo &II = AST.Idents.get("__handle");
    for (auto *Decl : ResourceTypeDecl->lookup(&II)) {
      if ((HandleField = dyn_cast<FieldDecl>(Decl)))
        break;
    }
    assert(HandleField && "Resource handle field not found");
  }

  MemberExpr *HandleExpr = MemberExpr::CreateImplicit(
      AST, ResourceExpr, false, HandleField, HandleField->getType(), VK_LValue,
      OK_Ordinary);
  StmtsList.push_back(HandleExpr);
  return *this;
}

template <typename T>
BuiltinTypeMethodBuilder &
BuiltinTypeMethodBuilder::accessFieldOnResource(T ResourceRecord,
                                                FieldDecl *Field) {
  ensureCompleteDecl();
  auto *Member = createMemberExpr(ResourceRecord, Field);
  StmtsList.push_back(Member);
  return *this;
}

void BuiltinTypeMethodBuilder::setMipsHandleField(LocalVar &ResourceRecord) {
  FieldDecl *MipsField = DeclBuilder.Fields.lookup("mips");
  if (!MipsField)
    return;

  QualType MipsTy = MipsField->getType();
  const auto *RT = MipsTy->castAs<RecordType>();
  CXXRecordDecl *MipsRecord = cast<CXXRecordDecl>(RT->getDecl());

  // The mips record should have a single field that is the handle.
  assert(MipsRecord->field_begin() != MipsRecord->field_end() &&
         "mips_type must have at least one field");
  assert(std::next(MipsRecord->field_begin()) == MipsRecord->field_end() &&
         "mips_type must have exactly one field");
  FieldDecl *MipsHandleField = *MipsRecord->field_begin();

  FieldDecl *HandleField = DeclBuilder.getResourceHandleField();
  Expr *ResExpr = convertPlaceholder(ResourceRecord);
  MemberExpr *HandleMemberExpr = createMemberExpr(ResExpr, HandleField);

  MemberExpr *MipsMemberExpr = createMemberExpr(ResExpr, MipsField);
  MemberExpr *MipsHandleMemberExpr =
      createMemberExpr(MipsMemberExpr, MipsHandleField);

  Stmt *AssignStmt = BinaryOperator::Create(
      getASTContext(), MipsHandleMemberExpr, HandleMemberExpr, BO_Assign,
      MipsHandleMemberExpr->getType(), ExprValueKind::VK_LValue,
      ExprObjectKind::OK_Ordinary, SourceLocation(), FPOptionsOverride());

  StmtsList.push_back(AssignStmt);
}

template <typename ValueT>
BuiltinTypeMethodBuilder &
BuiltinTypeMethodBuilder::setHandleFieldOnResource(LocalVar &ResourceRecord,
                                                   ValueT HandleValue) {
  setFieldOnResource(ResourceRecord, HandleValue,
                     DeclBuilder.getResourceHandleField());
  setMipsHandleField(ResourceRecord);
  return *this;
}

template <typename ResourceT, typename ValueT>
BuiltinTypeMethodBuilder &
BuiltinTypeMethodBuilder::setCounterHandleFieldOnResource(
    ResourceT ResourceRecord, ValueT HandleValue) {
  return setFieldOnResource(ResourceRecord, HandleValue,
                            DeclBuilder.getResourceCounterHandleField());
}

template <typename ResourceT, typename ValueT>
BuiltinTypeMethodBuilder &BuiltinTypeMethodBuilder::setFieldOnResource(
    ResourceT ResourceRecord, ValueT HandleValue, FieldDecl *HandleField) {
  ensureCompleteDecl();

  Expr *ResourceExpr = convertPlaceholder(ResourceRecord);
  assert(ResourceExpr->getType()->getAsCXXRecordDecl() ==
             HandleField->getParent() &&
         "Getting the field from the wrong resource type.");

  Expr *HandleValueExpr = convertPlaceholder(HandleValue);

  MemberExpr *HandleMemberExpr = createMemberExpr(ResourceExpr, HandleField);
  Stmt *AssignStmt = BinaryOperator::Create(
      getASTContext(), HandleMemberExpr, HandleValueExpr, BO_Assign,
      HandleMemberExpr->getType(), ExprValueKind::VK_PRValue,
      ExprObjectKind::OK_Ordinary, SourceLocation(), FPOptionsOverride());
  StmtsList.push_back(AssignStmt);
  return *this;
}

template <typename T>
BuiltinTypeMethodBuilder &
BuiltinTypeMethodBuilder::accessCounterHandleFieldOnResource(T ResourceRecord) {
  ensureCompleteDecl();

  Expr *ResourceExpr = convertPlaceholder(ResourceRecord);
  assert(ResourceExpr->getType()->getAsCXXRecordDecl() == DeclBuilder.Record &&
         "Getting the field from the wrong resource type.");

  FieldDecl *HandleField = DeclBuilder.getResourceCounterHandleField();
  MemberExpr *HandleExpr = createMemberExpr(ResourceExpr, HandleField);
  StmtsList.push_back(HandleExpr);
  return *this;
}

template <typename T>
BuiltinTypeMethodBuilder &BuiltinTypeMethodBuilder::returnValue(T ReturnValue) {
  ensureCompleteDecl();

  Expr *ReturnValueExpr = convertPlaceholder(ReturnValue);
  ASTContext &AST = getASTContext();

  QualType Ty = ReturnValueExpr->getType();
  if (Ty->isRecordType() && !Method->getReturnType()->isReferenceType()) {
    // For record types, create a call to copy constructor to ensure proper copy
    // semantics.
    auto *ICE =
        ImplicitCastExpr::Create(AST, Ty.withConst(), CK_NoOp, ReturnValueExpr,
                                 nullptr, VK_XValue, FPOptionsOverride());
    CXXConstructorDecl *CD = lookupCopyConstructor(Ty);
    assert(CD && "no copy constructor found");
    ReturnValueExpr = CXXConstructExpr::Create(
        AST, Ty, SourceLocation(), CD, /*Elidable=*/false, {ICE},
        /*HadMultipleCandidates=*/false, /*ListInitialization=*/false,
        /*StdInitListInitialization=*/false,
        /*ZeroInitListInitialization=*/false, CXXConstructionKind::Complete,
        SourceRange());
  }
  StmtsList.push_back(
      ReturnStmt::Create(AST, SourceLocation(), ReturnValueExpr, nullptr));
  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeMethodBuilder::finalize(AccessSpecifier Access) {
  assert(!DeclBuilder.Record->isCompleteDefinition() &&
         "record is already complete");

  ensureCompleteDecl();

  if (!Method->hasBody()) {
    ASTContext &AST = getASTContext();
    assert((ReturnTy == AST.VoidTy || !StmtsList.empty()) &&
           "nothing to return from non-void method");
    if (ReturnTy != AST.VoidTy) {
      if (Expr *LastExpr = dyn_cast<Expr>(StmtsList.back())) {
        assert(AST.hasSameUnqualifiedType(LastExpr->getType(),
                                          ReturnTy.getNonReferenceType()) &&
               "Return type of the last statement must match the return type "
               "of the method");
        if (!isa<ReturnStmt>(LastExpr)) {
          StmtsList.pop_back();
          StmtsList.push_back(
              ReturnStmt::Create(AST, SourceLocation(), LastExpr, nullptr));
        }
      }
    }

    Method->setBody(CompoundStmt::Create(AST, StmtsList, FPOptionsOverride(),
                                         SourceLocation(), SourceLocation()));
    Method->setLexicalDeclContext(DeclBuilder.Record);
    Method->setAccess(Access);
    Method->setImplicitlyInline();
    Method->addAttr(AlwaysInlineAttr::CreateImplicit(
        AST, SourceRange(), AlwaysInlineAttr::CXX11_clang_always_inline));
    Method->addAttr(ConvergentAttr::CreateImplicit(AST));
    if (!TemplateParamDecls.empty()) {
      TemplateParams = TemplateParameterList::Create(
          AST, SourceLocation(), SourceLocation(), TemplateParamDecls,
          SourceLocation(), nullptr);

      auto *FuncTemplate = FunctionTemplateDecl::Create(AST, DeclBuilder.Record,
                                                        SourceLocation(), Name,
                                                        TemplateParams, Method);
      FuncTemplate->setAccess(AS_public);
      FuncTemplate->setLexicalDeclContext(DeclBuilder.Record);
      FuncTemplate->setImplicit(true);
      Method->setDescribedFunctionTemplate(FuncTemplate);
      DeclBuilder.Record->addDecl(FuncTemplate);
    } else {
      DeclBuilder.Record->addDecl(Method);
    }
  }
  return DeclBuilder;
}

BuiltinTypeDeclBuilder::BuiltinTypeDeclBuilder(Sema &SemaRef, CXXRecordDecl *R)
    : SemaRef(SemaRef), Record(R) {
  Record->startDefinition();
  Template = Record->getDescribedClassTemplate();
}

BuiltinTypeDeclBuilder::BuiltinTypeDeclBuilder(Sema &SemaRef,
                                               NamespaceDecl *Namespace,
                                               StringRef Name)
    : SemaRef(SemaRef), HLSLNamespace(Namespace) {
  ASTContext &AST = SemaRef.getASTContext();
  IdentifierInfo &II = AST.Idents.get(Name, tok::TokenKind::identifier);

  LookupResult Result(SemaRef, &II, SourceLocation(), Sema::LookupTagName);
  CXXRecordDecl *PrevDecl = nullptr;
  if (SemaRef.LookupQualifiedName(Result, HLSLNamespace)) {
    // Declaration already exists (from precompiled headers)
    NamedDecl *Found = Result.getFoundDecl();
    if (auto *TD = dyn_cast<ClassTemplateDecl>(Found)) {
      PrevDecl = TD->getTemplatedDecl();
      PrevTemplate = TD;
    } else
      PrevDecl = dyn_cast<CXXRecordDecl>(Found);
    assert(PrevDecl && "Unexpected lookup result type.");
  }

  if (PrevDecl && PrevDecl->isCompleteDefinition()) {
    Record = PrevDecl;
    Template = PrevTemplate;
    return;
  }

  Record =
      CXXRecordDecl::Create(AST, TagDecl::TagKind::Class, HLSLNamespace,
                            SourceLocation(), SourceLocation(), &II, PrevDecl);
  Record->setImplicit(true);
  Record->setLexicalDeclContext(HLSLNamespace);
  Record->setHasExternalLexicalStorage();

  // Don't let anyone derive from built-in types.
  Record->addAttr(
      FinalAttr::CreateImplicit(AST, SourceRange(), FinalAttr::Keyword_final));
}

BuiltinTypeDeclBuilder::~BuiltinTypeDeclBuilder() {
  if (HLSLNamespace && !Template && Record->getDeclContext() == HLSLNamespace)
    HLSLNamespace->addDecl(Record);
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addMemberVariable(StringRef Name, QualType Type,
                                          llvm::ArrayRef<Attr *> Attrs,
                                          AccessSpecifier Access) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  assert(Record->isBeingDefined() &&
         "Definition must be started before adding members!");
  ASTContext &AST = Record->getASTContext();

  IdentifierInfo &II = AST.Idents.get(Name, tok::TokenKind::identifier);
  TypeSourceInfo *MemTySource =
      AST.getTrivialTypeSourceInfo(Type, SourceLocation());
  auto *Field = FieldDecl::Create(
      AST, Record, SourceLocation(), SourceLocation(), &II, Type, MemTySource,
      nullptr, false, InClassInitStyle::ICIS_NoInit);
  Field->setAccess(Access);
  Field->setImplicit(true);
  for (Attr *A : Attrs) {
    if (A)
      Field->addAttr(A);
  }

  Record->addDecl(Field);
  Fields[Name] = Field;
  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addBufferHandles(ResourceClass RC, bool IsROV,
                                         bool RawBuffer, bool HasCounter,
                                         AccessSpecifier Access) {
  QualType ElementTy = getHandleElementType();
  addHandleMember(RC, ResourceDimension::Unknown, IsROV, RawBuffer,
                  /*IsArray=*/false, ElementTy, Access);
  if (HasCounter)
    addCounterHandleMember(RC, IsROV, RawBuffer, ElementTy, Access);
  return *this;
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addTextureHandle(
    ResourceClass RC, bool IsROV, bool IsArray, ResourceDimension RD,
    Expr *SampleCountExpr, AccessSpecifier Access) {
  addResourceMember("__handle", RC, RD, IsROV, /*RawBuffer=*/false,
                    /*IsCounter=*/false, IsArray, getHandleElementType(),
                    SampleCountExpr, Access);
  return *this;
}

// Adds the handle member of RaytracingAccelerationStructure: an SRV resource
// handle with no contained type.
BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addAccelerationStructureHandle() {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();
  SmallVector<const Attr *> Attrs = {
      HLSLResourceClassAttr::CreateImplicit(AST, ResourceClass::SRV),
      HLSLIsAccelerationStructureAttr::CreateImplicit(AST)};
  QualType HandleTy;
  if (CreateHLSLAttributedResourceType(SemaRef, AST.HLSLResourceTy, Attrs,
                                       HandleTy, /*LocInfo=*/nullptr,
                                       /*SampleCountExpr=*/nullptr))
    addMemberVariable("__handle", HandleTy, {}, AccessSpecifier::AS_private);
  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addRayQueryTemplateParams(StringRef FlagsName) {
  if (Record->isCompleteDefinition()) {
    assert(Template && "existing record it not a template");
    assert(Template->getTemplateParameters()->size() == 1 &&
           "template param count mismatch");
    return *this;
  }

  ASTContext &AST = SemaRef.getASTContext();
  TemplateParameterListBuilder Builder = TemplateParameterListBuilder(*this);
  Builder.addNonTypeParameter(FlagsName, AST.UnsignedIntTy);
  return Builder.finalizeTemplateArgs(/*CD=*/nullptr);
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addRayQueryHandle() {
  return addMemberVariable("__handle", SemaRef.getASTContext().HLSLRayQueryTy,
                           {}, AccessSpecifier::AS_private);
}

// Adds the RayQuery constructor, which allocates the ray query:
// RayQuery::RayQuery() {
//   __handle = __builtin_hlsl_rayquery_allocate(flags);
// }
BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addRayQueryConstructor(
    NonTypeTemplateParmDecl *FlagsParam) {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  QualType HandleType = getResourceHandleField()->getType();
  Expr *FlagsExpr = SemaRef.BuildDeclRefExpr(FlagsParam, FlagsParam->getType(),
                                             VK_PRValue, SourceLocation());
  return BuiltinTypeMethodBuilder(*this, "", AST.VoidTy, false, true)
      .callBuiltin("__builtin_hlsl_rayquery_allocate", HandleType, FlagsExpr)
      .assign(PH::Handle, PH::LastStmt)
      .finalize();
}

// Adds the RayQuery methods:
// void TraceRayInline(RaytracingAccelerationStructure AccelerationStructure,
//                     uint RayFlags, uint InstanceInclusionMask, RayDesc Ray);
// bool Proceed();
// uint CommittedStatus();
BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addRayQueryMethods(
    NonTypeTemplateParmDecl *FlagsParam) {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  DeclContext *DC = Record->getDeclContext();
  auto MakeFlagsExpr = [&]() -> Expr * {
    return SemaRef.BuildDeclRefExpr(FlagsParam, FlagsParam->getType(),
                                    VK_PRValue, SourceLocation());
  };

  QualType ASTy =
      lookupBuiltinType(SemaRef, "RaytracingAccelerationStructure", DC);
  QualType RayDescTy = lookupBuiltinType(SemaRef, "RayDesc", DC);
  CXXRecordDecl *RayDescDecl = RayDescTy->getAsCXXRecordDecl();
  auto GetRayDescField = [&](StringRef Name) -> FieldDecl * {
    for (NamedDecl *D :
         RayDescDecl->lookup(&AST.Idents.get(Name, tok::TokenKind::identifier)))
      if (auto *F = dyn_cast<FieldDecl>(D))
        return F;
    llvm_unreachable("RayDesc field not found");
  };

  BuiltinTypeMethodBuilder Trace(*this, "TraceRayInline", AST.VoidTy);
  Trace.addParam("AccelerationStructure", ASTy)
      .addParam("RayFlags", AST.UnsignedIntTy)
      .addParam("InstanceInclusionMask", AST.UnsignedIntTy)
      .addParam("Ray", RayDescTy)
      .accessHandleFieldOnResource(PH::_0);
  Expr *ASHandle = Trace.convertPlaceholder(PH::LastStmt);
  Expr *Origin = Trace.createMemberExpr(PH::_3, GetRayDescField("Origin"));
  Expr *TMin = Trace.createMemberExpr(PH::_3, GetRayDescField("TMin"));
  Expr *Direction =
      Trace.createMemberExpr(PH::_3, GetRayDescField("Direction"));
  Expr *TMax = Trace.createMemberExpr(PH::_3, GetRayDescField("TMax"));
  Trace
      .callBuiltin("__builtin_hlsl_rayquery_trace_ray_inline", AST.VoidTy,
                   PH::Handle, ASHandle, MakeFlagsExpr(), PH::_1, PH::_2,
                   Origin, TMin, Direction, TMax)
      .finalize();

  // The methods that only query the ray query. Each calls a builtin on the
  // handle.
  struct StateMethod {
    StringRef Name;
    QualType ReturnTy;
    StringRef Builtin;
  };
  const StateMethod StateMethods[] = {
      {"Proceed", AST.BoolTy, "__builtin_hlsl_rayquery_proceed"},
      {"CommittedStatus", AST.UnsignedIntTy,
       "__builtin_hlsl_rayquery_committed_status"},
  };
  for (const StateMethod &M : StateMethods)
    BuiltinTypeMethodBuilder(*this, M.Name, M.ReturnTy)
        .callBuiltin(M.Builtin, M.ReturnTy, PH::Handle)
        .finalize();

  // All of the ray query methods require shader model 6.5.
  for (Decl *D : Record->decls())
    if (auto *MD = dyn_cast<CXXMethodDecl>(D);
        MD && !isa<CXXConstructorDecl>(MD))
      addRayTracingAvailabilityAttr(AST, MD);
  return *this;
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addSamplerHandle() {
  addHandleMember(ResourceClass::Sampler, ResourceDimension::Unknown,
                  /*IsROV=*/false, /*RawBuffer=*/false, /*IsArray=*/false,
                  getHandleElementType());
  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addConstantBufferConversionToType() {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  QualType ElemTy = getHandleElementType();
  QualType AddrSpaceElemTy = AST.getCanonicalType(
      AST.getAddrSpaceQualType(ElemTy.withConst(), LangAS::hlsl_constant));
  QualType ReturnTy =
      AST.getCanonicalType(AST.getLValueReferenceType(AddrSpaceElemTy));

  DeclarationName Name = AST.DeclarationNames.getCXXConversionFunctionName(
      AST.getCanonicalType(ReturnTy));

  return BuiltinTypeMethodBuilder(*this, Name, ReturnTy, /*IsConst=*/true)
      .callBuiltin("__builtin_hlsl_resource_getpointer",
                   AST.getPointerType(AddrSpaceElemTy), PH::Handle)
      .dereference(PH::LastStmt)
      .finalize();
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addFriend(CXXRecordDecl *Friend) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();
  QualType FriendTy = AST.getCanonicalTagType(Friend);
  TypeSourceInfo *TSI = AST.getTrivialTypeSourceInfo(FriendTy);
  FriendDecl *FD =
      FriendDecl::Create(AST, Record, SourceLocation(), TSI, SourceLocation());
  FD->setAccess(AS_public);
  Record->addDecl(FD);
  return *this;
}

CXXRecordDecl *BuiltinTypeDeclBuilder::addPrivateNestedRecord(StringRef Name) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();
  IdentifierInfo &II = AST.Idents.get(Name, tok::TokenKind::identifier);
  CXXRecordDecl *NestedRecord =
      CXXRecordDecl::Create(AST, TagDecl::TagKind::Struct, Record,
                            SourceLocation(), SourceLocation(), &II);
  NestedRecord->setImplicit(true);
  NestedRecord->setAccess(AccessSpecifier::AS_private);
  NestedRecord->setLexicalDeclContext(Record);
  Record->addDecl(NestedRecord);
  return NestedRecord;
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addHandleMember(
    ResourceClass RC, ResourceDimension RD, bool IsROV, bool RawBuffer,
    bool IsArray, QualType ElementTy, AccessSpecifier Access) {
  return addResourceMember("__handle", RC, RD, IsROV, RawBuffer,
                           /*IsCounter=*/false, IsArray, ElementTy,
                           /*SampleCountExpr=*/nullptr, Access);
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addCounterHandleMember(
    ResourceClass RC, bool IsROV, bool RawBuffer, QualType ElementTy,
    AccessSpecifier Access) {
  return addResourceMember("__counter_handle", RC, ResourceDimension::Unknown,
                           IsROV, RawBuffer, /*IsCounter=*/true,
                           /*IsArray=*/false, ElementTy,
                           /*SampleCountExpr=*/nullptr, Access);
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addResourceMember(
    StringRef MemberName, ResourceClass RC, ResourceDimension RD, bool IsROV,
    bool RawBuffer, bool IsCounter, bool IsArray, QualType ElementTy,
    Expr *SampleCountExpr, AccessSpecifier Access) {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  ASTContext &AST = SemaRef.getASTContext();

  assert(!ElementTy.isNull() &&
         "The caller should always pass in the type for the handle.");
  TypeSourceInfo *ElementTypeInfo =
      AST.getTrivialTypeSourceInfo(ElementTy, SourceLocation());

  // add handle member with resource type attributes
  QualType AttributedResTy = QualType();
  SmallVector<const Attr *> Attrs = {
      HLSLResourceClassAttr::CreateImplicit(AST, RC),
      IsROV ? HLSLIsROVAttr::CreateImplicit(AST) : nullptr,
      RawBuffer ? HLSLRawBufferAttr::CreateImplicit(AST) : nullptr,
      RD != ResourceDimension::Unknown
          ? HLSLResourceDimensionAttr::CreateImplicit(AST, RD)
          : nullptr,
      ElementTypeInfo && RC != ResourceClass::Sampler
          ? HLSLContainedTypeAttr::CreateImplicit(AST, ElementTypeInfo)
          : nullptr};
  if (IsCounter)
    Attrs.push_back(HLSLIsCounterAttr::CreateImplicit(AST));
  if (IsArray)
    Attrs.push_back(HLSLIsArrayAttr::CreateImplicit(AST));
  if (SampleCountExpr)
    Attrs.push_back(HLSLIsMultiSampledAttr::CreateImplicit(AST));

  if (CreateHLSLAttributedResourceType(SemaRef, AST.HLSLResourceTy, Attrs,
                                       AttributedResTy, /*LocInfo=*/nullptr,
                                       SampleCountExpr))
    addMemberVariable(MemberName, AttributedResTy, {}, Access);
  return *this;
}

// Adds default constructor to the resource class:
// Resource::Resource()
BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addDefaultHandleConstructor(AccessSpecifier Access) {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  QualType HandleType = getResourceHandleField()->getType();
  return BuiltinTypeMethodBuilder(*this, "", SemaRef.getASTContext().VoidTy,
                                  false, true)
      .callBuiltin("__builtin_hlsl_resource_uninitializedhandle", HandleType,
                   PH::Handle)
      .assign(PH::Handle, PH::LastStmt)
      .finalize(Access);
}

// Adds constructor that takes hlsl::__detail::heap_resource_info:
// Resource::Resource(hlsl::__detail::heap_resource_info info) {
//   __handle = __builtin_hlsl_resource_handlefromheap(__handle, info.Index);
// }
BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addHeapResourceInfoConstructor(bool HasCounter) {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  ASTContext &AST = SemaRef.getASTContext();
  QualType HandleType = getResourceHandleField()->getType();

  NamespaceDecl *HLSLDetailNS =
      lookupBuiltinNamespace(SemaRef, "__detail", Record->getDeclContext());
  QualType HeapResInfoType =
      lookupBuiltinType(SemaRef, "heap_resource_info", HLSLDetailNS);
  CXXRecordDecl *HeapResInfoDecl = HeapResInfoType->getAsCXXRecordDecl();

  FieldDecl *IndexField = *HeapResInfoDecl->field_begin();
  assert(IndexField && IndexField->getType() == AST.UnsignedIntTy &&
         "Index field not as expected");

  auto MB = BuiltinTypeMethodBuilder(*this, "", AST.VoidTy, false, true);
  MB.addParam("HeapResInfo", HeapResInfoType)
      .callBuiltin("__builtin_hlsl_resource_handlefromheap", HandleType,
                   PH::Handle, MB.createMemberExpr(PH::_0, IndexField))
      .assign(PH::Handle, PH::LastStmt);

  if (HasCounter) {
    QualType CounterHandleType = getResourceCounterHandleField()->getType();
    MB.callBuiltin("__builtin_hlsl_resource_counterhandlefromheap",
                   CounterHandleType, PH::Handle)
        .assign(PH::CounterHandle, PH::LastStmt);
  }

  return MB.finalize();
}

// Adds constructor that takes hlsl::__detail::heap_sampler_info:
// Resource::Resource(hlsl::__detail::heap_sampler_info info) {
//   __handle = __builtin_hlsl_resource_handlefromheap(__handle, info.Index);
// }
BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addHeapSamplerInfoConstructor() {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  ASTContext &AST = SemaRef.getASTContext();
  QualType HandleType = getResourceHandleField()->getType();

  NamespaceDecl *HLSLDetailNS =
      lookupBuiltinNamespace(SemaRef, "__detail", Record->getDeclContext());
  QualType HeapResInfoType =
      lookupBuiltinType(SemaRef, "heap_sampler_info", HLSLDetailNS);
  CXXRecordDecl *HeapResInfoDecl = HeapResInfoType->getAsCXXRecordDecl();

  FieldDecl *IndexField = *HeapResInfoDecl->field_begin();
  assert(IndexField && IndexField->getType() == AST.UnsignedIntTy &&
         "Index field not as expected");

  auto MB = BuiltinTypeMethodBuilder(*this, "", AST.VoidTy, false, true);
  MB.addParam("HeapResInfo", HeapResInfoType);
  MB.callBuiltin("__builtin_hlsl_resource_handlefromheap", HandleType,
                 PH::Handle, MB.createMemberExpr(PH::_0, IndexField))
      .assign(PH::Handle, PH::LastStmt);

  return MB.finalize();
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addStaticInitializationFunctions(bool HasCounter) {
  if (HasCounter) {
    addCreateFromBindingWithImplicitCounter();
    addCreateFromImplicitBindingWithImplicitCounter();
  } else {
    addCreateFromBinding();
    addCreateFromImplicitBinding();
  }
  return *this;
}

// Adds static method that initializes resource from binding:
//
// static Resource<T> __createFromBinding(unsigned registerNo,
//                                       unsigned spaceNo, int range,
//                                       unsigned index, const char *name) {
//   Resource<T> tmp;
//   tmp.__handle = __builtin_hlsl_resource_handlefrombinding(
//                                       tmp.__handle, registerNo, spaceNo,
//                                       range, index, name);
//   return tmp;
// }
BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addCreateFromBinding() {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  QualType HandleType = getResourceHandleField()->getType();
  QualType RecordType = AST.getTypeDeclType(cast<TypeDecl>(Record));
  BuiltinTypeMethodBuilder::LocalVar TmpVar("tmp", RecordType);

  return BuiltinTypeMethodBuilder(*this, "__createFromBinding", RecordType,
                                  false, false, SC_Static)
      .addParam("registerNo", AST.UnsignedIntTy)
      .addParam("spaceNo", AST.UnsignedIntTy)
      .addParam("range", AST.IntTy)
      .addParam("index", AST.UnsignedIntTy)
      .addParam("name", AST.getPointerType(AST.CharTy.withConst()))
      .declareLocalVar(TmpVar)
      .accessHandleFieldOnResource(TmpVar)
      .callBuiltin("__builtin_hlsl_resource_handlefrombinding", HandleType,
                   PH::LastStmt, PH::_0, PH::_1, PH::_2, PH::_3, PH::_4)
      .setHandleFieldOnResource(TmpVar, PH::LastStmt)
      .returnValue(TmpVar)
      .finalize();
}

// Adds static method that initializes resource from binding:
//
// static Resource<T> __createFromImplicitBinding(unsigned orderId,
//                                                unsigned spaceNo, int range,
//                                                unsigned index,
//                                                const char *name) {
//   Resource<T> tmp;
//   tmp.__handle = __builtin_hlsl_resource_handlefromimplicitbinding(
//                                                tmp.__handle, spaceNo,
//                                                range, index, orderId, name);
//   return tmp;
// }
BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addCreateFromImplicitBinding() {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  QualType HandleType = getResourceHandleField()->getType();
  QualType RecordType = AST.getTypeDeclType(cast<TypeDecl>(Record));
  BuiltinTypeMethodBuilder::LocalVar TmpVar("tmp", RecordType);

  return BuiltinTypeMethodBuilder(*this, "__createFromImplicitBinding",
                                  RecordType, false, false, SC_Static)
      .addParam("orderId", AST.UnsignedIntTy)
      .addParam("spaceNo", AST.UnsignedIntTy)
      .addParam("range", AST.IntTy)
      .addParam("index", AST.UnsignedIntTy)
      .addParam("name", AST.getPointerType(AST.CharTy.withConst()))
      .declareLocalVar(TmpVar)
      .accessHandleFieldOnResource(TmpVar)
      .callBuiltin("__builtin_hlsl_resource_handlefromimplicitbinding",
                   HandleType, PH::LastStmt, PH::_0, PH::_1, PH::_2, PH::_3,
                   PH::_4)
      .setHandleFieldOnResource(TmpVar, PH::LastStmt)
      .returnValue(TmpVar)
      .finalize();
}

// Adds static method that initializes resource from binding:
//
// static Resource<T>
// __createFromBindingWithImplicitCounter(unsigned registerNo,
//                                        unsigned spaceNo, int range,
//                                        unsigned index, const char *name,
//                                        unsigned counterOrderId) {
//   Resource<T> tmp;
//   tmp.__handle = __builtin_hlsl_resource_handlefrombinding(
//       tmp.__handle, registerNo, spaceNo, range, index, name);
//   tmp.__counter_handle =
//       __builtin_hlsl_resource_counterhandlefromimplicitbinding(
//           tmp.__handle, counterOrderId, spaceNo);
//   return tmp;
// }
BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addCreateFromBindingWithImplicitCounter() {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  QualType HandleType = getResourceHandleField()->getType();
  QualType CounterHandleType = getResourceCounterHandleField()->getType();
  QualType RecordType = AST.getTypeDeclType(cast<TypeDecl>(Record));
  BuiltinTypeMethodBuilder::LocalVar TmpVar("tmp", RecordType);

  return BuiltinTypeMethodBuilder(*this,
                                  "__createFromBindingWithImplicitCounter",
                                  RecordType, false, false, SC_Static)
      .addParam("registerNo", AST.UnsignedIntTy)
      .addParam("spaceNo", AST.UnsignedIntTy)
      .addParam("range", AST.IntTy)
      .addParam("index", AST.UnsignedIntTy)
      .addParam("name", AST.getPointerType(AST.CharTy.withConst()))
      .addParam("counterOrderId", AST.UnsignedIntTy)
      .declareLocalVar(TmpVar)
      .accessHandleFieldOnResource(TmpVar)
      .callBuiltin("__builtin_hlsl_resource_handlefrombinding", HandleType,
                   PH::LastStmt, PH::_0, PH::_1, PH::_2, PH::_3, PH::_4)
      .setHandleFieldOnResource(TmpVar, PH::LastStmt)
      .accessHandleFieldOnResource(TmpVar)
      .callBuiltin("__builtin_hlsl_resource_counterhandlefromimplicitbinding",
                   CounterHandleType, PH::LastStmt, PH::_5, PH::_1)
      .setCounterHandleFieldOnResource(TmpVar, PH::LastStmt)
      .returnValue(TmpVar)
      .finalize();
}

// Adds static method that initializes resource from binding:
//
// static Resource<T>
// __createFromImplicitBindingWithImplicitCounter(unsigned orderId,
//                                                unsigned spaceNo, int range,
//                                                unsigned index,
//                                                const char *name,
//                                                unsigned counterOrderId) {
//   Resource<T> tmp;
//   tmp.__handle = __builtin_hlsl_resource_handlefromimplicitbinding(
//       tmp.__handle, orderId, spaceNo, range, index, name);
//   tmp.__counter_handle =
//       __builtin_hlsl_resource_counterhandlefromimplicitbinding(
//           tmp.__handle, counterOrderId, spaceNo);
//   return tmp;
// }
BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addCreateFromImplicitBindingWithImplicitCounter() {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  QualType HandleType = getResourceHandleField()->getType();
  QualType CounterHandleType = getResourceCounterHandleField()->getType();
  QualType RecordType = AST.getTypeDeclType(cast<TypeDecl>(Record));
  BuiltinTypeMethodBuilder::LocalVar TmpVar("tmp", RecordType);

  return BuiltinTypeMethodBuilder(
             *this, "__createFromImplicitBindingWithImplicitCounter",
             RecordType, false, false, SC_Static)
      .addParam("orderId", AST.UnsignedIntTy)
      .addParam("spaceNo", AST.UnsignedIntTy)
      .addParam("range", AST.IntTy)
      .addParam("index", AST.UnsignedIntTy)
      .addParam("name", AST.getPointerType(AST.CharTy.withConst()))
      .addParam("counterOrderId", AST.UnsignedIntTy)
      .declareLocalVar(TmpVar)
      .accessHandleFieldOnResource(TmpVar)
      .callBuiltin("__builtin_hlsl_resource_handlefromimplicitbinding",
                   HandleType, PH::LastStmt, PH::_0, PH::_1, PH::_2, PH::_3,
                   PH::_4)
      .setHandleFieldOnResource(TmpVar, PH::LastStmt)
      .accessHandleFieldOnResource(TmpVar)
      .callBuiltin("__builtin_hlsl_resource_counterhandlefromimplicitbinding",
                   CounterHandleType, PH::LastStmt, PH::_5, PH::_1)
      .setCounterHandleFieldOnResource(TmpVar, PH::LastStmt)
      .returnValue(TmpVar)
      .finalize();
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addCopyConstructor(AccessSpecifier Access) {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  ASTContext &AST = SemaRef.getASTContext();
  QualType RecordType = AST.getCanonicalTagType(Record);
  QualType ConstRecordType = RecordType.withConst();
  QualType ConstRecordRefType = AST.getLValueReferenceType(ConstRecordType);

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  BuiltinTypeMethodBuilder MMB(*this, /*Name=*/"", AST.VoidTy,
                               /*IsConst=*/false, /*IsCtor=*/true);
  MMB.addParam("other", ConstRecordRefType);

  for (auto *Field : Record->fields()) {
    MMB.accessFieldOnResource(PH::_0, Field)
        .setFieldOnResource(PH::This, PH::LastStmt, Field);
  }

  return MMB.finalize(Access);
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addCopyAssignmentOperator(AccessSpecifier Access) {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  ASTContext &AST = SemaRef.getASTContext();
  QualType RecordType = AST.getCanonicalTagType(Record);
  QualType ConstRecordType = RecordType.withConst();
  QualType ConstRecordRefType = AST.getLValueReferenceType(ConstRecordType);
  QualType RecordRefType = AST.getLValueReferenceType(RecordType);

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  DeclarationName Name = AST.DeclarationNames.getCXXOperatorName(OO_Equal);
  BuiltinTypeMethodBuilder MMB(*this, Name, RecordRefType);
  MMB.addParam("other", ConstRecordRefType);

  for (auto *Field : Record->fields()) {
    MMB.accessFieldOnResource(PH::_0, Field)
        .setFieldOnResource(PH::This, PH::LastStmt, Field);
  }

  return MMB.returnThis().finalize(Access);
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addArraySubscriptOperators(ResourceDimension Dim,
                                                   bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();

  uint32_t VecSize = 1;
  if (Dim != ResourceDimension::Unknown)
    VecSize = getResourceDimensions(Dim) + (IsArray ? 1 : 0);

  QualType IndexTy = getVectorOrScalarType(AST, AST.UnsignedIntTy, VecSize);

  DeclarationName Subscript =
      AST.DeclarationNames.getCXXOperatorName(OO_Subscript);

  addHandleAccessFunction(Subscript,
                          /*IsConstReturn=*/getResourceAttrs().ResourceClass !=
                              llvm::dxil::ResourceClass::UAV,
                          /*IsRef=*/true, IndexTy);

  return *this;
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addLoadMethods() {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  ASTContext &AST = Record->getASTContext();
  IdentifierInfo &II = AST.Idents.get("Load", tok::TokenKind::identifier);
  DeclarationName Load(&II);

  addHandleAccessFunction(Load,
                          /*IsConstReturn=*/false, /*IsRef=*/false,
                          AST.UnsignedIntTy);
  addLoadWithStatusFunction(Load);

  return *this;
}

CXXRecordDecl *BuiltinTypeDeclBuilder::addMipsSliceType(ResourceDimension Dim,
                                                        QualType ReturnType) {
  ASTContext &AST = Record->getASTContext();
  uint32_t VecSize =
      getResourceDimensions(Dim) + (getResourceAttrs().IsArray ? 1 : 0);
  QualType IntTy = AST.IntTy;
  QualType IndexTy = getVectorOrScalarType(AST, IntTy, VecSize);
  QualType CoordLevelTy = AST.getExtVectorType(IntTy, VecSize + 1);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // Define the mips_slice_type which is returned by mips_type::operator[].
  // It holds the resource handle and the mip level. It has an operator[]
  // that takes the coordinate and performs the actual resource load.
  CXXRecordDecl *MipsSliceRecord = addPrivateNestedRecord("mips_slice_type");
  BuiltinTypeDeclBuilder MipsSliceBuilder(SemaRef, MipsSliceRecord);
  MipsSliceBuilder.addFriend(Record)
      .addHandleMember(getResourceAttrs().ResourceClass, Dim,
                       getResourceAttrs().IsROV, /*RawBuffer=*/false,
                       getResourceAttrs().IsArray, ReturnType,
                       AccessSpecifier::AS_public)
      .addMemberVariable("__level", IntTy, {}, AccessSpecifier::AS_public)
      .addDefaultHandleConstructor(AccessSpecifier::AS_protected)
      .addCopyConstructor(AccessSpecifier::AS_protected)
      .addCopyAssignmentOperator(AccessSpecifier::AS_protected);

  FieldDecl *LevelField = MipsSliceBuilder.Fields["__level"];
  assert(LevelField && "Could not find the level field.");

  DeclarationName SubscriptName =
      AST.DeclarationNames.getCXXOperatorName(OO_Subscript);

  // operator[](intN coord) on mips_slice_type
  BuiltinTypeMethodBuilder(MipsSliceBuilder, SubscriptName, ReturnType,
                           /*IsConst=*/true)
      .addParam("Coord", IndexTy)
      .accessFieldOnResource(PH::This, LevelField)
      .concat(PH::_0, PH::LastStmt, CoordLevelTy)
      .callBuiltin("__builtin_hlsl_resource_load_level", ReturnType, PH::Handle,
                   PH::LastStmt)
      .finalize();

  MipsSliceBuilder.completeDefinition();
  return MipsSliceRecord;
}

CXXRecordDecl *BuiltinTypeDeclBuilder::addMipsType(ResourceDimension Dim,
                                                   QualType ReturnType) {
  ASTContext &AST = Record->getASTContext();
  QualType IntTy = AST.IntTy;
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // First, define the mips_slice_type that will be returned by our operator[].
  CXXRecordDecl *MipsSliceRecord = addMipsSliceType(Dim, ReturnType);

  // Define the mips_type, which provides the syntax `Resource.mips[level]`.
  // It only holds the handle, and its operator[] returns a mips_slice_type
  // initialized with the handle and the requested mip level.
  CXXRecordDecl *MipsRecord = addPrivateNestedRecord("mips_type");
  BuiltinTypeDeclBuilder MipsBuilder(SemaRef, MipsRecord);
  MipsBuilder.addFriend(Record)
      .addHandleMember(getResourceAttrs().ResourceClass, Dim,
                       getResourceAttrs().IsROV, /*RawBuffer=*/false,
                       getResourceAttrs().IsArray, ReturnType,
                       AccessSpecifier::AS_public)
      .addDefaultHandleConstructor(AccessSpecifier::AS_protected)
      .addCopyConstructor(AccessSpecifier::AS_protected)
      .addCopyAssignmentOperator(AccessSpecifier::AS_protected);

  QualType MipsSliceTy = AST.getCanonicalTagType(MipsSliceRecord);

  DeclarationName SubscriptName =
      AST.DeclarationNames.getCXXOperatorName(OO_Subscript);

  // Locate the fields in the slice type so we can initialize them.
  auto FieldIt = MipsSliceRecord->field_begin();
  FieldDecl *MipsSliceHandleField = *FieldIt;
  FieldDecl *LevelField = *++FieldIt;
  assert(MipsSliceHandleField->getName() == "__handle" &&
         LevelField->getName() == "__level" &&
         "Could not find fields on mips_slice_type");

  // operator[](int level) on mips_type
  BuiltinTypeMethodBuilder::LocalVar MipsSliceVar("slice", MipsSliceTy);
  BuiltinTypeMethodBuilder(MipsBuilder, SubscriptName, MipsSliceTy,
                           /*IsConst=*/true)
      .addParam("Level", IntTy)
      .declareLocalVar(MipsSliceVar)
      .accessHandleFieldOnResource(PH::This)
      .setFieldOnResource(MipsSliceVar, PH::LastStmt, MipsSliceHandleField)
      .setFieldOnResource(MipsSliceVar, PH::_0, LevelField)
      .returnValue(MipsSliceVar)
      .finalize();

  MipsBuilder.completeDefinition();
  return MipsRecord;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addMipsMember(ResourceDimension Dim) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = getHandleElementType();

  CXXRecordDecl *MipsRecord = addMipsType(Dim, ReturnType);

  // Add the mips field to the texture
  QualType MipsTy = AST.getCanonicalTagType(MipsRecord);
  addMemberVariable("mips", MipsTy, {}, AccessSpecifier::AS_public);

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addTextureLoadMethods(ResourceDimension Dim,
                                              bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  uint32_t OffsetSize = getResourceDimensions(Dim);
  uint32_t CoordSize = OffsetSize + (IsArray ? 2 : 1);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  QualType LocationTy = getVectorOrScalarType(AST, IntTy, CoordSize);
  QualType ReturnType = getHandleElementType();

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // T Load(int3 location)
  BuiltinTypeMethodBuilder(*this, "Load", ReturnType)
      .addParam("Location", LocationTy)
      .callBuiltin("__builtin_hlsl_resource_load_level", ReturnType, PH::Handle,
                   PH::_0)
      .finalize();

  // T Load(int3 location, int2 offset)
  BuiltinTypeMethodBuilder(*this, "Load", ReturnType)
      .addParam("Location", LocationTy)
      .addParam("Offset", OffsetTy)
      .callBuiltin("__builtin_hlsl_resource_load_level", ReturnType, PH::Handle,
                   PH::_0, PH::_1)
      .finalize();

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addRWTextureLoadMethods(ResourceDimension Dim,
                                                bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  ASTContext &AST = Record->getASTContext();
  // A UAV binds a single mip slice: no mip component, no offset overload.
  uint32_t CoordSize = getResourceDimensions(Dim) + (IsArray ? 1 : 0);
  QualType LocationTy = getVectorOrScalarType(AST, AST.IntTy, CoordSize);
  QualType ReturnType = getHandleElementType();

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // T Load(int2 location)
  BuiltinTypeMethodBuilder(*this, "Load", ReturnType)
      .addParam("Location", LocationTy)
      .callBuiltin("__builtin_hlsl_resource_load_level", ReturnType, PH::Handle,
                   PH::_0)
      .finalize();

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addTextureLoadMSMethods(ResourceDimension Dim,
                                                bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  uint32_t OffsetSize = getResourceDimensions(Dim);
  // Multisampled textures use a plain location (no mip/LOD component).
  uint32_t CoordSize = OffsetSize + (IsArray ? 1 : 0);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  QualType LocationTy = getVectorOrScalarType(AST, IntTy, CoordSize);
  QualType ReturnType = getHandleElementType();

  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // T Load(int2 location, int sampleIndex)
  BuiltinTypeMethodBuilder(*this, "Load", ReturnType)
      .addParam("Location", LocationTy)
      .addParam("SampleIndex", IntTy)
      .callBuiltin("__builtin_hlsl_resource_load_ms", ReturnType, PH::Handle,
                   PH::_0, PH::_1)
      .finalize();

  // T Load(int2 location, int sampleIndex, int2 offset)
  BuiltinTypeMethodBuilder(*this, "Load", ReturnType)
      .addParam("Location", LocationTy)
      .addParam("SampleIndex", IntTy)
      .addParam("Offset", OffsetTy)
      .callBuiltin("__builtin_hlsl_resource_load_ms", ReturnType, PH::Handle,
                   PH::_0, PH::_1, PH::_2)
      .finalize();

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addByteAddressBufferLoadMethods() {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  ASTContext &AST = SemaRef.getASTContext();

  auto AddLoads = [&](StringRef MethodName, QualType ReturnType,
                      bool TransposeResult = false) {
    IdentifierInfo &II = AST.Idents.get(MethodName, tok::TokenKind::identifier);
    DeclarationName Load(&II);

    addHandleAccessFunction(Load,
                            /*IsConstReturn=*/false, /*IsRef=*/false,
                            AST.UnsignedIntTy, ReturnType, TransposeResult);
    addLoadWithStatusFunction(Load, ReturnType);
  };

  AddLoads("Load", AST.UnsignedIntTy);
  AddLoads("Load2", AST.getExtVectorType(AST.UnsignedIntTy, 2));
  AddLoads("Load3", AST.getExtVectorType(AST.UnsignedIntTy, 3));
  AddLoads("Load4", AST.getExtVectorType(AST.UnsignedIntTy, 4));

  // Templated Load<T>() needs buffer-order-aware handling for matrix T.
  AddLoads("Load", AST.DependentTy, /*TransposeResult=*/true);

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addByteAddressBufferStoreMethods() {
  assert(!Record->isCompleteDefinition() && "record is already complete");

  ASTContext &AST = SemaRef.getASTContext();

  auto AddStore = [&](StringRef MethodName, QualType ValueType,
                      bool TransposeArg = false) {
    IdentifierInfo &II = AST.Idents.get(MethodName, tok::TokenKind::identifier);
    DeclarationName Store(&II);

    addStoreFunction(Store, /*IsConst=*/false, ValueType, TransposeArg);
  };

  AddStore("Store", AST.UnsignedIntTy);
  AddStore("Store2", AST.getExtVectorType(AST.UnsignedIntTy, 2));
  AddStore("Store3", AST.getExtVectorType(AST.UnsignedIntTy, 3));
  AddStore("Store4", AST.getExtVectorType(AST.UnsignedIntTy, 4));

  // Templated Store<T>(); see addByteAddressBufferLoadMethods() above.
  AddStore("Store", AST.DependentTy, /*TransposeArg=*/true);

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addByteAddressBufferInterlockedMethods() {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();

  // This is a helper that declares two overloads with and without an out
  // original-value parameter for each entry, except where the original value
  // is required.
  addByteAddressBufferInterlockedMethod("InterlockedAdd", AST.UnsignedIntTy,
                                        "__builtin_hlsl_interlocked_add");
  addByteAddressBufferInterlockedMethod("InterlockedAnd", AST.UnsignedIntTy,
                                        "__builtin_hlsl_interlocked_and");
  addByteAddressBufferInterlockedCompareMethod(
      "InterlockedCompareExchange", AST.UnsignedIntTy,
      "__builtin_hlsl_interlocked_compare_exchange",
      /*WithOriginalValue=*/true);
  addByteAddressBufferInterlockedCompareMethod(
      "InterlockedCompareExchangeFloatBitwise", AST.FloatTy,
      "__builtin_hlsl_interlocked_compare_exchange_float_bitwise",
      /*WithOriginalValue=*/true);
  addByteAddressBufferInterlockedCompareMethod(
      "InterlockedCompareStore", AST.UnsignedIntTy,
      "__builtin_hlsl_interlocked_compare_store");
  addByteAddressBufferInterlockedCompareMethod(
      "InterlockedCompareStoreFloatBitwise", AST.FloatTy,
      "__builtin_hlsl_interlocked_compare_store_float_bitwise");
  addByteAddressBufferInterlockedMethod(
      "InterlockedExchange", AST.UnsignedIntTy,
      "__builtin_hlsl_interlocked_exchange", /*RequiresOriginalValue=*/true);
  addByteAddressBufferInterlockedMethod("InterlockedExchangeFloat", AST.FloatTy,
                                        "__builtin_hlsl_interlocked_exchange",
                                        /*RequiresOriginalValue=*/true);
  addByteAddressBufferInterlockedMethod("InterlockedMax", AST.IntTy,
                                        "__builtin_hlsl_interlocked_max");
  addByteAddressBufferInterlockedMethod("InterlockedMax", AST.UnsignedIntTy,
                                        "__builtin_hlsl_interlocked_max");
  addByteAddressBufferInterlockedMethod("InterlockedMin", AST.IntTy,
                                        "__builtin_hlsl_interlocked_min");
  addByteAddressBufferInterlockedMethod("InterlockedMin", AST.UnsignedIntTy,
                                        "__builtin_hlsl_interlocked_min");
  addByteAddressBufferInterlockedMethod("InterlockedOr", AST.UnsignedIntTy,
                                        "__builtin_hlsl_interlocked_or");
  addByteAddressBufferInterlockedMethod("InterlockedXor", AST.UnsignedIntTy,
                                        "__builtin_hlsl_interlocked_xor");

  // Skip synthesizing the 64 bit methods on DXIL targets older than SM 6.6.
  const llvm::Triple &TT = AST.getTargetInfo().getTriple();
  bool HasInt64AtomicSupport =
      TT.getArch() != llvm::Triple::dxil ||
      AST.getTargetInfo().getPlatformMinVersion() >= VersionTuple(6, 6);
  if (HasInt64AtomicSupport) {
    // HLSL's uint64_t is `unsigned long`.
    addByteAddressBufferInterlockedMethod("InterlockedAdd64",
                                          AST.UnsignedLongTy,
                                          "__builtin_hlsl_interlocked_add");
    addByteAddressBufferInterlockedMethod("InterlockedAnd64",
                                          AST.UnsignedLongTy,
                                          "__builtin_hlsl_interlocked_and");
    addByteAddressBufferInterlockedCompareMethod(
        "InterlockedCompareExchange64", AST.UnsignedLongTy,
        "__builtin_hlsl_interlocked_compare_exchange",
        /*WithOriginalValue=*/true);
    addByteAddressBufferInterlockedCompareMethod(
        "InterlockedCompareStore64", AST.UnsignedLongTy,
        "__builtin_hlsl_interlocked_compare_store");
    addByteAddressBufferInterlockedMethod(
        "InterlockedExchange64", AST.UnsignedLongTy,
        "__builtin_hlsl_interlocked_exchange", /*RequiresOriginalValue=*/true);
    addByteAddressBufferInterlockedMethod("InterlockedMax64", AST.LongTy,
                                          "__builtin_hlsl_interlocked_max");
    addByteAddressBufferInterlockedMethod("InterlockedMax64",
                                          AST.UnsignedLongTy,
                                          "__builtin_hlsl_interlocked_max");
    addByteAddressBufferInterlockedMethod("InterlockedMin64", AST.LongTy,
                                          "__builtin_hlsl_interlocked_min");
    addByteAddressBufferInterlockedMethod("InterlockedMin64",
                                          AST.UnsignedLongTy,
                                          "__builtin_hlsl_interlocked_min");
    addByteAddressBufferInterlockedMethod("InterlockedOr64", AST.UnsignedLongTy,
                                          "__builtin_hlsl_interlocked_or");
    addByteAddressBufferInterlockedMethod("InterlockedXor64",
                                          AST.UnsignedLongTy,
                                          "__builtin_hlsl_interlocked_xor");
  }

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addDerivativeAvailability(StringRef MethodName) {
  ASTContext &AST = Record->getASTContext();
  DeclarationName Name(&AST.Idents.get(MethodName, tok::TokenKind::identifier));
  for (NamedDecl *D : Record->lookup(Name)) {
    if (auto *FTD = dyn_cast<FunctionTemplateDecl>(D))
      D = FTD->getTemplatedDecl();
    if (auto *MD = dyn_cast<CXXMethodDecl>(D))
      addDerivativeAvailabilityAttrs(AST, MD);
  }
  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addSampleMethods(ResourceDimension Dim, bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = getHandleElementType();
  QualType SamplerStateType =
      lookupBuiltinType(SemaRef, "SamplerState", Record->getDeclContext());
  uint32_t OffsetSize = getResourceDimensions(Dim);
  uint32_t CoordSize = OffsetSize + (IsArray ? 1 : 0);
  QualType FloatTy = AST.FloatTy;
  QualType CoordTy = getVectorOrScalarType(AST, FloatTy, CoordSize);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // T Sample(SamplerState s, float2 location)
  BuiltinTypeMethodBuilder(*this, "Sample", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample", ReturnType, PH::Handle,
                   PH::LastStmt, PH::_1)
      .returnValue(PH::LastStmt)
      .finalize();

  // Resources without offsets have a clamp overload that takes no offset.
  if (!hasResourceOffset(Dim)) {
    // T Sample(SamplerState s, float3 location, float clamp)
    BuiltinTypeMethodBuilder(*this, "Sample", ReturnType)
        .addParam("Sampler", SamplerStateType)
        .addParam("Location", CoordTy)
        .addParam("Clamp", FloatTy)
        .accessHandleFieldOnResource(PH::_0)
        .callBuiltin("__builtin_hlsl_resource_sample", ReturnType, PH::Handle,
                     PH::LastStmt, PH::_1, PH::_2)
        .returnValue(PH::LastStmt)
        .finalize();

    // Sample uses implicit derivatives to calculate the mip level.
    return addDerivativeAvailability("Sample");
  }

  // T Sample(SamplerState s, float2 location, int2 offset)
  BuiltinTypeMethodBuilder(*this, "Sample", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("Offset", OffsetTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample", ReturnType, PH::Handle,
                   PH::LastStmt, PH::_1, PH::_2)
      .returnValue(PH::LastStmt)
      .finalize();

  // T Sample(SamplerState s, float2 location, int2 offset, float clamp)
  BuiltinTypeMethodBuilder(*this, "Sample", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("Offset", OffsetTy)
      .addParam("Clamp", FloatTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample", ReturnType, PH::Handle,
                   PH::LastStmt, PH::_1, PH::_2, PH::_3)
      .returnValue(PH::LastStmt)
      .finalize();

  // Sample uses implicit derivatives to calculate the mip level.
  return addDerivativeAvailability("Sample");
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addSampleBiasMethods(ResourceDimension Dim,
                                             bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = getHandleElementType();
  QualType SamplerStateType =
      lookupBuiltinType(SemaRef, "SamplerState", Record->getDeclContext());
  uint32_t OffsetSize = getResourceDimensions(Dim);
  uint32_t CoordSize = OffsetSize + (IsArray ? 1 : 0);
  QualType FloatTy = AST.FloatTy;
  QualType CoordTy = getVectorOrScalarType(AST, FloatTy, CoordSize);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // T SampleBias(SamplerState s, float2 location, float bias)
  BuiltinTypeMethodBuilder(*this, "SampleBias", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("Bias", FloatTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_bias", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2)
      .returnValue(PH::LastStmt)
      .finalize();

  // Resources without offsets have a clamp overload that takes no offset.
  if (!hasResourceOffset(Dim)) {
    // T SampleBias(SamplerState s, float3 location, float bias, float clamp)
    BuiltinTypeMethodBuilder(*this, "SampleBias", ReturnType)
        .addParam("Sampler", SamplerStateType)
        .addParam("Location", CoordTy)
        .addParam("Bias", FloatTy)
        .addParam("Clamp", FloatTy)
        .accessHandleFieldOnResource(PH::_0)
        .callBuiltin("__builtin_hlsl_resource_sample_bias", ReturnType,
                     PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3)
        .returnValue(PH::LastStmt)
        .finalize();

    // SampleBias uses implicit derivatives to calculate the mip level.
    return addDerivativeAvailability("SampleBias");
  }

  // T SampleBias(SamplerState s, float2 location, float bias, int2 offset)
  BuiltinTypeMethodBuilder(*this, "SampleBias", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("Bias", FloatTy)
      .addParam("Offset", OffsetTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_bias", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3)
      .returnValue(PH::LastStmt)
      .finalize();

  // T SampleBias(SamplerState s, float2 location, float bias, int2 offset,
  // float clamp)
  BuiltinTypeMethodBuilder(*this, "SampleBias", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("Bias", FloatTy)
      .addParam("Offset", OffsetTy)
      .addParam("Clamp", FloatTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_bias", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3, PH::_4)
      .returnValue(PH::LastStmt)
      .finalize();

  // SampleBias uses implicit derivatives to calculate the mip level.
  return addDerivativeAvailability("SampleBias");
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addSampleGradMethods(ResourceDimension Dim,
                                             bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = getHandleElementType();
  QualType SamplerStateType =
      lookupBuiltinType(SemaRef, "SamplerState", Record->getDeclContext());
  uint32_t OffsetSize = getResourceDimensions(Dim);
  uint32_t CoordSize = OffsetSize + (IsArray ? 1 : 0);
  QualType FloatTy = AST.FloatTy;
  QualType CoordTy = getVectorOrScalarType(AST, FloatTy, CoordSize);
  QualType OffsetFloatTy = getVectorOrScalarType(AST, FloatTy, OffsetSize);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // T SampleGrad(SamplerState s, float2 location, float2 ddx, float2 ddy)
  BuiltinTypeMethodBuilder(*this, "SampleGrad", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("DDX", OffsetFloatTy)
      .addParam("DDY", OffsetFloatTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_grad", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3)
      .returnValue(PH::LastStmt)
      .finalize();

  // Resources without offsets have a clamp overload that takes no offset.
  if (!hasResourceOffset(Dim)) {
    // T SampleGrad(SamplerState s, float3 location, float3 ddx, float3 ddy,
    // float clamp)
    BuiltinTypeMethodBuilder(*this, "SampleGrad", ReturnType)
        .addParam("Sampler", SamplerStateType)
        .addParam("Location", CoordTy)
        .addParam("DDX", OffsetFloatTy)
        .addParam("DDY", OffsetFloatTy)
        .addParam("Clamp", FloatTy)
        .accessHandleFieldOnResource(PH::_0)
        .callBuiltin("__builtin_hlsl_resource_sample_grad", ReturnType,
                     PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3, PH::_4)
        .returnValue(PH::LastStmt)
        .finalize();
    return *this;
  }

  // T SampleGrad(SamplerState s, float2 location, float2 ddx, float2 ddy,
  // int2 offset)
  BuiltinTypeMethodBuilder(*this, "SampleGrad", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("DDX", OffsetFloatTy)
      .addParam("DDY", OffsetFloatTy)
      .addParam("Offset", OffsetTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_grad", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3, PH::_4)
      .returnValue(PH::LastStmt)
      .finalize();

  // T SampleGrad(SamplerState s, float2 location, float2 ddx, float2 ddy,
  // int2 offset, float clamp)
  BuiltinTypeMethodBuilder(*this, "SampleGrad", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("DDX", OffsetFloatTy)
      .addParam("DDY", OffsetFloatTy)
      .addParam("Offset", OffsetTy)
      .addParam("Clamp", FloatTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_grad", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3, PH::_4,
                   PH::_5)
      .returnValue(PH::LastStmt)
      .finalize();

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addSampleLevelMethods(ResourceDimension Dim,
                                              bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = getHandleElementType();
  QualType SamplerStateType =
      lookupBuiltinType(SemaRef, "SamplerState", Record->getDeclContext());
  uint32_t OffsetSize = getResourceDimensions(Dim);
  uint32_t CoordSize = OffsetSize + (IsArray ? 1 : 0);
  QualType FloatTy = AST.FloatTy;
  QualType CoordTy = getVectorOrScalarType(AST, FloatTy, CoordSize);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // T SampleLevel(SamplerState s, float2 location, float lod)
  BuiltinTypeMethodBuilder(*this, "SampleLevel", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("LOD", FloatTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_level", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2)
      .returnValue(PH::LastStmt)
      .finalize();

  // Resources without offsets have no offset overloads.
  if (!hasResourceOffset(Dim))
    return *this;

  // T SampleLevel(SamplerState s, float2 location, float lod, int2 offset)
  BuiltinTypeMethodBuilder(*this, "SampleLevel", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", CoordTy)
      .addParam("LOD", FloatTy)
      .addParam("Offset", OffsetTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_level", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3)
      .returnValue(PH::LastStmt)
      .finalize();

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addSampleCmpMethods(ResourceDimension Dim,
                                            bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = AST.FloatTy;
  QualType SamplerComparisonStateType = lookupBuiltinType(
      SemaRef, "SamplerComparisonState", Record->getDeclContext());
  uint32_t OffsetSize = getResourceDimensions(Dim);
  uint32_t CoordSize = OffsetSize + (IsArray ? 1 : 0);
  QualType FloatTy = AST.FloatTy;
  QualType CoordTy = getVectorOrScalarType(AST, FloatTy, CoordSize);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // T SampleCmp(SamplerComparisonState s, float2 location, float compare_value)
  BuiltinTypeMethodBuilder(*this, "SampleCmp", ReturnType)
      .addParam("Sampler", SamplerComparisonStateType)
      .addParam("Location", CoordTy)
      .addParam("CompareValue", FloatTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_cmp", ReturnType, PH::Handle,
                   PH::LastStmt, PH::_1, PH::_2)
      .returnValue(PH::LastStmt)
      .finalize();

  // Resources without offsets have a clamp overload that takes no offset.
  if (!hasResourceOffset(Dim)) {
    // T SampleCmp(SamplerComparisonState s, float3 location, float
    // compare_value, float clamp)
    BuiltinTypeMethodBuilder(*this, "SampleCmp", ReturnType)
        .addParam("Sampler", SamplerComparisonStateType)
        .addParam("Location", CoordTy)
        .addParam("CompareValue", FloatTy)
        .addParam("Clamp", FloatTy)
        .accessHandleFieldOnResource(PH::_0)
        .callBuiltin("__builtin_hlsl_resource_sample_cmp", ReturnType,
                     PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3)
        .returnValue(PH::LastStmt)
        .finalize();

    // SampleCmp uses implicit derivatives to calculate the mip level.
    return addDerivativeAvailability("SampleCmp");
  }

  // T SampleCmp(SamplerComparisonState s, float2 location, float
  // compare_value, int2 offset)
  BuiltinTypeMethodBuilder(*this, "SampleCmp", ReturnType)
      .addParam("Sampler", SamplerComparisonStateType)
      .addParam("Location", CoordTy)
      .addParam("CompareValue", FloatTy)
      .addParam("Offset", OffsetTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_cmp", ReturnType, PH::Handle,
                   PH::LastStmt, PH::_1, PH::_2, PH::_3)
      .returnValue(PH::LastStmt)
      .finalize();

  // T SampleCmp(SamplerComparisonState s, float2 location, float
  // compare_value, int2 offset, float clamp)
  BuiltinTypeMethodBuilder(*this, "SampleCmp", ReturnType)
      .addParam("Sampler", SamplerComparisonStateType)
      .addParam("Location", CoordTy)
      .addParam("CompareValue", FloatTy)
      .addParam("Offset", OffsetTy)
      .addParam("Clamp", FloatTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_cmp", ReturnType, PH::Handle,
                   PH::LastStmt, PH::_1, PH::_2, PH::_3, PH::_4)
      .returnValue(PH::LastStmt)
      .finalize();

  // SampleCmp uses implicit derivatives to calculate the mip level.
  return addDerivativeAvailability("SampleCmp");
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addSampleCmpLevelZeroMethods(ResourceDimension Dim,
                                                     bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = AST.FloatTy;
  QualType SamplerComparisonStateType = lookupBuiltinType(
      SemaRef, "SamplerComparisonState", Record->getDeclContext());
  uint32_t OffsetSize = getResourceDimensions(Dim);
  uint32_t CoordSize = OffsetSize + (IsArray ? 1 : 0);
  QualType FloatTy = AST.FloatTy;
  QualType CoordTy = getVectorOrScalarType(AST, FloatTy, CoordSize);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // T SampleCmpLevelZero(SamplerComparisonState s, float2 location, float
  // compare_value)
  BuiltinTypeMethodBuilder(*this, "SampleCmpLevelZero", ReturnType)
      .addParam("Sampler", SamplerComparisonStateType)
      .addParam("Location", CoordTy)
      .addParam("CompareValue", FloatTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_cmp_level_zero", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2)
      .returnValue(PH::LastStmt)
      .finalize();

  // Resources without offsets have no offset overloads.
  if (!hasResourceOffset(Dim))
    return *this;

  // T SampleCmpLevelZero(SamplerComparisonState s, float2 location, float
  // compare_value, int2 offset)
  BuiltinTypeMethodBuilder(*this, "SampleCmpLevelZero", ReturnType)
      .addParam("Sampler", SamplerComparisonStateType)
      .addParam("Location", CoordTy)
      .addParam("CompareValue", FloatTy)
      .addParam("Offset", OffsetTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_sample_cmp_level_zero", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1, PH::_2, PH::_3)
      .returnValue(PH::LastStmt)
      .finalize();

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addGetDimensionsMethods(ResourceDimension Dim) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  QualType UIntTy = AST.UnsignedIntTy;

  assert(Dim != ResourceDimension::Unknown);

  QualType FloatTy = AST.FloatTy;
  // Add overloads for uint and float.
  QualType Params[] = {UIntTy, FloatTy};

  for (QualType OutTy : Params) {
    if (Dim == ResourceDimension::Dim2D) {
      StringRef XYName = "__builtin_hlsl_resource_getdimensions_xy";
      StringRef LevelsXYName =
          "__builtin_hlsl_resource_getdimensions_levels_xy";

      if (OutTy == FloatTy) {
        XYName = "__builtin_hlsl_resource_getdimensions_xy_float";
        LevelsXYName = "__builtin_hlsl_resource_getdimensions_levels_xy_float";
      }

      // void GetDimensions(out [uint|float] width, out [uint|float] height)
      BuiltinTypeMethodBuilder(*this, "GetDimensions", AST.VoidTy)
          .addParam("width", OutTy, HLSLParamModifierAttr::Keyword_out)
          .addParam("height", OutTy, HLSLParamModifierAttr::Keyword_out)
          .callBuiltin(XYName, QualType(), PH::Handle, PH::_0, PH::_1)
          .finalize();

      // void GetDimensions(uint mipLevel, out [uint|float] width, out
      // [uint|float] height, out [uint|float] numberOfLevels)
      BuiltinTypeMethodBuilder(*this, "GetDimensions", AST.VoidTy)
          .addParam("mipLevel", UIntTy)
          .addParam("width", OutTy, HLSLParamModifierAttr::Keyword_out)
          .addParam("height", OutTy, HLSLParamModifierAttr::Keyword_out)
          .addParam("numberOfLevels", OutTy, HLSLParamModifierAttr::Keyword_out)
          .callBuiltin(LevelsXYName, QualType(), PH::Handle, PH::_0, PH::_1,
                       PH::_2, PH::_3)
          .finalize();
    }
  }

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addCalculateLodMethods(ResourceDimension Dim) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = AST.FloatTy;
  QualType SamplerStateType =
      lookupBuiltinType(SemaRef, "SamplerState", Record->getDeclContext());
  uint32_t VecSize = getResourceDimensions(Dim);
  QualType FloatTy = AST.FloatTy;
  QualType LocationTy = getVectorOrScalarType(AST, FloatTy, VecSize);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // float CalculateLevelOfDetail(SamplerState s, float2 location)
  BuiltinTypeMethodBuilder(*this, "CalculateLevelOfDetail", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", LocationTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_calculate_lod", ReturnType,
                   PH::Handle, PH::LastStmt, PH::_1)
      .finalize();

  // float CalculateLevelOfDetailUnclamped(SamplerState s, float2 location)
  BuiltinTypeMethodBuilder(*this, "CalculateLevelOfDetailUnclamped", ReturnType)
      .addParam("Sampler", SamplerStateType)
      .addParam("Location", LocationTy)
      .accessHandleFieldOnResource(PH::_0)
      .callBuiltin("__builtin_hlsl_resource_calculate_lod_unclamped",
                   ReturnType, PH::Handle, PH::LastStmt, PH::_1)
      .finalize();

  // Both methods use implicit derivatives to calculate the level of detail.
  addDerivativeAvailability("CalculateLevelOfDetail");
  return addDerivativeAvailability("CalculateLevelOfDetailUnclamped");
}

QualType BuiltinTypeDeclBuilder::getGatherReturnType() {
  ASTContext &AST = SemaRef.getASTContext();
  QualType T = getHandleElementType();
  if (T.isNull())
    return QualType();

  if (const auto *VT = T->getAs<VectorType>())
    T = VT->getElementType();
  else if (const auto *DT = T->getAs<DependentSizedExtVectorType>())
    T = DT->getElementType();

  return AST.getExtVectorType(T, 4);
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addGatherMethods(ResourceDimension Dim, bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = getGatherReturnType();

  QualType SamplerStateType =
      lookupBuiltinType(SemaRef, "SamplerState", Record->getDeclContext());
  uint32_t OffsetSize = getResourceDimensions(Dim);
  uint32_t CoordSize = OffsetSize + (IsArray ? 1 : 0);
  QualType LocationTy = AST.FloatTy;
  QualType CoordTy = getVectorOrScalarType(AST, LocationTy, CoordSize);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // Overloads for Gather, GatherRed, GatherGreen, GatherBlue, GatherAlpha
  struct GatherVariant {
    const char *Name;
    int Component;
  };
  GatherVariant Variants[] = {{"Gather", 0},
                              {"GatherRed", 0},
                              {"GatherGreen", 1},
                              {"GatherBlue", 2},
                              {"GatherAlpha", 3}};

  for (const auto &V : Variants) {
    // ret GatherVariant(SamplerState s, float2 location)
    BuiltinTypeMethodBuilder(*this, V.Name, ReturnType)
        .addParam("Sampler", SamplerStateType)
        .addParam("Location", CoordTy)
        .accessHandleFieldOnResource(PH::_0)
        .callBuiltin("__builtin_hlsl_resource_gather", ReturnType, PH::Handle,
                     PH::LastStmt, PH::_1,
                     getConstantUnsignedIntExpr(V.Component))
        .finalize();

    // Resources without offsets have no offset overloads.
    if (!hasResourceOffset(Dim))
      continue;

    // ret GatherVariant(SamplerState s, float2 location, int2 offset)
    BuiltinTypeMethodBuilder(*this, V.Name, ReturnType)
        .addParam("Sampler", SamplerStateType)
        .addParam("Location", CoordTy)
        .addParam("Offset", OffsetTy)
        .accessHandleFieldOnResource(PH::_0)
        .callBuiltin("__builtin_hlsl_resource_gather", ReturnType, PH::Handle,
                     PH::LastStmt, PH::_1,
                     getConstantUnsignedIntExpr(V.Component), PH::_2)
        .finalize();
  }

  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addGatherCmpMethods(ResourceDimension Dim,
                                            bool IsArray) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = Record->getASTContext();
  QualType ReturnType = AST.getExtVectorType(AST.FloatTy, 4);

  QualType SamplerComparisonStateType = lookupBuiltinType(
      SemaRef, "SamplerComparisonState", Record->getDeclContext());
  uint32_t OffsetSize = getResourceDimensions(Dim);
  uint32_t CoordSize = OffsetSize + (IsArray ? 1 : 0);
  QualType FloatTy = AST.FloatTy;
  QualType CoordTy = getVectorOrScalarType(AST, FloatTy, CoordSize);
  QualType IntTy = AST.IntTy;
  QualType OffsetTy = getVectorOrScalarType(AST, IntTy, OffsetSize);
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // Overloads for GatherCmp, GatherCmpRed, GatherCmpGreen, GatherCmpBlue,
  // GatherCmpAlpha
  struct GatherVariant {
    const char *Name;
    int Component;
  };
  GatherVariant Variants[] = {{"GatherCmp", 0},
                              {"GatherCmpRed", 0},
                              {"GatherCmpGreen", 1},
                              {"GatherCmpBlue", 2},
                              {"GatherCmpAlpha", 3}};

  for (const auto &V : Variants) {
    // ret GatherCmpVariant(SamplerComparisonState s, float2 location, float
    // compare_value)
    BuiltinTypeMethodBuilder(*this, V.Name, ReturnType)
        .addParam("Sampler", SamplerComparisonStateType)
        .addParam("Location", CoordTy)
        .addParam("CompareValue", FloatTy)
        .accessHandleFieldOnResource(PH::_0)
        .callBuiltin("__builtin_hlsl_resource_gather_cmp", ReturnType,
                     PH::Handle, PH::LastStmt, PH::_1, PH::_2,
                     getConstantUnsignedIntExpr(V.Component))
        .finalize();

    // Resources without offsets have no offset overloads.
    if (!hasResourceOffset(Dim))
      continue;

    // ret GatherCmpVariant(SamplerComparisonState s, float2 location, float
    // compare_value, int2 offset)
    BuiltinTypeMethodBuilder(*this, V.Name, ReturnType)
        .addParam("Sampler", SamplerComparisonStateType)
        .addParam("Location", CoordTy)
        .addParam("CompareValue", FloatTy)
        .addParam("Offset", OffsetTy)
        .accessHandleFieldOnResource(PH::_0)
        .callBuiltin("__builtin_hlsl_resource_gather_cmp", ReturnType,
                     PH::Handle, PH::LastStmt, PH::_1, PH::_2,
                     getConstantUnsignedIntExpr(V.Component), PH::_3)
        .finalize();
  }

  return *this;
}

FieldDecl *BuiltinTypeDeclBuilder::getResourceHandleField() const {
  auto I = Fields.find("__handle");
  assert(I != Fields.end() &&
         (I->second->getType()->isHLSLAttributedResourceType() ||
          I->second->getType()->isHLSLRayQueryType()) &&
         "record does not have resource handle field");
  return I->second;
}

FieldDecl *BuiltinTypeDeclBuilder::getResourceCounterHandleField() const {
  auto I = Fields.find("__counter_handle");
  if (I == Fields.end() ||
      !I->second->getType()->isHLSLAttributedResourceType())
    return nullptr;
  return I->second;
}

QualType BuiltinTypeDeclBuilder::getFirstTemplateTypeParam() {
  assert(Template && "record it not a template");
  if (const auto *TTD = dyn_cast<TemplateTypeParmDecl>(
          Template->getTemplateParameters()->getParam(0))) {
    return QualType(TTD->getTypeForDecl(), 0);
  }
  return QualType();
}

QualType BuiltinTypeDeclBuilder::getHandleElementType() {
  if (Template)
    return getFirstTemplateTypeParam();

  if (auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(Record)) {
    const auto &Args = Spec->getTemplateArgs();
    if (Args.size() > 0 && Args[0].getKind() == TemplateArgument::Type)
      return Args[0].getAsType();
  }

  // TODO: Should we default to VoidTy? Using `i8` is arguably ambiguous.
  return SemaRef.getASTContext().Char8Ty;
}

HLSLAttributedResourceType::Attributes
BuiltinTypeDeclBuilder::getResourceAttrs() const {
  QualType HandleType = getResourceHandleField()->getType();
  return cast<HLSLAttributedResourceType>(HandleType)->getAttrs();
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::completeDefinition() {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  assert(Record->isBeingDefined() &&
         "Definition must be started before completing it.");

  Record->completeDefinition();
  Record->setIsHLSLBuiltinRecord(true);
  return *this;
}

Expr *BuiltinTypeDeclBuilder::getConstantIntExpr(int value) {
  ASTContext &AST = SemaRef.getASTContext();
  return IntegerLiteral::Create(
      AST, llvm::APInt(AST.getTypeSize(AST.IntTy), value, true), AST.IntTy,
      SourceLocation());
}

Expr *BuiltinTypeDeclBuilder::getConstantUnsignedIntExpr(unsigned value) {
  ASTContext &AST = SemaRef.getASTContext();
  return IntegerLiteral::Create(
      AST, llvm::APInt(AST.getTypeSize(AST.UnsignedIntTy), value),
      AST.UnsignedIntTy, SourceLocation());
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addSimpleTemplateParams(ArrayRef<StringRef> Names,
                                                ConceptDecl *CD) {
  return addSimpleTemplateParams(Names, {}, CD);
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addSimpleTemplateParams(ArrayRef<StringRef> Names,
                                                ArrayRef<QualType> DefaultTypes,
                                                ConceptDecl *CD) {
  if (Record->isCompleteDefinition()) {
    assert(Template && "existing record it not a template");
    assert(Template->getTemplateParameters()->size() == Names.size() &&
           "template param count mismatch");
    return *this;
  }

  assert((DefaultTypes.empty() || DefaultTypes.size() == Names.size()) &&
         "template default argument count mismatch");

  TemplateParameterListBuilder Builder = TemplateParameterListBuilder(*this);
  for (unsigned i = 0; i < Names.size(); ++i) {
    QualType DefaultTy = DefaultTypes.empty() ? QualType() : DefaultTypes[i];
    Builder.addTypeParameter(Names[i], DefaultTy);
  }
  return Builder.finalizeTemplateArgs(CD);
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addMSTextureTemplateParams(
    StringRef ElementName, StringRef SampleCountName, ConceptDecl *CD) {
  if (Record->isCompleteDefinition()) {
    assert(Template && "existing record it not a template");
    assert(Template->getTemplateParameters()->size() == 2 &&
           "template param count mismatch");
    return *this;
  }

  ASTContext &AST = SemaRef.getASTContext();
  TemplateParameterListBuilder Builder = TemplateParameterListBuilder(*this);
  // No default element type (`Texture2DMS` and `Texture2DMS<>` are errors).
  // A sample count of 0 means the count comes from the bound resource rather
  // than denoting zero samples.
  Builder.addTypeParameter(ElementName);
  Builder.addNonTypeParameter(SampleCountName, AST.IntTy,
                              getConstantIntExpr(0));
  return Builder.finalizeTemplateArgs(CD);
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addIncrementCounterMethod() {
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  QualType UnsignedIntTy = SemaRef.getASTContext().UnsignedIntTy;
  return BuiltinTypeMethodBuilder(*this, "IncrementCounter", UnsignedIntTy)
      .callBuiltin("__builtin_hlsl_buffer_update_counter", UnsignedIntTy,
                   PH::CounterHandle, getConstantIntExpr(1))
      .finalize();
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addDecrementCounterMethod() {
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  QualType UnsignedIntTy = SemaRef.getASTContext().UnsignedIntTy;
  return BuiltinTypeMethodBuilder(*this, "DecrementCounter", UnsignedIntTy)
      .callBuiltin("__builtin_hlsl_buffer_update_counter", UnsignedIntTy,
                   PH::CounterHandle, getConstantIntExpr(-1))
      .finalize();
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addLoadWithStatusFunction(DeclarationName &Name,
                                                  QualType ReturnTy) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  bool NeedsTypedBuiltin = !ReturnTy.isNull();

  // The empty QualType is a placeholder. The actual return type is set below.
  // All load methods will be const.
  BuiltinTypeMethodBuilder MMB(*this, Name, QualType(), true);

  if (!NeedsTypedBuiltin)
    ReturnTy = getHandleElementType();
  if (ReturnTy == AST.DependentTy)
    ReturnTy = MMB.addTemplateTypeParam("element_type");
  MMB.ReturnTy = ReturnTy;

  MMB.addParam("Index", AST.UnsignedIntTy)
      .addParam("Status", AST.UnsignedIntTy,
                HLSLParamModifierAttr::Keyword_out);

  if (NeedsTypedBuiltin)
    MMB.callBuiltin("__builtin_hlsl_resource_load_with_status_typed", ReturnTy,
                    PH::Handle, PH::_0, PH::_1, ReturnTy);
  else
    MMB.callBuiltin("__builtin_hlsl_resource_load_with_status", ReturnTy,
                    PH::Handle, PH::_0, PH::_1);

  return MMB.finalize();
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addHandleAccessFunction(
    DeclarationName &Name, bool IsConstReturn, bool IsRef, QualType IndexTy,
    QualType ElemTy, bool TransposeResult) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  bool NeedsTypedBuiltin = !ElemTy.isNull();

  // The empty QualType is a placeholder. The actual return type is set below.
  // All access methods are const; none of them rebind the resource handle.
  BuiltinTypeMethodBuilder MMB(*this, Name, QualType(), true);

  if (!NeedsTypedBuiltin)
    ElemTy = getHandleElementType();
  if (ElemTy == AST.DependentTy)
    ElemTy = MMB.addTemplateTypeParam("element_type");
  QualType AddrSpaceElemTy =
      AST.getAddrSpaceQualType(ElemTy, LangAS::hlsl_device);
  QualType ElemPtrTy = AST.getPointerType(AddrSpaceElemTy);
  QualType ReturnTy;

  if (IsRef) {
    ReturnTy = AddrSpaceElemTy;
    if (IsConstReturn)
      ReturnTy.addConst();
    ReturnTy = AST.getLValueReferenceType(ReturnTy);
  } else {
    assert(!IsConstReturn && "There shouldn't be any resource methods with a "
                             "const ref return value");
    ReturnTy = ElemTy;
  }
  MMB.ReturnTy = ReturnTy;

  MMB.addParam("Index", IndexTy);

  if (NeedsTypedBuiltin)
    MMB.callBuiltin("__builtin_hlsl_resource_getpointer_typed", ElemPtrTy,
                    PH::Handle, PH::_0, ElemTy);
  else
    MMB.callBuiltin("__builtin_hlsl_resource_getpointer", ElemPtrTy, PH::Handle,
                    PH::_0);

  MMB.dereference(PH::LastStmt);
  if (TransposeResult)
    MMB.callBuiltin("__builtin_hlsl_transpose_if_memory_is_row_major", ElemTy,
                    PH::LastStmt, getConstantIntExpr(1));
  return MMB.finalize();
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addStoreFunction(DeclarationName &Name, bool IsConst,
                                         QualType ValueTy, bool TransposeArg) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  BuiltinTypeMethodBuilder MMB(*this, Name, AST.VoidTy, IsConst);

  if (ValueTy == AST.DependentTy)
    ValueTy = MMB.addTemplateTypeParam("element_type");
  QualType AddrSpaceElemTy =
      AST.getAddrSpaceQualType(ValueTy, LangAS::hlsl_device);
  QualType ElemPtrTy = AST.getPointerType(AddrSpaceElemTy);

  MMB.addParam("Index", AST.UnsignedIntTy).addParam("Value", ValueTy);
  if (TransposeArg)
    MMB.callBuiltin("__builtin_hlsl_transpose_if_memory_is_row_major", ValueTy,
                    PH::_1, getConstantIntExpr(0));
  MMB.callBuiltin("__builtin_hlsl_resource_getpointer_typed", ElemPtrTy,
                  PH::Handle, PH::_0, ValueTy)
      .dereference(PH::LastStmt)
      .assign(PH::LastStmt, TransposeArg ? PH::LastStmt : PH::_1);
  return MMB.finalize();
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addByteAddressBufferInterlockedMethod(
    StringRef MethodName, QualType ValueTy, StringRef BuiltinName,
    bool RequiresOriginalValue) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  // Interlocked atomics operate on a typed slot in the buffer. Compose
  // `resource_getpointer_typed` with the scalar `__builtin_hlsl_interlocked_*`
  // builtin so backend lowering (DXIL and SPIR-V) can pattern-match a
  // resource-pointer atomicrmw.
  QualType AddrSpaceElemTy =
      AST.getAddrSpaceQualType(ValueTy, LangAS::hlsl_device);
  QualType ElemPtrTy = AST.getPointerType(AddrSpaceElemTy);

  auto BuildOverload = [&](bool WithOriginalValue) {
    BuiltinTypeMethodBuilder MMB(*this, MethodName, AST.VoidTy);
    MMB.addParam("Offset", AST.UnsignedIntTy).addParam("Value", ValueTy);
    if (WithOriginalValue)
      MMB.addParam("OriginalValue", ValueTy,
                   HLSLParamModifierAttr::Keyword_out);
    MMB.callBuiltin("__builtin_hlsl_resource_getpointer_typed", ElemPtrTy,
                    PH::Handle, PH::_0, ValueTy)
        .dereference(PH::LastStmt);
    if (WithOriginalValue)
      MMB.callBuiltin(BuiltinName, AST.VoidTy, PH::LastStmt, PH::_1, PH::_2);
    else
      MMB.callBuiltin(BuiltinName, AST.VoidTy, PH::LastStmt, PH::_1);
    MMB.finalize();
  };

  if (!RequiresOriginalValue)
    BuildOverload(/*WithOriginalValue=*/false);
  BuildOverload(/*WithOriginalValue=*/true);
  return *this;
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addByteAddressBufferInterlockedCompareMethod(
    StringRef MethodName, QualType ValueTy, StringRef BuiltinName,
    bool WithOriginalValue) {
  assert(!Record->isCompleteDefinition() && "record is already complete");
  ASTContext &AST = SemaRef.getASTContext();
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;

  QualType AddrSpaceElemTy =
      AST.getAddrSpaceQualType(ValueTy, LangAS::hlsl_device);
  QualType ElemPtrTy = AST.getPointerType(AddrSpaceElemTy);

  BuiltinTypeMethodBuilder MMB(*this, MethodName, AST.VoidTy);
  MMB.addParam("Offset", AST.UnsignedIntTy)
      .addParam("CompareValue", ValueTy)
      .addParam("Value", ValueTy);
  if (WithOriginalValue)
    MMB.addParam("OriginalValue", ValueTy, HLSLParamModifierAttr::Keyword_out);
  MMB.callBuiltin("__builtin_hlsl_resource_getpointer_typed", ElemPtrTy,
                  PH::Handle, PH::_0, ValueTy)
      .dereference(PH::LastStmt);
  if (WithOriginalValue)
    MMB.callBuiltin(BuiltinName, AST.VoidTy, PH::LastStmt, PH::_1, PH::_2,
                    PH::_3);
  else
    MMB.callBuiltin(BuiltinName, AST.VoidTy, PH::LastStmt, PH::_1, PH::_2);
  MMB.finalize();
  return *this;
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addAppendMethod() {
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  QualType ElemTy = getHandleElementType();
  QualType AddrSpaceElemTy =
      AST.getAddrSpaceQualType(ElemTy, LangAS::hlsl_device);
  return BuiltinTypeMethodBuilder(*this, "Append", AST.VoidTy)
      .addParam("value", ElemTy)
      .callBuiltin("__builtin_hlsl_buffer_update_counter", AST.UnsignedIntTy,
                   PH::CounterHandle, getConstantIntExpr(1))
      .callBuiltin("__builtin_hlsl_resource_getpointer",
                   AST.getPointerType(AddrSpaceElemTy), PH::Handle,
                   PH::LastStmt)
      .dereference(PH::LastStmt)
      .assign(PH::LastStmt, PH::_0)
      .finalize();
}

BuiltinTypeDeclBuilder &BuiltinTypeDeclBuilder::addConsumeMethod() {
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  QualType ElemTy = getHandleElementType();
  QualType AddrSpaceElemTy =
      AST.getAddrSpaceQualType(ElemTy, LangAS::hlsl_device);
  return BuiltinTypeMethodBuilder(*this, "Consume", ElemTy)
      .callBuiltin("__builtin_hlsl_buffer_update_counter", AST.UnsignedIntTy,
                   PH::CounterHandle, getConstantIntExpr(-1))
      .callBuiltin("__builtin_hlsl_resource_getpointer",
                   AST.getPointerType(AddrSpaceElemTy), PH::Handle,
                   PH::LastStmt)
      .dereference(PH::LastStmt)
      .finalize();
}

BuiltinTypeDeclBuilder &
BuiltinTypeDeclBuilder::addGetDimensionsMethodForBuffer() {
  using PH = BuiltinTypeMethodBuilder::PlaceHolder;
  ASTContext &AST = SemaRef.getASTContext();
  QualType UIntTy = AST.UnsignedIntTy;

  QualType HandleTy = getResourceHandleField()->getType();
  auto *AttrResTy = cast<HLSLAttributedResourceType>(HandleTy.getTypePtr());

  // Structured buffers except {RW}ByteAddressBuffer have overload
  // GetDimensions(out uint numStructs, out uint stride).
  if (AttrResTy->getAttrs().RawBuffer &&
      AttrResTy->getContainedType() != AST.Char8Ty) {
    return BuiltinTypeMethodBuilder(*this, "GetDimensions", AST.VoidTy)
        .addParam("numStructs", UIntTy, HLSLParamModifierAttr::Keyword_out)
        .addParam("stride", UIntTy, HLSLParamModifierAttr::Keyword_out)
        .callBuiltin("__builtin_hlsl_resource_getdimensions_x", QualType(),
                     PH::Handle, PH::_0)
        .callBuiltin("__builtin_hlsl_resource_getstride", QualType(),
                     PH::Handle, PH::_1)
        .finalize();
  }

  // Typed buffers and {RW}ByteAddressBuffer have overload
  // GetDimensions(out uint dim).
  return BuiltinTypeMethodBuilder(*this, "GetDimensions", AST.VoidTy)
      .addParam("dim", UIntTy, HLSLParamModifierAttr::Keyword_out)
      .callBuiltin("__builtin_hlsl_resource_getdimensions_x", QualType(),
                   PH::Handle, PH::_0)
      .finalize();
}

} // namespace hlsl
} // namespace clang
