//===--- SemaSafeCxxTypes.cpp - Tuples, arrays and slices -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements semantic analysis for the tuples, arrays, slices and
// string constants of Safe C++.
//
//===----------------------------------------------------------------------===//

#include "SafeCxxSemaUtils.h"
#include "TreeTransform.h"
#include "TypeLocBuilder.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Sema/EnterExpressionEvaluationContext.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/Template.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/ConvertUTF.h"

using namespace clang;
using namespace clang::safecxx;

/// The implicit declarations of the allocation functions are attached to the
/// global module in the same way. Specializations of the shared template are
/// then the same types everywhere.
void Sema::attachSafeCxxImplicitTemplateToGlobalModule(ClassTemplateDecl *TD) {
  Module *Current = getCurrentModule();
  if (!getLangOpts().CPlusPlusModules || !Current ||
      Current->isExplicitGlobalModule())
    return;
  // Inside a linkage-specification the current module is already a fragment of
  // the global module.
  Module *GMF = Current;
  if (!Current->isImplicitGlobalModule()) {
    GMF = PushGlobalModuleFragment(SourceLocation());
    PopGlobalModuleFragment();
  }
  for (Decl *D :
       {static_cast<Decl *>(TD), static_cast<Decl *>(TD->getTemplatedDecl())}) {
    D->setModuleOwnershipKind(Decl::ModuleOwnershipKind::ReachableWhenImported);
    D->setLocalOwningModule(GMF);
  }
}

//===----------------------------------------------------------------------===//
// Tuples
//===----------------------------------------------------------------------===//

ClassTemplateDecl *Sema::getSafeCxxTupleTemplate() {
  if (SafeCxxTupleTemplate)
    return SafeCxxTupleTemplate;

  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  IdentifierInfo *II = &Context.Idents.get(SafeCxxTupleTemplateName);
  for (NamedDecl *D : TU->lookup(II))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D); isSafeCxxTupleTemplate(TD))
      return SafeCxxTupleTemplate = TD;

  // template <class... Ts> struct __safecxx_tuple {};
  auto *Param = TemplateTypeParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, /*P=*/0,
      &Context.Idents.get("Ts"), /*Typename=*/false, /*ParameterPack=*/true);
  Param->setImplicit();
  auto *Params = TemplateParameterList::Create(
      Context, SourceLocation(), SourceLocation(), {Param}, SourceLocation(),
      /*RequiresClause=*/nullptr);
  auto *Pattern = CXXRecordDecl::Create(Context, TagTypeKind::Struct, TU,
                                        SourceLocation(), SourceLocation(), II);
  Pattern->setImplicit();
  auto *TD = ClassTemplateDecl::Create(Context, TU, SourceLocation(),
                                       DeclarationName(II), Params, Pattern);
  TD->setImplicit();
  Pattern->setDescribedClassTemplate(TD);
  // The pattern has no members: instantiating a specialization gives it the
  // fields its arguments call for (BuildSafeCxxTupleFields).
  Pattern->startDefinition();
  Pattern->completeDefinition();
  attachSafeCxxImplicitTemplateToGlobalModule(TD);
  TU->addDecl(TD);
  return SafeCxxTupleTemplate = TD;
}

TypeResult Sema::ActOnSafeCxxTupleType(SourceLocation LParenLoc,
                                       ArrayRef<ParsedType> Elements,
                                       SourceLocation RParenLoc) {
  TemplateArgumentListInfo Args(LParenLoc, RParenLoc);
  for (ParsedType Element : Elements) {
    TypeSourceInfo *TSI = nullptr;
    QualType T = GetTypeFromParser(Element, &TSI);
    if (T.isNull())
      return true;
    if (!TSI)
      TSI = Context.getTrivialTypeSourceInfo(T, LParenLoc);
    Args.addArgument(TemplateArgumentLoc(TemplateArgument(T), TSI));
  }

  ClassTemplateDecl *TD = getSafeCxxTupleTemplate();
  QualType Tuple = CheckTemplateIdType(ElaboratedTypeKeyword::None,
                                       TemplateName(TD), LParenLoc, Args,
                                       /*Scope=*/nullptr,
                                       /*ForNestedNameSpecifier=*/false);
  if (Tuple.isNull())
    return true;

  TypeLocBuilder TLB;
  TLB.push<TemplateSpecializationTypeLoc>(Tuple).set(
      SourceLocation(), NestedNameSpecifierLoc(), SourceLocation(), LParenLoc,
      Args);
  return CreateParsedType(Tuple, TLB.getTypeSourceInfo(Context, Tuple));
}

ExprResult Sema::ActOnSafeCxxTupleExpr(SourceLocation LParenLoc,
                                       MultiExprArg Elements,
                                       SourceLocation RParenLoc) {
  // An element's type is the type it would have as a by-value 'auto'
  // variable: references, cv-qualifiers, arrays and functions decay.
  auto Decay = [&](QualType T, SourceLocation Loc) {
    if (T->isDependentType())
      return BuildUnaryTransformType(T, UnaryTransformType::Decay, Loc);
    return BuiltinDecay(T, Loc);
  };

  TemplateArgumentListInfo Args(LParenLoc, RParenLoc);
  for (Expr *&E : Elements) {
    if (E->hasPlaceholderType()) {
      ExprResult R = CheckPlaceholderExpr(E);
      if (R.isInvalid())
        return ExprError();
      E = R.get();
    }
    QualType T;
    if (auto *PE = dyn_cast<PackExpansionExpr>(E)) {
      // A dependent pattern such as 'rel args' may have a type that no longer
      // names the pack; its element type is then 'decltype' of the pattern.
      Expr *Pattern = PE->getPattern();
      QualType PatternTy = Pattern->getType();
      if (!PatternTy->containsUnexpandedParameterPack())
        PatternTy = BuildDecltypeType(Pattern, /*AsUnevaluated=*/false);
      if (PatternTy.isNull())
        return ExprError();
      T = Context.getPackExpansionType(Decay(PatternTy, E->getBeginLoc()),
                                       PE->getNumExpansions());
    } else
      T = Decay(E->getType(), E->getBeginLoc());
    if (T.isNull())
      return ExprError();
    if (T->isVoidType()) {
      Diag(E->getBeginLoc(), diag::err_safecxx_tuple_void_operand)
          << T << E->getSourceRange();
      Diag(LParenLoc, diag::note_safecxx_tuple_comma_operator);
      return ExprError();
    }
    Args.addArgument(TemplateArgumentLoc(
        TemplateArgument(T),
        Context.getTrivialTypeSourceInfo(T, E->getBeginLoc())));
  }

  QualType Tuple = CheckTemplateIdType(
      ElaboratedTypeKeyword::None, TemplateName(getSafeCxxTupleTemplate()),
      LParenLoc, Args, /*Scope=*/nullptr, /*ForNestedNameSpecifier=*/false);
  if (Tuple.isNull())
    return ExprError();
  TypeLocBuilder TLB;
  TLB.push<TemplateSpecializationTypeLoc>(Tuple).set(
      SourceLocation(), NestedNameSpecifierLoc(), SourceLocation(), LParenLoc,
      Args);
  TypeSourceInfo *TSI = TLB.getTypeSourceInfo(Context, Tuple);

  // The braces of the init list are the parentheses, which marks this as a
  // tuple expression (getSafeCxxTupleExprElements).
  ExprResult Init = ActOnInitList(LParenLoc, Elements, RParenLoc);
  if (Init.isInvalid())
    return ExprError();
  Expr *InitExpr = Init.get();
  return BuildCXXTypeConstructExpr(TSI, LParenLoc, InitExpr, RParenLoc,
                                   /*ListInitialization=*/true);
}

void Sema::BuildSafeCxxTupleFields(ClassTemplateSpecializationDecl *Tuple,
                                   SourceLocation PointOfInstantiation,
                                   SmallVectorImpl<Decl *> &Fields) {
  const TemplateArgumentList &Args = Tuple->getTemplateArgs();
  assert(Args.size() == 1 && Args[0].getKind() == TemplateArgument::Pack &&
         "a tuple's argument is its pack of element types");
  SourceLocation Loc = PointOfInstantiation;
  unsigned Index = 0;
  for (const TemplateArgument &Arg : Args[0].pack_elements()) {
    QualType T = Arg.getAsType();
    unsigned I = Index++;
    bool Invalid = false;
    if (T->isVoidType() || T->isFunctionType()) {
      Diag(Loc, diag::err_safecxx_tuple_element_type)
          << I << (T->isVoidType() ? 0 : 1) << T;
      Invalid = true;
    } else if (!T->isReferenceType()) {
      Invalid = RequireCompleteType(
                    Loc, T, diag::err_safecxx_tuple_element_incomplete, I) ||
                RequireNonAbstractType(
                    Loc, T, diag::err_safecxx_tuple_element_abstract, I);
    }

    // The type records the template argument it is, as in a class template
    // that is written out, so that the lifetimes of the field are found among
    // those of the tuple. Pack indices count from the last element.
    QualType FieldType = Context.getSubstTemplateTypeParmType(
        T, Tuple, /*Index=*/0, Args[0].pack_size() - 1 - I, /*Final=*/false);
    auto *Field = FieldDecl::Create(
        Context, Tuple, Loc, Loc, &Context.Idents.get(llvm::utostr(I)),
        FieldType, Context.getTrivialTypeSourceInfo(FieldType, Loc),
        /*BW=*/nullptr,
        /*Mutable=*/false, ICIS_NoInit);
    Field->setAccess(AS_public);
    // An empty element takes no space, as with Circle's
    // [[circle::no_unique_address_any]]. Non-empty elements don't reuse each
    // other's tail padding, which matches Circle's layout too, so the
    // attribute is only on empty ones. (Circle also overlaps two empty
    // elements of the same type; the C++ object model doesn't allow it.)
    if (const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
        !Invalid && RD && RD->hasDefinition() && RD->isEmpty())
      Field->addAttr(NoUniqueAddressAttr::CreateImplicit(Context));
    if (Invalid) {
      Field->setInvalidDecl();
      Tuple->setInvalidDecl();
    }
    Tuple->addDecl(Field);
    Fields.push_back(Field);
  }
}

//===----------------------------------------------------------------------===//
// Tuple and array slices
//===----------------------------------------------------------------------===//

namespace {
/// What a slice 'base.[b:e]' selects from: a tuple, whose elements are
/// fields, or an array (builtin or '[T; N]'), whose elements are subscripts.
struct SafeCxxSliceable {
  bool IsArray;
  uint64_t Size;
};
} // namespace

static std::optional<SafeCxxSliceable> getSafeCxxSliceable(ASTContext &Ctx,
                                                           QualType T) {
  T = T.getNonReferenceType();
  if (const ConstantArrayType *CAT = Ctx.getAsConstantArrayType(T))
    return SafeCxxSliceable{true, CAT->getZExtSize()};
  const auto *Spec = dyn_cast_if_present<ClassTemplateSpecializationDecl>(
      T->getAsCXXRecordDecl());
  if (!Spec)
    return std::nullopt;
  const TemplateArgumentList &Args = Spec->getTemplateArgs();
  if (isSafeCxxTupleRecord(Spec))
    return SafeCxxSliceable{false, Args[0].pack_size()};
  if (isSafeCxxArrayRecord(Spec))
    return SafeCxxSliceable{true, Args[1].getAsIntegral().getZExtValue()};
  return std::nullopt;
}

/// The elements [First, First + Count) that the bounds \p Begin and \p End
/// select from the non-dependent \p Base. Returns true after diagnosing an
/// invalid slice.
static bool getSafeCxxSliceRange(Sema &S, Expr *Base, Expr *Begin, Expr *End,
                                 uint64_t &First, uint64_t &Count) {
  std::optional<SafeCxxSliceable> Sliceable =
      getSafeCxxSliceable(S.Context, Base->getType());
  if (!Sliceable) {
    S.Diag(Base->getExprLoc(), diag::err_safecxx_slice_base_type)
        << Base->getType() << Base->getSourceRange();
    return true;
  }
  int64_t Size = Sliceable->Size;
  // A bound counts from the front, or if negative from one past the end.
  auto Evaluate = [&](Expr *E, int64_t Default, int64_t &Out) {
    if (!E) {
      Out = Default;
      return false;
    }
    llvm::APSInt Value;
    if (S.VerifyIntegerConstantExpression(E, &Value).isInvalid())
      return true;
    std::optional<int64_t> V = Value.trySExtValue();
    if (Value.isUnsigned() && Value.isNegative())
      V = std::nullopt;
    if (V && *V < 0)
      *V += Size + 1;
    if (!V || *V < 0 || *V > Size) {
      S.Diag(E->getExprLoc(), diag::err_safecxx_slice_bound_range)
          << toString(Value, 10) << Sliceable->IsArray << Size
          << E->getSourceRange();
      return true;
    }
    Out = *V;
    return false;
  };
  int64_t B, E;
  if (Evaluate(Begin, 0, B) || Evaluate(End, Size, E))
    return true;
  if (B > E) {
    // An omitted bound can't be out of order: 0 and the size are the limits.
    S.Diag(Begin->getExprLoc(), diag::err_safecxx_slice_bounds_order)
        << B << E << Begin->getSourceRange() << End->getSourceRange();
    return true;
  }
  First = B;
  Count = E - B;
  return false;
}

ExprResult Sema::BuildSafeCxxSlice(Expr *Base, SourceLocation PeriodLoc,
                                   Expr *Begin, Expr *End,
                                   SourceLocation RBracketLoc) {
  if (Base->hasPlaceholderType()) {
    ExprResult R = CheckPlaceholderExpr(Base);
    if (R.isInvalid())
      return ExprError();
    Base = R.get();
  }
  // The slice is the pack; packs inside its base would have to be expanded
  // along with it.
  if (Base->containsUnexpandedParameterPack()) {
    Diag(Base->getExprLoc(), diag::err_safecxx_slice_base_pack)
        << Base->getSourceRange();
    return ExprError();
  }
  for (Expr **Bound : {&Begin, &End}) {
    if (!*Bound || (*Bound)->isValueDependent())
      continue;
    ExprResult R = VerifyIntegerConstantExpression(*Bound, /*Result=*/nullptr);
    if (R.isInvalid())
      return ExprError();
    *Bound = R.get();
  }

  if (!Base->isTypeDependent()) {
    std::optional<SafeCxxSliceable> Sliceable =
        getSafeCxxSliceable(Context, Base->getType());
    if (!Sliceable) {
      Diag(Base->getExprLoc(), diag::err_safecxx_slice_base_type)
          << Base->getType() << Base->getSourceRange();
      return ExprError();
    }
    // Each element names the base again, so it must be an object, not a
    // value to be computed once per element.
    if (Base->isPRValue()) {
      Diag(Base->getExprLoc(), diag::err_safecxx_slice_base_prvalue)
          << Sliceable->IsArray << Base->getSourceRange();
      return ExprError();
    }
    uint64_t First, Count;
    if ((!Begin || !Begin->isValueDependent()) &&
        (!End || !End->isValueDependent()) &&
        getSafeCxxSliceRange(*this, Base, Begin, End, First, Count))
      return ExprError();
  }
  return new (Context)
      SafeCxxSliceExpr(Context, Base, PeriodLoc, Begin, End, RBracketLoc);
}

ExprResult Sema::BuildSafeCxxSliceElement(Expr *Base, Expr *Begin, Expr *End,
                                          unsigned Index, SourceLocation Loc) {
  uint64_t First, Count;
  if (getSafeCxxSliceRange(*this, Base, Begin, End, First, Count))
    return ExprError();
  assert(Index < Count && "slice element out of range");
  uint64_t Element = First + Index;

  if (getSafeCxxSliceable(Context, Base->getType())->IsArray) {
    Expr *Subscript = IntegerLiteral::Create(
        Context,
        llvm::APInt(Context.getTypeSize(Context.getSizeType()), Element),
        Context.getSizeType(), Loc);
    return ActOnArraySubscriptExpr(/*S=*/nullptr, Base, Loc, Subscript, Loc);
  }

  // A tuple's element is its field named by the index.
  CXXScopeSpec SS;
  DeclarationNameInfo NameInfo(&Context.Idents.get(llvm::utostr(Element)), Loc);
  return BuildMemberReferenceExpr(Base, Base->getType(), Loc, /*IsArrow=*/false,
                                  SS, SourceLocation(),
                                  /*FirstQualifierInScope=*/nullptr, NameInfo,
                                  /*TemplateArgs=*/nullptr, /*S=*/nullptr);
}

bool Sema::getSafeCxxSliceSize(
    const SafeCxxSliceExpr *E,
    const MultiLevelTemplateArgumentList &TemplateArgs, UnsignedOrNone &Size) {
  Size = std::nullopt;
  Expr *Base = E->getBase(), *Begin = E->getBegin(), *End = E->getEnd();
  // The size depends only on the base's type and the bounds, so substitute
  // into those; the elements are built when the pattern is transformed.
  if (TemplateArgs.getNumLevels()) {
    ExprResult R = SubstExpr(Base, TemplateArgs);
    if (R.isInvalid())
      return true;
    Base = R.get();
    EnterExpressionEvaluationContext ConstantEvaluated(
        *this, ExpressionEvaluationContext::ConstantEvaluated);
    for (Expr **Bound : {&Begin, &End}) {
      if (!*Bound)
        continue;
      R = SubstExpr(*Bound, TemplateArgs);
      if (R.isInvalid())
        return true;
      *Bound = R.get();
    }
  }
  if (Base->isTypeDependent() || (Begin && Begin->isValueDependent()) ||
      (End && End->isValueDependent()))
    return false;
  uint64_t First, Count;
  if (getSafeCxxSliceRange(*this, Base, Begin, End, First, Count))
    return true;
  Size = Count;
  return false;
}

bool Sema::hasOnlyKnownSafeCxxSlicePacks(Expr *Pattern) {
  SmallVector<UnexpandedParameterPack, 2> Unexpanded;
  collectUnexpandedParameterPacks(Pattern, Unexpanded);
  return !Unexpanded.empty() &&
         llvm::all_of(Unexpanded, [](UnexpandedParameterPack P) {
           auto *Slice = dyn_cast<const SafeCxxSliceExpr *>(P.first);
           return Slice && !Slice->getBase()->isTypeDependent() &&
                  !(Slice->getBegin() &&
                    Slice->getBegin()->isValueDependent()) &&
                  !(Slice->getEnd() && Slice->getEnd()->isValueDependent());
         });
}

namespace {
/// Expands pack expansions whose packs are slices of known tuples or arrays,
/// rebuilding the dependent expressions around them. It is not a template
/// instantiation: there are no template arguments, and nothing else in the
/// expression is dependent.
class SafeCxxSliceExpander : public TreeTransform<SafeCxxSliceExpander> {
public:
  explicit SafeCxxSliceExpander(Sema &S) : TreeTransform(S) {}

  bool TryExpandParameterPacks(SourceLocation EllipsisLoc,
                               SourceRange PatternRange,
                               ArrayRef<UnexpandedParameterPack> Unexpanded,
                               bool FailOnPackProducingTemplates,
                               bool &ShouldExpand, bool &RetainExpansion,
                               UnsignedOrNone &NumExpansions) {
    return getSema().CheckParameterPacksForExpansion(
        EllipsisLoc, PatternRange, Unexpanded, MultiLevelTemplateArgumentList(),
        FailOnPackProducingTemplates, ShouldExpand, RetainExpansion,
        NumExpansions);
  }
};
} // namespace

bool Sema::ExpandSafeCxxSlicePack(Expr *E, SmallVectorImpl<Expr *> &Out,
                                  bool &Invalid) {
  Invalid = false;
  auto *Expansion = dyn_cast_if_present<PackExpansionExpr>(E);
  if (!Expansion || !hasOnlyKnownSafeCxxSlicePacks(Expansion->getPattern()))
    return false;
  Invalid =
      SafeCxxSliceExpander(*this).TransformExprs(&E, 1, /*IsCall=*/false, Out);
  return true;
}

ExprResult Sema::ExpandSafeCxxSlices(Expr *E) {
  return SafeCxxSliceExpander(*this).TransformExpr(E);
}

//===----------------------------------------------------------------------===//
// Arrays
//===----------------------------------------------------------------------===//

ClassTemplateDecl *Sema::getSafeCxxArrayTemplate() {
  if (SafeCxxArrayTemplate)
    return SafeCxxArrayTemplate;

  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  IdentifierInfo *II = &Context.Idents.get(SafeCxxArrayTemplateName);
  for (NamedDecl *D : TU->lookup(II))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D); isSafeCxxArrayTemplate(TD))
      return SafeCxxArrayTemplate = TD;

  // template <class T, size_t N> struct __safecxx_array {};
  auto *TParam = TemplateTypeParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, /*P=*/0,
      &Context.Idents.get("T"), /*Typename=*/false, /*ParameterPack=*/false);
  TParam->setImplicit();
  QualType SizeTy = Context.getSizeType();
  auto *NParam = NonTypeTemplateParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, /*P=*/1,
      &Context.Idents.get("N"), SizeTy, /*ParameterPack=*/false,
      Context.getTrivialTypeSourceInfo(SizeTy));
  NParam->setImplicit();
  NamedDecl *ParamDecls[] = {TParam, NParam};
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
  // As for tuples, a specialization gets its field when it is instantiated
  // (BuildSafeCxxArrayFields).
  Pattern->startDefinition();
  Pattern->completeDefinition();
  attachSafeCxxImplicitTemplateToGlobalModule(TD);
  TU->addDecl(TD);
  return SafeCxxArrayTemplate = TD;
}

TypeResult Sema::ActOnSafeCxxArrayType(SourceLocation LSquareLoc,
                                       ParsedType Element, Expr *Size,
                                       SourceLocation RSquareLoc) {
  TypeSourceInfo *TSI = nullptr;
  QualType T = GetTypeFromParser(Element, &TSI);
  if (T.isNull() || !Size)
    return true;
  if (!TSI)
    TSI = Context.getTrivialTypeSourceInfo(T, LSquareLoc);

  TemplateArgumentListInfo Args(LSquareLoc, RSquareLoc);
  Args.addArgument(TemplateArgumentLoc(TemplateArgument(T), TSI));
  Args.addArgument(
      TemplateArgumentLoc(TemplateArgument(Size, /*IsCanonical=*/false), Size));

  ClassTemplateDecl *TD = getSafeCxxArrayTemplate();
  QualType Array = CheckTemplateIdType(ElaboratedTypeKeyword::None,
                                       TemplateName(TD), LSquareLoc, Args,
                                       /*Scope=*/nullptr,
                                       /*ForNestedNameSpecifier=*/false);
  if (Array.isNull())
    return true;

  TypeLocBuilder TLB;
  TLB.push<TemplateSpecializationTypeLoc>(Array).set(
      SourceLocation(), NestedNameSpecifierLoc(), SourceLocation(), LSquareLoc,
      Args);
  return CreateParsedType(Array, TLB.getTypeSourceInfo(Context, Array));
}

QualType Sema::BuildSafeCxxSliceType(QualType Element, SourceRange Brackets) {
  // The element type rules are those of an array of unknown bound: no
  // references, functions, void, incomplete or abstract types.
  if (BuildArrayType(Element, ArraySizeModifier::Normal, /*ArraySize=*/nullptr,
                     /*Quals=*/0, Brackets, DeclarationName())
          .isNull())
    return QualType();
  // The element type may be incomplete where the slice is named, as in a
  // pointer: a class can declare functions taking or returning slices of a
  // type that is still being defined, such as vector<Json> inside Json
  // (Rust's `enum Json { Array(Vec<Json>) }`). An element access requires it
  // complete (CreateSafeCxxSliceSubscript). Elements must be sized, so a
  // slice of slices is rejected.
  if (Element->isSafeCxxSliceType() || Element->isSizelessType()) {
    Diag(Brackets.getBegin(), diag::err_array_incomplete_or_sizeless_type)
        << Element->isSizelessType() << Element;
    return QualType();
  }
  return Context.getSafeCxxSliceType(Element);
}

TypeResult Sema::ActOnSafeCxxSliceType(SourceLocation LSquareLoc,
                                       ParsedType Element,
                                       SourceLocation RSquareLoc) {
  TypeSourceInfo *ElementTSI = nullptr;
  QualType T = GetTypeFromParser(Element, &ElementTSI);
  if (T.isNull())
    return true;
  if (!ElementTSI)
    ElementTSI = Context.getTrivialTypeSourceInfo(T, LSquareLoc);

  QualType Slice =
      BuildSafeCxxSliceType(T, SourceRange(LSquareLoc, RSquareLoc));
  if (Slice.isNull())
    return true;

  TypeLocBuilder TLB;
  TLB.pushFullCopy(ElementTSI->getTypeLoc());
  SafeCxxSliceTypeLoc TL = TLB.push<SafeCxxSliceTypeLoc>(Slice);
  TL.setLSquareLoc(LSquareLoc);
  TL.setRSquareLoc(RSquareLoc);
  return CreateParsedType(Slice, TLB.getTypeSourceInfo(Context, Slice));
}

QualType Sema::getSafeCxxArrayToSliceConversion(QualType FromType,
                                                QualType ToType) {
  // Only like converts to like: a pointer to a pointer, a borrow to a borrow.
  auto GetPointee = [](QualType T, bool &IsBorrow) -> QualType {
    if (const auto *P = T->getAs<PointerType>()) {
      IsBorrow = false;
      return P->getPointeeType();
    }
    if (const auto *B = T->getAs<BorrowType>()) {
      IsBorrow = true;
      return B->getPointeeType();
    }
    return QualType();
  };
  bool ToBorrow = false, FromBorrow = false;
  QualType ToPointee = GetPointee(ToType, ToBorrow);
  if (ToPointee.isNull() || !ToPointee->isSafeCxxSliceType())
    return QualType();
  QualType FromPointee = GetPointee(FromType, FromBorrow);
  if (FromPointee.isNull() || FromBorrow != ToBorrow)
    return QualType();
  QualType Element;
  uint64_t Length = 0;
  if (!Context.getSafeCxxArrayElements(FromPointee, Element, Length) ||
      !Context.hasSameUnqualifiedType(
          Element, Context.getSafeCxxSliceElementType(ToPointee)))
    return QualType();
  QualType Slice = Context.getSafeCxxSliceType(Element);
  return ToBorrow ? Context.getBorrowType(Slice)
                  : Context.getPointerType(Slice);
}

bool Sema::isSafeCxxStringConstantConversion(Expr *From, QualType ToType) {
  const auto *Lit = dyn_cast<StringLiteral>(From->IgnoreParens());
  if (!Lit || !getLangOpts().CPlusPlus)
    return false;
  const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
      ToType->getAsCXXRecordDecl());
  if (!Spec || !Spec->getIdentifier() ||
      !Spec->getIdentifier()->isStr("string_constant"))
    return false;
  const auto *NS =
      dyn_cast<NamespaceDecl>(Spec->getDeclContext()->getRedeclContext());
  if (!NS || !NS->getIdentifier() || !NS->getIdentifier()->isStr("std2") ||
      !NS->getDeclContext()->getRedeclContext()->isTranslationUnit())
    return false;
  const TemplateArgumentList &Args = Spec->getTemplateArgs();
  if (Args.size() != 1 || Args[0].getKind() != TemplateArgument::Type)
    return false;
  QualType Char = Args[0].getAsType();
  const ArrayType *LitArray = Context.getAsArrayType(Lit->getType());
  if (!LitArray ||
      !Context.hasSameUnqualifiedType(LitArray->getElementType(), Char))
    return false;

  // CodeGen stores the borrow into the one data member directly.
  if (!isCompleteType(From->getBeginLoc(), ToType))
    return false;
  const CXXRecordDecl *Def = Spec->getDefinition();
  auto Field = Def->field_begin();
  if (Field == Def->field_end() || std::next(Field) != Def->field_end())
    return false;
  const auto *Text = Field->getType()->getAs<BorrowType>();
  return Text && Text->getPointeeType()->isSafeCxxSliceType() &&
         Context.hasSameUnqualifiedType(
             Context.getSafeCxxSliceElementType(Text->getPointeeType()), Char);
}

bool Sema::checkSafeCxxStringConstantText(const StringLiteral *Lit,
                                          QualType ToType) {
  unsigned Width = Lit->getCharByteWidth();
  unsigned Length = Lit->getLength();
  // The index of the first code unit that doesn't continue well-formed UTF,
  // or Length. Escapes such as "\xff" and u"\xd800" are the only way to get
  // such a unit into a literal.
  unsigned Bad = Length;
  if (Width == 1) {
    StringRef Bytes = Lit->getBytes();
    const auto *P = reinterpret_cast<const llvm::UTF8 *>(Bytes.data());
    const llvm::UTF8 *End = P + Bytes.size();
    for (unsigned I = 0; I < Length;) {
      // isLegalUTF8Sequence rejects stray continuation bytes, overlong
      // forms, surrogates, code points above U+10FFFF and truncation.
      if (!llvm::isLegalUTF8Sequence(P + I, End)) {
        Bad = I;
        break;
      }
      I += llvm::getNumBytesForUTF8(P[I]);
    }
  } else if (Width == 2) {
    for (unsigned I = 0; I < Length; ++I) {
      uint32_t U = Lit->getCodeUnit(I);
      if (U < 0xD800 || U > 0xDFFF)
        continue;
      if (U <= 0xDBFF && I + 1 < Length) {
        uint32_t Next = Lit->getCodeUnit(I + 1);
        if (Next >= 0xDC00 && Next <= 0xDFFF) {
          ++I;
          continue;
        }
      }
      Bad = I;
      break;
    }
  } else {
    for (unsigned I = 0; I < Length; ++I) {
      uint32_t U = Lit->getCodeUnit(I);
      if ((U >= 0xD800 && U <= 0xDFFF) || U > 0x10FFFF) {
        Bad = I;
        break;
      }
    }
  }
  if (Bad == Length)
    return true;

  // Only narrow literals can locate a code unit within the literal.
  SourceLocation Loc = Lit->getBeginLoc();
  if (Width == 1 && (Lit->getKind() == StringLiteralKind::Ordinary ||
                     Lit->getKind() == StringLiteralKind::UTF8))
    Loc = Lit->getLocationOfByte(Bad, getSourceManager(), getLangOpts(),
                                 Context.getTargetInfo());
  Diag(Loc, diag::err_safecxx_string_constant_invalid_utf)
      << ToType.getUnqualifiedType()
      << (Width == 1   ? 0
          : Width == 2 ? 1
                       : 2)
      << Lit->getSourceRange();
  return false;
}

QualType Sema::CheckSafeCxxSliceProperty(Expr *E, UnaryOperatorKind Opc,
                                         SourceLocation OpLoc) {
  assert((Opc == UO_Length || Opc == UO_AsPointer) && "not a slice property");
  QualType T = E->getType();
  if (T->isDependentType())
    return Context.DependentTy;
  QualType Element;
  uint64_t Length = 0;
  if (T->isSafeCxxSliceType())
    Element = Context.getSafeCxxSliceElementType(T);
  else if (!Context.getSafeCxxArrayElements(T, Element, Length)) {
    Diag(OpLoc, diag::err_safecxx_slice_property)
        << (Opc == UO_AsPointer) << T << E->getSourceRange();
    return QualType();
  }
  if (Opc == UO_Length)
    return Context.getSizeType();
  // The data pointer of a temporary array would dangle.
  if (!E->isGLValue()) {
    Diag(OpLoc, diag::err_typecheck_invalid_lvalue_addrof)
        << T << E->getSourceRange();
    return QualType();
  }
  return Context.getPointerType(Element);
}

ExprResult Sema::CreateSafeCxxSliceSubscript(Expr *Base, SourceLocation LLoc,
                                             Expr *Idx, SourceLocation RLoc) {
  // 'b[i]' for a borrow 'b' of a slice means '(*b)[i]'.
  if (Base->getType()->isBorrowType()) {
    ExprResult Deref =
        CreateBuiltinUnaryOp(Base->getBeginLoc(), UO_Deref, Base);
    if (Deref.isInvalid())
      return ExprError();
    Base = Deref.get();
  }
  assert(Base->getType()->isSafeCxxSliceType() && Base->isGLValue() &&
         "subscript of a non-slice");

  ExprResult Index = DefaultLvalueConversion(Idx);
  if (Index.isInvalid())
    return ExprError();
  Index = UsualUnaryConversions(Index.get());
  if (Index.isInvalid())
    return ExprError();
  Idx = Index.get();
  if (!Idx->isTypeDependent() &&
      !Idx->getType()->isIntegralOrUnscopedEnumerationType())
    return ExprError(Diag(LLoc, diag::err_typecheck_subscript_not_integer)
                     << Idx->getSourceRange());

  QualType Element = Context.getSafeCxxSliceElementType(Base->getType());
  // The element type may be incomplete where the slice type is named; an
  // element access needs its size.
  if (!Element->isDependentType() &&
      RequireCompleteSizedType(LLoc, Element,
                               diag::err_subscript_incomplete_or_sizeless_type,
                               Base->getSourceRange()))
    return ExprError();
  return new (Context)
      ArraySubscriptExpr(Base, Idx, Element, VK_LValue, OK_Ordinary, RLoc);
}

bool Sema::CheckSafeCxxSlicePointerConversion(QualType FromType,
                                              QualType ToType,
                                              SourceLocation Loc,
                                              SourceRange Range) {
  bool FromFat = FromType->isSafeCxxFatPointerType();
  bool ToFat = ToType->isSafeCxxFatPointerType();
  // A cast to a reference binds a glvalue, which is a slice exactly when the
  // reference is fat.
  QualType FromPointee =
      ToType->isReferenceType() ? FromType : FromType->getPointeeType();
  if (ToType->isReferenceType())
    FromFat = FromType->isSafeCxxSliceType() || FromType->isSafeCxxDynType();
  // The second word is a length for one and a method table for the other, and
  // each interface has its own tables.
  bool Mixed =
      FromFat && ToFat &&
      (FromPointee->isSafeCxxDynType() ||
       ToType->getPointeeType()->isSafeCxxDynType()) &&
      !Context.hasSameUnqualifiedType(FromPointee, ToType->getPointeeType());
  if ((FromFat == ToFat && !Mixed) || ToType->isBooleanType() ||
      ToType->isVoidType())
    return false;
  // A null pointer constant, or a nullptr_t, converts to a slice pointer.
  if (ToFat && FromType->isNullPtrType())
    return false;
  bool IsDyn = (FromFat && FromPointee->isSafeCxxDynType()) ||
               (ToFat && ToType->getPointeeType()->isSafeCxxDynType());
  Diag(Loc, diag::err_safecxx_slice_pointer_cast)
      << (FromFat ? FromType : ToType) << (FromFat ? ToType : FromType) << IsDyn
      << Range;
  return true;
}

bool Sema::isSafeCxxSafetyOn(SourceLocation Loc) const {
  return getLangOpts().CPlusPlus &&
         PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety, Loc);
}

void Sema::markSafeCxxSubscript(ArraySubscriptExpr *E, SourceLocation LLoc,
                                bool Unsafe) {
  E->setSafeCxxUnsafe(Unsafe);
  E->setSafeCxxRuntimeChecks(!Unsafe && isSafeCxxSafetyOn(LLoc));
}

ExprResult Sema::BuildSafeCxxNoRuntimeCheck(SourceLocation Loc, Expr *Base) {
  CXXRecordDecl *Tag = nullptr;
  LookupResult NS(*this, &PP.getIdentifierTable().get("std2"), Loc,
                  LookupNamespaceName);
  LookupQualifiedName(NS, Context.getTranslationUnitDecl());
  if (auto *Std2 = NS.getAsSingle<NamespaceDecl>()) {
    LookupResult R(*this, &PP.getIdentifierTable().get("no_runtime_check"), Loc,
                   LookupTagName);
    LookupQualifiedName(R, Std2);
    Tag = R.getAsSingle<CXXRecordDecl>();
  }
  if (!Tag || !Tag->hasDefinition()) {
    Diag(Loc, diag::err_safecxx_unsafe_subscript_tag)
        << Base->getType() << Base->getSourceRange();
    return ExprError();
  }
  QualType T = Context.getCanonicalTagType(Tag);
  return BuildCXXTypeConstructExpr(Context.getTrivialTypeSourceInfo(T, Loc),
                                   Loc, {}, Loc, /*ListInitialization=*/false);
}

void Sema::BuildSafeCxxArrayFields(ClassTemplateSpecializationDecl *Array,
                                   SourceLocation PointOfInstantiation,
                                   SmallVectorImpl<Decl *> &Fields) {
  const TemplateArgumentList &Args = Array->getTemplateArgs();
  assert(Args.size() == 2 && "an array's arguments are its type and bound");
  SourceLocation Loc = PointOfInstantiation;
  QualType ElemTy = Args[0].getAsType();
  llvm::APSInt Bound = Args[1].getAsIntegral();
  Expr *BoundExpr = IntegerLiteral::Create(
      Context, Bound.extOrTrunc(Context.getTypeSize(Context.getSizeType())),
      Context.getSizeType(), Loc);
  // A class template specialization is instantiated first, so that the
  // array's special members follow from the element's.
  if (!ElemTy->isDependentType())
    (void)isCompleteType(Loc, ElemTy);
  // The checks of a builtin array's element type apply: no references,
  // functions, void, incomplete or abstract types.
  // The element type records the template argument it is; see
  // BuildSafeCxxTupleFields.
  ElemTy = Context.getSubstTemplateTypeParmType(
      ElemTy, Array, /*Index=*/0, /*PackIndex=*/std::nullopt, /*Final=*/false);
  QualType T = BuildArrayType(ElemTy, ArraySizeModifier::Normal, BoundExpr,
                              /*Quals=*/0, SourceRange(Loc), DeclarationName());
  bool Invalid = T.isNull();
  if (Invalid)
    T = Context.getConstantArrayType(Context.IntTy, Bound, nullptr,
                                     ArraySizeModifier::Normal, 0);

  auto *Field = FieldDecl::Create(
      Context, Array, Loc, Loc, &Context.Idents.get(SafeCxxArrayElementsName),
      T, Context.getTrivialTypeSourceInfo(T, Loc), /*BW=*/nullptr,
      /*Mutable=*/false, ICIS_NoInit);
  Field->setAccess(AS_public);
  Field->setImplicit();
  if (Invalid) {
    Field->setInvalidDecl();
    Array->setInvalidDecl();
  }
  Array->addDecl(Field);
  Fields.push_back(Field);
}

Expr *Sema::BuildSafeCxxArrayElements(Expr *E) {
  QualType T = E->getType();
  const auto *RD = T->getAsCXXRecordDecl();
  if (!RD || !isSafeCxxArrayRecord(RD) || RD->isInvalidDecl())
    return nullptr;
  if (RequireCompleteType(E->getExprLoc(), T, diag::err_incomplete_type))
    return nullptr;
  FieldDecl *Field = *RD->getDefinition()->field_begin();
  if (E->isPRValue())
    E = CreateMaterializeTemporaryExpr(T, E, /*BoundToLvalueReference=*/false);
  return MemberExpr::CreateImplicit(Context, E, /*IsArrow=*/false, Field,
                                    getSafeCxxFieldType(Context, T, Field),
                                    E->isLValue() ? VK_LValue : VK_XValue,
                                    OK_Ordinary);
}
