//===--- ExpandStructuredBinding.cpp -----------------------------*- C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ParsedAST.h"
#include "Selection.h"
#include "refactor/Tweak.h"

#include "Protocol.h"
#include "support/Logger.h"
#include "clang/AST/APValue.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTFwd.h"
#include "clang/AST/ASTTypeTraits.h"
#include "clang/AST/Attr.h"
#include "clang/AST/CXXInheritance.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclBase.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/DeclarationName.h"
#include "clang/AST/Expr.h"
#include "clang/AST/PrettyPrinter.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/AST/TemplateBase.h"
#include "clang/AST/TypeBase.h"
#include "clang/AST/TypeLoc.h"
#include "clang/Basic/IdentifierTable.h"
#include "clang/Basic/LLVM.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/Specifiers.h"
#include "clang/Tooling/Core/Replacement.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/ScopedPrinter.h"
#include "llvm/Support/raw_ostream.h"
#include <array>
#include <optional>
#include <string>

namespace clang {
namespace clangd {
namespace {

/// The binding type for the type E of the initializer is either:
/// Invalid    - E cannot be decomposed.
/// Array      - E is an array of known bound.
/// TupleLike  - E implements the tuple protocol, i.e.,
///              std::tuple_size<E> is a complete type with member value.
/// StructLike - E is not tuple-like and all non-static data fields are public
///              and are defined in E or the same base class.
enum BindingType { Invalid, Array, TupleLike, StructLike };

/// Tweak that expands a variable to a structured binding.
/// Before:
///   int arr[2] = {1, 2};
///   auto& x = arr;
///         ^
/// After:
///   int arr[2] = {1, 2};
///   auto& [param_0, param_1] = arr;
///         ^^^^^^^^^^^^^^^^^^
/// Tweak is offered only when the code is valid after expansion. For an
/// expression like
///   E e = ...
///   auto X = e;
/// the tweak is offered in the following cases:
/// 1. Array-like: E is a standard array of fixed size.
/// 2. Tuple-like: E implements the tuple protocol, examples are std::pair,
/// std::complex (since C++26) and std::ranges::subrange.
/// 3. Struct-like: All non-static members of E are public and direct members
/// of E or the same base class of E.
///
/// For struct-like E, the binding uses the names of the data members of E.
/// For array- or tuple-like E, the names are [param_0, param_1, ...] by
/// default, except for:
/// - std::pair: [key, value] (map elements), [it, inserted] (result of
///   insert) or [first, second] (other cases),
/// - std::complex: [real, imag],
/// - std::ranges::subrange: [begin, end].
class ExpandStructuredBinding : public Tweak {
public:
  const char *id() const final;

  bool prepare(const Selection &Sel) override;

  Expected<Effect> apply(const Selection &Sel) override;

  std::string title() const override {
    return "Replace with structured binding";
  }

  llvm::StringLiteral kind() const override {
    return CodeAction::REFACTOR_KIND;
  }

private:
  /// The deduced type in `auto A = Foo()`. Will be set during prepare.
  const CXXRecordDecl *Struct = nullptr;

  /// The decomposition type
  BindingType BType = Invalid;

  /// For case: Type == StructLike
  /// Pointer to the class where the non-static data members for the
  /// decomposition are defined. Found by prepare() and used by apply().
  const CXXRecordDecl *ClassWithFields = nullptr;

  /// For case: Type == Array or TupleLike
  /// The number of elements in the decomposition.
  unsigned TupleSize = 0;

  /// VarDecl to which the tweak is applied.
  const VarDecl *Var = nullptr;

  /// Determine the variable names within the binding.
  llvm::SmallVector<std::string> getBindingNames() const;
};

REGISTER_TWEAK(ExpandStructuredBinding)

/// Helper function implementing a white list with conditions under which the
/// tweak will be offered.
bool isAtValidPosition(const SelectionTree::Node *N, const VarDecl *VD,
                       const ParsedAST *AST) {
  // Whether another declarator shares VD's declaration
  auto IsMultiDecl = [VD](auto DeclList) {
    return llvm::any_of(DeclList, [VD](auto *D) {
      return D != VD && D->getBeginLoc() == VD->getBeginLoc();
    });
  };

  // A structured binding must be the only declarator in its declaration.
  const DeclContext *LexContext = VD->getLexicalDeclContext();
  if (LexContext->isFileContext()) {
    // Check for multiple declarators in the namespace,
    if (auto *NSDecl = llvm::dyn_cast<NamespaceDecl>(LexContext))
      return !IsMultiDecl(NSDecl->decls());
    // and in the global namespace in the current TU.
    return !IsMultiDecl(AST->getLocalTopLevelDecls());
  }

  // Returns the condition variable of an if/while/for/switch statement.
  auto GetConditionVariable = [](const Stmt *S) -> const VarDecl * {
    if (const auto *If = llvm::dyn_cast_if_present<IfStmt>(S))
      return If->getConditionVariable();
    if (const auto *While = llvm::dyn_cast_if_present<WhileStmt>(S))
      return While->getConditionVariable();
    if (const auto *For = llvm::dyn_cast_if_present<ForStmt>(S))
      return For->getConditionVariable();
    if (const auto *Switch = llvm::dyn_cast_if_present<SwitchStmt>(S))
      return Switch->getConditionVariable();
    return nullptr;
  };

  if (!N->Parent)
    return false;

  // Get the declaration statement which contains VarDecl.
  if (const auto *DS = N->Parent->ASTNode.get<DeclStmt>()) {
    // The parent is a DeclStmt with only one declaration.
    if (!DS->isSingleDecl())
      return false;

    // We exclude decl statements for the condition variable in a
    // if/for/while/switch statement.
    auto *GS =
        N->Parent->Parent ? N->Parent->Parent->ASTNode.get<Stmt>() : nullptr;

    return !declaresSameEntity(VD, GetConditionVariable(GS));
  }

  // The SelectionTree attaches a range-for loop variable in `for (auto X : A)`
  // directly to the CXXForRangeStmt rather than to a DeclStmt.
  if (const auto *FRS = N->Parent->ASTNode.get<CXXForRangeStmt>())
    return FRS->getLoopVariable() == VD;

  return false;
}

bool isArrayDecl(const ASTContext &Ctx, const VarDecl *VD,
                 std::optional<unsigned> &TupleSize) {

  TupleSize = std::nullopt;
  const ConstantArrayType *AType = nullptr;
  if (VD->getType()->isReferenceType()) {
    // Reference to an array (auto& X = arr;).
    QualType BaseType = VD->getType().getNonReferenceType();
    AType = Ctx.getAsConstantArrayType(BaseType);
  } else if (const AutoType *AT = llvm::dyn_cast<AutoType>(VD->getType())) {
    // Copy array into binding (auto X = arr;).
    if (AT->getDeducedType().isNull())
      return false;
    auto *DT = llvm::dyn_cast<DecayedType>(AT->getDeducedType());
    if (!DT)
      return false;
    AType = Ctx.getAsConstantArrayType(DT->getOriginalType());
  } else {
    return false;
  }
  
  if (!AType)
    return false;

  // Determine array size.
  llvm::APInt Size = AType->getSize();
  if (Size.isZero() || Size.getActiveBits() > 32)
    return false;

  TupleSize = Size.getZExtValue();
  return true;
}

/// Check if there exists a function E::get<I>() or get<I>(E&). This is required
/// for a class which implements the tuple protocol and this determines to what
/// the element I in a structured binding refers to.
bool hasGetFunction(const ASTContext &Ctx, const CXXRecordDecl *R) {
  // Search for a get method
  IdentifierInfo &II = Ctx.Idents.get("get");
  for (NamedDecl *D : R->lookup(&II)) {
    FunctionTemplateDecl *FTDecl =
        llvm::dyn_cast<FunctionTemplateDecl>(D->getUnderlyingDecl());
    if (!FTDecl)
      continue;

    auto *TPL = FTDecl->getTemplateParameters();
    if (!TPL->empty() && llvm::isa<NonTypeTemplateParmDecl>(TPL->getParam(0)))
      return true;
  }

  // Search for a free get function.
  const DeclContext *NSContext = R->getEnclosingNamespaceContext();
  for (NamedDecl *D : NSContext->lookup(&Ctx.Idents.get("get"))) {
    auto *FTDecl = llvm::dyn_cast<FunctionTemplateDecl>(D->getUnderlyingDecl());
    if (!FTDecl)
      continue;

    auto *Params = FTDecl->getTemplateParameters();
    if (Params->empty() ||
        !llvm::isa<NonTypeTemplateParmDecl>(Params->getParam(0)))
      continue;

    FunctionDecl *FDecl = FTDecl->getTemplatedDecl();
    if (FDecl->getNumParams() == 0)
      continue;

    // Check if the parameter E of get(E&) is the class we are looking for.
    auto *Parm = FDecl->getParamDecl(0);
    if (const TemplateSpecializationType *Type =
            Parm->getType()
                .getNonReferenceType()
                ->getAsNonAliasTemplateSpecializationType()) {
      // Type is a template specialization like std::pair<int, int>.
      const auto *CTSDecl = llvm::dyn_cast<ClassTemplateSpecializationDecl>(R);
      if (CTSDecl &&
          declaresSameEntity(Type->getTemplateName().getAsTemplateDecl(),
                             CTSDecl->getSpecializedTemplate()))
        return true;
    } else if (const CXXRecordDecl *Type = Parm->getType()
                                               .getNonReferenceType()
                                               ->getAsCXXRecordDecl()) {
      // Type is a non-template C++ class.
      if (declaresSameEntity(Type, R))
        return true;
    }
  }

  return false;
}

/// Find a class defined in std by its name.
ClassTemplateDecl *findStdClassTemplate(const ASTContext &Ctx, StringRef Name) {
  if (auto *NSDecl = Ctx.getTranslationUnitDecl()
                         ->lookup(&Ctx.Idents.get("std"))
                         .find_first<NamespaceDecl>())
    return NSDecl->lookup(&Ctx.Idents.get(Name))
        .find_first<ClassTemplateDecl>();
  return nullptr;
}

/// Check if there is a (partial) specialization of std::tuple_element<I,T>. Its
/// member `type` will be the type of the element within the structured binding.
bool hasTupleElementSpecialization(const ASTContext &Ctx,
                                   const CXXRecordDecl *R) {
  ClassTemplateDecl *TupleElementDecl =
      findStdClassTemplate(Ctx, "tuple_element");
  if (!TupleElementDecl)
    return false;

  // Check if there is an explicit specialization tuple_element<I,R>.
  for (const ClassTemplateSpecializationDecl *Specialization :
       TupleElementDecl->specializations()) {
    if (!Specialization->hasDefinition())
      continue;
    // Is the second template argument our class R?
    const TemplateArgumentList &Args = Specialization->getTemplateArgs();
    if (Args.size() == 2 &&
        Args.get(1).getKind() == TemplateArgument::ArgKind::Type) {
      if (declaresSameEntity(Args.get(1).getAsType()->getAsCXXRecordDecl(), R))
        return true;
    }
  }

  // Check if there is a partial specialization e.g.
  // tuple_element<I,std::pair<U,V>>.  
  auto *TSR = llvm::dyn_cast<ClassTemplateSpecializationDecl>(R);
  if (!TSR)
    return false;

  SmallVector<ClassTemplatePartialSpecializationDecl *> PS;
  TupleElementDecl->getPartialSpecializations(PS);
  for (const auto &PartialSpecialization : PS) {
    // Is the second template argument our class R?
    auto &Args = PartialSpecialization->getTemplateArgs();
    if (Args.size() == 2 &&
        Args.get(1).getKind() == TemplateArgument::ArgKind::Type) {
      QualType QT = Args.get(1).getAsType();
      const TemplateSpecializationType *Type =
          QT->getAsNonAliasTemplateSpecializationType();
      if (!Type)
        continue;

      if (declaresSameEntity(TSR->getSpecializedTemplate(),
                             Type->getTemplateName().getAsTemplateDecl()))
        return true;
    }
  }
  return false;
}

/// Converts APSInt into a strictly positive number or nullopt.
std::optional<unsigned> toUnsigned(const llvm::APSInt &Value) {
  if (Value.isStrictlyPositive() && Value.getActiveBits() <= 32)
    return Value.getZExtValue();
  return std::nullopt;
}

/// Checks if a class has a member named value. When value is found and can be
/// evaluated, the result is stored in the output parameter `Value`.
bool mayHaveMemberNamedValueImpl(const ASTContext &Ctx, const CXXRecordDecl *R,
                                 std::optional<unsigned> &Value) {
  Value = std::nullopt;

  IdentifierInfo &II = Ctx.Idents.get("value");
  auto Lookup = R->lookup(&II);
  if (Lookup.empty())
    return false;

  // At this point we know already, that R has a member named `value`. This is
  // the criterion to be tuple-like.
  for (NamedDecl *D : Lookup) {
    const VarDecl *VD = llvm::dyn_cast<VarDecl>(D);
    if (!VD)
      continue;

    // Find a static member named `value` and try to evaluate it.
    if (VD->isStaticDataMember() &&
        (VD->isConstexpr() || VD->isUsableInConstantExpressions(Ctx))) {
      // We try to obtain the value v of the declaration. This should work if
      // the member is written in the form `static const[expr] value = N;`.
      const Expr *Init = VD->getInit();
      if (Init && !Init->isValueDependent()) {
        const APValue *DeclValue = VD->evaluateValue();
        llvm::APSInt Result;
        if (DeclValue &&
            DeclValue->toIntegralConstant(Result, VD->getType(), Ctx))
          Value = toUnsigned(Result);

        return true;
      }

      // `value` cannot be evaluated. One last chance we have is to check
      // if it is defined by inheritance from
      // `std::integral_constant<size_type, N>` where the value is the second
      // template argument.
      if (const auto *BaseClass =
              llvm::dyn_cast<ClassTemplateSpecializationDecl>(
                  VD->getDeclContext())) {
        if (BaseClass->getName() != "integral_constant" ||
            !BaseClass->isInStdNamespace())
          continue;

        const TemplateArgumentList &Args = BaseClass->getTemplateArgs();
        if (Args.size() >= 2 &&
            Args.get(1).getKind() == TemplateArgument::ArgKind::Integral) {
          llvm::APSInt Result = Args.get(1).getAsIntegral();
          Value = toUnsigned(Result);
        }

        return true;
      }
    }
  }
  return true;
}

/// Checks if the specialization of std::tuple_size has a member named `value`.
/// This is required for a class being tuple-like. In this case the function
/// tries to extract the value which will be the number of parameters in the
/// structured binding. The tuple size is the output parameter and nullopt means
/// it cannot be determined.
bool mayHaveMemberNamedValue(const ASTContext &Ctx, const CXXRecordDecl *R,
                             std::optional<unsigned> &Value) {
  Value = std::nullopt;
  if (!R->hasDefinition())
    return false;

  // Check if a member named `value` exists in R.
  if (mayHaveMemberNamedValueImpl(Ctx, R, Value))
    return true;

  // FIXME: If tuple_size<E> is a partial specialization, `value` may depend on
  // its template parameters, either through a dependent base (e.g.
  // std::integral_constant<std::size_t, N> for std::array<T, N>, or
  // sizeof...(Ts) for std::tuple<Ts...>) or through a value-dependent
  // initializer. We cannot evaluate it, so we assume `value` exists but leave
  // the size unknown, and the tweak is rejected.
  if (llvm::any_of(R->bases(), [](const CXXBaseSpecifier &B) {
        return B.getType()->isDependentType();
      }))
    return true;

  // Check if `value`  exists in one of the base classes.
  auto ValueFinder = [&Ctx, &Value](const CXXBaseSpecifier *Specifier,
                                    CXXBasePath &Path) {
    const auto *Base = Specifier->getType()->getAsCXXRecordDecl();
    return Base && mayHaveMemberNamedValueImpl(Ctx, Base, Value);
  };

  CXXBasePaths Paths;
  return R->lookupInBases(ValueFinder, Paths);
}

/// A class E is tuple-like if there exists a specialization
/// std::tuple_size<E> and std::tuple_size<E>::value must be an integral
/// constant (at compile time) expression whose value is non-negative.
bool isTupleLike(const ASTContext &Ctx, const CXXRecordDecl *R,
                 std::optional<unsigned> &TupleSize) {
  TupleSize = std::nullopt;
  auto *TupleSizeDecl = findStdClassTemplate(Ctx, "tuple_size");
  if (!TupleSizeDecl)
    return false;

  // Check among the explicit specializations of tuple_size if there is one
  // for R.
  for (ClassTemplateSpecializationDecl *Specialization :
       TupleSizeDecl->specializations()) {
    if (!Specialization->hasDefinition())
      continue;

    // Get the type written in the first template argument
    const auto &TemplateArgs = Specialization->getTemplateArgs();
    if (TemplateArgs.size() == 0)
      continue;
    QualType TempArgType = TemplateArgs.get(0).getAsType();

    // Check if this argument is our class R.
    if (declaresSameEntity(TempArgType->getAsCXXRecordDecl(), R)) {
      // Does it provide value?
      return mayHaveMemberNamedValue(Ctx, Specialization, TupleSize);
    }
  }

  // If R is itself a specialization of a template class, e.g.,
  // std::pair<int, int>, we have to traverse the partial specializations of
  // tuple_size and check if it has one for R as template specialization.
  auto *RasCTS = llvm::dyn_cast<ClassTemplateSpecializationDecl>(R);
  if (!RasCTS)
    return false;

  SmallVector<ClassTemplatePartialSpecializationDecl *> PS;
  TupleSizeDecl->getPartialSpecializations(PS);

  for (ClassTemplatePartialSpecializationDecl *PartialSpecialization : PS) {
    if (!PartialSpecialization->hasDefinition())
      continue;
    const TemplateArgumentList &PSArgs =
        PartialSpecialization->getTemplateArgs();

    // Get first template argument of tuple_size and check if it is our
    // Struct.
    if (PSArgs.size() == 0 ||
        PSArgs.get(0).getKind() != TemplateArgument::ArgKind::Type)
      continue;

    QualType QT = PSArgs.get(0).getAsType();
    const TemplateSpecializationType *Type =
        QT->getAsNonAliasTemplateSpecializationType();
    if (!Type)
      continue;

    if (declaresSameEntity(RasCTS->getSpecializedTemplate(),
                           Type->getTemplateName().getAsTemplateDecl())) {
      return mayHaveMemberNamedValue(Ctx, PartialSpecialization, TupleSize);
    }
  }
  return false;
}

/// Check if the class R is struct-like, which means, it has only public fields,
/// and all of them are defined in R or in exactly one of its base classes.
bool isStructLike(const ASTContext &Ctx, const CXXRecordDecl *R,
                  const CXXRecordDecl *&ClassWithFields) {

  bool StructHasFields = R->hasDirectFields();
  auto CheckForFields = [](const CXXBaseSpecifier *Specifier, CXXBasePath &) {
    const auto *Base = Specifier->getType()->getAsCXXRecordDecl();
    return Base && Base->hasDirectFields();
  };

  // Find all paths to base classes with fields.
  CXXBasePaths Paths;
  Paths.setOrigin(R);
  bool BaseHasFields = R->lookupInBases(CheckForFields, Paths);

  // Stop if both or neither of struct and base have fields.  
  if (StructHasFields == BaseHasFields)
    return false;

  // Check if multiple base classes have fields.
  if (BaseHasFields) {
    CXXBasePath *CurPath = nullptr;
    for (auto &Path : Paths) {
      // If the path links classes by non-public inheritance we lose access to
      // the public fields.
      if (Path.Access != AccessSpecifier::AS_public)
        return false;

      // Save the first path
      if (!CurPath) {
        CurPath = &Path;
        continue;
      }

      // Check if further paths end in different base classes with fields
      if (!ASTContext::hasSameType(CurPath->back().Base->getType(),
                                   Path.back().Base->getType()))
        return false;
    }
    ClassWithFields = CurPath->back().Base->getType()->getAsCXXRecordDecl();
  } else {
    ClassWithFields = R;
  }

  // Diamond inheritance is not allowed, but passed the last filter.
  if (Paths.isAmbiguous(Ctx.getCanonicalTagType(ClassWithFields)))
    return false;

  // Previously determined paths end at a class with fields. Does this class
  // inherit from another class with fields?
  CXXBasePaths MorePaths;
  MorePaths.setOrigin(ClassWithFields);
  if (ClassWithFields->lookupInBases(CheckForFields, MorePaths))
    return false;

  // Classes with non-public fields and unions are rejected
  // FIXME: The standard says "the names are bound to the *accessible* data
  // members of E". The rule depends thus on the context. Also private
  // members are allowed in a structured binding within the class or
  // protected members within a derived class. For now we simplify this rule
  // and accept only the case that all data members are public.
  if (llvm::any_of(ClassWithFields->fields(), [](FieldDecl *F) {
        return F->getAccess() != AccessSpecifier::AS_public ||
               F->isAnonymousStructOrUnion();
      }))
    return false;

  // Reject the tweak if the class has a public field whose name is reserved
  // for internal usage only. Otherwise, e.g.,
  //   `auto It = Deque.erase(x)`
  // would unpack the iterator `It` as (names depend on STL implementation)
  //   `[_M_cur, _M_first, _M_last, _M_node]`
  // Accessing these variables should be avoided.
  const LangOptions &LO = Ctx.getLangOpts();
  if (llvm::any_of(ClassWithFields->fields(), [&LO](FieldDecl *F) {
        return F->isReserved(LO) != ReservedIdentifierStatus::NotReserved;
      }))
    return false;

  return true;
}

/// For a structured binding of type std::pair we define special names:
/// - [key, value] as result of `for(auto e: map)`
/// - [it, inserted] as result of `map.insert(x)`
/// - [first, second] for all other cases
std::optional<std::array<llvm::StringRef, 2>>
namesForPair(const CXXRecordDecl *Struct) {
  const ClassTemplateSpecializationDecl *CTSDecl =
      llvm::dyn_cast<ClassTemplateSpecializationDecl>(Struct);

  if (!CTSDecl)
    return std::nullopt;

  const TemplateArgumentList &Args = CTSDecl->getTemplateArgs();
  if (Args.size() != 2 ||
      Args.get(0).getKind() != TemplateArgument::ArgKind::Type ||
      Args.get(1).getKind() != TemplateArgument::ArgKind::Type)
    return std::nullopt;

  QualType Type1 = Args.get(0).getAsType();
  QualType Type2 = Args.get(1).getAsType();

  // FIXME: This heuristic only looks at the template arguments and can be
  // inaccurate, e.g., any pair<T*, bool> gets [it, inserted]. Better names
  // could be derived from the initializer, by checking whether the pair
  // comes from iterating a map or map::insert etc.
  if (Type1.isConstQualified())
    return std::array<llvm::StringRef, 2>{"key", "value"};
  if (Type2->isBooleanType())
    return std::array<llvm::StringRef, 2>{"it", "inserted"};

  return std::array<llvm::StringRef, 2>{"first", "second"};
}

/// Generate the list of names which should appear in the binding. Per default
/// we use `param_0`, `param_1`, etc. For std::pair, std::complex and
/// std::ranges::subrange special names, depending on the use case, are
/// generated. For bindings where the initializer is struct-like we take the
/// field names of the class.
llvm::SmallVector<std::string>
ExpandStructuredBinding::getBindingNames() const {
  // Special case: Struct is a pair, complex or subrange. Use special names
  // depending on the use-case.  
  if (BType == TupleLike) {
    // std::pair -> key/value, it/inserted or first/second
    if (Struct->getName() == "pair" && Struct->isInStdNamespace() &&
        TupleSize == 2) {
      if (auto PairNames = namesForPair(Struct))
        return {PairNames->at(0).str(), PairNames->at(1).str()};
    }
    // std::complex -> real/imag
    if (Struct->getName() == "complex" && Struct->isInStdNamespace() &&
        TupleSize == 2)
      return {"real", "imag"};

    // std::ranges::subrange -> begin/end
    if (Struct->getQualifiedNameAsString() == "std::ranges::subrange" &&
        TupleSize == 2)
      return {"begin", "end"};
  }

  llvm::SmallVector<std::string> Names;
  if (BType == Array || BType == TupleLike) {
    Names.reserve(TupleSize);
    for (unsigned I = 0; I < TupleSize; ++I)
      Names.emplace_back("param_" + llvm::to_string(I));
    return Names;
  }

  if (BType == StructLike) {
    Names.reserve(ClassWithFields->getNumFields());
    for (const auto &F : ClassWithFields->fields()) {
      // Unnamed bitfields have to be skipped
      if (!F->isUnnamedBitField())
        Names.emplace_back(F->getName());
    }
    return Names;
  }
  llvm_unreachable("unexpected binding type");
}

/// Check if the cursor is at a variable for which a replacement with a
/// structured binding is feasible.
bool ExpandStructuredBinding::prepare(const Selection &Sel) {
  // Structured bindings exist since C++17.
  const LangOptions &LO = Sel.AST->getLangOpts();
  if (!LO.CPlusPlus17)
    return false;

  auto *Node = Sel.ASTSelection.commonAncestor();
  if (!Node)
    return false;

  // Only pure, valid, non-macro var decls are accepted (excludes ParmVarDecl,
  // DecompositionDecl, etc.).
  Var = Node->ASTNode.get<VarDecl>();
  if (!Var || Var->getKind() != Decl::Var || Var->isInvalidDecl() ||
      Var->getLocation().isMacroID())
    return false;

  ASTContext &Ctx = Sel.AST->getASTContext();

  // Reject if no type source info is available.
  TypeSourceInfo *TSI = Var->getTypeSourceInfo();
  if (!TSI || !TSI->getTypeLoc())
    return false;

  // Only declarations with auto specifier allowed.
  AutoTypeLoc ATL = TSI->getTypeLoc().getContainedAutoTypeLoc();
  if (!ATL || ATL.getAutoKeyword() != AutoTypeKeyword::Auto ||
      ATL.isConstrained())
    return false;

  // Accept var decls at namespace or global scope, within a DeclStmt, or as the
  // loop variable of a range-based for statement.
  if (!isAtValidPosition(Node, Var, Sel.AST))
    return false;

  // Structured bindings cannot be class members,
  if (Var->isStaticDataMember())
    return false;
  // ... can be static and thread_local since C++20,
  if (!LO.CPlusPlus20 && (Var->getStorageClass() == SC_Static ||
                          Var->getTSCSpec() != TSCS_unspecified))
    return false;
  // ... can be constexpr and constinit since C++26,
  if (!LO.CPlusPlus26 && (Var->isConstexpr() || Var->hasAttr<ConstInitAttr>()))
    return false;
  // ... cannot be inline,
  if (Var->isInlineSpecified())
    return false;
  // ... cannot depend on a template parameter,
  if (Var->getType()->isDependentType())
    return false;
  // ... should not be used for string literals (`auto X = "foo";`),
  if (Var->getInit() &&
      llvm::isa<StringLiteral>(Var->getInit()->IgnoreParenImpCasts()))
    return false;
  // ... cannot appear in an init capture.
  if (Var->isInitCapture())
    return false;

  // Now we check which type of structured binding we have (array-, tuple- or
  // struct-like).
  // Is the type a reference to an array, e.g., &(int[3])?
  std::optional<unsigned> TupleSize;
  if (isArrayDecl(Ctx, Var, TupleSize)) {
    BType = Array;
    this->TupleSize = TupleSize.value();
    return true;
  }

  // If the initializer is not an array, only C++ classes are allowed in the
  // remaining possible cases.  
  Struct = Var->getType().getNonReferenceType()->getAsCXXRecordDecl();
  if (!Struct)
    return false;

  // Is the class tuple-like? This means std::tuple_size<E> is a complete
  // type and provides a member named `value`.
  if (isTupleLike(Ctx, Struct, TupleSize)) {
    // If not all information necessary to handle tuple types are available,
    // better reject the tweak.
    if (!TupleSize.has_value())
      return false;

    BType = TupleLike;
    this->TupleSize = TupleSize.value();
    return true;
  }

  // The variable is of a class which is not a tuple but still valid for
  // decomposition.
  if (isStructLike(Ctx, Struct, ClassWithFields)) {
    BType = StructLike;
    return true;
  }
  return false;
}

/// Performs the final checks of the decomposition, determines the names of
/// the structured binding and builds the replacement.
Expected<Tweak::Effect> ExpandStructuredBinding::apply(const Selection &Sel) {
  // Check if Var is used in this context.
  if (Var->isReferenced())
    return error("Variable '{0}' still used within this scope; remove its "
                 "uses first",
                 Var->getName());

  auto &SM = Sel.AST->getSourceManager();
  const ASTContext &Ctx = Sel.AST->getASTContext();

  // Still reject the tweak if certain conditions are fulfilled:
  // The tuple protocol requires that a specialization of
  // std::tuple_element<I,T>::type exists for our struct.
  if (BType == TupleLike && !hasTupleElementSpecialization(Ctx, Struct))
    return error("Class '{0}' is tuple-like but provides no tuple_element "
                 "specialization",
                 Struct->getName());
  // Also, our class needs to implement a get<I> method or function.
  if (BType == TupleLike && !hasGetFunction(Ctx, Struct))
    return error("Class '{0}' is tuple-like but provides no get<I> function",
                 Struct->getName());

  // The variable name to be removed.
  CharSourceRange DeleteRange =
      CharSourceRange::getTokenRange(Var->getLocation());
  std::string BindingStr;
  llvm::raw_string_ostream OS(BindingStr);

  SmallVector<std::string> Names = getBindingNames();
  OS << "[" << llvm::join(Names, ", ") << "]";

  tooling::Replacement Repl(SM, DeleteRange, BindingStr);

  return Effect::mainFileEdit(SM, tooling::Replacements(Repl));
}

} // namespace
} // namespace clangd
} // namespace clang
