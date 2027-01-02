//===-- UncheckedExpectedAccessModel.cpp ------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//  This file defines a dataflow analysis that detects unsafe accesses to the
//  values of `std::expected`, `tl::expected` and `bsl::expected` objects.
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/FlowSensitive/Models/UncheckedExpectedAccessModel.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
#include "clang/ASTMatchers/ASTMatchersMacros.h"
#include "clang/Analysis/FlowSensitive/Arena.h"
#include "clang/Analysis/FlowSensitive/Formula.h"
#include "clang/Analysis/FlowSensitive/StorageLocation.h"
#include "clang/Analysis/FlowSensitive/Value.h"

namespace clang {
namespace dataflow {

/// Returns true if `DC` is `std` or one of the top-level namespaces `tl` and
/// `bsl`, which hold `tl::expected` (https://github.com/TartanLlama/expected)
/// and `bsl::expected` (https://github.com/bloomberg/bde).
static bool isSupportedNamespace(const DeclContext &DC) {
  if (DC.isStdNamespace())
    return true;
  const auto *NS = dyn_cast<NamespaceDecl>(&DC);
  return NS != nullptr && NS->getDeclName().isIdentifier() &&
         (NS->getName() == "tl" || NS->getName() == "bsl") &&
         NS->getParent()->isTranslationUnit();
}

static bool isExpectedClass(const CXXRecordDecl &RD) {
  return RD.getDeclName().isIdentifier() && RD.getName() == "expected" &&
         isSupportedNamespace(*RD.getDeclContext());
}

/// Returns the name of the expected class `RD` to show in diagnostics.
static llvm::StringRef getExpectedTypeName(const CXXRecordDecl &RD) {
  if (RD.getDeclContext()->isStdNamespace())
    return "std::expected";
  return cast<NamespaceDecl>(RD.getDeclContext())->getName() == "bsl"
             ? "bsl::expected"
             : "tl::expected";
}

// Classes derived from the expected class are deliberately not
// supported.
static bool isExpectedType(QualType Ty) {
  const CXXRecordDecl *RD = Ty->getAsCXXRecordDecl();
  return RD != nullptr && isExpectedClass(*RD);
}

/// Returns true if `Ty` is a supported expected type whose value type is
/// `void`, e.g. `std::expected<void, E>`.
static bool isVoidExpectedType(QualType Ty) {
  const auto *CTSD = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
      Ty->getAsCXXRecordDecl());
  if (CTSD == nullptr || !isExpectedClass(*CTSD))
    return false;
  const TemplateArgument &ValueType = CTSD->getTemplateArgs()[0];
  return ValueType.getKind() == TemplateArgument::Type &&
         ValueType.getAsType()->isVoidType();
}

/// Returns the expected class of the object that `Receiver`, the object
/// argument of a member call, refers or points to. Returns null for other
/// objects, including those of classes derived from an expected.
static const CXXRecordDecl *getReceiverExpectedClass(const Expr *Receiver) {
  if (Receiver == nullptr)
    return nullptr;

  // Skip the implicit conversion to the class that declares the method.
  Receiver = Receiver->IgnoreParens();
  while (const auto *Cast = dyn_cast<ImplicitCastExpr>(Receiver)) {
    if (Cast->getCastKind() != CK_UncheckedDerivedToBase &&
        Cast->getCastKind() != CK_DerivedToBase &&
        Cast->getCastKind() != CK_NoOp)
      break;
    Receiver = Cast->getSubExpr()->IgnoreParens();
  }

  QualType Ty = Receiver->getType();
  if (Ty->isPointerType())
    Ty = Ty->getPointeeType();
  return isExpectedType(Ty) ? Ty->getAsCXXRecordDecl() : nullptr;
}

namespace {

using namespace ::clang::ast_matchers;

using LatticeTransferState = TransferState<NoopLattice>;

AST_MATCHER(CXXRecordDecl, expectedClass) { return isExpectedClass(Node); }

AST_MATCHER(CXXRecordDecl, unexpectedClass) {
  return Node.getDeclName().isIdentifier() && Node.getName() == "unexpected" &&
         isSupportedNamespace(*Node.getDeclContext());
}

AST_MATCHER(CXXMemberCallExpr, hasExpectedReceiver) {
  return getReceiverExpectedClass(Node.getImplicitObjectArgument()) != nullptr;
}

AST_MATCHER(CXXOperatorCallExpr, isMemberOfExpectedReceiver) {
  return isa_and_nonnull<CXXMethodDecl>(Node.getCalleeDecl()) &&
         getReceiverExpectedClass(Node.getArg(0)) != nullptr;
}

auto expectedMemberCall(ast_matchers::internal::Matcher<NamedDecl> Name) {
  return cxxMemberCallExpr(callee(cxxMethodDecl(Name)), hasExpectedReceiver());
}

auto expectedOperatorCall(ArrayRef<StringRef> Names) {
  return cxxOperatorCallExpr(hasAnyOverloadedOperatorName(Names),
                             isMemberOfExpectedReceiver());
}

auto hasExpectedType() {
  return hasType(hasUnqualifiedDesugaredType(
      recordType(hasDeclaration(cxxRecordDecl(expectedClass())))));
}

auto hasUnexpectedType() {
  return hasType(hasUnqualifiedDesugaredType(
      recordType(hasDeclaration(cxxRecordDecl(unexpectedClass())))));
}

/// Matches `operator==` and `operator!=` calls between an expected and an
/// operand that matches `Other`, in either order.
auto expectedComparisonCall(
    const ast_matchers::internal::Matcher<Expr> &Other) {
  return cxxOperatorCallExpr(
      hasAnyOverloadedOperatorName("==", "!="), argumentCountIs(2),
      anyOf(allOf(hasArgument(0, hasExpectedType()), hasArgument(1, Other)),
            allOf(hasArgument(0, Other), hasArgument(1, hasExpectedType()))));
}

auto expectedEqualityCall() {
  return expectedComparisonCall(hasExpectedType());
}

auto expectedValueEqualityCall() {
  return expectedComparisonCall(
      unless(anyOf(hasExpectedType(), hasUnexpectedType())));
}

auto expectedUnexpectedEqualityCall() {
  return expectedComparisonCall(hasUnexpectedType());
}

// Copy and move constructors are handled by the framework.
auto expectedConstructor() {
  return cxxConstructExpr(hasDeclaration(cxxConstructorDecl(
      ofClass(expectedClass()),
      unless(anyOf(isCopyConstructor(), isMoveConstructor())))));
}

auto isErrorStateArgument() {
  return expr(
      anyOf(hasType(namedDecl(hasAnyName("std::unexpect_t", "tl::unexpect_t",
                                         "bsl::unexpect_t"))),
            hasUnexpectedType()));
}

// `expected(unexpect_t, ...)`, `expected(const unexpected<G> &)` and
// `expected(unexpected<G> &&)`.
auto expectedErrorConstructor() {
  return cxxConstructExpr(expectedConstructor(),
                          hasArgument(0, isErrorStateArgument()));
}

// Matches constructor templates whose parameter `Index` is an `expected<U, G>`
// and is the last one without a default argument. They are matched by
// declaration since `expected(U &&)` may also take an `expected`.
AST_MATCHER_P(CXXConstructorDecl, isConvertingFromExpectedParam, unsigned,
              Index) {
  const FunctionTemplateDecl *Template = Node.getPrimaryTemplate();
  if (Template == nullptr)
    return false;
  const FunctionDecl *Pattern = Template->getTemplatedDecl();
  // `bsl::expected` constrains its constructors with defaulted parameters.
  if (Pattern->getMinRequiredArguments() != Index + 1)
    return false;
  const auto *ParamType = Pattern->getParamDecl(Index)
                              ->getType()
                              .getNonReferenceType()
                              ->getAs<TemplateSpecializationType>();
  if (ParamType == nullptr)
    return false;
  const auto *ParamTemplate = dyn_cast_or_null<ClassTemplateDecl>(
      ParamType->getTemplateName().getAsTemplateDecl());
  return ParamTemplate != nullptr &&
         isExpectedClass(*ParamTemplate->getTemplatedDecl());
}

// `expected(const expected<U, G> &)` and `expected(expected<U, G> &&)`.
auto expectedConvertingConstructor() {
  return cxxConstructExpr(
      expectedConstructor(),
      hasDeclaration(cxxConstructorDecl(isConvertingFromExpectedParam(0))));
}

// `expected(allocator_arg_t, allocator, ...)`. Only `bsl::expected` has these
// constructors.
auto expectedAllocatorExtendedConstructor() {
  return cxxConstructExpr(
      expectedConstructor(),
      hasArgument(0, hasType(namedDecl(hasAnyName("std::allocator_arg_t",
                                                  "bsl::allocator_arg_t")))));
}

// Allocator-extended versions of the constructors that are matched by
// `expectedErrorConstructor`.
auto expectedAllocatorExtendedErrorConstructor() {
  return cxxConstructExpr(expectedAllocatorExtendedConstructor(),
                          hasArgument(2, isErrorStateArgument()));
}

// `expected(allocator_arg_t, allocator, const expected &)` and
// `expected(allocator_arg_t, allocator, expected &&)`.
AST_MATCHER(CXXConstructorDecl, isAllocatorExtendedCopyOrMove) {
  return Node.getPrimaryTemplate() == nullptr && Node.getNumParams() == 3 &&
         isExpectedType(Node.getParamDecl(2)->getType().getNonReferenceType());
}

// Allocator-extended versions of the copy, move and converting constructors.
auto expectedAllocatorExtendedConvertingConstructor() {
  return cxxConstructExpr(
      expectedAllocatorExtendedConstructor(),
      hasDeclaration(cxxConstructorDecl(anyOf(
          isConvertingFromExpectedParam(2), isAllocatorExtendedCopyOrMove()))));
}

// Copy and move assignments are handled by the framework.
auto expectedAssignment() {
  return cxxOperatorCallExpr(
      hasOverloadedOperatorName("="), argumentCountIs(2),
      callee(cxxMethodDecl(ofClass(expectedClass()),
                           unless(anyOf(isCopyAssignmentOperator(),
                                        isMoveAssignmentOperator())))));
}

// `operator=(const unexpected<G> &)` and `operator=(unexpected<G> &&)`.
auto expectedErrorAssignment() {
  return cxxOperatorCallExpr(expectedAssignment(),
                             hasArgument(1, hasUnexpectedType()));
}

auto makeUnexpectedErrorCall() {
  return callExpr(callee(functionDecl(hasName("::bsl::make_unexpected_error"))),
                  hasExpectedType());
}

auto isCallReturningExpected() { return callExpr(hasExpectedType()); }

/// Ensures that `E` is mapped to a `BoolValue` and returns its formula.
const Formula &forceBoolValue(Environment &Env, const Expr &E) {
  auto *Value = Env.get<BoolValue>(E);
  if (Value != nullptr)
    return Value->formula();

  Value = &Env.makeAtomicBoolValue();
  Env.setValue(E, *Value);
  return Value->formula();
}

/// Returns the formula that is true if and only if the operands of the
/// `operator==` or `operator!=` call `E` are equal.
const Formula &equalityFormula(Environment &Env, const CXXOperatorCallExpr &E) {
  const Formula &Result = forceBoolValue(Env, E);
  if (E.getOperator() == OO_ExclaimEqual)
    return Env.arena().makeNot(Result);
  return Result;
}

/// Returns the expected operand of the comparison `E`, which has exactly one.
const Expr &getExpectedOperand(const CXXOperatorCallExpr &E) {
  if (isExpectedType(E.getArg(0)->getType()))
    return *E.getArg(0);

  assert(isExpectedType(E.getArg(1)->getType()) &&
         "comparison must have an expected operand");
  return *E.getArg(1);
}

StorageLocation &locForHasValue(const RecordStorageLocation &ExpectedLoc) {
  return ExpectedLoc.getSyntheticField("has_value");
}

/// Returns the symbolic value that represents the "has_value" property of the
/// expected at `ExpectedLoc`. Returns null if `ExpectedLoc` is null or is not
/// the location of a supported expected object (e.g. of a
/// derived class object).
BoolValue *getHasValue(Environment &Env, RecordStorageLocation *ExpectedLoc) {
  if (ExpectedLoc == nullptr || !isExpectedType(ExpectedLoc->getType()))
    return nullptr;
  StorageLocation &HasValueLoc = locForHasValue(*ExpectedLoc);
  auto *HasValueVal = Env.get<BoolValue>(HasValueLoc);
  if (HasValueVal == nullptr) {
    HasValueVal = &Env.makeAtomicBoolValue();
    Env.setValue(HasValueLoc, *HasValueVal);
  }
  return HasValueVal;
}

/// Sets `HasValueVal` as the symbolic value that represents the "has_value"
/// property of the expected at `ExpectedLoc`. Does nothing if `ExpectedLoc` is
/// null or is not the location of a supported expected object (e.g. of a
/// derived class object).
void setHasValue(RecordStorageLocation *ExpectedLoc, BoolValue &HasValueVal,
                 Environment &Env) {
  if (ExpectedLoc == nullptr || !isExpectedType(ExpectedLoc->getType()))
    return;
  Env.setValue(locForHasValue(*ExpectedLoc), HasValueVal);
}

void transferHasValueCall(const CXXMemberCallExpr *E,
                          const MatchFinder::MatchResult &,
                          LatticeTransferState &State) {
  if (BoolValue *HasValueVal =
          getHasValue(State.Env, getImplicitObjectLocation(*E, State.Env)))
    State.Env.setValue(*E, *HasValueVal);
}

void transferEmplaceCall(const CXXMemberCallExpr *E,
                         const MatchFinder::MatchResult &,
                         LatticeTransferState &State) {
  setHasValue(getImplicitObjectLocation(*E, State.Env),
              State.Env.getBoolLiteralValue(true), State.Env);
}

void transferTransformCall(const CXXMemberCallExpr *E,
                           const MatchFinder::MatchResult &,
                           LatticeTransferState &State) {
  // `transform` maps the value and `transform_error` maps the error, so the
  // result holds a value if and only if the source does.
  if (BoolValue *HasValueVal =
          getHasValue(State.Env, getImplicitObjectLocation(*E, State.Env)))
    setHasValue(&State.Env.getResultObjectLocation(*E), *HasValueVal,
                State.Env);
}

void transferExpectedEqualityCall(const CXXOperatorCallExpr *E,
                                  const MatchFinder::MatchResult &,
                                  LatticeTransferState &State) {
  Environment &Env = State.Env;
  BoolValue *LHasValueVal =
      getHasValue(Env, Env.get<RecordStorageLocation>(*E->getArg(0)));
  BoolValue *RHasValueVal =
      getHasValue(Env, Env.get<RecordStorageLocation>(*E->getArg(1)));
  if (LHasValueVal == nullptr || RHasValueVal == nullptr)
    return;

  Arena &A = Env.arena();
  const Formula &EqVal = equalityFormula(Env, *E);
  const Formula &LHasValue = LHasValueVal->formula();
  const Formula &RHasValue = RHasValueVal->formula();

  // Equal expecteds either both hold a value or both hold an error. Nothing
  // more follows in general: the values (or errors) themselves may differ.
  Env.assume(A.makeImplies(EqVal, A.makeEquals(LHasValue, RHasValue)));

  // `expected<void, E>` objects that both hold a value are always equal.
  if (isVoidExpectedType(E->getArg(0)->getType()) &&
      isVoidExpectedType(E->getArg(1)->getType()))
    Env.assume(A.makeImplies(A.makeAnd(LHasValue, RHasValue), EqVal));
}

void transferExpectedValueEqualityCall(const CXXOperatorCallExpr *E,
                                       const MatchFinder::MatchResult &,
                                       LatticeTransferState &State) {
  Environment &Env = State.Env;
  BoolValue *HasValueVal =
      getHasValue(Env, Env.get<RecordStorageLocation>(getExpectedOperand(*E)));
  if (HasValueVal == nullptr)
    return;

  // `e == v` --> `e.has_value() && *e == v`
  Env.assume(Env.arena().makeImplies(equalityFormula(Env, *E),
                                     HasValueVal->formula()));
}

void transferExpectedUnexpectedEqualityCall(const CXXOperatorCallExpr *E,
                                            const MatchFinder::MatchResult &,
                                            LatticeTransferState &State) {
  Environment &Env = State.Env;
  BoolValue *HasValueVal =
      getHasValue(Env, Env.get<RecordStorageLocation>(getExpectedOperand(*E)));
  if (HasValueVal == nullptr)
    return;

  // `e == u` --> `!e.has_value() && e.error() == u.error()`
  Arena &A = Env.arena();
  Env.assume(A.makeImplies(equalityFormula(Env, *E),
                           A.makeNot(HasValueVal->formula())));
}

void constructExpected(const CXXConstructExpr &E, BoolValue &HasValueVal,
                       Environment &Env) {
  setHasValue(&Env.getResultObjectLocation(E), HasValueVal, Env);
}

void transferValueConstructor(const CXXConstructExpr *E,
                              const MatchFinder::MatchResult &,
                              LatticeTransferState &State) {
  constructExpected(*E, State.Env.getBoolLiteralValue(true), State.Env);
}

void transferErrorConstructor(const CXXConstructExpr *E,
                              const MatchFinder::MatchResult &,
                              LatticeTransferState &State) {
  constructExpected(*E, State.Env.getBoolLiteralValue(false), State.Env);
}

/// The new expected holds a value if and only if `Source` does.
void constructFromExpected(const CXXConstructExpr &E, const Expr &Source,
                           Environment &Env) {
  if (BoolValue *HasValueVal =
          getHasValue(Env, Env.get<RecordStorageLocation>(Source)))
    constructExpected(E, *HasValueVal, Env);
}

void transferConvertingConstructor(const CXXConstructExpr *E,
                                   const MatchFinder::MatchResult &,
                                   LatticeTransferState &State) {
  constructFromExpected(*E, *E->getArg(0), State.Env);
}

void transferAllocatorExtendedConvertingConstructor(
    const CXXConstructExpr *E, const MatchFinder::MatchResult &,
    LatticeTransferState &State) {
  constructFromExpected(*E, *E->getArg(2), State.Env);
}

void assignExpected(const CXXOperatorCallExpr &E, BoolValue &HasValueVal,
                    Environment &Env) {
  auto *Loc = Env.get<RecordStorageLocation>(*E.getArg(0));
  if (Loc == nullptr)
    return;
  setHasValue(Loc, HasValueVal, Env);
  // Assign a storage location for the whole expression.
  Env.setStorageLocation(E, *Loc);
}

void transferValueAssignment(const CXXOperatorCallExpr *E,
                             const MatchFinder::MatchResult &,
                             LatticeTransferState &State) {
  assignExpected(*E, State.Env.getBoolLiteralValue(true), State.Env);
}

void transferErrorAssignment(const CXXOperatorCallExpr *E,
                             const MatchFinder::MatchResult &,
                             LatticeTransferState &State) {
  assignExpected(*E, State.Env.getBoolLiteralValue(false), State.Env);
}

void transferMakeUnexpectedErrorCall(const CallExpr *E,
                                     const MatchFinder::MatchResult &,
                                     LatticeTransferState &State) {
  setHasValue(&State.Env.getResultObjectLocation(*E),
              State.Env.getBoolLiteralValue(false), State.Env);
}

void transferCallReturningExpected(const CallExpr *E,
                                   const MatchFinder::MatchResult &,
                                   LatticeTransferState &State) {
  RecordStorageLocation *Loc = nullptr;
  if (E->isPRValue()) {
    Loc = &State.Env.getResultObjectLocation(*E);
  } else {
    Loc = State.Env.get<RecordStorageLocation>(*E);
    if (Loc == nullptr) {
      Loc = &cast<RecordStorageLocation>(State.Env.createStorageLocation(*E));
      State.Env.setStorageLocation(*E, *Loc);
    }
  }
  // The framework initializes fields (including the "has_value" synthetic
  // field) in some cases. Otherwise, `getHasValue` initializes it on demand
  // here.
  getHasValue(State.Env, Loc);
}

// FIXME: Model `swap`.
auto buildTransferMatchSwitch() {
  return CFGMatchSwitchBuilder<LatticeTransferState>()
      // expected::has_value, expected::operator bool
      .CaseOfCFGStmt<CXXMemberCallExpr>(
          expectedMemberCall(hasAnyName("has_value", "operator bool")),
          transferHasValueCall)
      // expected::emplace
      .CaseOfCFGStmt<CXXMemberCallExpr>(expectedMemberCall(hasName("emplace")),
                                        transferEmplaceCall)
      // expected::transform, expected::transform_error, and their
      // `tl::expected` aliases expected::map, expected::map_error
      .CaseOfCFGStmt<CXXMemberCallExpr>(
          expectedMemberCall(
              hasAnyName("transform", "transform_error", "map", "map_error")),
          transferTransformCall)
      // operator==, operator!= between two expecteds
      .CaseOfCFGStmt<CXXOperatorCallExpr>(expectedEqualityCall(),
                                          transferExpectedEqualityCall)
      // operator==, operator!= between an expected and a value
      .CaseOfCFGStmt<CXXOperatorCallExpr>(expectedValueEqualityCall(),
                                          transferExpectedValueEqualityCall)
      // operator==, operator!= between an expected and an unexpected
      .CaseOfCFGStmt<CXXOperatorCallExpr>(
          expectedUnexpectedEqualityCall(),
          transferExpectedUnexpectedEqualityCall)
      // expected::expected (unexpect_t, unexpected)
      .CaseOfCFGStmt<CXXConstructExpr>(expectedErrorConstructor(),
                                       transferErrorConstructor)
      // expected::expected (converting)
      .CaseOfCFGStmt<CXXConstructExpr>(expectedConvertingConstructor(),
                                       transferConvertingConstructor)
      // bsl::expected::expected (allocator, then unexpect_t or unexpected)
      .CaseOfCFGStmt<CXXConstructExpr>(
          expectedAllocatorExtendedErrorConstructor(), transferErrorConstructor)
      // bsl::expected::expected (allocator, then copy, move or converting)
      .CaseOfCFGStmt<CXXConstructExpr>(
          expectedAllocatorExtendedConvertingConstructor(),
          transferAllocatorExtendedConvertingConstructor)
      // expected::expected (value, default, in place)
      .CaseOfCFGStmt<CXXConstructExpr>(expectedConstructor(),
                                       transferValueConstructor)
      // expected::operator= (unexpected)
      .CaseOfCFGStmt<CXXOperatorCallExpr>(expectedErrorAssignment(),
                                          transferErrorAssignment)
      // expected::operator= (value)
      .CaseOfCFGStmt<CXXOperatorCallExpr>(expectedAssignment(),
                                          transferValueAssignment)
      // bsl::make_unexpected_error
      .CaseOfCFGStmt<CallExpr>(makeUnexpectedErrorCall(),
                               transferMakeUnexpectedErrorCall)
      // other cases of returning expected
      .CaseOfCFGStmt<CallExpr>(isCallReturningExpected(),
                               transferCallReturningExpected)
      .Build();
}

/// `Receiver` is the object argument of the called accessor.
llvm::SmallVector<UncheckedExpectedAccessDiagnostic>
diagnoseAccess(SourceLocation AccessLoc, UncheckedExpectedAccessKind Kind,
               const Expr *Receiver, const RecordStorageLocation *ExpectedLoc,
               const Environment &Env) {
  if (ExpectedLoc != nullptr) {
    // The object may still be of a derived class, e.g. after an explicit cast,
    // whose location has no "has_value" field.
    if (!isExpectedType(ExpectedLoc->getType()))
      return {};
    if (auto *HasValueVal = Env.get<BoolValue>(locForHasValue(*ExpectedLoc))) {
      // The value may only be accessed if the expected holds a value, and the
      // error only if it does not.
      const Formula &Safe = Kind == UncheckedExpectedAccessKind::Value
                                ? HasValueVal->formula()
                                : Env.arena().makeNot(HasValueVal->formula());
      if (Env.proves(Safe))
        return {};
    }
  }

  return {{AccessLoc, Kind,
           getExpectedTypeName(*getReceiverExpectedClass(Receiver))}};
}

auto buildDiagnoseMatchSwitch(
    const UncheckedExpectedAccessModelOptions &Options) {
  auto DiagBuilder =
      CFGMatchSwitchBuilder<
          const Environment,
          llvm::SmallVector<UncheckedExpectedAccessDiagnostic>>()
          // expected::operator*, expected::operator->
          .CaseOfCFGStmt<CXXOperatorCallExpr>(
              expectedOperatorCall({"*", "->"}),
              [](const CXXOperatorCallExpr *E, const MatchFinder::MatchResult &,
                 const Environment &Env) {
                // `getExprLoc` of `operator->` is the start of the object
                // expression, so point at the operator token instead.
                return diagnoseAccess(
                    E->getOperatorLoc(), UncheckedExpectedAccessKind::Value,
                    E->getArg(0), Env.get<RecordStorageLocation>(*E->getArg(0)),
                    Env);
              })
          // expected::error
          .CaseOfCFGStmt<CXXMemberCallExpr>(
              expectedMemberCall(hasName("error")),
              [](const CXXMemberCallExpr *E, const MatchFinder::MatchResult &,
                 const Environment &Env) {
                return diagnoseAccess(E->getExprLoc(),
                                      UncheckedExpectedAccessKind::Error,
                                      E->getImplicitObjectArgument(),
                                      getImplicitObjectLocation(*E, Env), Env);
              });

  auto Builder =
      Options.IgnoreValueCalls
          ? std::move(DiagBuilder)
          : std::move(DiagBuilder)
                // expected::value
                .CaseOfCFGStmt<CXXMemberCallExpr>(
                    expectedMemberCall(hasName("value")),
                    [](const CXXMemberCallExpr *E,
                       const MatchFinder::MatchResult &,
                       const Environment &Env) {
                      return diagnoseAccess(
                          E->getExprLoc(), UncheckedExpectedAccessKind::Value,
                          E->getImplicitObjectArgument(),
                          getImplicitObjectLocation(*E, Env), Env);
                    });

  return std::move(Builder).Build();
}

} // namespace

ast_matchers::StatementMatcher
UncheckedExpectedAccessModel::callToExpectedClass() {
  return callExpr(anyOf(cxxMemberCallExpr(hasExpectedReceiver()),
                        cxxOperatorCallExpr(isMemberOfExpectedReceiver())));
}

UncheckedExpectedAccessModel::UncheckedExpectedAccessModel(ASTContext &Ctx,
                                                           Environment &Env)
    : DataflowAnalysis<UncheckedExpectedAccessModel, NoopLattice>(Ctx),
      TransferMatchSwitch(buildTransferMatchSwitch()) {
  Env.getDataflowAnalysisContext().setSyntheticFieldCallback(
      [&Ctx](QualType Ty) -> llvm::StringMap<QualType> {
        if (!isExpectedType(Ty))
          return {};
        return {{"has_value", Ctx.BoolTy}};
      });
}

void UncheckedExpectedAccessModel::transfer(const CFGElement &Elt,
                                            NoopLattice &L, Environment &Env) {
  LatticeTransferState State(L, Env);
  TransferMatchSwitch(Elt, getASTContext(), State);
}

UncheckedExpectedAccessDiagnoser::UncheckedExpectedAccessDiagnoser(
    UncheckedExpectedAccessModelOptions Options)
    : DiagnoseMatchSwitch(buildDiagnoseMatchSwitch(Options)) {}

} // namespace dataflow
} // namespace clang
