//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FunctionPointerEqualityCheck.h"
#include "../utils/Matchers.h"
#include "../utils/OptionsUtils.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"

using namespace clang::ast_matchers;

namespace clang::tidy::portability {

FunctionPointerEqualityCheck::FunctionPointerEqualityCheck(
    StringRef Name, ClangTidyContext *Context)
    : ClangTidyCheck(Name, Context),
      KeyedContainerTypes(utils::options::parseStringList(
          Options.get("KeyedContainerTypes", "^::std::flat_map;"
                                             "^::std::flat_set;"
                                             "^::std::map;"
                                             "^::std::multimap;"
                                             "^::std::multiset;"
                                             "^::std::set;"
                                             "^::std::flat_multimap;"
                                             "^::std::flat_multiset;"
                                             "^::std::unordered_map;"
                                             "^::std::unordered_multimap;"
                                             "^::std::unordered_multiset;"
                                             "^::std::unordered_set"))) {}

void FunctionPointerEqualityCheck::registerMatchers(MatchFinder *Finder) {
  const auto CompileTimeOrUnevaluated =
      anyOf(hasAncestor(
                expr(anyOf(matchers::hasUnevaluatedContext(), constantExpr()))),
            hasAncestor(staticAssertDecl()),
            hasAncestor(typeLoc(loc(decltypeType()))));

  // Helps us ignore comparisons against nullptr_t/integers, as these are
  // always false positives.
  const auto IsBuiltin = hasEitherOperand(
      ignoringParenCasts(hasType(hasCanonicalType(builtinType()))));

  // Matching ptr == ptr, but not ptr == nullptr, or ptr == integer (function
  // pointers to 1 and -1 are frequently used for "invalid" function pointers).
  // Also match equality comparisons of member pointers that point to
  // functions.
  const auto FunctionPointerType = hasCanonicalType(anyOf(
      pointsTo(functionType()), memberPointerType(pointee(functionType()))));
  Finder->addMatcher(binaryOperator(hasAnyOperatorName("==", "!="),
                                    hasLHS(hasType(FunctionPointerType)),
                                    hasRHS(hasType(FunctionPointerType)),
                                    unless(IsBuiltin),
                                    unless(CompileTimeOrUnevaluated))
                         .bind("op"),
                     this);

  if (getLangOpts().CPlusPlus) {
    // Note, that while some of these containers check equality through the
    // `Compare` requirement, the `Compare` requirement mandates strict weak
    // ordering, which is unspecified behaviour or implementation defined
    // anyways when they don't default to std::less.
    const auto ContainerTypesMatcher =
        matchers::matchesAnyListedRegexName(KeyedContainerTypes);
    Finder->addMatcher(
        declaratorDecl(
            hasType(hasCanonicalType(
                recordType(hasDeclaration(classTemplateSpecializationDecl(
                    hasTemplateArgument(0, refersToType(FunctionPointerType)),
                    ContainerTypesMatcher))))),
            unless(isImplicit()))
            .bind("var"),
        this);
  }
}

void FunctionPointerEqualityCheck::check(
    const MatchFinder::MatchResult &Result) {
  const auto isCpp = getLangOpts().CPlusPlus;
  if (const auto *MatchedOp = Result.Nodes.getNodeAs<BinaryOperator>("op")) {
    diag(MatchedOp->getOperatorLoc(),
         "function pointers can unexpectedly compare equal "
         "when linked with '--icf=all', violating the %select{C|C++}0 "
         "language standard")
        << isCpp;
    diag(MatchedOp->getOperatorLoc(),
         "consider comparing unique identifiers instead of function pointers",
         DiagnosticIDs::Note);
    return;
  }
  if (!isCpp)
    return;
  if (const auto *MatchedDecl = Result.Nodes.getNodeAs<DeclaratorDecl>("var")) {
    const auto name{MatchedDecl->getDeclName()};
    constexpr llvm::StringRef msg{
        "associative or unordered container %select{|%1 }0"
        "with a function pointer key type "
        "can unexpectedly have key collisions "
        "when linked with '--icf=all', "
        "violating the C++ language standard"};
    diag(MatchedDecl->getLocation(), msg) << !name.isEmpty() << name;
    diag(MatchedDecl->getLocation(),
         "consider keying on unique identifiers instead of function pointers",
         DiagnosticIDs::Note);
  }
}

void FunctionPointerEqualityCheck::storeOptions(
    ClangTidyOptions::OptionMap &Opts) {
  Options.store(Opts, "KeyedContainerTypes",
                utils::options::serializeStringList(KeyedContainerTypes));
}

} // namespace clang::tidy::portability
