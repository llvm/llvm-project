//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "UniquePtrNonVirtualDestructorCheck.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"

using namespace clang::ast_matchers;

namespace clang::tidy::bugprone {

namespace {

AST_MATCHER(FunctionDecl, isDestroyingOperatorDelete) {
  return Node.isDestroyingOperatorDelete();
}

} // namespace

void UniquePtrNonVirtualDestructorCheck::registerMatchers(MatchFinder *Finder) {
  const auto UnsafeBase =
      cxxRecordDecl(unless(hasMethod(cxxDestructorDecl(isVirtual()))),
                    unless(isSameOrDerivedFrom(cxxRecordDecl(
                        hasMethod(isDestroyingOperatorDelete())))))
          .bind("base");

  const auto UniquePtrToBase = classTemplateSpecializationDecl(
      hasName("::std::unique_ptr"),
      hasTemplateArgument(0, refersToType(hasDeclaration(UnsafeBase))),
      hasTemplateArgument(1, refersToType(hasDeclaration(cxxRecordDecl(
                                 hasName("::std::default_delete"))))));

  const auto Derived =
      cxxRecordDecl(isDerivedFrom(equalsBoundNode("base"))).bind("derived");

  const auto UniquePtrToDerived = classTemplateSpecializationDecl(
      hasName("::std::unique_ptr"),
      hasTemplateArgument(0, refersToType(hasDeclaration(Derived))));

  const auto HasClassType = [](const auto &Class) {
    return hasType(hasCanonicalType(hasDeclaration(Class)));
  };
  const auto UniquePtrArg =
      expr(HasClassType(UniquePtrToDerived)).bind("argument");

  Finder->addMatcher(
      cxxConstructExpr(
          hasDeclaration(cxxConstructorDecl(ofClass(UniquePtrToBase))),
          argumentCountIs(1), hasArgument(0, UniquePtrArg)),
      this);
  Finder->addMatcher(
      cxxOperatorCallExpr(hasOverloadedOperatorName("="),
                          hasArgument(0, HasClassType(UniquePtrToBase)),
                          hasArgument(1, UniquePtrArg)),
      this);
}

void UniquePtrNonVirtualDestructorCheck::check(
    const MatchFinder::MatchResult &Result) {
  const auto *Base = Result.Nodes.getNodeAs<CXXRecordDecl>("base");
  const auto *Derived = Result.Nodes.getNodeAs<CXXRecordDecl>("derived");
  const auto *Argument = Result.Nodes.getNodeAs<Expr>("argument");

  diag(Argument->getBeginLoc(), "%0 may be deleted through a pointer to %1, "
                                "which has a non-virtual destructor")
      << Derived << Base << Argument->getSourceRange();
  diag(Base->getLocation(), "%0 declared here", DiagnosticIDs::Note) << Base;
}

} // namespace clang::tidy::bugprone
