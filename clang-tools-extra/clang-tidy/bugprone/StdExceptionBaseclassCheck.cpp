//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "StdExceptionBaseclassCheck.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ParentMapContext.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"

using namespace clang::ast_matchers;

namespace clang::tidy::bugprone {

void StdExceptionBaseclassCheck::registerMatchers(MatchFinder *Finder) {
  Finder->addMatcher(
      cxxThrowExpr(
          unless(has(expr(anyOf(isTypeDependent(), isValueDependent())))),
          // The thrown value is not derived from 'std::exception'.
          has(expr(unless(
              hasType(qualType(hasCanonicalType(hasDeclaration(cxxRecordDecl(
                  isSameOrDerivedFrom(hasName("::std::exception")))))))))),
          // This condition is always true, but will bind to the
          // template value if the thrown type is templated.
          optionally(has(
              expr(hasType(substTemplateTypeParmType().bind("templ_type"))))),
          // Bind to the declaration of the type of the value that
          // is thrown. 'optionally' is necessary because builtin types
          // are not 'namedDecl'.
          optionally(has(expr(hasType(namedDecl().bind("decl"))))))
          .bind("bad_throw"),
      this);
}

static const Stmt *constantEvaluationBranch(const IfStmt &If) {
  if (If.isConsteval())
    return If.isNegatedConsteval() ? If.getElse() : If.getThen();
  // An if constexpr condition is evaluated at compile time even when the
  // selected branch executes at runtime.
  if (If.isConstexpr())
    return nullptr;

  const Expr *Cond = If.getCond()->IgnoreParenImpCasts();
  const auto *Unary = dyn_cast<UnaryOperator>(Cond);
  const bool Negated = Unary && Unary->getOpcode() == UO_LNot;
  if (Negated)
    Cond = Unary->getSubExpr()->IgnoreParenImpCasts();
  const auto *Call = dyn_cast<CallExpr>(Cond);
  if (!Call)
    return nullptr;
  const auto *Callee = Call->getDirectCallee();
  if (!Callee || !Callee->isInStdNamespace() || !Callee->getIdentifier() ||
      Callee->getName() != "is_constant_evaluated")
    return nullptr;
  return Negated ? If.getElse() : If.getThen();
}

static bool isConstantEvaluationOnly(const CXXThrowExpr &Throw,
                                     ASTContext &Context) {
  DynTypedNode Node = DynTypedNode::create(Throw);
  while (true) {
    const auto Parents = Context.getParents(Node);
    if (Parents.size() != 1)
      return false;
    const auto &Parent = Parents[0];
    if (const auto *Function = Parent.get<FunctionDecl>())
      return Function->isConsteval();
    if (const auto *If = Parent.get<IfStmt>())
      if (const auto *Branch = constantEvaluationBranch(*If))
        if (Branch == Node.get<Stmt>())
          return true;
    Node = Parent;
  }
}

void StdExceptionBaseclassCheck::check(const MatchFinder::MatchResult &Result) {
  const auto *BadThrow = Result.Nodes.getNodeAs<CXXThrowExpr>("bad_throw");
  assert(BadThrow && "Did not match the throw expression");

  if (getLangOpts().CPlusPlus20 &&
      isConstantEvaluationOnly(*BadThrow, *Result.Context))
    return;

  diag(BadThrow->getSubExpr()->getBeginLoc(), "throwing an exception whose "
                                              "type %0 is not derived from "
                                              "'std::exception'")
      << BadThrow->getSubExpr()->getType() << BadThrow->getSourceRange();

  if (const auto *Template =
          Result.Nodes.getNodeAs<SubstTemplateTypeParmType>("templ_type"))
    diag(BadThrow->getSubExpr()->getBeginLoc(),
         "type %0 is a template instantiation of %1", DiagnosticIDs::Note)
        << BadThrow->getSubExpr()->getType()
        << Template->getReplacedParameter();

  if (const auto *TypeDecl = Result.Nodes.getNodeAs<NamedDecl>("decl"))
    diag(TypeDecl->getBeginLoc(), "type defined here", DiagnosticIDs::Note);
}

} // namespace clang::tidy::bugprone
