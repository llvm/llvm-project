//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "NoexceptMoveTraitCheck.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Type.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/ADT/STLExtras.h"

using namespace clang::ast_matchers;

namespace clang::tidy::performance {

// A record is "interesting" when it has at least one user-visible move
// constructor that is not deleted and whose exception specification does not
// resolve to noexcept. Implicitly declared or trivially-generated move ctors
// are typically noexcept and are intentionally ignored: the check fires only
// where a programmer wrote a move ctor whose missing noexcept turns a move
// into a copy at the use site.
static bool isNonNoexceptUserMoveCtor(const CXXConstructorDecl *Ctor) {
  if (!Ctor->isMoveConstructor() || Ctor->isDeleted() || Ctor->isImplicit())
    return false;
  const auto *FPT = Ctor->getType()->getAs<FunctionProtoType>();
  return FPT && !isUnresolvedExceptionSpec(FPT->getExceptionSpecType()) &&
         !FPT->isNothrow();
}

namespace {

// Matches a VarTemplateSpecializationDecl. Named to match the upstream
// matcher naming convention (classTemplateSpecializationDecl etc.).
const internal::VariadicDynCastAllOfMatcher<Decl, VarTemplateSpecializationDecl>
    varTemplateSpecializationDecl; // NOLINT(readability-identifier-naming)

AST_MATCHER(CXXRecordDecl, hasNonNoexceptMoveConstructor) {
  return Node.hasDefinition() &&
         llvm::any_of(Node.ctors(), isNonNoexceptUserMoveCtor);
}

} // namespace

void NoexceptMoveTraitCheck::registerMatchers(MatchFinder *Finder) {
  // Class-template instantiations of std::is_nothrow_move_constructible whose
  // template argument is a user record with a non-noexcept move ctor.
  Finder->addMatcher(
      classTemplateSpecializationDecl(
          hasName("::std::is_nothrow_move_constructible"),
          hasTemplateArgument(0,
                              refersToType(hasDeclaration(
                                  cxxRecordDecl(hasNonNoexceptMoveConstructor())
                                      .bind("record")))))
          .bind("trait"),
      this);

  // Variable template std::is_nothrow_move_constructible_v<T>.
  Finder->addMatcher(
      varTemplateSpecializationDecl(
          hasName("::std::is_nothrow_move_constructible_v"),
          hasTemplateArgument(0,
                              refersToType(hasDeclaration(
                                  cxxRecordDecl(hasNonNoexceptMoveConstructor())
                                      .bind("record")))))
          .bind("traitVar"),
      this);

  // std::move_if_noexcept call sites. The function template parameter is the
  // type whose move ctor noexcept-ness decides the move/copy fallback.
  Finder->addMatcher(
      callExpr(
          callee(functionDecl(hasName("::std::move_if_noexcept"))),
          hasArgument(0, expr(hasType(hasUnqualifiedDesugaredType(
                             recordType(hasDeclaration(
                                 cxxRecordDecl(hasNonNoexceptMoveConstructor())
                                     .bind("record"))))))))
          .bind("moveIfNoexcept"),
      this);
}

void NoexceptMoveTraitCheck::check(const MatchFinder::MatchResult &Result) {
  const auto *Record = Result.Nodes.getNodeAs<CXXRecordDecl>("record");
  if (!Record)
    return;
  const SourceManager &SM = *Result.SourceManager;

  SourceLocation UseLoc;
  const char *Why = nullptr;
  if (const auto *Trait =
          Result.Nodes.getNodeAs<ClassTemplateSpecializationDecl>("trait")) {
    UseLoc = Trait->getPointOfInstantiation();
    Why = "'std::is_nothrow_move_constructible'";
  } else if (const auto *TraitVar =
                 Result.Nodes.getNodeAs<VarTemplateSpecializationDecl>(
                     "traitVar")) {
    UseLoc = TraitVar->getPointOfInstantiation();
    Why = "'std::is_nothrow_move_constructible_v'";
  } else if (const auto *Call =
                 Result.Nodes.getNodeAs<CallExpr>("moveIfNoexcept")) {
    UseLoc = Call->getExprLoc();
    Why = "'std::move_if_noexcept'";
  } else {
    return;
  }

  // Standard-library internals instantiate these traits against their own
  // internal types (allocators, iterator proxies, etc.). Those instantiations
  // are not actionable for the user, and clang-tidy will also already
  // suppress diagnostics in system headers. Skip to keep the no-op path fast.
  if (UseLoc.isInvalid() || SM.isInSystemHeader(UseLoc))
    return;

  // The move ctor the user would annotate. Report the first non-noexcept one
  // as the note target.
  const auto Ctors = Record->ctors();
  const auto TargetIt = llvm::find_if(Ctors, isNonNoexceptUserMoveCtor);
  const CXXConstructorDecl *Target =
      TargetIt == Ctors.end() ? nullptr : *TargetIt;

  diag(UseLoc,
       "%0 is instantiated for %1 whose move constructor is not 'noexcept'; "
       "standard-library code will fall back to copying")
      << Why << Record;
  if (Target)
    diag(Target->getLocation(), "move constructor declared here",
         DiagnosticIDs::Note);
}

} // namespace clang::tidy::performance
