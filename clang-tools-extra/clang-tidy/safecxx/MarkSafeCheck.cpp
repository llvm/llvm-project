//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MarkSafeCheck.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/TypeLoc.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/Preprocessor.h"

using namespace clang::ast_matchers;

namespace clang::tidy::safecxx {

void MarkSafeCheck::registerPPCallbacks(const SourceManager &,
                                        Preprocessor *PP, Preprocessor *) {
  this->PP = PP;
}

void MarkSafeCheck::registerMatchers(MatchFinder *Finder) {
  Finder->addMatcher(
      functionDecl(isDefinition(), unless(isImplicit()),
                   unless(isExpansionInSystemHeader()),
                   unless(ast_matchers::isTemplateInstantiation()),
                   unless(isDeleted()), unless(isDefaulted()),
                   unless(isExternC()), unless(isMain()), unless(isVariadic()),
                   unless(cxxMethodDecl(anyOf(isVirtual(), isOverride(),
                                              ofClass(isLambda())))))
          .bind("fn"),
      this);
}

/// Where the safe-specifier goes in \p FD's declarator: after the
/// cv-qualifiers, ref-qualifier and exception specification, before
/// attributes, a trailing return type and virt-specifiers. Returns the
/// location to insert at and sets \p Before when the text goes before the
/// token there rather than after it.
static SourceLocation safeSpecifierLoc(const FunctionDecl *FD,
                                       const SourceManager &SM,
                                       const LangOptions &LO, bool &Before) {
  FunctionTypeLoc FTL = FD->getFunctionTypeLoc();
  if (!FTL)
    return {};
  SourceLocation End = FTL.getLocalRangeEnd();
  if (End.isInvalid() || End.isMacroID())
    return {};
  Token Tok;
  if (Lexer::getRawToken(End, Tok, SM, LO, /*IgnoreWhiteSpace=*/true))
    return {};
  // With a trailing return type the declarator's end is the '->'.
  Before = Tok.is(tok::arrow);
  return Before ? End : Lexer::getLocForEndOfToken(End, 0, SM, LO);
}

void MarkSafeCheck::check(const MatchFinder::MatchResult &Result) {
  const auto *FD = Result.Nodes.getNodeAs<FunctionDecl>("fn");
  if (!FD || !PP)
    return;
  const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
  if (!FPT || FPT->isSafe())
    return;
  const SourceManager &SM = *Result.SourceManager;
  const LangOptions &LO = getLangOpts();

  // Every declaration gets the specifier, since it is part of the function's
  // type, so each must be in code with the safety feature, outside macros.
  SmallVector<FixItHint, 2> Fixes;
  for (const FunctionDecl *Redecl : FD->redecls()) {
    SourceLocation Loc = Redecl->getLocation();
    if (Loc.isMacroID() ||
        !PP->isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                     Loc))
      return;
    bool Before = false;
    SourceLocation At = safeSpecifierLoc(Redecl, SM, LO, Before);
    if (At.isInvalid())
      return;
    if (Inserted.contains(At))
      continue;
    Fixes.push_back(
        FixItHint::CreateInsertion(At, Before ? "safe " : " safe"));
  }
  for (const FixItHint &Fix : Fixes)
    Inserted.insert(Fix.RemoveRange.getBegin());

  auto Diag = diag(FD->getLocation(), "function %0 is not declared 'safe'")
              << FD;
  for (const FixItHint &Fix : Fixes)
    Diag << Fix;
}

} // namespace clang::tidy::safecxx
