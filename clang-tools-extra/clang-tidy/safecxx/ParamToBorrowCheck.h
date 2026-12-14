//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_PARAMTOBORROWCHECK_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_PARAMTOBORROWCHECK_H

#include "../ClangTidyCheck.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

namespace clang::tidy::safecxx {

/// Suggests a Safe C++ borrow for a function parameter of lvalue reference or
/// pointer type, in code where '#feature on safety' is in effect.
///
/// - 'const T&', and 'T&' that the function never writes through, become
///   'const T^'. A shared borrow is formed implicitly from an lvalue, so call
///   sites stay as they are.
/// - 'T&' that the function writes through becomes 'T^', and each call site
///   borrows its argument with '^'.
/// - 'T*' that the function only dereferences ('*p', 'p->m') becomes
///   'const T^' or 'T^' by the same rule; a call site's '&x' becomes 'x' or
///   '^x'.
///
/// A change that rewrites call sites is made only when all of them are in
/// this translation unit: the function has internal linkage, its address
/// isn't taken, and no dependent call could name it. Otherwise the parameter
/// is reported without a fix. With the option RewriteExternalFunctions, a
/// function with external linkage is changed too, with its call sites in
/// this translation unit; calls elsewhere then fail to compile, and the
/// compiler's fix-it on each ('^x' for '&x') completes the change. In the body, member access works on a borrow
/// as on a reference or pointer; other uses of a reference parameter become
/// '*p'. Every declaration of the function in the translation unit is
/// rewritten.
///
/// For the user-facing documentation see:
/// https://clang.llvm.org/extra/clang-tidy/checks/safecxx/param-to-borrow.html
class ParamToBorrowCheck : public ClangTidyCheck {
public:
  ParamToBorrowCheck(StringRef Name, ClangTidyContext *Context)
      : ClangTidyCheck(Name, Context),
        RewriteExternalFunctions(
            Options.get("RewriteExternalFunctions", false)) {}
  void storeOptions(ClangTidyOptions::OptionMap &Opts) override {
    Options.store(Opts, "RewriteExternalFunctions", RewriteExternalFunctions);
  }
  bool isLanguageVersionSupported(const LangOptions &LangOpts) const override {
    return LangOpts.CPlusPlus;
  }
  void registerPPCallbacks(const SourceManager &SM, Preprocessor *PP,
                           Preprocessor *ModuleExpanderPP) override;
  void registerMatchers(ast_matchers::MatchFinder *Finder) override;
  void check(const ast_matchers::MatchFinder::MatchResult &Result) override;
  void onEndOfTranslationUnit() override;

private:
  void checkFunction(const FunctionDecl *FD);

  const bool RewriteExternalFunctions;
  /// The '#feature' state is the preprocessor's, which lives as long as the
  /// translation unit's AST.
  const Preprocessor *PP = nullptr;
  ASTContext *Context = nullptr;
  /// The function definitions to check, in the order they were found.
  llvm::SetVector<const FunctionDecl *> Definitions;
  /// Each function's references (declaration references and member
  /// expressions), by canonical declaration.
  llvm::DenseMap<const FunctionDecl *, SmallVector<const Expr *, 4>>
      References;
  /// The names that dependent calls look up; a function with one of these
  /// names may have callers that aren't resolved.
  llvm::DenseSet<DeclarationName> UnresolvedNames;
};

} // namespace clang::tidy::safecxx

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_PARAMTOBORROWCHECK_H
