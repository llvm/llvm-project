//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_MARKSAFECHECK_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_MARKSAFECHECK_H

#include "../ClangTidyCheck.h"
#include "llvm/ADT/DenseSet.h"

namespace clang::tidy::safecxx {

/// Reports a function definition that isn't declared 'safe', in code where
/// '#feature on safety' is in effect, with a fix that adds the 'safe'
/// specifier to every declaration of the function.
///
/// The check doesn't know whether the body is safe: after the fix, the
/// compiler's "unsafe in a safe context" errors list the operations to
/// rewrite or wrap in an 'unsafe' block. Virtual functions, lambdas,
/// C-variadic, defaulted, deleted, 'extern "C"' functions and 'main' are left
/// alone, as is a function with a declaration outside the safety feature or
/// in a macro.
///
/// For the user-facing documentation see:
/// https://clang.llvm.org/extra/clang-tidy/checks/safecxx/mark-safe.html
class MarkSafeCheck : public ClangTidyCheck {
public:
  MarkSafeCheck(StringRef Name, ClangTidyContext *Context)
      : ClangTidyCheck(Name, Context) {}
  bool isLanguageVersionSupported(const LangOptions &LangOpts) const override {
    return LangOpts.CPlusPlus;
  }
  void registerPPCallbacks(const SourceManager &SM, Preprocessor *PP,
                           Preprocessor *ModuleExpanderPP) override;
  void registerMatchers(ast_matchers::MatchFinder *Finder) override;
  void check(const ast_matchers::MatchFinder::MatchResult &Result) override;
  void onEndOfTranslationUnit() override { Inserted.clear(); }

private:
  /// The '#feature' state is the preprocessor's, which lives as long as the
  /// translation unit's AST.
  const Preprocessor *PP = nullptr;
  /// Where a specifier has been inserted in this translation unit. Explicit
  /// specializations of a member function template share the template's
  /// declaration, which gets the specifier once.
  llvm::DenseSet<SourceLocation> Inserted;
};

} // namespace clang::tidy::safecxx

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_MARKSAFECHECK_H
