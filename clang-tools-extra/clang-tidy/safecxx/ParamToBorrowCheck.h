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

namespace clang::tidy::safecxx {

/// Suggests a Safe C++ borrow for a function parameter of lvalue reference
/// type, in code where '#feature on safety' is in effect:
///
/// - 'const T&' becomes 'const T^';
/// - 'T&' that the function never writes through becomes 'const T^';
/// - 'T&' that it writes through is reported without a fix: it becomes 'T^',
///   and every call site, in every translation unit, borrows its argument
///   with '^'.
///
/// A shared borrow is formed implicitly from an lvalue, so call sites stay as
/// they are. In the body, member access works on a borrow as on a reference;
/// other uses of the parameter become '*p'. Every declaration of the function
/// in the translation unit is rewritten.
///
/// For the user-facing documentation see:
/// https://clang.llvm.org/extra/clang-tidy/checks/safecxx/param-to-borrow.html
class ParamToBorrowCheck : public ClangTidyCheck {
public:
  ParamToBorrowCheck(StringRef Name, ClangTidyContext *Context)
      : ClangTidyCheck(Name, Context) {}
  bool isLanguageVersionSupported(const LangOptions &LangOpts) const override {
    return LangOpts.CPlusPlus;
  }
  void registerPPCallbacks(const SourceManager &SM, Preprocessor *PP,
                           Preprocessor *ModuleExpanderPP) override;
  void registerMatchers(ast_matchers::MatchFinder *Finder) override;
  void check(const ast_matchers::MatchFinder::MatchResult &Result) override;

private:
  /// The '#feature' state is the preprocessor's, which lives as long as the
  /// translation unit's AST.
  const Preprocessor *PP = nullptr;
};

} // namespace clang::tidy::safecxx

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_PARAMTOBORROWCHECK_H
