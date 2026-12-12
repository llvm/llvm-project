//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_PERFORMANCE_NOEXCEPTMOVETRAITCHECK_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_PERFORMANCE_NOEXCEPTMOVETRAITCHECK_H

#include "../ClangTidyCheck.h"

namespace clang::tidy::performance {

/// Flags user types whose move constructor is not ``noexcept`` at the point
/// where the compiler is asked about that very property, i.e. at
/// instantiations of ``std::is_nothrow_move_constructible[_v]`` and at calls
/// to ``std::move_if_noexcept``. In those contexts the missing ``noexcept``
/// silently downgrades a move into a copy in standard-library code.
///
/// Complementary to ``performance-noexcept-move-constructor``, which flags
/// every move ctor regardless of whether anything downstream cares.
///
/// For the user-facing documentation see:
/// https://clang.llvm.org/extra/clang-tidy/checks/performance/noexcept-move-trait.html
class NoexceptMoveTraitCheck : public ClangTidyCheck {
public:
  NoexceptMoveTraitCheck(StringRef Name, ClangTidyContext *Context)
      : ClangTidyCheck(Name, Context) {}
  void registerMatchers(ast_matchers::MatchFinder *Finder) override;
  void check(const ast_matchers::MatchFinder::MatchResult &Result) override;
  bool isLanguageVersionSupported(const LangOptions &LangOpts) const override {
    return LangOpts.CPlusPlus;
  }
};

} // namespace clang::tidy::performance

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_PERFORMANCE_NOEXCEPTMOVETRAITCHECK_H
