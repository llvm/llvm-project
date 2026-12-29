//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_PANICKINGCALLCHECK_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_PANICKINGCALLCHECK_H

#include "../ClangTidyCheck.h"
#include "llvm/ADT/StringMap.h"

namespace clang::tidy::safecxx {

/// Reports a call of a std2 function that can panic, and names the std2
/// function that reports the same condition in what it returns: 'get' for
/// 'operator[]', 'try_push_back' for 'push_back'.
///
/// A panic ends the program, so the check is for code that must not: it is
/// not part of any default set of checks. It knows std2's functions by name;
/// it doesn't follow calls into the program's own functions.
///
/// For the user-facing documentation see:
/// https://clang.llvm.org/extra/clang-tidy/checks/safecxx/panicking-call.html
class PanickingCallCheck : public ClangTidyCheck {
public:
  PanickingCallCheck(StringRef Name, ClangTidyContext *Context);
  bool isLanguageVersionSupported(const LangOptions &LangOpts) const override {
    return LangOpts.CPlusPlus;
  }
  void storeOptions(ClangTidyOptions::OptionMap &Opts) override;
  void registerMatchers(ast_matchers::MatchFinder *Finder) override;
  void check(const ast_matchers::MatchFinder::MatchResult &Result) override;

  /// What the check knows about one std2 function.
  struct Entry {
    /// When it panics, other than by running out of memory: "if the position
    /// is out of bounds". Empty when running out of memory is the only way.
    StringRef When;
    /// Whether it panics when memory runs out.
    bool Allocates;
    /// The function to call instead, or empty if std2 has none.
    StringRef Instead;
  };

private:
  void report(SourceLocation Loc, StringRef Name, const Entry &E);

  /// Whether to report a function that panics only when memory runs out.
  const bool AllocationFailure;
  /// The entries by "class::member", or by name for a function that is not a
  /// member.
  llvm::StringMap<Entry> Entries;
};

} // namespace clang::tidy::safecxx

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_SAFECXX_PANICKINGCALLCHECK_H
