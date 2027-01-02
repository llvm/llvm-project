//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_PERFORMANCE_UNNECESSARYCONSTREFPARAMCHECK_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_PERFORMANCE_UNNECESSARYCONSTREFPARAMCHECK_H

#include "../ClangTidyCheck.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include <vector>

namespace clang::tidy::performance {

/// Flags const reference parameters of cheap to copy types that could be passed
/// by value instead.
///
/// For the user-facing documentation see:
/// https://clang.llvm.org/extra/clang-tidy/checks/performance/unnecessary-const-ref-param.html
class UnnecessaryConstRefParamCheck : public ClangTidyCheck {
public:
  UnnecessaryConstRefParamCheck(StringRef Name, ClangTidyContext *Context);
  void registerPPCallbacks(const SourceManager &SM, Preprocessor *PP,
                           Preprocessor *ModuleExpanderPP) override;
  void registerMatchers(ast_matchers::MatchFinder *Finder) override;
  void check(const ast_matchers::MatchFinder::MatchResult &Result) override;
  void storeOptions(ClangTidyOptions::OptionMap &Opts) override;
  void onEndOfTranslationUnit() override;
  bool isLanguageVersionSupported(const LangOptions &LangOpts) const override {
    return LangOpts.CPlusPlus;
  }

  // The files that each file includes directly.
  using IncludeGraph = llvm::DenseMap<const FileEntry *,
                                      llvm::SmallVector<const FileEntry *, 8>>;

private:
  struct Candidate {
    const FunctionDecl *Function;
    const ParmVarDecl *Param;
  };

  void diagnose(const Candidate &C);

  const std::vector<StringRef> ValueTypes;
  ASTContext *Context = nullptr;
  IncludeGraph Includes;
  // Parameters that could be passed by value. They are reported at the end of
  // the translation unit, once every use of their function has been seen.
  std::vector<Candidate> Candidates;
  // References to functions that are the callee of a call.
  llvm::SmallPtrSet<const DeclRefExpr *, 32> CalleeRefs;
  // Every reference to a function that has a candidate parameter.
  std::vector<const DeclRefExpr *> FunctionRefs;
};

} // namespace clang::tidy::performance

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_PERFORMANCE_UNNECESSARYCONSTREFPARAMCHECK_H
