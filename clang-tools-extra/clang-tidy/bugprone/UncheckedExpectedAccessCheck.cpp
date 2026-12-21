//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "UncheckedExpectedAccessCheck.h"
#include "clang/AST/ASTContext.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/Analysis/FlowSensitive/DataflowAnalysis.h"
#include "clang/Analysis/FlowSensitive/DataflowAnalysisContext.h"
#include "clang/Analysis/FlowSensitive/Models/UncheckedExpectedAccessModel.h"
#include "clang/Basic/SourceLocation.h"
#include "llvm/ADT/STLForwardCompat.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <optional>
#include <utility>

namespace clang::tidy {
template <> struct OptionEnumMapping<dataflow::BoolModelKind> {
  static llvm::ArrayRef<std::pair<dataflow::BoolModelKind, llvm::StringRef>>
  getEnumMapping() {
    static constexpr std::pair<dataflow::BoolModelKind, llvm::StringRef>
        Mapping[] = {{dataflow::BoolModelKind::SAT, "SAT"},
                     {dataflow::BoolModelKind::Simple, "Simple"}};
    return {Mapping};
  }
};
} // namespace clang::tidy

namespace clang::tidy::bugprone {
using ast_matchers::MatchFinder;
using dataflow::UncheckedExpectedAccessDiagnoser;
using dataflow::UncheckedExpectedAccessDiagnostic;
using dataflow::UncheckedExpectedAccessModel;

static constexpr StringRef FuncID = "fun";

namespace {
AST_MATCHER(Decl, isTemplated) { return Node.isTemplated(); }
} // namespace

UncheckedExpectedAccessCheck::UncheckedExpectedAccessCheck(
    StringRef Name, ClangTidyContext *Context)
    : ClangTidyCheck(Name, Context),
      ModelOptions{Options.get("IgnoreValueCalls", false)},
      BoolModel(Options.get("BoolSolverModel", dataflow::BoolModelKind::SAT)) {}

void UncheckedExpectedAccessCheck::storeOptions(
    ClangTidyOptions::OptionMap &Opts) {
  Options.store(Opts, "IgnoreValueCalls", ModelOptions.IgnoreValueCalls);
  Options.store(Opts, "BoolSolverModel", BoolModel);
}

void UncheckedExpectedAccessCheck::registerMatchers(MatchFinder *Finder) {
  using namespace ast_matchers;

  const auto ExpectedCall = UncheckedExpectedAccessModel::callToExpectedClass();
  const auto HasExpectedCallDescendant = hasDescendant(ExpectedCall);
  Finder->addMatcher(
      decl(
          unless(isTemplated()),
          anyOf(functionDecl(
                    // FIXME: Remove the filter below when lambdas are
                    // well supported by the dataflow framework.
                    unless(hasDeclContext(cxxRecordDecl(isLambda()))),
                    hasBody(HasExpectedCallDescendant)),
                cxxConstructorDecl(hasAnyConstructorInitializer(withInitializer(
                    expr(anyOf(ExpectedCall, HasExpectedCallDescendant)))))))
          .bind(FuncID),
      this);
}

void UncheckedExpectedAccessCheck::check(
    const MatchFinder::MatchResult &Result) {
  if (Result.SourceManager->getDiagnostics().hasUncompilableErrorOccurred())
    return;

  const auto *FuncDecl = Result.Nodes.getNodeAs<FunctionDecl>(FuncID);
  UncheckedExpectedAccessDiagnoser Diagnoser(ModelOptions);
  if (llvm::Expected<SmallVector<UncheckedExpectedAccessDiagnostic>> Diags =
          dataflow::diagnoseFunction<UncheckedExpectedAccessModel,
                                     UncheckedExpectedAccessDiagnostic>(
              *FuncDecl, *Result.Context, Diagnoser,
              dataflow::kDefaultMaxSATIterations,
              dataflow::kDefaultMaxBlockVisits,
              {/*ContextSensitiveOpts=*/std::nullopt,
               /*Logger=*/nullptr,
               /*BoolModel=*/BoolModel}))
    for (const UncheckedExpectedAccessDiagnostic &Diag : *Diags)
      diag(Diag.Loc, "unchecked access to '%0' %select{value|error}1")
          << Diag.TypeName << llvm::to_underlying(Diag.Kind);
  else
    llvm::consumeError(Diags.takeError());
}

} // namespace clang::tidy::bugprone
