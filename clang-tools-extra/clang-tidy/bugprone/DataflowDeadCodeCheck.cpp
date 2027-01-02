//===--- DataflowDeadCodeCheck.cpp - clang-tidy-------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DataflowDeadCodeCheck.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/Analysis/FlowSensitive/Models/DeadCodeModel.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <cassert>
#include <optional>
#include <utility>

using namespace clang::dataflow;

namespace clang::tidy::bugprone {

using ast_matchers::MatchFinder;
using dataflow::DeadCodeDiagnoser;
using dataflow::DeadCodeModel;
using Diagnoser = DeadCodeDiagnoser;
using Diagnostic = DeadCodeDiagnoser::DiagnosticEntry;
using ResultType = Diagnoser::ResultType;

static constexpr llvm::StringLiteral FuncID("fun");

static std::optional<ResultType> analyzeFunction(const FunctionDecl &FuncDecl) {
  ASTContext &ASTCtx = FuncDecl.getASTContext();

  if (!FuncDecl.doesThisDeclarationHaveABody())
    return std::nullopt;

  Diagnoser DiagnoserInstance;
  ResultType Diagnostics;

  clang::dataflow::DiagnosisCallbacks<DeadCodeModel, Diagnostic> Callbacks = {
      nullptr, DiagnoserInstance};

  if (llvm::Error E =
          diagnoseFunction(
              FuncDecl, ASTCtx, Callbacks, dataflow::kDefaultMaxSATIterations,
              dataflow::kDefaultMaxBlockVisits,

              // Context sensitive analysis is disabled until
              // DataflowEnvironment.cpp is fixed
              // (https://github.com/llvm/llvm-project/issues/248376)
              clang::dataflow::DataflowAnalysisContext::Options({
                  // clang::dataflow::ContextSensitiveOptions{2}
              }))
              .moveInto(Diagnostics)) {
    llvm::consumeError(std::move(E));
    return std::nullopt;
  }

  return Diagnostics;
}

void DataflowDeadCodeCheck::registerMatchers(MatchFinder *Finder) {
  using namespace ast_matchers;
  Finder->addMatcher(
    functionDecl(isDefinition(),
      unless(isImplicit()),
      unless(isExpansionInSystemHeader()),
      unless(isTemplateInstantiation())
      )
    .bind(FuncID), this);
}

void DataflowDeadCodeCheck::check(const MatchFinder::MatchResult &Result) {
  if (Result.SourceManager->getDiagnostics().hasUncompilableErrorOccurred())
    return;

  const auto *FuncDecl = Result.Nodes.getNodeAs<FunctionDecl>(FuncID);
  assert(FuncDecl && "invalid FuncDecl matcher");
  if (FuncDecl->isTemplated())
    return;

  if (const auto Diagnostics = analyzeFunction(*FuncDecl)) {
    for (const auto &[Loc, Type] : *Diagnostics) {
      switch (Type) {
      case Diagnoser::DiagnosticType::Unreachable:
        if (Loc.isValid())
          diag(Loc, "unreachable code");
        break;
      }
    }
  }
}
} // namespace clang::tidy::bugprone
