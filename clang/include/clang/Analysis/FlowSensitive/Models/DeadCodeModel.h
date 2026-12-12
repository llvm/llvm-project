//===-- DeadCodeModel.h -----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_ANALYSIS_FLOWSENSITIVE_MODELS_DEADCODEMODEL_H
#define CLANG_ANALYSIS_FLOWSENSITIVE_MODELS_DEADCODEMODEL_H

#include "clang/AST/ASTContext.h"
#include "clang/AST/Stmt.h"
#include "clang/Analysis/FlowSensitive/DataflowAnalysis.h"
#include "clang/Analysis/FlowSensitive/DataflowEnvironment.h"
#include "clang/Analysis/FlowSensitive/NoopLattice.h"
#include "clang/Basic/SourceLocation.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace clang::dataflow {

class DeadCodeModel : public DataflowAnalysis<DeadCodeModel, NoopLattice> {
public:
  explicit DeadCodeModel(ASTContext &Context,
                         DataflowAnalysisOptions Options = {})
      : DataflowAnalysis<DeadCodeModel, NoopLattice>(Context, Options) {}

  static NoopLattice initialElement() { return {}; }

  void transfer(const CFGElement &, NoopLattice &, Environment &) {}
};

/// Returns source locations that are not reachable, based on dataflow analysis
class DeadCodeDiagnoser {
public:
  enum class DiagnosticType { Unreachable };

  struct DiagnosticEntry {
    SourceLocation Loc;
    DiagnosticType Type;
  };
  using ResultType = llvm::SmallVector<DiagnosticEntry>;

private:
  llvm::DenseSet<const IfStmt *> DiagnosedIfs;

public:
  DeadCodeDiagnoser();

  ResultType operator()(const CFGElement &Elt, ASTContext &Ctx,
                        const TransferStateForDiagnostics<NoopLattice> &State);
};
} // namespace clang::dataflow

#endif
