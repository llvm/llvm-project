//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "UseAfterMoveCheck.h"
#include "../ClangTidyDiagnosticConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/ParentMapContext.h"
#include "clang/Basic/SourceManager.h"
#include "clang/CIR/CIRGenerator.h"
#include "clang/CIR/Dialect/Analysis/CIRUseAfterMoveAnalysis.h"

namespace clang::tidy::cir_check {

/// Find the full-expression containing E when its parent chain is unique.
static const Expr *getFullExpr(const Expr *E, ASTContext &AST) {
  while (true) {
    const DynTypedNodeList Parents = AST.getParents(*E);
    if (Parents.size() != 1)
      return nullptr;
    const auto *Parent = Parents[0].get<Expr>();
    if (!Parent)
      return E;
    E = Parent;
  }
}

void checkUseAfterMove(const cir::CIRGenerator &Generator, ASTContext &AST,
                       ClangTidyContext &Context) {
  static constexpr llvm::StringLiteral CheckName = "cir-use-after-move";
  const SourceManager &SM = AST.getSourceManager();
  cir::analyzeUseAfterMove(
      Generator.getModule(), [&](const cir::UseAfterMoveFinding &Finding) {
        const auto *Move = dyn_cast_or_null<CXXConstructExpr>(
            Generator.getSourceExpr(Finding.move));
        const auto *Copy = dyn_cast_or_null<CXXConstructExpr>(
            Generator.getSourceExpr(Finding.use));
        if (!Move || !Copy || !Move->getConstructor()->isMoveConstructor() ||
            !Copy->getConstructor()->isCopyConstructor() ||
            Move->getNumArgs() != 1 || Copy->getNumArgs() != 1)
          return false;

        const Expr *MoveExpr = getFullExpr(Move, AST);
        const Expr *CopyExpr = getFullExpr(Copy, AST);
        if (!MoveExpr || !CopyExpr || MoveExpr == CopyExpr)
          return false;

        const Expr *MoveArg = Move->getArg(0)->IgnoreParenImpCasts();
        const Expr *CopyArg = Copy->getArg(0)->IgnoreParenImpCasts();
        const SourceLocation MoveLoc = MoveArg->getExprLoc();
        const SourceLocation CopyLoc = CopyArg->getExprLoc();
        if (CopyLoc.isInvalid())
          return false;
        // A macro whose body both moves and copies leaves nothing to fix at
        // the place where it is used, unlike code passed to it as arguments.
        if (SM.isMacroBodyExpansion(Move->getExprLoc()) &&
            SM.isMacroBodyExpansion(Copy->getExprLoc()) &&
            SM.getExpansionLoc(Move->getExprLoc()) ==
                SM.getExpansionLoc(Copy->getExprLoc()))
          return false;
        // The note can be in the main file even if the copy is in a system
        // header, and would then let the warning through.
        if (!Context.getOptions().SystemHeaders.value_or(false) &&
            (SM.isInSystemHeader(CopyLoc) || SM.isInSystemMacro(CopyLoc)))
          return false;

        Context.diag(CheckName, CopyLoc, "copy of a moved-from object")
            << CopyArg->getSourceRange();
        if (MoveLoc.isValid())
          Context.diag(CheckName, MoveLoc, "object moved from here",
                       DiagnosticIDs::Note)
              << MoveArg->getSourceRange();
        return true;
      });
}

} // namespace clang::tidy::cir_check
