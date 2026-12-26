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
    // An initializer list can have both syntactic and semantic parents.
    if (Parents.empty() ||
        (Parents.size() != 1 && !Parents[0].get<InitListExpr>()))
      return nullptr;
    const auto *Parent = Parents[0].get<Expr>();
    if (!Parent)
      return E;
    E = Parent;
  }
}

/// Whether one loop contains both the move and the use.
static bool shareLoop(cir::CallOp Move, cir::CallOp Use) {
  for (mlir::Operation *Parent = Move->getParentOp(); Parent;
       Parent = Parent->getParentOp())
    if (mlir::isa<cir::LoopOpInterface>(Parent) && Parent->isAncestor(Use))
      return true;
  return false;
}

void checkUseAfterMove(const cir::CIRGenerator &Generator, ASTContext &AST,
                       ClangTidyContext &Context) {
  static constexpr llvm::StringLiteral CheckName = "cir-use-after-move";
  const SourceManager &SM = AST.getSourceManager();
  cir::analyzeUseAfterMove(
      Generator.getModule(), [&](const cir::UseAfterMoveFinding &Finding) {
        const auto *Copy = dyn_cast_or_null<CXXConstructExpr>(
            Generator.getSourceExpr(Finding.use));
        if (!Copy || !Copy->getConstructor()->isCopyConstructor() ||
            Copy->getNumArgs() != 1)
          return false;

        const Expr *CopyExpr = getFullExpr(Copy, AST);
        const Expr *CopyArg = Copy->getArg(0)->IgnoreParenImpCasts();
        const SourceLocation CopyLoc = CopyArg->getExprLoc();
        if (CopyLoc.isInvalid() || !CopyExpr)
          return false;

        struct Move {
          const Expr *Arg;
          bool InEarlierIteration;
        };
        SmallVector<Move, 1> Moves;
        for (const cir::UseAfterMoveEvent &Event : Finding.moves) {
          const auto *Construct = dyn_cast_or_null<CXXConstructExpr>(
              Generator.getSourceExpr(Event.call));
          if (!Construct || !Construct->getConstructor()->isMoveConstructor() ||
              Construct->getNumArgs() != 1)
            return false;
          const Expr *MoveExpr = getFullExpr(Construct, AST);
          if (!MoveExpr || MoveExpr == CopyExpr)
            return false;
          const Expr *MoveArg = Construct->getArg(0)->IgnoreParenImpCasts();
          // A macro whose body both moves and copies leaves nothing to fix at
          // the place where it is used, unlike code passed to it as arguments.
          if (SM.isMacroBodyExpansion(Construct->getExprLoc()) &&
              SM.isMacroBodyExpansion(Copy->getExprLoc()) &&
              SM.getExpansionLoc(Construct->getExprLoc()) ==
                  SM.getExpansionLoc(Copy->getExprLoc()))
            return false;
          Moves.push_back({MoveArg, Event.fromEarlierIteration &&
                                        shareLoop(Event.call, Finding.use)});
        }
        llvm::sort(Moves, [&](const Move &A, const Move &B) {
          return SM.isBeforeInTranslationUnit(A.Arg->getExprLoc(),
                                              B.Arg->getExprLoc());
        });
        // The note can be in the main file even if the copy is in a system
        // header, and would then let the warning through.
        if (!Context.getOptions().SystemHeaders.value_or(false) &&
            (SM.isInSystemHeader(CopyLoc) || SM.isInSystemMacro(CopyLoc)))
          return false;

        Context.diag(CheckName, CopyLoc, "copy of a moved-from object")
            << CopyArg->getSourceRange();
        for (const Move &M : Moves)
          if (M.Arg->getExprLoc().isValid())
            Context.diag(CheckName, M.Arg->getExprLoc(),
                         M.InEarlierIteration
                             ? "object moved from here in an earlier "
                               "iteration of the loop"
                             : "object moved from here",
                         DiagnosticIDs::Note)
                << M.Arg->getSourceRange();
        return true;
      });
}

} // namespace clang::tidy::cir_check
