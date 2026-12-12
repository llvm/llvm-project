//===- ReturnRange.cpp - Return value range verification ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Helpers and CFG-based verification for the return_range attribute.
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/ReturnRange.h"
#include "ThreadSafetyInternal.h"
#include "clang/AST/Attr.h"
#include "clang/AST/ParentMap.h"
#include "clang/AST/StmtCXX.h"
#include "llvm/ADT/STLExtras.h"

using namespace clang;
using namespace threadSafety;

bool returnRange::isReturnRangeReturnType(QualType Ty) {
  return !Ty.isNull() && !Ty->isDependentType() && !Ty->isBooleanType() &&
         Ty->isIntegralOrUnscopedEnumerationType();
}

bool returnRange::fitsIn64BitInt(const llvm::APSInt &V) {
  llvm::APSInt MinS64 = llvm::APSInt::getMinValue(64, /*Unsigned=*/false);
  llvm::APSInt MaxU64 = llvm::APSInt::getMaxValue(64, /*Unsigned=*/true);
  return llvm::APSInt::compareValues(V, MinS64) >= 0 &&
         llvm::APSInt::compareValues(V, MaxU64) <= 0;
}

std::optional<std::pair<llvm::APSInt, llvm::APSInt>>
returnRange::getReturnRangeBounds(const ReturnRangeAttr *A,
                                  const ASTContext &Ctx) {
  if (!A)
    return std::nullopt;
  const Expr *MinE = A->getMinValue();
  const Expr *MaxE = A->getMaxValue();
  if (!MinE || !MaxE || MinE->isTypeDependent() || MaxE->isTypeDependent() ||
      MinE->getType()->isBooleanType() || MaxE->getType()->isBooleanType() ||
      !MinE->getType()->isIntegralOrUnscopedEnumerationType() ||
      !MaxE->getType()->isIntegralOrUnscopedEnumerationType())
    return std::nullopt;
  auto Min = getIntegralOrEnumConstantExpr(MinE, Ctx);
  auto Max = getIntegralOrEnumConstantExpr(MaxE, Ctx);
  if (!Min || !Max || !fitsIn64BitInt(*Min) || !fitsIn64BitInt(*Max) ||
      llvm::APSInt::compareValues(*Min, *Max) > 0)
    return std::nullopt;
  return std::make_pair(std::move(*Min), std::move(*Max));
}

std::optional<std::pair<llvm::APSInt, llvm::APSInt>>
returnRange::getDeclReturnRange(const Decl *D, const ASTContext &Ctx) {
  if (!D)
    return std::nullopt;
  const auto *RR = D->getMostRecentDecl()->getAttr<ReturnRangeAttr>();
  if (!RR)
    return std::nullopt;
  return getReturnRangeBounds(RR, Ctx);
}

std::optional<std::pair<llvm::APSInt, llvm::APSInt>>
returnRange::getCallReturnRange(const CallExpr *CE, const ASTContext &Ctx) {
  if (!CE || !isReturnRangeReturnType(CE->getType()))
    return std::nullopt;
  return getDeclReturnRange(CE->getCalleeDecl(), Ctx);
}

namespace clang::threadSafety {

/// CFG-based verifier for functions annotated with return_range(min, max).
/// Reuses ThreadSafetyAnalyzer's interval domain, expression evaluator, and
/// branch/switch constraint propagation without building locksets.
class LLVM_LIBRARY_VISIBILITY ReturnRangeVerifier {
  using TrylockValueState = ThreadSafetyAnalyzer::TrylockValueState;
  using RangeEvalCtx = ThreadSafetyAnalyzer::RangeEvalCtx;

  ThreadSafetyAnalyzer &Analyzer;
  returnRange::ReturnRangeHandler &Handler;
  CFG *CFGraph = nullptr;
  const PostOrderCFGView *SortedGraph = nullptr;
  const ParentMap *CurrentParentMap = nullptr;
  llvm::SmallPtrSet<const ValueDecl *, 8> EscapedVars;
  llvm::DenseSet<const BinaryOperator *> ValueLogicalOps;
  llvm::DenseMap<const ValueDecl *, const Stmt *> VarScopes;
  std::vector<unsigned> RPOIdx;
  std::vector<TrylockValueState> BlockExitValState;
  llvm::APSInt DeclMin;
  llvm::APSInt DeclMax;
  SourceLocation AttrLoc;
  IntDomain RetDom;
  IntRangeSet DeclRange;

  void pruneOutOfScopeVars(TrylockValueState &State, const CFGBlock *B) const {
    if (State.Infeasible || !CurrentParentMap || State.VarRanges.empty())
      return;
    const Stmt *Rep = nullptr;
    for (const CFGElement &E : *B)
      if (std::optional<CFGStmt> CS = E.getAs<CFGStmt>()) {
        Rep = CS->getStmt();
        break;
      }
    if (!Rep)
      Rep = B->getTerminatorStmt();
    if (!Rep)
      return;
    auto IsAncestorOfRep = [&](const Stmt *S) {
      for (const Stmt *P = Rep; P; P = CurrentParentMap->getParent(P))
        if (P == S)
          return true;
      return false;
    };
    auto InScope = [&](const ValueDecl *VD) {
      auto It = VarScopes.find(VD);
      return It == VarScopes.end() || IsAncestorOfRep(It->second);
    };
    auto MayStillBeReferenced = [&](const ValueDecl *VD) {
      const Stmt *Top = VarScopes.lookup(VD);
      if (!isa_and_nonnull<StmtExpr>(Top))
        return false;
      while (const Stmt *P = CurrentParentMap->getParent(Top)) {
        if (isa<Expr, ReturnStmt>(P)) {
          Top = P;
          continue;
        }
        if (isa<CompoundStmt>(P) &&
            isa_and_nonnull<StmtExpr>(CurrentParentMap->getParent(P))) {
          Top = CurrentParentMap->getParent(P);
          continue;
        }
        break;
      }
      return IsAncestorOfRep(Top);
    };
    SmallVector<const ValueDecl *, 4> Dead;
    for (const auto &[VD, R] : State.VarRanges)
      if (!InScope(VD) && !MayStillBeReferenced(VD))
        Dead.push_back(VD);
    for (const ValueDecl *VD : Dead)
      State.VarRanges.erase(VD);
  }

  void recordVarScopes(const Stmt *S) {
    const auto *DS = dyn_cast_or_null<DeclStmt>(S);
    if (!DS || !CurrentParentMap)
      return;
    const Stmt *Scope = CurrentParentMap->getParent(DS);
    if (!Scope)
      return;
    if (const Stmt *P = CurrentParentMap->getParent(Scope);
        isa_and_nonnull<StmtExpr>(P))
      Scope = P;
    for (const Decl *D : DS->decls())
      if (const auto *VD = dyn_cast<VarDecl>(D); VD && VD->hasLocalStorage())
        VarScopes.try_emplace(cast<ValueDecl>(VD->getCanonicalDecl()), Scope);
  }

  void updateVarFromExpr(TrylockValueState &State, const ValueDecl *VD,
                         const Expr *RHS) {
    VD = cast<ValueDecl>(VD->getCanonicalDecl());
    if (!Analyzer.isTrackableLocalVar(VD, EscapedVars) || !RHS) {
      State.VarRanges.erase(VD);
      return;
    }
    auto VarDom = Analyzer.getScalarDomain(VD->getType());
    auto R =
        Analyzer.evaluatePureExprRange(RHS, State, RangeEvalCtx{&EscapedVars});
    if (VarDom && R) {
      IntRangeSet Mapped = reprojectRangeSet(*R, *VarDom);
      if (IntRangeSet::full(*VarDom).subsetOfSet(Mapped))
        State.VarRanges.erase(VD);
      else
        State.VarRanges[VD] = std::move(Mapped);
    } else {
      State.VarRanges.erase(VD);
    }
  }

  void updateValueStateForStmtImpl(TrylockValueState &State, const Stmt *S) {
    if (State.Infeasible || !S)
      return;

    if (const auto *E = dyn_cast<Expr>(S))
      State.ExprRanges.erase(stripNoOpExprWrappers(E));

    if (const auto *DS = dyn_cast<DeclStmt>(S)) {
      forEachDeclVLAExpr(DS, /*IncludeTopLevelVLA=*/false, [&](const Expr *Sz) {
        llvm::SmallPtrSet<const ValueDecl *, 4> ModVars;
        scanModifiedVars(Sz, *Analyzer.ASTCtx, ModVars);
        for (const ValueDecl *ModVD : ModVars)
          State.VarRanges.erase(ModVD);
      });
      for (const Decl *D : DS->decls())
        if (const auto *VD = dyn_cast<VarDecl>(D))
          updateVarFromExpr(State, VD, VD->getInit());
      return;
    }

    auto InvalidateCompoundLValue = [&](const Expr *LV) {
      SmallVector<const DeclRefExpr *, 2> DREs;
      collectModifiedLValueDREs(LV, DREs);
      for (const DeclRefExpr *ModDRE : DREs)
        if (const auto *VD =
                dyn_cast<ValueDecl>(ModDRE->getDecl()->getCanonicalDecl()))
          State.VarRanges.erase(VD);
    };

    if (const auto *BO = dyn_cast<BinaryOperator>(S)) {
      if (!BO->isAssignmentOp())
        return;
      const auto *DRE = BO->getLHS()->refersToBitField()
                            ? nullptr
                            : unwrapDirectLValueDRE(BO->getLHS());
      if (!DRE) {
        InvalidateCompoundLValue(BO->getLHS());
        if (BO->getOpcode() == BO_Assign) {
          if (const FieldDecl *BF = BO->getLHS()->getSourceBitField();
              BF && BF->hasConstantIntegerBitWidth()) {
            auto BODom = Analyzer.getScalarDomain(BO->getType());
            auto R = Analyzer.evaluatePureExprRange(BO->getRHS(), State,
                                                    RangeEvalCtx{&EscapedVars});
            if (BODom && R)
              State.ExprRanges[stripNoOpExprWrappers(BO)] =
                  truncateToBitField(*R, BF->getBitWidthValue(), BO->getType(),
                                     *BODom, *Analyzer.ASTCtx);
          }
        }
        return;
      }
      const auto *VD = dyn_cast<ValueDecl>(DRE->getDecl()->getCanonicalDecl());
      if (!VD)
        return;
      if (BO->getOpcode() == BO_Assign) {
        updateVarFromExpr(State, VD, BO->getRHS());
        if (auto It = State.VarRanges.find(VD); It != State.VarRanges.end())
          State.ExprRanges[stripNoOpExprWrappers(BO)] = It->second;
      } else {
        if (Analyzer.isTrackableLocalVar(VD, EscapedVars) &&
            VD->getType()->isIntegralOrEnumerationType()) {
          auto L = Analyzer.evaluatePureExprRange(BO->getLHS(), State,
                                                  RangeEvalCtx{&EscapedVars});
          auto R = Analyzer.evaluatePureExprRange(BO->getRHS(), State,
                                                  RangeEvalCtx{&EscapedVars});
          auto StoreUpdated = [&](IntRangeSet Updated) {
            auto VarDom = Analyzer.getScalarDomain(VD->getType());
            if (VarDom && IntRangeSet::full(*VarDom).subsetOfSet(Updated)) {
              State.VarRanges.erase(VD);
              return;
            }
            State.ExprRanges[stripNoOpExprWrappers(BO)] = Updated;
            State.VarRanges[VD] = std::move(Updated);
          };
          if (L && R &&
              (BO->getOpcode() == BO_AddAssign ||
               BO->getOpcode() == BO_SubAssign)) {
            bool Sub = BO->getOpcode() == BO_SubAssign;
            llvm::APSInt RV;
            IntRangeSet Updated =
                R->isSingleValue(RV)
                    ? addConstToRangeSet(*L, RV, Sub, VD->getType(),
                                         *Analyzer.ASTCtx)
                    : addRangeSets(*L, *R, Sub, VD->getType(),
                                   *Analyzer.ASTCtx);
            StoreUpdated(std::move(Updated));
            return;
          }
          if (BO->getOpcode() == BO_AndAssign) {
            if (auto Updated =
                    andRangeSets(L, R, VD->getType(), *Analyzer.ASTCtx)) {
              StoreUpdated(std::move(*Updated));
              return;
            }
          }
          if (BO->getOpcode() == BO_RemAssign && R) {
            llvm::APSInt RV;
            if (R->isSingleValue(RV)) {
              if (auto Updated = remRangeSetByConst(L, RV, VD->getType(),
                                                    *Analyzer.ASTCtx)) {
                StoreUpdated(std::move(*Updated));
                return;
              }
            }
          }
        }
        State.VarRanges.erase(VD);
      }
      return;
    }

    if (const auto *UO = dyn_cast<UnaryOperator>(S)) {
      if (!UO->isIncrementDecrementOp())
        return;
      const auto *DRE = unwrapDirectLValueDRE(UO->getSubExpr());
      if (!DRE) {
        InvalidateCompoundLValue(UO->getSubExpr());
        return;
      }
      const auto *VD = dyn_cast<ValueDecl>(DRE->getDecl()->getCanonicalDecl());
      if (!VD)
        return;
      if (Analyzer.isTrackableLocalVar(VD, EscapedVars) &&
          VD->getType()->isIntegralOrEnumerationType()) {
        if (auto It = State.VarRanges.find(VD); It != State.VarRanges.end()) {
          IntRangeSet Updated =
              addConstToRangeSet(It->second, llvm::APSInt::get(1),
                                 /*Subtract=*/!UO->isIncrementOp(),
                                 VD->getType(), *Analyzer.ASTCtx);
          if (UO->isPrefix())
            State.ExprRanges[stripNoOpExprWrappers(UO)] = Updated;
          else
            State.ExprRanges[stripNoOpExprWrappers(UO)] = It->second;
          State.VarRanges[VD] = std::move(Updated);
          return;
        }
      }
      State.VarRanges.erase(VD);
      return;
    }

    if (const auto *AS = dyn_cast<AsmStmt>(S)) {
      for (unsigned I = 0, N = AS->getNumOutputs(); I < N; ++I)
        InvalidateCompoundLValue(AS->getOutputExpr(I)->IgnoreParenCasts());
      return;
    }

    if (const auto *SE = dyn_cast<StmtExpr>(S)) {
      if (const CompoundStmt *CS = SE->getSubStmt(); CS && !CS->body_empty()) {
        if (const auto *LastExpr = dyn_cast<Expr>(CS->body_back())) {
          if (auto Dom = Analyzer.getScalarDomain(SE->getType())) {
            auto R = Analyzer.evaluatePureExprRange(LastExpr, State,
                                                    RangeEvalCtx{&EscapedVars});
            State.ExprRanges[stripNoOpExprWrappers(SE)] =
                R ? reprojectRangeSet(*R, *Dom) : IntRangeSet::full(*Dom);
          }
        }
      }
    }
  }

  void updateValueStateForStmt(TrylockValueState &State, const Stmt *S) {
    updateValueStateForStmtImpl(State, S);
    if (State.Infeasible || !CurrentParentMap)
      return;
    if (const auto *DS = dyn_cast<DeclStmt>(S)) {
      for (const Decl *D : DS->decls())
        if (const auto *VD = dyn_cast<VarDecl>(D); VD && VD->getInit())
          State.ExprRanges.erase(stripNoOpExprWrappers(VD->getInit()));
      State.ShortCircuitedOps.clear();
      return;
    }
    if (const auto *E = dyn_cast<Expr>(S)) {
      if (const auto *SE = dyn_cast<StmtExpr>(E)) {
        if (const CompoundStmt *CS = SE->getSubStmt(); CS && !CS->body_empty())
          if (const auto *LastExpr = dyn_cast<Expr>(CS->body_back()))
            State.ExprRanges.erase(stripNoOpExprWrappers(LastExpr));
      }
      const Stmt *Parent = CurrentParentMap->getParent(S);
      if (const auto *CS = dyn_cast_if_present<CompoundStmt>(Parent)) {
        if (CS->body_back() != S ||
            !isa_and_nonnull<StmtExpr>(CurrentParentMap->getParent(CS))) {
          State.ExprRanges.erase(stripNoOpExprWrappers(E));
          State.ShortCircuitedOps.clear();
        }
      } else if (isa_and_nonnull<LabelStmt, CaseStmt, DefaultStmt,
                                 AttributedStmt>(Parent)) {
        State.ExprRanges.erase(stripNoOpExprWrappers(E));
        State.ShortCircuitedOps.clear();
      }
    }
  }

  void enterLoopHeader(const CFGBlock *CurrBlock,
                       ArrayRef<const CFGBlock *> UnvisitedBackPreds,
                       TrylockValueState &CurrValState) {
    const CFGBlock *EntryBlock = &CFGraph->getEntry();
    llvm::SmallPtrSet<const CFGBlock *, 16> LoopBlocks;
    SmallVector<const CFGBlock *, 16> Worklist;
    LoopBlocks.insert(CurrBlock);
    for (const CFGBlock *BP : UnvisitedBackPreds)
      if (LoopBlocks.insert(BP).second)
        Worklist.push_back(BP);

    bool IrreducibleLoop = false;
    while (!Worklist.empty()) {
      const CFGBlock *LB = Worklist.pop_back_val();
      if (LB == EntryBlock) {
        IrreducibleLoop = true;
        break;
      }
      for (auto LPI = LB->pred_begin(), LPE = LB->pred_end(); LPI != LPE;
           ++LPI) {
        const CFGBlock *Pred = *LPI;
        if (!Pred || RPOIdx[Pred->getBlockID()] == UINT_MAX)
          continue;
        if (LoopBlocks.insert(Pred).second)
          Worklist.push_back(Pred);
      }
    }

    if (IrreducibleLoop) {
      llvm::SmallPtrSet<const CFGBlock *, 16> CanReach, Cycle;
      SmallVector<const CFGBlock *, 16> Work{CurrBlock};
      CanReach.insert(CurrBlock);
      while (!Work.empty())
        for (const CFGBlock *Pred : Work.pop_back_val()->preds())
          if (Pred && RPOIdx[Pred->getBlockID()] != UINT_MAX &&
              CanReach.insert(Pred).second)
            Work.push_back(Pred);
      Work.push_back(CurrBlock);
      Cycle.insert(CurrBlock);
      while (!Work.empty())
        for (const CFGBlock *Succ : Work.pop_back_val()->succs())
          if (Succ && CanReach.contains(Succ) && Cycle.insert(Succ).second)
            Work.push_back(Succ);
      if (CurrValState.Infeasible)
        CurrValState = TrylockValueState();
      for (const CFGBlock *B : Cycle)
        for (const ValueDecl *VD :
             Analyzer.LocalVarMap.getBlockModifiedVars(B->getBlockID()))
          CurrValState.VarRanges.erase(VD);
      CurrValState.ExprRanges.clear();
      CurrValState.ShortCircuitedOps.clear();
      return;
    }

    // Natural loop: erase modified variables, then simulate one iteration from
    // the erased header state to recover pre-loop + back-edge ranges of
    // variables that are assigned bounded values inside the loop.
    llvm::SmallDenseMap<const ValueDecl *, IntRangeSet, 4> PreLoopRanges;
    for (const CFGBlock *LB : LoopBlocks) {
      for (const ValueDecl *VD :
           Analyzer.LocalVarMap.getBlockModifiedVars(LB->getBlockID())) {
        if (auto It = CurrValState.VarRanges.find(VD);
            It != CurrValState.VarRanges.end())
          PreLoopRanges.try_emplace(VD, It->second);
        CurrValState.VarRanges.erase(VD);
      }
    }
    CurrValState.ExprRanges.clear();
    CurrValState.ShortCircuitedOps.clear();

    if (CurrValState.Infeasible || PreLoopRanges.empty())
      return;

    for (const CFGBlock *LB : LoopBlocks) {
      if (LB == CurrBlock)
        continue;
      for (const CFGBlock *Pred : LB->preds())
        if (Pred && LoopBlocks.contains(Pred) &&
            RPOIdx[Pred->getBlockID()] >= RPOIdx[LB->getBlockID()])
          return;
    }

    SmallVector<const CFGBlock *, 16> SortedLoopBlocks(LoopBlocks.begin(),
                                                       LoopBlocks.end());
    llvm::sort(SortedLoopBlocks, [this](const CFGBlock *A, const CFGBlock *B) {
      return RPOIdx[A->getBlockID()] < RPOIdx[B->getBlockID()];
    });
    llvm::SmallDenseMap<const CFGBlock *, TrylockValueState, 16> SimExitStates;
    for (const CFGBlock *LB : SortedLoopBlocks) {
      TrylockValueState BState;
      if (LB == CurrBlock) {
        BState = CurrValState;
      } else {
        BState.Infeasible = true;
        for (const CFGBlock *Pred : LB->preds()) {
          if (!Pred || !LoopBlocks.contains(Pred) || neverReturns(Pred))
            continue;
          auto It = SimExitStates.find(Pred);
          if (It == SimExitStates.end() || It->second.Infeasible)
            continue;
          TrylockValueState EdgeState = It->second;
          Analyzer.constrainValueStateOnEdge(EdgeState, Pred, LB, EscapedVars,
                                             ValueLogicalOps);
          unionIntoValueState(BState, EdgeState, *Analyzer.ASTCtx);
        }
        pruneOutOfScopeVars(BState, LB);
      }
      if (!BState.Infeasible) {
        for (const CFGElement &BI : *LB) {
          if (std::optional<CFGStmt> CS = BI.getAs<CFGStmt>()) {
            const Stmt *S = CS->getStmt();
            recordVarScopes(S);
            updateValueStateForStmt(BState, S);
          }
        }
      }
      SimExitStates.try_emplace(LB, std::move(BState));
    }

    TrylockValueState BackState;
    BackState.Infeasible = true;
    for (const CFGBlock *BP : UnvisitedBackPreds) {
      if (neverReturns(BP))
        continue;
      auto It = SimExitStates.find(BP);
      if (It == SimExitStates.end() || It->second.Infeasible)
        continue;
      TrylockValueState EdgeState = It->second;
      Analyzer.constrainValueStateOnEdge(EdgeState, BP, CurrBlock, EscapedVars,
                                         ValueLogicalOps);
      unionIntoValueState(BackState, EdgeState, *Analyzer.ASTCtx);
    }

    for (const auto &[VD, EntryR] : PreLoopRanges) {
      if (BackState.Infeasible) {
        CurrValState.VarRanges[VD] = EntryR;
      } else if (auto It = BackState.VarRanges.find(VD);
                 It != BackState.VarRanges.end()) {
        IntRangeSet Joined = EntryR.unionWith(It->second);
        Joined.widen(MaxStateRangeIntervals);
        auto Dom = Analyzer.getScalarDomain(VD->getType());
        if (Dom && !IntRangeSet::full(*Dom).subsetOfSet(Joined))
          CurrValState.VarRanges[VD] = std::move(Joined);
      }
    }
  }

  void verifyReturnStmt(const ReturnStmt *RS, const TrylockValueState &State) {
    if (State.Infeasible)
      return;
    const Expr *RetVal = RS->getRetValue();
    if (!RetVal || RetVal->isTypeDependent() || RetVal->isValueDependent())
      return;

    const RangeEvalCtx RetEC{&EscapedVars, /*AssumeDerefValid=*/true};
    IntRangeSet Values = IntRangeSet::full(RetDom);
    if (auto R = Analyzer.evaluatePureExprRange(RetVal, State, RetEC))
      Values = reprojectRangeSet(*R, RetDom);

    if (Values.empty() || Values.subsetOfSet(DeclRange))
      return;

    if (!Values.intersectsSet(DeclRange)) {
      llvm::APSInt SingleV;
      std::optional<llvm::APSInt> SingleOpt;
      if (Values.isSingleValue(SingleV))
        SingleOpt = SingleV;
      Handler.handleReturnOutsideRange(RS->getBeginLoc(), DeclMin, DeclMax,
                                       SingleOpt, AttrLoc);
      return;
    }

    Handler.handleReturnUnverified(RS->getBeginLoc(), DeclMin, DeclMax,
                                   AttrLoc);
  }

public:
  ReturnRangeVerifier(ThreadSafetyAnalyzer &Analyzer,
                      returnRange::ReturnRangeHandler &Handler)
      : Analyzer(Analyzer), Handler(Handler) {}

  void run(AnalysisDeclContext &AC) {
    const auto *FD = dyn_cast_or_null<FunctionDecl>(AC.getDecl());
    if (!FD || isa_and_nonnull<CoroutineBodyStmt>(FD->getBody()))
      return;
    const auto *RR = FD->getAttr<ReturnRangeAttr>();
    if (!RR)
      return;

    ASTContext &Ctx = AC.getASTContext();
    QualType RetTy = FD->getReturnType();
    if (!returnRange::isReturnRangeReturnType(RetTy))
      return;
    auto Bounds = returnRange::getReturnRangeBounds(RR, Ctx);
    if (!Bounds)
      return;
    auto RetDomOpt = getScalarDomainForType(RetTy, Ctx);
    if (!RetDomOpt)
      return;
    RetDom = *RetDomOpt;
    DeclMin = std::move(Bounds->first);
    DeclMax = std::move(Bounds->second);
    AttrLoc = RR->getLocation();
    DeclRange = IntRangeSet::closedRange(RetDom, DeclMin, DeclMax);
    if (DeclRange.empty())
      return;

    CFGWalker Walker;
    if (!Walker.init(AC))
      return;
    CFGraph = Walker.getGraph();
    SortedGraph = Walker.getSortedGraph();
    if (SortedGraph->empty())
      return;

    Analyzer.ASTCtx = &Ctx;
    Analyzer.CurrentFunction = FD;
    unsigned NumBlocks = CFGraph->getNumBlockIDs();
    Analyzer.BlockInfo.resize(
        NumBlocks, CFGBlockInfo::getEmptyBlockInfo(Analyzer.LocalVarMap));
    Analyzer.BlockInfo[CFGraph->getEntry().getBlockID()].Reachable = true;
    llvm::SmallPtrSet<const ValueDecl *, 8> ModifiedVars;
    scanTrylockVars(AC.getBody(), *Analyzer.ASTCtx, EscapedVars, ModifiedVars);
    Analyzer.LocalVarMap.traverseCFG(CFGraph, SortedGraph, Analyzer.BlockInfo,
                                     FD);
    Analyzer.CurrentSortedGraph = SortedGraph;

    const ParentMap &PM = AC.getParentMap();
    CurrentParentMap = &PM;
    auto IsTrackedVar = [&](const ValueDecl *VD) {
      return Analyzer.isTrackableLocalVar(
          cast<ValueDecl>(VD->getCanonicalDecl()), EscapedVars);
    };
    auto MarkValueLogicalOps = [&](auto &Self, const Stmt *Root) -> void {
      if (!Root)
        return;
      if (const auto *BO = dyn_cast_or_null<BinaryOperator>(
              stripNoOpExprWrappers(dyn_cast<Expr>(Root)));
          BO && BO->isLogicalOp())
        ValueLogicalOps.insert(BO);
      for (const Stmt *Child : Root->children())
        if (Child)
          Self(Self, Child);
    };

    RPOIdx.assign(NumBlocks, UINT_MAX);
    unsigned CurRPO = 0;
    for (const CFGBlock *B : *SortedGraph) {
      RPOIdx[B->getBlockID()] = CurRPO++;
      for (const CFGElement &BI : *B) {
        std::optional<CFGStmt> CS = BI.getAs<CFGStmt>();
        if (!CS)
          continue;
        const Stmt *S = CS->getStmt();
        if (const auto *RS = dyn_cast<ReturnStmt>(S)) {
          MarkValueLogicalOps(MarkValueLogicalOps, RS->getRetValue());
        } else if (const auto *DS = dyn_cast<DeclStmt>(S)) {
          for (const Decl *D : DS->decls())
            if (const auto *VD = dyn_cast<VarDecl>(D);
                VD && VD->getInit() && IsTrackedVar(VD))
              MarkValueLogicalOps(MarkValueLogicalOps, VD->getInit());
        } else if (const auto *BO = dyn_cast<BinaryOperator>(S);
                   BO && BO->isAssignmentOp()) {
          if (const auto *DRE = unwrapDirectLValueDRE(BO->getLHS());
              DRE && IsTrackedVar(DRE->getDecl()))
            MarkValueLogicalOps(MarkValueLogicalOps, BO->getRHS());
        }
      }
      if (const auto *TermBO =
              dyn_cast_or_null<BinaryOperator>(B->getTerminatorStmt());
          TermBO && TermBO->isLogicalOp()) {
        const Stmt *P = PM.getParent(TermBO);
        while (P && (isa<ParenExpr, FullExpr>(P) ||
                     (isa<BinaryOperator>(P) &&
                      cast<BinaryOperator>(P)->isLogicalOp())))
          P = PM.getParent(P);
        if (!isa_and_nonnull<IfStmt, WhileStmt, ForStmt>(P))
          ValueLogicalOps.insert(TermBO);
      }
    }

    BlockExitValState.resize(NumBlocks);
    PostOrderCFGView::CFGBlockSet VisitedBlocks(CFGraph);
    const CFGBlock *EntryBlock = &CFGraph->getEntry();
    const CFGBlock *ExitBlock = &CFGraph->getExit();

    for (const CFGBlock *CurrBlock : *SortedGraph) {
      unsigned CurrBlockID = CurrBlock->getBlockID();
      Analyzer.InlineExpansionCount = 0;
      VisitedBlocks.insert(CurrBlock);
      if (CurrBlock == ExitBlock)
        continue;

      TrylockValueState CurrValState;
      bool Reachable = (CurrBlock == EntryBlock);
      if (!Reachable)
        CurrValState.Infeasible = true;
      SmallVector<const CFGBlock *, 2> UnvisitedBackPreds;

      for (const CFGBlock *Pred : CurrBlock->preds()) {
        if (!Pred || RPOIdx[Pred->getBlockID()] == UINT_MAX)
          continue;
        if (!VisitedBlocks.alreadySet(Pred)) {
          UnvisitedBackPreds.push_back(Pred);
          continue;
        }
        unsigned PredID = Pred->getBlockID();
        if (neverReturns(Pred) || !Analyzer.BlockInfo[PredID].Reachable)
          continue;
        Reachable = true;
        TrylockValueState EdgeState = BlockExitValState[PredID];
        Analyzer.constrainValueStateOnEdge(EdgeState, Pred, CurrBlock,
                                           EscapedVars, ValueLogicalOps);
        pruneOutOfScopeVars(EdgeState, CurrBlock);
        unionIntoValueState(CurrValState, EdgeState, Ctx);
      }

      Analyzer.BlockInfo[CurrBlockID].Reachable = Reachable;
      if (!Reachable)
        continue;

      pruneOutOfScopeVars(CurrValState, CurrBlock);
      if (!UnvisitedBackPreds.empty())
        enterLoopHeader(CurrBlock, UnvisitedBackPreds, CurrValState);

      if (!CurrValState.Infeasible) {
        for (const CFGElement &BI : *CurrBlock) {
          std::optional<CFGStmt> CS = BI.getAs<CFGStmt>();
          if (!CS)
            continue;
          const Stmt *S = CS->getStmt();
          if (!S)
            continue;
          recordVarScopes(S);
          if (const auto *RS = dyn_cast<ReturnStmt>(S))
            verifyReturnStmt(RS, CurrValState);
          updateValueStateForStmt(CurrValState, S);
        }
      }

      BlockExitValState[CurrBlockID] = std::move(CurrValState);

      // Free predecessor states once all their successors have been visited.
      for (const CFGBlock *Pred : CurrBlock->preds()) {
        if (!Pred || !VisitedBlocks.alreadySet(Pred))
          continue;
        if (llvm::all_of(Pred->succs(), [&](const CFGBlock *Succ) {
              return !Succ || VisitedBlocks.alreadySet(Succ);
            }))
          BlockExitValState[Pred->getBlockID()] = TrylockValueState();
      }
    }
  }
};

} // namespace clang::threadSafety

void returnRange::runReturnRangeAnalysis(AnalysisDeclContext &AC,
                                         ReturnRangeHandler &Handler,
                                         ThreadSafetyCache **Cache) {
  if (!*Cache)
    *Cache = new ThreadSafetyCache;
  ThreadSafetyHandler QuietHandler;
  ThreadSafetyAnalyzer Analyzer(QuietHandler, *Cache);
  ReturnRangeVerifier Verifier(Analyzer, Handler);
  Verifier.run(AC);
}
