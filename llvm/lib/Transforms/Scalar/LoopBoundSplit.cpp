//===------- LoopBoundSplit.cpp - Split Loop Bound --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Scalar/LoopBoundSplit.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/LoopIterator.h"
#include "llvm/Analysis/MustExecute.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#include <optional>

#define DEBUG_TYPE "loop-bound-split"

using namespace llvm;

namespace {
struct SplitPoint {
  CondBrInst *Branch;
  const SCEV *PreLoopExitCount;
};
} // namespace

/// Return the number of iterations for which the condition is initially
/// true. Once false, the condition must stay false.
static const SCEV *getTruePrefixLength(Loop &L, ScalarEvolution &SE,
                                       ICmpInst *Cmp) {
  if (!Cmp->getOperand(0)->getType()->isIntegerTy())
    return nullptr;

  auto Pred = Cmp->getPredicate();
  const SCEV *LHS = SE.getSCEV(Cmp->getOperand(0));
  const SCEV *RHS = SE.getSCEV(Cmp->getOperand(1));
  if (SE.isLoopInvariant(LHS, &L)) {
    std::swap(LHS, RHS);
    Pred = ICmpInst::getSwappedPredicate(Pred);
  }

  auto *AR = dyn_cast<SCEVAddRecExpr>(LHS);
  if (!AR || AR->getLoop() != &L || !AR->isAffine() ||
      !SE.isAvailableAtLoopEntry(RHS, &L))
    return nullptr;

  // As before, only consider increasing IVs with a constant step.
  auto *Step = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE));
  if (!Step || !Step->getAPInt().isStrictlyPositive() ||
      SE.getMonotonicPredicateType(AR, Pred) !=
          ScalarEvolution::MonotonicallyDecreasing)
    return nullptr;

  // This is an internal branch, so we cannot assume the loop will exit
  // before this recurrence wraps.
  auto Limit = SE.computeExitLimitFromCond(&L, Cmp, /*ExitIfTrue=*/false,
                                           /*ControlsOnlyExit=*/false);
  const SCEV *K = Limit.ExactNotTaken;
  if (isa<SCEVCouldNotCompute>(K) || !SE.isAvailableAtLoopEntry(K, &L) ||
      !SE.isLoopEntryGuardedByCond(&L, ICmpInst::ICMP_NE, K,
                                   SE.getZero(K->getType())))
    return nullptr;
  return K;
}

static bool canSplitLoopBound(const Loop &L, const DominatorTree &DT) {
  // Skip function with optsize.
  if (L.getHeader()->getParent()->hasOptSize())
    return false;

  // Split only innermost loop.
  if (!L.isInnermost())
    return false;

  // Check loop is in simplified form.
  if (!L.isLoopSimplifyForm())
    return false;

  // Check loop is in LCSSA form.
  if (!L.isLCSSAForm(DT))
    return false;

  // The post-loop is conditional. In particular, we cannot form exit
  // PHIs for token values that escape the loop.
  if (!L.isSafeToCloneConditionally(DT))
    return false;

  BasicBlock *Exiting = L.getExitingBlock();
  if (!Exiting)
    return false;
  auto *BI = dyn_cast<CondBrInst>(Exiting->getTerminator());
  if (!BI || !isa<ICmpInst>(BI->getCondition()))
    return false;

  if (Exiting == L.getLoopLatch())
    return true;

  // At a header exit, the split iteration visits the header twice. Only
  // allow PHIs and the exit test, so we cannot duplicate side effects.
  return Exiting == L.getHeader() &&
         &*Exiting->getFirstNonPHIIt() == BI->getCondition() &&
         BI->getPrevNode() == BI->getCondition();
}

static bool isProfitableToTransform(const CondBrInst *BI) {
  // If the conditional branch splits a loop into two halves, we could
  // generally say it is profitable.
  //
  // ToDo: Add more profitable cases here.

  // Check this branch causes diamond CFG.
  BasicBlock *Succ0 = BI->getSuccessor(0);
  BasicBlock *Succ1 = BI->getSuccessor(1);

  BasicBlock *Succ0Succ = Succ0->getSingleSuccessor();
  BasicBlock *Succ1Succ = Succ1->getSingleSuccessor();
  if (!Succ0Succ || !Succ1Succ || Succ0Succ != Succ1Succ)
    return false;

  // ToDo: Calculate each successor's instruction cost.

  return true;
}

static std::optional<SplitPoint> findSplitPoint(Loop &L, ScalarEvolution &SE,
                                                const DominatorTree &DT,
                                                SCEVExpander &Expander,
                                                const SCEV *ExitCount) {
  BasicBlock *Latch = L.getLoopLatch();
  BasicBlock *Exiting = L.getExitingBlock();
  for (BasicBlock *BB : L.blocks()) {
    // The candidate must execute on every iteration of the body.
    if (BB == Exiting || !DT.dominates(BB, Latch))
      continue;

    auto *BI = dyn_cast<CondBrInst>(BB->getTerminator());
    if (!BI || BI->getSuccessor(0) == BI->getSuccessor(1) ||
        !isProfitableToTransform(BI))
      continue;

    auto *Cmp = dyn_cast<ICmpInst>(BI->getCondition());
    if (!Cmp)
      continue;
    const SCEV *K = getTruePrefixLength(L, SE, Cmp);
    if (!K || K->getType() != ExitCount->getType())
      continue;

    // A latch exit tests the last iteration of the prefix (K - 1), while
    // a header exit tests the first iteration of the suffix (K). Work in
    // backedge counts throughout, as ExitCount + 1 may overflow.
    const SCEV *Last = K;
    if (Exiting == Latch)
      Last = SE.getMinusSCEV(K, SE.getOne(K->getType()));

    // The exact count may not fold out of umin even when its constant
    // upper bound proves that the post-loop is empty.
    const SCEV *MaxBECount = SE.getConstantMaxBackedgeTakenCount(&L);
    if (!isa<SCEVCouldNotCompute>(MaxBECount) &&
        MaxBECount->getType() == Last->getType() &&
        SE.isKnownPredicate(ICmpInst::ICMP_UGE, Last, MaxBECount))
      continue;

    const SCEV *PreExitCount = SE.getUMinExpr(Last, ExitCount);
    if (PreExitCount == ExitCount || SE.containsUndefs(PreExitCount) ||
        !Expander.isSafeToExpandAt(PreExitCount,
                                   L.getLoopPreheader()->getTerminator()))
      continue;

    // At a header exit we use the split point before the original branch.
    // An implicit exit may prevent that branch from ever consuming poison.
    if (Exiting != Latch &&
        !ScalarEvolution::isGuaranteedNotToBePoison(PreExitCount) &&
        !ICFLoopSafetyInfo(&L).isGuaranteedToExecute(*BI, &DT))
      continue;

    return SplitPoint{BI, PreExitCount};
  }
  return std::nullopt;
}

/// A canonical IV need not be used by the original exit. In particular,
/// an unrelated nsw increment may become poison before the split point.
static PHINode *getReusableIV(Loop &L, ScalarEvolution &SE, const SCEV *End) {
  auto *IV = L.getCanonicalInductionVariable();
  if (!IV || IV->getType() != End->getType())
    return nullptr;
  auto *Inc =
      cast<BinaryOperator>(IV->getIncomingValueForBlock(L.getLoopLatch()));
  if (Inc->hasNoSignedWrap() && !SE.isKnownNonNegative(End))
    return nullptr;
  return IV;
}

/// Check the actual expansion, as the expander may reuse an instruction
/// whose SCEV no longer mentions an undef input. For example, the two uses
/// of S in S - umin(S, N) must agree. Freezing the result is too late.
static bool mayDuplicateUndef(Value *Count) {
  SmallPtrSet<Value *, 16> Seen;
  SmallVector<Value *, 8> Worklist = {Count};
  while (!Worklist.empty()) {
    Value *V = Worklist.pop_back_val();
    if (isGuaranteedNotToBeUndef(V))
      continue;
    // Bound the search through existing IR outside the loop.
    if (!Seen.insert(V).second || Seen.size() > 16)
      return true;
    if (auto *I = dyn_cast<Instruction>(V))
      append_range(Worklist, I->operands());
  }
  return false;
}

static bool splitLoopBound(Loop &L, DominatorTree &DT, LoopInfo &LI,
                           ScalarEvolution &SE, AssumptionCache &AC,
                           LPMUpdater &U) {
  if (!canSplitLoopBound(L, DT))
    return false;

  BasicBlock *Latch = L.getLoopLatch();
  BasicBlock *Exiting = L.getExitingBlock();
  auto *ExitingBI = cast<CondBrInst>(Exiting->getTerminator());

  // Keep requiring a loop-invariant exit bound. With two varying operands,
  // the exit count can miss unsigned wrap of a decreasing IV.
  auto *ExitCmp = cast<ICmpInst>(ExitingBI->getCondition());
  if (!SE.isAvailableAtLoopEntry(SE.getSCEV(ExitCmp->getOperand(0)), &L) &&
      !SE.isAvailableAtLoopEntry(SE.getSCEV(ExitCmp->getOperand(1)), &L))
    return false;

  BasicBlock *PreHeader = L.getLoopPreheader();
  SCEVExpander Expander(SE, "split");
  const SCEV *ExitCount = SE.getExitCount(&L, Exiting);
  if (isa<SCEVCouldNotCompute>(ExitCount) || SE.containsUndefs(ExitCount) ||
      !Expander.isSafeToExpandAt(ExitCount, PreHeader->getTerminator()))
    return false;

  // A zero-trip header exit need not evaluate the internal condition.
  if (Exiting != Latch && !SE.isKnownNonZero(ExitCount))
    return false;

  auto Split = findSplitPoint(L, SE, DT, Expander, ExitCount);
  if (!Split)
    return false;

  // An irreducible cycle can prevent execution from ever reaching the
  // split branch, even if it dominates the latch and has no implicit exits.
  LoopBlocksRPO RPO(&L);
  RPO.perform(&LI);
  if (containsIrreducibleCFG<const BasicBlock *>(RPO, LI))
    return false;

  // Now, we have a split candidate. Let's build a form as below.
  //    +--------------------+
  //    |     preheader      |
  //    |  set up newbound   |
  //    +--------------------+
  //             |     /----------------\
  //    +--------v----v------+          |
  //    |      header        |---\      |
  //    | with true condition|   |      |
  //    +--------------------+   |      |
  //             |               |      |
  //    +--------v-----------+   |      |
  //    |     if.then.BB     |   |      |
  //    +--------------------+   |      |
  //             |               |      |
  //    +--------v-----------<---/      |
  //    |       latch        >----------/
  //    |   with newbound    |
  //    +--------------------+
  //             |
  //    +--------v-----------+
  //    |     preheader2     |--------------\
  //    | if (pre exit count |              |
  //    |  != exit count)    |              |
  //    +--------------------+              |
  //             |     /----------------\   |
  //    +--------v----v------+          |   |
  //    |      header2       |---\      |   |
  //    | conditional branch |   |      |   |
  //    |with false condition|   |      |   |
  //    +--------------------+   |      |   |
  //             |               |      |   |
  //    +--------v-----------+   |      |   |
  //    |    if.then.BB2     |   |      |   |
  //    +--------------------+   |      |   |
  //             |               |      |   |
  //    +--------v-----------<---/      |   |
  //    |       latch2       >----------/   |
  //    |   with org bound   |              |
  //    +--------v-----------+              |
  //             |                          |
  //             |  +---------------+       |
  //             +-->     exit      <-------/
  //                +---------------+

  // Expand the counts before changing the loop.
  PHINode *IV = getReusableIV(L, SE, Split->PreLoopExitCount);
  Type *CountTy = ExitCount->getType();
  Instruction *PreHeaderBr = PreHeader->getTerminator();
  SCEVExpanderCleaner Cleaner(Expander);
  Value *PreLoopEnd =
      Expander.expandCodeFor(Split->PreLoopExitCount, CountTy, PreHeaderBr);
  Value *LoopEnd = Expander.expandCodeFor(ExitCount, CountTy, PreHeaderBr);

  if (mayDuplicateUndef(PreLoopEnd) || mayDuplicateUndef(LoopEnd))
    return false;
  Cleaner.markResultUsed();

  // An implicit exit can prevent the original branch from ever observing
  // an undef condition. Use the same frozen count for both new branches.
  if (!SE.loopHasNoAbnormalExits(&L) &&
      !isGuaranteedNotToBeUndefOrPoison(PreLoopEnd, &AC, PreHeaderBr, &DT))
    PreLoopEnd = IRBuilder<>(PreHeaderBr).CreateFreeze(PreLoopEnd);

  LLVMContext &Context = PreHeader->getContext();
  SmallVector<MDNode *, 6> LoopLocalNoAliasDeclScopes;
  identifyNoAliasScopesToClone(L.getBlocks(), LoopLocalNoAliasDeclScopes);

  SmallVector<BasicBlock *, 8> PostLoopBlocks;
  ValueToValueMapTy VMap;
  BasicBlock *SplitLoopPH = SplitEdge(PreHeader, L.getHeader(), &DT, &LI);
  Loop *PostLoop =
      cloneLoopWithPreheader(L.getExitBlock(), SplitLoopPH, &L, VMap, ".split",
                             &LI, &DT, PostLoopBlocks);
  remapInstructionsInBlocks(PostLoopBlocks, VMap, &AC);
  cloneAndAdaptNoAliasScopes(LoopLocalNoAliasDeclScopes, PostLoopBlocks,
                             Context, "split");

  BasicBlock *PostLoopPreHeader = PostLoop->getLoopPreheader();
  IRBuilder<> Builder(&PostLoopPreHeader->front());

  // Replace exit branch target of pre-loop by post-loop's preheader.
  // Note: update the branch here after calling cloneLoopWithPreheader()
  // to keep the IR valid.
  bool ExitOnTrue = L.getExitBlock() == ExitingBI->getSuccessor(0);
  ExitingBI->setSuccessor(ExitOnTrue ? 0 : 1, PostLoopPreHeader);

  // Update dominator tree.
  DT.changeImmediateDominator(PostLoopPreHeader, Exiting);
#ifndef NDEBUG
  LI.verify();
#endif
  // Update phi nodes in header of post-loop.
  for (PHINode &PN : L.getHeader()->phis()) {
    // Create LCSSA phi node in preheader of post-loop.
    PHINode *LCSSAPhi =
        Builder.CreatePHI(PN.getType(), 1, PN.getName() + ".lcssa");
    LCSSAPhi->setDebugLoc(PN.getDebugLoc());
    // A header exit already has the state for the first post-loop iteration.
    Value *Start = Exiting == Latch ? PN.getIncomingValueForBlock(Latch) : &PN;
    LCSSAPhi->addIncoming(Start, Exiting);

    // Update the start value of phi node in post-loop with the LCSSA phi node.
    PHINode *PostLoopPN = cast<PHINode>(VMap[&PN]);
    PostLoopPN->setIncomingValueForBlock(PostLoopPreHeader, LCSSAPhi);
  }

  // Enter the post-loop only if there are iterations left to execute.
  Instruction *OrigBI = PostLoopPreHeader->getTerminator();
  Value *Cond = Builder.CreateICmpNE(PreLoopEnd, LoopEnd);
  Builder.CreateCondBr(Cond, PostLoop->getHeader(), PostLoop->getExitBlock());
  OrigBI->eraseFromParent();
  DT.changeImmediateDominator(PostLoop->getExitBlock(), PostLoopPreHeader);
#ifdef EXPENSIVE_CHECKS
  assert(DT.verify(DominatorTree::VerificationLevel::Full) &&
         "DT broken during transformation!");
#else
  assert(DT.verify(DominatorTree::VerificationLevel::Fast) &&
         "DT broken during transformation!");
#endif

  // Compare the zero-based iteration number with the pre-loop exit count.
  // Leave other users of the original exit comparison intact.
  if (!IV) {
    IV = PHINode::Create(CountTy, 2, "indvar", L.getHeader()->begin());
    IV->addIncoming(ConstantInt::get(CountTy, 0), SplitLoopPH);
    Builder.SetInsertPoint(Latch->getTerminator());
    Value *Next =
        Builder.CreateAdd(IV, ConstantInt::get(CountTy, 1), "indvar.next");
    IV->addIncoming(Next, Latch);
  }
  Builder.SetInsertPoint(ExitingBI);
  auto Pred = ExitOnTrue ? ICmpInst::ICMP_EQ : ICmpInst::ICMP_NE;
  ExitingBI->setCondition(
      Builder.CreateICmp(Pred, IV, PreLoopEnd, "split.cond"));
  if (ExitCmp->use_empty()) {
    salvageDebugInfo(*ExitCmp);
    ExitCmp->eraseFromParent();
  }

  // The condition holds exactly in the pre-loop.
  Split->Branch->setCondition(ConstantInt::getTrue(Context));
  auto *PostBranch = cast<CondBrInst>(VMap[Split->Branch]);
  PostBranch->setCondition(ConstantInt::getFalse(Context));

  // Update phi node in exit block of post-loop.
  Builder.SetInsertPoint(PostLoopPreHeader->begin());
  for (PHINode &PN : PostLoop->getExitBlock()->phis()) {
    for (auto i : seq<int>(0, PN.getNumOperands())) {
      // Check incoming block is pre-loop's exiting block.
      if (PN.getIncomingBlock(i) == Exiting) {
        Value *IncomingValue = PN.getIncomingValue(i);

        // Create LCSSA phi node for incoming value.
        PHINode *LCSSAPhi =
            Builder.CreatePHI(PN.getType(), 1, PN.getName() + ".lcssa");
        LCSSAPhi->setDebugLoc(PN.getDebugLoc());
        LCSSAPhi->addIncoming(IncomingValue, PN.getIncomingBlock(i));

        // Replace pre-loop's exiting block by post-loop's preheader.
        PN.setIncomingBlock(i, PostLoopPreHeader);
        // Replace incoming value by LCSSAPhi.
        PN.setIncomingValue(i, LCSSAPhi);
        // Add a new incoming value with post-loop's exiting block.
        Value *PostValue = VMap.lookup(IncomingValue);
        PN.addIncoming(PostValue ? PostValue : IncomingValue,
                       PostLoop->getExitingBlock());
      }
    }
  }

  // Invalidate cached SE information.
  SE.forgetLoop(&L);

  // Canonicalize loops.
  simplifyLoop(&L, &DT, &LI, &SE, nullptr, nullptr, true);
  simplifyLoop(PostLoop, &DT, &LI, &SE, nullptr, nullptr, true);

  // Add new post-loop to loop pass manager.
  U.addSiblingLoops(PostLoop);

  return true;
}

PreservedAnalyses LoopBoundSplitPass::run(Loop &L, LoopAnalysisManager &AM,
                                          LoopStandardAnalysisResults &AR,
                                          LPMUpdater &U) {
  [[maybe_unused]] Function &F = *L.getHeader()->getParent();

  LLVM_DEBUG(dbgs() << "Spliting bound of loop in " << F.getName() << ": " << L
                    << "\n");

  if (!splitLoopBound(L, AR.DT, AR.LI, AR.SE, AR.AC, U))
    return PreservedAnalyses::all();

  assert(AR.DT.verify(DominatorTree::VerificationLevel::Fast));
  AR.LI.verify();

  return getLoopPassPreservedAnalyses();
}
