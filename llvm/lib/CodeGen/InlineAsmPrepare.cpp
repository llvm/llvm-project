//===-- InlineAsmPrepare - Prepare inline asm for code generation ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass lowers inline asm calls in LLVM IR in order to to assist
// SelectionDAG's codegen.
//
// CallBrInst:
//
//   Assists in inserting register copies for the output values of a callbr
//   along the edges leading to its successors. Though the output SSA value is
//   defined by the callbr instruction itself in the IR representation, the
//   value cannot be copied to the appropriate virtual registers right after
//   the asm: on an indirect edge, the jump occurs within the user-provided
//   assembly blob, and on the default edge, nothing may follow the
//   INLINEASM_BR once it is a terminator.
//
//   Instead, those copies must occur separately at the beginning of each
//   successor, the default destination included. That requires that we create
//   a separate SSA definition in each of them (via llvm.callbr.landingpad), and
//   may require splitting critical edges so we have a location to place the
//   intrinsic. Finally, we remap users of the original callbr output SSA value
//   to instead point to the appropriate llvm.callbr.landingpad value.
//
//   Ideally, this could be done inside SelectionDAG, or in the
//   MachineInstruction representation, without the use of an IR-level
//   intrinsic.  But, within the current framework, it’s simpler to implement
//   as an IR pass.  (If support for callbr in GlobalISel is implemented, it’s
//   worth considering whether this is still required.)
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/InlineAsmPrepare.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/iterator.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"

using namespace llvm;

namespace {

class InlineAsmPrepare : public FunctionPass {
public:
  InlineAsmPrepare() : FunctionPass(ID) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addPreserved<DominatorTreeWrapperPass>();
  }
  bool runOnFunction(Function &F) override;

  static char ID;
};

char InlineAsmPrepare::ID = 0;

} // end anonymous namespace

INITIALIZE_PASS_BEGIN(InlineAsmPrepare, "inline-asm-prepare",
                      "Prepare inline asm insts", false, false)
INITIALIZE_PASS_DEPENDENCY(DominatorTreeWrapperPass)
INITIALIZE_PASS_END(InlineAsmPrepare, "inline-asm-prepare",
                    "Prepare inline asm insts", false, false)

FunctionPass *llvm::createInlineAsmPreparePass() {
  return new InlineAsmPrepare();
}

/// Return the landingpad in \p LandingPads whose block dominates \p BB, or
/// nullptr if there's none, as at a join that several of them reach. Each
/// landingpad's block has the callbr's block as its only predecessor, so no
/// other landingpad reaches a block that one of them dominates.
static CallInst *findDominatingLandingPad(ArrayRef<CallInst *> LandingPads,
                                          const BasicBlock *BB,
                                          const DominatorTree &DT) {
  auto It = find_if(LandingPads, [&](const CallInst *LandingPad) {
    return DT.dominates(LandingPad->getParent(), BB);
  });
  return It == LandingPads.end() ? nullptr : *It;
}

/// Rewrite each use of \p CBR's output to read the llvm.callbr.landingpad that
/// reaches it, or a PHI of those that do. \p SSAUpdate must already have every
/// landingpad in \p LandingPads, so that each use is rewritten once, knowing
/// all of them. A join that a use is rewritten in, a block that no landingpad
/// dominates, gets the value read there in \p JoinValues.
static void
updateSSA(CallBrInst *CBR, ArrayRef<CallInst *> LandingPads,
          SSAUpdater &SSAUpdate, const DominatorTree &DT,
          SmallDenseMap<const BasicBlock *, Value *, 4> &JoinValues) {
  SmallVector<Use *, 4> Uses(make_pointer_range(CBR->uses()));
  for (Use *U : Uses) {
    auto *User = cast<Instruction>(U->getUser());

    // Don't rewrite the landingpads' own uses of the callbr.
    if (const auto *II = dyn_cast<IntrinsicInst>(User))
      if (II->getIntrinsicID() == Intrinsic::callbr_landingpad)
        continue;

    // Most uses are in a block that a landingpad dominates, and read it.
    // Looking for one is cheaper than SSAUpdater's walk of the CFG, which
    // crosses every block between the use and the landingpad. A PHI reads its
    // value at the end of the incoming block.
    auto *PN = dyn_cast<PHINode>(User);
    BasicBlock *UseBB = PN ? PN->getIncomingBlock(*U) : User->getParent();
    if (CallInst *LandingPad =
            findDominatingLandingPad(LandingPads, UseBB, DT)) {
      U->set(LandingPad);
      continue;
    }

    // The rest are at joins, which read a PHI of the landingpads that reach
    // them. SSAUpdater puts its PHIs at the tops of blocks, so the value read
    // here is the one throughout UseBB.
    SSAUpdate.RewriteUse(*U);
    JoinValues[UseBB] = U->get();
  }
}

static bool splitCriticalEdges(CallBrInst *CBR, DominatorTree *DT) {
  bool Changed = false;

  // Every successor, the default destination included, needs a block of its
  // own whose only predecessor edge is this one, so that the landingpad at its
  // top reads the output from exactly one edge. A destination can appear more
  // than once...
  //
  //   %0 = callbr ... to label %x [label %x, label %x]
  //
  // ...so each such edge gets its own block. Identical edges aren't merged:
  // merging would move the later edges onto the first new block, which would
  // then have several predecessor edges and be split again, leaving a chain of
  // blocks rather than one per edge. Without merging, each split moves exactly
  // one PHI entry.
  CriticalEdgeSplittingOptions Options(DT);

  for (unsigned I = 0, E = CBR->getNumSuccessors(); I != E; ++I)
    if (pred_size(CBR->getSuccessor(I)) != 1 &&
        SplitKnownCriticalEdge(CBR, I, Options))
      Changed = true;

  return Changed;
}

/// Create a separate SSA definition in each successor (via
/// llvm.callbr.landingpad), after splitCriticalEdges gave each one the callbr's
/// block as its only predecessor. Then remap users of the original callbr
/// output SSA value to instead point to the appropriate llvm.callbr.landingpad
/// value.
static void insertIntrinsicCalls(CallBrInst *CBR, const DominatorTree &DT) {
  IRBuilder<> Builder(*CBR->getModule());

  SSAUpdater SSAUpdate;
  SSAUpdate.Initialize(CBR->getType(), CBR->getName());
  SSAUpdate.AddAvailableValue(CBR->getParent(), CBR);

  // After the split, no two successors are the same block.
  SmallVector<CallInst *, 2> LandingPads;
  for (BasicBlock *Dest : CBR->successors()) {
    // After the split, Dest's only predecessor is the callbr's block, so any
    // PHI in it has a single entry. Fold them away: the landingpad must be the
    // first instruction in the block, and the PHIs' uses of the callbr then
    // get rewritten to the landingpad like any other use.
    FoldSingleEntryPHINodes(Dest);

    // Insert with the iterator form so the landingpad goes ahead of any debug
    // records attached to the first instruction, which may refer to it.
    Builder.SetInsertPoint(Dest->getFirstInsertionPt());
    CallInst *Intrinsic = Builder.CreateIntrinsicWithoutFolding(
        CBR->getType(), Intrinsic::callbr_landingpad, {CBR});
    SSAUpdate.AddAvailableValue(Dest, Intrinsic);
    LandingPads.push_back(Intrinsic);
  }

  // Rewrite the uses only once every landingpad is available. SSAUpdater
  // caches the value it finds for each block it visits, so a rewrite done
  // before a later landingpad is added can leave a block that the later one
  // reaches with the callbr's value, such as a block that two indirect targets
  // both branch to.
  SmallDenseMap<const BasicBlock *, Value *, 4> JoinValues;
  updateSSA(CBR, LandingPads, SSAUpdate, DT, JoinValues);

  // Debug records aren't uses, so they're remapped here. One at a join reads
  // the value that a use in its block was given. Without such a use, it would
  // need a PHI of its own, and adding one for debug info alone would let -g
  // change codegen, so its location is killed instead.
  SmallVector<DbgVariableRecord *, 4> DVRs;
  findDbgUsers(CBR, DVRs);
  for (DbgVariableRecord *DVR : DVRs) {
    const BasicBlock *BB = DVR->getParent();
    Value *V = findDominatingLandingPad(LandingPads, BB, DT);
    if (!V)
      V = JoinValues.lookup(BB);

    if (V)
      DVR->replaceVariableLocationOp(CBR, V);
    else
      DVR->setKillLocation();
  }
}

static bool processCallBrInst(Function &F, CallBrInst *CBR, DominatorTree *DT) {
  bool Changed = false;

  Changed |= splitCriticalEdges(CBR, DT);
  insertIntrinsicCalls(CBR, *DT);
  Changed = true;

#ifndef NDEBUG
  if (Changed) {
    for (const BasicBlock *Succ : CBR->successors()) {
      const auto *II = dyn_cast<IntrinsicInst>(Succ->getFirstNonPHIIt());
      assert(II && II->getIntrinsicID() == Intrinsic::callbr_landingpad &&
             "Successors of a callbr must be a callbr landingpad!");
    }
  }
#endif

  return Changed;
}

/// Erase the llvm.callbr.landingpads that already read \p CBR, such as those
/// that an earlier run of this pass put in, and give their users \p CBR,
/// which is the same value. Splitting the edges can give such a landingpad's
/// block other predecessors, so the landingpads are all put back afresh.
/// Returns true if any was erased.
static bool eraseLandingPads(CallBrInst *CBR) {
  SmallVector<IntrinsicInst *, 2> LandingPads;
  for (User *U : CBR->users())
    if (auto *II = dyn_cast<IntrinsicInst>(U))
      if (II->getIntrinsicID() == Intrinsic::callbr_landingpad)
        LandingPads.push_back(II);

  for (IntrinsicInst *LandingPad : LandingPads) {
    LandingPad->replaceAllUsesWith(CBR);
    LandingPad->eraseFromParent();
  }

  return !LandingPads.empty();
}

/// Kill the locations of the debug records that describe \p CBR's output.
/// Debug records aren't uses, so a callbr whose output only they refer to
/// counts as unused and gets no landingpads: adding them for debug info alone
/// would let -g change codegen. Once the asm is a terminator, the callbr's
/// value is gone in every successor, so there's nothing left to describe.
/// Returns true if any record changed.
static bool killDbgOnlyUses(CallBrInst *CBR) {
  SmallVector<DbgVariableRecord *, 4> DVRs;

  findDbgUsers(CBR, DVRs);
  for (DbgVariableRecord *DVR : DVRs)
    DVR->setKillLocation();

  return !DVRs.empty();
}

/// Return the callbrs whose outputs need landingpads. Sets \p Changed if
/// landingpads were erased, or the debug records of an unused callbr were
/// killed, along the way.
static SmallVector<CallBrInst *, 2> findCallBrs(Function &F, bool &Changed) {
  SmallVector<CallBrInst *, 2> CBRs;
  for (BasicBlock &BB : F) {
    auto *CBR = dyn_cast<CallBrInst>(BB.getTerminator());
    if (!CBR)
      continue;

    Changed |= eraseLandingPads(CBR);
    if (!CBR->getType()->isVoidTy() && CBR->use_empty())
      Changed |= killDbgOnlyUses(CBR);

    if (!CBR->use_empty())
      CBRs.push_back(CBR);
  }

  return CBRs;
}

static bool runImpl(Function &F, ArrayRef<CallBrInst *> CBRs,
                    DominatorTree *DT) {
  bool Changed = false;

  for (CallBrInst *CBR : CBRs)
    Changed |= processCallBrInst(F, CBR, DT);

  return Changed;
}

bool InlineAsmPrepare::runOnFunction(Function &F) {
  bool Changed = false;
  SmallVector<CallBrInst *, 2> CBRs = findCallBrs(F, Changed);
  if (CBRs.empty())
    return Changed;

  // It's highly likely that most programs do not contain CallBrInsts. Follow a
  // similar pattern from SafeStackLegacyPass::runOnFunction to reuse previous
  // domtree analysis if available, otherwise compute it lazily. This avoids
  // forcing Dominator Tree Construction at -O0 for programs that likely do not
  // contain CallBrInsts. It does pessimize programs with callbr at higher
  // optimization levels, as the DominatorTree created here is not reused by
  // subsequent passes.
  DominatorTree *DT;
  std::optional<DominatorTree> LazilyComputedDomTree;
  if (auto *DTWP = getAnalysisIfAvailable<DominatorTreeWrapperPass>())
    DT = &DTWP->getDomTree();
  else {
    LazilyComputedDomTree.emplace(F);
    DT = &*LazilyComputedDomTree;
  }

  return runImpl(F, CBRs, DT) || Changed;
}

PreservedAnalyses InlineAsmPreparePass::run(Function &F,
                                            FunctionAnalysisManager &FAM) {
  bool Changed = false;
  SmallVector<CallBrInst *, 2> CBRs = findCallBrs(F, Changed);
  if (!CBRs.empty())
    Changed |= runImpl(F, CBRs, &FAM.getResult<DominatorTreeAnalysis>(F));

  if (Changed) {
    PreservedAnalyses PA;
    PA.preserve<DominatorTreeAnalysis>();
    return PA;
  }

  return PreservedAnalyses::all();
}
