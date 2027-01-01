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
//   along the edges leading to the indirect target blocks. Though the output
//   SSA value is defined by the callbr instruction itself in the IR
//   representation, the value cannot be copied to the appropriate virtual
//   registers prior to jumping to an indirect label, since the jump occurs
//   within the user-provided assembly blob.
//
//   Instead, those copies must occur separately at the beginning of each
//   indirect target. That requires that we create a separate SSA definition in
//   each of them (via llvm.callbr.landingpad), and may require splitting
//   critical edges so we have a location to place the intrinsic. Finally, we
//   remap users of the original callbr output SSA value to instead point to
//   the appropriate llvm.callbr.landingpad value.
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
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/iterator.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/IR/BasicBlock.h"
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

#define DEBUG_TYPE "inline-asm-prepare"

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

#ifndef NDEBUG
static void printDebugDomInfo(const DominatorTree &DT, const Use &U,
                              const BasicBlock *BB, bool IsDefaultDest) {
  if (isa<Instruction>(U.getUser()))
    LLVM_DEBUG(dbgs() << "Use: " << *U.getUser() << ", in block "
                      << cast<Instruction>(U.getUser())->getParent()->getName()
                      << ", is " << (DT.dominates(BB, U) ? "" : "NOT ")
                      << "dominated by " << BB->getName() << " ("
                      << (IsDefaultDest ? "in" : "") << "direct)\n");
}
#endif

/// The Use is in the same BasicBlock as the intrinsic call.
static bool isInSameBasicBlock(const Use &U, const BasicBlock *BB) {
  const auto *I = dyn_cast<Instruction>(U.getUser());
  return I && I->getParent() == BB;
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

/// Rewrite the uses of \p CBR's output that the edge to the default
/// destination doesn't dominate, from the landingpads in \p SSAUpdate, which
/// must all be there already. A use in the block of \p Intrinsic, one of them,
/// reads it directly, since SSAUpdater would give it the value live into the
/// block, the callbr's, so a use in another landingpad's block keeps the
/// callbr until the call for that landingpad. A block that SSAUpdater rewrites
/// a use in gets the value read there in \p JoinValues.
static void
updateSSA(DominatorTree &DT, CallBrInst *CBR, CallInst *Intrinsic,
          SSAUpdater &SSAUpdate,
          SmallDenseMap<const BasicBlock *, Value *, 4> &JoinValues) {
  SmallPtrSet<Use *, 4> Visited;
  BasicBlock *DefaultDest = CBR->getDefaultDest();
  BasicBlockEdge DefaultEdge(CBR->getParent(), DefaultDest);
  BasicBlock *LandingPad = Intrinsic->getParent();

  SmallVector<Use *, 4> Uses(make_pointer_range(CBR->uses()));
  for (Use *U : Uses) {
    if (!Visited.insert(U).second)
      continue;

#ifndef NDEBUG
    printDebugDomInfo(DT, *U, LandingPad, /*IsDefaultDest*/ false);
    printDebugDomInfo(DT, *U, DefaultDest, /*IsDefaultDest*/ true);
#endif

    // Don't rewrite the use in the newly inserted intrinsic.
    if (const auto *II = dyn_cast<IntrinsicInst>(U->getUser()))
      if (II->getIntrinsicID() == Intrinsic::callbr_landingpad)
        continue;

    // If the Use is in the same BasicBlock as the Intrinsic call, replace
    // the Use with the value of the Intrinsic call.
    if (isInSameBasicBlock(*U, LandingPad)) {
      U->set(Intrinsic);
      continue;
    }

    // If the Use is dominated by the edge to the default dest, do not touch it.
    // The default dest itself may also be reached from an indirect dest.
    if (DT.dominates(DefaultEdge, *U))
      continue;

    SSAUpdate.RewriteUse(*U);

    // Remember the value that the use reads, which a debug record at a join
    // can read too. SSAUpdater puts its PHIs at the tops of blocks, so it's the
    // value throughout the block. A PHI reads its value at the end of the
    // incoming block.
    auto *User = cast<Instruction>(U->getUser());
    if (auto *PN = dyn_cast<PHINode>(User))
      JoinValues[PN->getIncomingBlock(*U)] = U->get();
    else
      JoinValues[User->getParent()] = U->get();
  }
}

static bool splitCriticalEdges(CallBrInst *CBR, DominatorTree *DT) {
  bool Changed = false;

  CriticalEdgeSplittingOptions Options(DT);
  Options.setMergeIdenticalEdges();

  // The indirect destination might be duplicated between another parameter...
  //
  //   %0 = callbr ... [label %x, label %x]
  //
  // ...hence MergeIdenticalEdges and AllowIndentical edges, but we don't need
  // to split the default destination if it's duplicated between an indirect
  // destination...
  //
  //   %1 = callbr ... to label %x [label %x]
  //
  // ...hence starting at 1 and checking against successor 0 (aka the default
  // destination).
  for (unsigned I = 1, E = CBR->getNumSuccessors(); I != E; ++I)
    if (CBR->getSuccessor(I) == CBR->getSuccessor(0) ||
        isCriticalEdge(CBR, I, /*AllowIdenticalEdges*/ true))
      if (SplitKnownCriticalEdge(CBR, I, Options))
        Changed = true;

  return Changed;
}

/// Remap the debug records that describe \p CBR's output, given \p LandingPads,
/// the landingpads in its indirect destinations, and \p JoinValues, the values
/// that updateSSA() gave its uses at joins. Returns true if any record changed.
///
/// Debug records aren't uses, so SSAUpdater doesn't rewrite them. As with a
/// use, one that the edge to the default destination dominates keeps the
/// callbr's value. Elsewhere, the callbr's value is that of the copies after
/// the asm, which the indirect paths never run. One in a block that a
/// landingpad dominates reads it, and one at a join reads the value that a use
/// in its block was given. Without such a use, it would need a PHI of its own,
/// and adding one for debug info alone would let -g change codegen, so its
/// location is killed instead.
static bool
remapDbgRecords(CallBrInst *CBR, ArrayRef<CallInst *> LandingPads,
                const SmallDenseMap<const BasicBlock *, Value *, 4> &JoinValues,
                const DominatorTree &DT) {
  BasicBlockEdge DefaultEdge(CBR->getParent(), CBR->getDefaultDest());
  SmallVector<DbgVariableRecord *, 4> DVRs;
  findDbgUsers(CBR, DVRs);

  bool Changed = false;
  for (DbgVariableRecord *DVR : DVRs) {
    const BasicBlock *BB = DVR->getParent();
    if (DT.dominates(DefaultEdge, BB))
      continue;

    Value *V = findDominatingLandingPad(LandingPads, BB, DT);
    if (!V)
      V = JoinValues.lookup(BB);

    if (V)
      DVR->replaceVariableLocationOp(CBR, V);
    else
      DVR->setKillLocation();

    Changed = true;
  }

  return Changed;
}

/// Create a separate SSA definition in each indirect target (via
/// llvm.callbr.landingpad). This may require splitting critical edges so we
/// have a location to place the intrinsic. Then remap users of the original
/// callbr output SSA value to instead point to the appropriate
/// llvm.callbr.landingpad value.
static bool insertIntrinsicCalls(CallBrInst *CBR, DominatorTree &DT) {
  bool Changed = false;
  SmallPtrSet<const BasicBlock *, 4> Visited;
  IRBuilder<> Builder(*CBR->getModule());

  if (!CBR->getNumIndirectDests())
    return false;

  SSAUpdater SSAUpdate;
  SSAUpdate.Initialize(CBR->getType(), CBR->getName());
  SSAUpdate.AddAvailableValue(CBR->getParent(), CBR);

  SmallVector<CallInst *, 2> LandingPads;
  SmallDenseMap<const BasicBlock *, Value *, 4> JoinValues;
  for (BasicBlock *IndDest : CBR->getIndirectDests()) {
    if (!Visited.insert(IndDest).second)
      continue;

    // After the split, IndDest's only predecessor is the callbr's block, so any
    // PHI in it has a single entry, or several equal ones. Fold them away: the
    // landingpad must be the first instruction in the block, and the PHIs' uses
    // of the callbr then get rewritten to the landingpad like any other use.
    FoldSingleEntryPHINodes(IndDest);

    // Insert with the iterator form so the landingpad goes ahead of any debug
    // records attached to the first instruction, which may refer to it.
    Builder.SetInsertPoint(IndDest->begin());
    CallInst *Intrinsic = Builder.CreateIntrinsicWithoutFolding(
        CBR->getType(), Intrinsic::callbr_landingpad, {CBR});
    SSAUpdate.AddAvailableValue(IndDest, Intrinsic);
    LandingPads.push_back(Intrinsic);
    Changed = true;
  }

  // Rewrite the uses only once every landingpad is available. SSAUpdater
  // caches the value it finds for each block it visits, so a rewrite done
  // before a later landingpad is added can leave a block that the later one
  // reaches with the callbr's value, such as a block that two indirect targets
  // both branch to.
  for (CallInst *Intrinsic : LandingPads)
    updateSSA(DT, CBR, Intrinsic, SSAUpdate, JoinValues);

  remapDbgRecords(CBR, LandingPads, JoinValues, DT);
  return Changed;
}

static bool processCallBrInst(Function &F, CallBrInst *CBR, DominatorTree *DT) {
  // A callbr whose output only debug records read gets no landingpads, since
  // adding them for debug info alone would let -g change codegen. Its records
  // still need remapping, which kills those that the indirect paths reach.
  if (CBR->use_empty())
    return remapDbgRecords(CBR, {}, {}, *DT);

  bool Changed = false;

  Changed |= splitCriticalEdges(CBR, DT);
  Changed |= insertIntrinsicCalls(CBR, *DT);

  return Changed;
}

/// Erase the llvm.callbr.landingpads that already read \p CBR, such as those
/// that an earlier run of this pass put in, and give their users \p CBR, which
/// is the same value. A new landingpad would otherwise go in front of an old
/// one, and splitting an edge can give an old one's block other predecessors,
/// so the landingpads are all put back afresh. Returns true if any was erased.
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

/// Return the callbrs whose outputs need landingpads, or whose debug records
/// need remapping. Sets \p Changed if landingpads were erased along the way.
static SmallVector<CallBrInst *, 2> findCallBrs(Function &F, bool &Changed) {
  SmallVector<CallBrInst *, 2> CBRs;
  for (BasicBlock &BB : F) {
    auto *CBR = dyn_cast<CallBrInst>(BB.getTerminator());
    if (!CBR || CBR->getType()->isVoidTy())
      continue;

    // Erase the old landingpads first, so that a callbr whose output only
    // they used counts as unused. A debug record refers to the output through
    // metadata rather than a use.
    Changed |= eraseLandingPads(CBR);
    if (!CBR->use_empty() || CBR->isUsedByMetadata())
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
