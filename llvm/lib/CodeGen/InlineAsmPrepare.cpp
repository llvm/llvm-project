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
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/iterator.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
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

static void updateSSA(DominatorTree &DT, CallBrInst *CBR, CallInst *Intrinsic,
                      SSAUpdater &SSAUpdate) {
  SmallPtrSet<Use *, 4> Visited;
  BasicBlock *DefaultDest = CBR->getDefaultDest();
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

    SSAUpdate.RewriteUse(*U);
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

/// Return the landingpad in \p LandingPads whose block dominates \p BB, or
/// nullptr if there's none, as at a join that several successors reach. After
/// the split, each successor has the callbr's block as its only predecessor, so
/// at most one landingpad dominates a given block.
static CallInst *findDominatingLandingPad(const DominatorTree &DT,
                                          ArrayRef<CallInst *> LandingPads,
                                          const BasicBlock *BB) {
  for (CallInst *LP : LandingPads)
    if (DT.dominates(LP->getParent(), BB))
      return LP;
  return nullptr;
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
  SmallVector<CallInst *, 2> LandingPads;

  SSAUpdater SSAUpdate;
  SSAUpdate.Initialize(CBR->getType(), CBR->getName());
  SSAUpdate.AddAvailableValue(CBR->getParent(), CBR);

  for (BasicBlock *Dest : CBR->successors()) {
    if (!Visited.insert(Dest).second)
      continue;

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
    LandingPads.push_back(Intrinsic);
    SSAUpdate.AddAvailableValue(Dest, Intrinsic);
    updateSSA(DT, CBR, Intrinsic, SSAUpdate);
    Changed = true;
  }

  if (Changed) {
    SmallVector<DbgVariableRecord *, 4> DVRs;

    findDbgUsers(CBR, DVRs);
    for (DbgVariableRecord *DVR : DVRs) {
      if (CallInst *LP =
              findDominatingLandingPad(DT, LandingPads, DVR->getParent()))
        DVR->replaceVariableLocationOp(CBR, LP);
      else
        DVR->setKillLocation(); // A join: no single value without a PHI.
    }
  }

  return Changed;
}

/// Return true if \p Code names a register without naming a target-specific
/// register class: "r", or a specific register such as "{eax}".
static bool isGenericRegisterCode(StringRef Code) {
  return Code == "r" ||
         (Code.size() > 2 && Code.front() == '{' && Code.back() == '}');
}

/// Return true if \p CI is an indirect output whose constraint only allows a
/// register ("=*r", "=*&r", "=*{eax}"). ISel puts such an output in a register
/// and stores it through its pointer after the asm, which can't follow an
/// INLINEASM_BR once it's a terminator. An indirect output that allows memory
/// ("=*m", "=*rm") is written by the asm itself and needs no store.
///
/// Without TargetLowering, only target-independent register codes are
/// recognized. A target-specific register class ("=*w") is left as it is.
static bool isIndirectRegisterOutput(const InlineAsm::ConstraintInfo &CI) {
  return CI.Type == InlineAsm::isOutput && CI.isIndirect &&
         !CI.isMultipleAlternative && !CI.Codes.empty() &&
         all_of(CI.Codes, isGenericRegisterCode);
}

static bool hasIndirectRegisterOutput(const CallBrInst *CBR) {
  const auto *IA = dyn_cast<InlineAsm>(CBR->getCalledOperand());
  return IA && any_of(IA->ParseConstraints(), isIndirectRegisterOutput);
}

namespace {

/// How an inline asm call changes when some of its indirect outputs become
/// direct. makeOutputsDirect plans it. The caller creates the new call, since a
/// call and a callbr are created differently, and then stores the rewritten
/// outputs and rebuilds the old result wherever it reads the new one.
struct DirectOutputRewrite {
  FunctionType *FTy = nullptr;
  InlineAsm *NewAsm = nullptr;

  /// The arguments that are kept, and the new call's attributes.
  SmallVector<Value *, 8> Args;
  AttributeList Attrs;

  /// Each rewritten output: the pointer it was stored through, and its element
  /// of the new result.
  SmallVector<std::pair<Value *, unsigned>, 2> Stores;

  /// The new element of each of the old call's direct outputs.
  SmallVector<unsigned, 4> OldToNewIdx;

  /// Return element \p Idx of \p NewResult, which is \p NewResult itself when
  /// the new call has a single output.
  Value *getElement(IRBuilderBase &Builder, Value *NewResult,
                    unsigned Idx) const {
    if (!isa<StructType>(FTy->getReturnType()))
      return NewResult;
    return Builder.CreateExtractValue(NewResult, Idx);
  }

  /// Rebuild the old call's result, of type \p OldRetTy, from \p NewResult.
  /// A rewritten output can sit between the old direct outputs in the new
  /// result, so a struct is rebuilt element by element.
  Value *rebuildOldResult(IRBuilderBase &Builder, Value *NewResult,
                          Type *OldRetTy) const {
    if (!isa<StructType>(OldRetTy))
      return getElement(Builder, NewResult, OldToNewIdx.front());

    Value *OldResult = PoisonValue::get(OldRetTy);
    for (auto [OldIdx, NewIdx] : enumerate(OldToNewIdx))
      OldResult = Builder.CreateInsertValue(
          OldResult, getElement(Builder, NewResult, NewIdx), OldIdx);
    return OldResult;
  }
};

} // end anonymous namespace

/// Plan the rewrite of the inline asm call \p CB that makes the indirect
/// outputs picked by \p ShouldRewrite direct. Returns std::nullopt if \p CB
/// isn't inline asm or nothing is picked.
///
/// The constraints stay where they are, with only the '*' dropped from the
/// rewritten ones, so a tied input ("0") and an operand reference ("$0") in
/// the asm string still name the same operand. The new result has one element
/// per direct output in constraint order, so a rewritten output can sit
/// between old ones.
static std::optional<DirectOutputRewrite> makeOutputsDirect(
    const CallBase &CB,
    function_ref<bool(const InlineAsm::ConstraintInfo &)> ShouldRewrite) {
  auto *IA = dyn_cast<InlineAsm>(CB.getCalledOperand());
  if (!IA)
    return std::nullopt;

  InlineAsm::ConstraintInfoVector Constraints = IA->ParseConstraints();
  if (none_of(Constraints, ShouldRewrite))
    return std::nullopt;

  // Each piece of the constraint string goes with the ConstraintInfo at the
  // same index.
  SmallVector<StringRef, 8> Pieces;
  SplitString(IA->getConstraintString(), Pieces, ",");
  assert(Pieces.size() == Constraints.size() &&
         "Constraint string doesn't match its parsed constraints");

  const AttributeList &Attrs = CB.getAttributes();
  Type *OldRetTy = CB.getType();
  DirectOutputRewrite R;
  SmallVector<Type *, 4> RetTys;
  SmallVector<Type *, 8> ArgTys;
  SmallVector<AttributeSet, 8> ArgAttrs;
  SmallVector<std::string, 8> NewPieces;
  unsigned ArgNo = 0;

  for (auto [CI, Piece] : zip_equal(Constraints, Pieces)) {
    NewPieces.push_back(Piece.str());

    // Outputs that were already direct keep their order in the new result.
    if (CI.Type == InlineAsm::isOutput && !CI.isIndirect) {
      unsigned OldIdx = R.OldToNewIdx.size();
      R.OldToNewIdx.push_back(RetTys.size());
      RetTys.push_back(isa<StructType>(OldRetTy)
                           ? OldRetTy->getStructElementType(OldIdx)
                           : OldRetTy);
      continue;
    }

    // Labels and clobbers take no argument. Indirect outputs and inputs do.
    if (CI.Type != InlineAsm::isOutput && CI.Type != InlineAsm::isInput)
      continue;

    Value *Arg = CB.getArgOperand(ArgNo);
    if (ShouldRewrite(CI)) {
      assert(CI.Type == InlineAsm::isOutput && CI.isIndirect &&
             "Only an indirect output can be made direct");

      // "=*..." becomes "=...": the '*' always comes right after the '='.
      assert(Piece.starts_with("=*") && "Unexpected indirect output syntax");
      NewPieces.back() = ("=" + Piece.drop_front(2)).str();

      Type *Ty = CB.getParamElementType(ArgNo);
      assert(Ty && "Indirect output without an elementtype");
      R.Stores.emplace_back(Arg, RetTys.size());
      RetTys.push_back(Ty);
    } else {
      R.Args.push_back(Arg);
      ArgTys.push_back(Arg->getType());
      ArgAttrs.push_back(Attrs.getParamAttrs(ArgNo));
    }

    ++ArgNo;
  }

  LLVMContext &Ctx = CB.getContext();
  Type *NewRetTy =
      RetTys.size() == 1 ? RetTys.front() : StructType::get(Ctx, RetTys);
  R.FTy = FunctionType::get(NewRetTy, ArgTys, /*isVarArg=*/false);
  R.NewAsm = InlineAsm::get(R.FTy, IA->getAsmString(), join(NewPieces, ","),
                            IA->hasSideEffects(), IA->isAlignStack(),
                            IA->getDialect(), IA->canThrow());

  // The return attributes described the old result, so they're dropped. The
  // function attributes stay: the asm no longer writes through the pointers,
  // so any memory effects they state are now an over-approximation.
  R.Attrs =
      AttributeList::get(Ctx, Attrs.getFnAttrs(), AttributeSet(), ArgAttrs);
  return R;
}

/// In \p Succ, a successor of \p NewCBR, read \p NewCBR's result with a new
/// landingpad, store the rewritten outputs, and give the users of \p OldCBR's
/// landingpad there, if it has one, the old result.
static void rewriteLandingPad(IRBuilderBase &Builder,
                              const DirectOutputRewrite &R, BasicBlock *Succ,
                              CallBrInst *OldCBR, CallBrInst *NewCBR) {
  auto *OldLP = dyn_cast<IntrinsicInst>(&*Succ->getFirstNonPHIIt());
  if (OldLP && (OldLP->getIntrinsicID() != Intrinsic::callbr_landingpad ||
                OldLP->getArgOperand(0) != OldCBR))
    OldLP = nullptr;

  Builder.SetInsertPoint(Succ->getFirstInsertionPt());
  CallInst *NewLP = Builder.CreateIntrinsicWithoutFolding(
      NewCBR->getType(), Intrinsic::callbr_landingpad, {NewCBR});

  for (auto [Ptr, Idx] : R.Stores)
    Builder.CreateStore(R.getElement(Builder, NewLP, Idx), Ptr);

  if (!OldLP)
    return;

  OldLP->replaceAllUsesWith(
      R.rebuildOldResult(Builder, NewLP, OldCBR->getType()));
  OldLP->eraseFromParent();
}

/// Replace \p CBR with a callbr whose indirect register outputs (see
/// isIndirectRegisterOutput) are direct outputs, and store each one through its
/// old pointer at the top of every successor. Returns the new callbr, or
/// nullptr if there's nothing to rewrite.
///
/// This runs after the edges are split and the landingpads are in, so each
/// successor has the callbr's block as its only predecessor, and the only users
/// of \p CBR are the landingpads at the successors' tops. Each successor is
/// then rewritten on its own, with no SSA updating.
static CallBrInst *rewriteIndirectRegisterOutputs(CallBrInst *CBR) {
  std::optional<DirectOutputRewrite> R =
      makeOutputsDirect(*CBR, isIndirectRegisterOutput);
  if (!R)
    return nullptr;

  SmallVector<OperandBundleDef, 1> Bundles;
  CBR->getOperandBundlesAsDefs(Bundles);

  // Build the new callbr just before the old one. The block briefly has two
  // terminators, until the old callbr is erased below.
  IRBuilder<> Builder(CBR);
  CallBrInst *NewCBR =
      Builder.CreateCallBr(R->FTy, R->NewAsm, CBR->getDefaultDest(),
                           CBR->getIndirectDests(), R->Args, Bundles);
  NewCBR->takeName(CBR);
  NewCBR->setCallingConv(CBR->getCallingConv());
  NewCBR->setAttributes(R->Attrs);
  NewCBR->copyMetadata(*CBR);

  SmallPtrSet<BasicBlock *, 4> Visited;
  for (BasicBlock *Succ : NewCBR->successors())
    if (Visited.insert(Succ).second)
      rewriteLandingPad(Builder, *R, Succ, CBR, NewCBR);

  assert(CBR->use_empty() && "A use of the old callbr outside a landingpad");
  CBR->eraseFromParent();
  return NewCBR;
}

static bool processCallBrInst(Function &F, CallBrInst *CBR, DominatorTree *DT) {
  bool Changed = false;

  Changed |= splitCriticalEdges(CBR, DT);

  // A callbr with an unused result is here only for an indirect register
  // output to rewrite, which needs no landingpads of the old type.
  if (!CBR->use_empty())
    Changed |= insertIntrinsicCalls(CBR, *DT);

  if (CallBrInst *NewCBR = rewriteIndirectRegisterOutputs(CBR)) {
    CBR = NewCBR;
    Changed = true;
  }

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

/// Return the callbrs whose outputs need landingpads, or that have an indirect
/// register output to rewrite, which needs landingpads even when the callbr is
/// void. Sets \p Changed if the debug records of an unused callbr were killed
/// along the way.
static SmallVector<CallBrInst *, 2> findCallBrs(Function &F, bool &Changed) {
  SmallVector<CallBrInst *, 2> CBRs;
  for (BasicBlock &BB : F) {
    auto *CBR = dyn_cast<CallBrInst>(BB.getTerminator());
    if (!CBR)
      continue;

    if (!CBR->getType()->isVoidTy() && CBR->use_empty())
      Changed |= killDbgOnlyUses(CBR);

    if (!CBR->use_empty() || hasIndirectRegisterOutput(CBR))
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
