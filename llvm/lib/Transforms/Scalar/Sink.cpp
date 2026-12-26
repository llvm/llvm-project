//===-- Sink.cpp - Code Sinking -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass moves instructions into successor blocks, when possible, so that
// they aren't executed on paths where their results aren't needed.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Scalar/Sink.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Scalar.h"
using namespace llvm;

#define DEBUG_TYPE "sink"

STATISTIC(NumSunk, "Number of instructions sunk");
STATISTIC(NumSinkIter, "Number of sinking iterations");

static cl::opt<unsigned> SinkMaxUsesToScan(
    "sink-max-uses-to-scan", cl::init(32), cl::Hidden,
    cl::desc("Maximum number of uses of an operand to scan when checking "
             "whether sinking extends its live range"));

static bool isSafeToMove(Instruction *Inst, AliasAnalysis &AA,
                         SmallPtrSetImpl<Instruction *> &Stores) {

  if (Inst->mayWriteToMemory()) {
    Stores.insert(Inst);
    return false;
  }

  // Don't sink static alloca instructions.  CodeGen assumes allocas outside the
  // entry block are dynamically sized stack objects.
  if (AllocaInst *AI = dyn_cast<AllocaInst>(Inst))
    if (AI->isStaticAlloca())
      return false;

  if (LoadInst *L = dyn_cast<LoadInst>(Inst)) {
    MemoryLocation Loc = MemoryLocation::get(L);
    for (Instruction *S : Stores)
      if (isModSet(AA.getModRefInfo(S, Loc)))
        return false;
  }

  if (Inst->isTerminator() || isa<PHINode>(Inst) || Inst->isEHPad() ||
      Inst->mayThrow() || !Inst->willReturn())
    return false;

  if (auto *Call = dyn_cast<CallBase>(Inst)) {
    // Convergent operations cannot be made control-dependent on additional
    // values.
    if (Call->isConvergent())
      return false;

    for (Instruction *S : Stores)
      if (isModSet(AA.getModRefInfo(S, Call)))
        return false;
  }

  return true;
}

/// IsAcceptableTarget - Return true if it is possible to sink the instruction
/// in the specified basic block.
static bool IsAcceptableTarget(Instruction *Inst, BasicBlock *SuccToSinkTo,
                               DominatorTree &DT, LoopInfo &LI) {
  assert(Inst && "Instruction to be sunk is null");
  assert(SuccToSinkTo && "Candidate sink target is null");

  // It's never legal to sink an instruction into an EH-pad block.
  if (SuccToSinkTo->isEHPad())
    return false;

  // If the block has multiple predecessors, this would introduce computation
  // on different code paths.  We could split the critical edge, but for now we
  // just punt.
  // FIXME: Split critical edges if not backedges.
  if (SuccToSinkTo->getUniquePredecessor() != Inst->getParent()) {
    // We cannot sink a load across a critical edge - there may be stores in
    // other code paths.
    if (Inst->mayReadFromMemory() &&
        !Inst->hasMetadata(LLVMContext::MD_invariant_load))
      return false;

    // Don't sink instructions into a loop.
    Loop *succ = LI.getLoopFor(SuccToSinkTo);
    Loop *cur = LI.getLoopFor(Inst->getParent());
    if (succ != nullptr && succ != cur)
      return false;
  }

  return true;
}

/// SinkInstruction - Determine whether it is safe to sink the specified machine
/// instruction out of its current block into a successor.
static bool SinkInstruction(Instruction *Inst,
                            SmallPtrSetImpl<Instruction *> &Stores,
                            DominatorTree &DT, LoopInfo &LI, AAResults &AA) {

  // Check if it's safe to move the instruction.
  if (!isSafeToMove(Inst, AA, Stores))
    return false;

  // FIXME: This should include support for sinking instructions within the
  // block they are currently in to shorten the live ranges.  We often get
  // instructions sunk into the top of a large block, but it would be better to
  // also sink them down before their first use in the block.  This xform has to
  // be careful not to *increase* register pressure though, e.g. sinking
  // "x = y + z" down if it kills y and z would increase the live ranges of y
  // and z and only shrink the live range of x.

  // SuccToSinkTo - This is the successor to sink this instruction to, once we
  // decide.
  BasicBlock *SuccToSinkTo = nullptr;

  // Find the nearest common dominator of all users as the candidate.
  BasicBlock *BB = Inst->getParent();
  for (Use &U : Inst->uses()) {
    Instruction *UseInst = cast<Instruction>(U.getUser());
    BasicBlock *UseBlock = UseInst->getParent();
    if (PHINode *PN = dyn_cast<PHINode>(UseInst)) {
      // PHI nodes use the operand in the predecessor block, not the block with
      // the PHI.
      unsigned Num = PHINode::getIncomingValueNumForOperand(U.getOperandNo());
      UseBlock = PN->getIncomingBlock(Num);
    }
    // Don't worry about dead users.
    if (!DT.isReachableFromEntry(UseBlock))
      continue;

    if (SuccToSinkTo)
      SuccToSinkTo = DT.findNearestCommonDominator(SuccToSinkTo, UseBlock);
    else
      SuccToSinkTo = UseBlock;
  }

  if (SuccToSinkTo) {
    // The nearest common dominator may be in a parent loop of BB, which may not
    // be beneficial. Find an ancestor.
    while (SuccToSinkTo != BB &&
           !IsAcceptableTarget(Inst, SuccToSinkTo, DT, LI))
      SuccToSinkTo = DT.getNode(SuccToSinkTo)->getIDom()->getBlock();
    if (SuccToSinkTo == BB)
      SuccToSinkTo = nullptr;
  }

  // If we couldn't find a block to sink to, ignore this instruction.
  if (!SuccToSinkTo)
    return false;

  LLVM_DEBUG(dbgs() << "Sink" << *Inst << " (";
             Inst->getParent()->printAsOperand(dbgs(), false); dbgs() << " -> ";
             SuccToSinkTo->printAsOperand(dbgs(), false); dbgs() << ")\n");

  // The current location of Inst dominates all uses, thus it must dominate
  // SuccToSinkTo, which is on the IDom chain between the nearest common
  // dominator to all uses and the current location.
  assert(DT.dominates(BB, SuccToSinkTo) &&
         "SuccToSinkTo must be dominated by current Inst location!");

  // Move the instruction.
  Inst->moveBefore(SuccToSinkTo->getFirstInsertionPt());
  return true;
}

static bool ProcessBlock(BasicBlock &BB, DominatorTree &DT, LoopInfo &LI,
                         AAResults &AA) {
  // Don't bother sinking code out of unreachable blocks. In addition to being
  // unprofitable, it can also lead to infinite looping, because in an
  // unreachable loop there may be nowhere to stop.
  if (!DT.isReachableFromEntry(&BB)) return false;

  bool MadeChange = false;

  // Walk the basic block bottom-up.  Remember if we saw a store.
  BasicBlock::iterator I = BB.end();
  --I;
  bool ProcessedBegin = false;
  SmallPtrSet<Instruction *, 8> Stores;
  do {
    Instruction *Inst = &*I; // The instruction to sink.

    // Predecrement I (if it's not begin) so that it isn't invalidated by
    // sinking.
    ProcessedBegin = I == BB.begin();
    if (!ProcessedBegin)
      --I;

    if (isa<PseudoProbeInst>(Inst))
      continue;

    if (SinkInstruction(Inst, Stores, DT, LI, AA)) {
      ++NumSunk;
      MadeChange = true;
    }

    // If we just processed the first instruction in the block, we're done.
  } while (!ProcessedBegin);

  return MadeChange;
}

//===----------------------------------------------------------------------===//
// Sinking that does not increase the number of live bits
// (avoid-post-dominators).
//
// Sinking an instruction extends the live ranges of its operands from its
// block to the destination and shortens the live range of its result. On
// targets where register pressure limits performance (e.g. GPU occupancy),
// moves that keep more values live than they free are harmful even when they
// save work. Instructions are therefore considered in groups: all movable
// instructions of a block that would sink to the same destination, which
// includes the operands that only feed other members. A group is sunk only if
// the bits its inputs keep live into the destination (those not live there
// anyway) do not exceed the bits of its results used outside the group. With
// uniformity information, only divergent values are counted, since uniform
// values do not add to per-thread register pressure.
//===----------------------------------------------------------------------===//

/// Return true if \p Op is live into \p Dest because of a use by an
/// instruction for which \p IsMoving returns false, i.e. such a use can be
/// reached from \p Dest without executing the definition of \p Op again.
/// Conservatively returns true if \p Op has too many uses to scan.
static bool isLiveInto(Value *Op, function_ref<bool(Instruction *)> IsMoving,
                       BasicBlock *Dest, DominatorTree &DT, LoopInfo &LI) {
  BasicBlock *DefBlock = nullptr;
  if (auto *I = dyn_cast<Instruction>(Op))
    DefBlock = I->getParent();
  if (Op->hasNUsesOrMore(SinkMaxUsesToScan + 1))
    return true;
  SmallPtrSet<const BasicBlock *, 8> UseBlocks;
  for (Use &U : Op->uses()) {
    auto *User = cast<Instruction>(U.getUser());
    if (IsMoving(User))
      continue;
    BasicBlock *UseBlock = User->getParent();
    // PHI nodes use the operand in the predecessor block.
    if (auto *PN = dyn_cast<PHINode>(User))
      UseBlock = PN->getIncomingBlock(U);
    // Reaching a use in the defining block means passing the definition first,
    // since that block dominates Dest.
    if (UseBlock == DefBlock || !DT.isReachableFromEntry(UseBlock))
      continue;
    if (DT.dominates(Dest, UseBlock))
      return true;
    UseBlocks.insert(UseBlock);
  }
  if (UseBlocks.empty())
    return false;
  SmallVector<BasicBlock *, 1> Worklist = {Dest};
  SmallPtrSet<BasicBlock *, 1> ExclusionSet;
  if (DefBlock)
    ExclusionSet.insert(DefBlock);
  return isManyPotentiallyReachableFromMany(Worklist, UseBlocks, &ExclusionSet,
                                            &DT, &LI);
}

/// Return the block \p Inst would sink to, given the destinations already
/// chosen in \p Dest for its users in the same block, or null if it cannot
/// leave its block.
static BasicBlock *
findDestination(Instruction *Inst,
                const DenseMap<Instruction *, BasicBlock *> &Dest,
                DominatorTree &DT, LoopInfo &LI) {
  BasicBlock *BB = Inst->getParent();
  BasicBlock *Target = nullptr;
  for (Use &U : Inst->uses()) {
    auto *User = cast<Instruction>(U.getUser());
    BasicBlock *UseBlock = User->getParent();
    if (auto *PN = dyn_cast<PHINode>(User)) {
      // PHI nodes use the operand in the predecessor block.
      UseBlock = PN->getIncomingBlock(U);
    } else if (UseBlock == BB) {
      auto It = Dest.find(User);
      if (It == Dest.end())
        return nullptr;
      UseBlock = It->second;
    }
    if (UseBlock == BB)
      return nullptr;
    // Don't worry about dead users.
    if (!DT.isReachableFromEntry(UseBlock))
      continue;
    Target =
        Target ? DT.findNearestCommonDominator(Target, UseBlock) : UseBlock;
  }
  if (!Target)
    return nullptr;
  // The nearest common dominator may be in a parent loop of BB, which may not
  // be beneficial. Find an ancestor.
  while (Target != BB && !IsAcceptableTarget(Inst, Target, DT, LI))
    Target = DT.getNode(Target)->getIDom()->getBlock();
  return Target == BB ? nullptr : Target;
}

/// Return the number of bits that moving \p Members into \p Target keeps live
/// minus the number it frees. Inputs computed by instructions for which
/// \p SinksElsewhere returns true are left to their own group.
static int64_t liveBitsDelta(ArrayRef<Instruction *> Members,
                             const SmallPtrSetImpl<Instruction *> &InGroup,
                             function_ref<bool(Instruction *)> SinksElsewhere,
                             BasicBlock *Target, DominatorTree &DT,
                             LoopInfo &LI, const UniformityInfo *UI) {
  const DataLayout &DL = Members.front()->getDataLayout();
  auto SizeInBits = [&](const Value *V) -> int64_t {
    Type *Ty = V->getType();
    if (!Ty->isSized())
      return 0;
    // On targets with divergent branches, an i1 is a lane mask, which takes a
    // whole scalar register rather than a bit of a per-thread one. Count each
    // as a 32-bit value.
    int64_t Bits = DL.getTypeSizeInBits(Ty).getKnownMinValue();
    return UI && Ty->isIntOrIntVectorTy(1) ? 32 * Bits : Bits;
  };
  // A value that is uniform at its definition is still divergent where it is
  // used outside of a cycle with a divergent exit, so check the uses.
  auto IsDivergentUse = [&](const Use &U) {
    return !UI || UI->isDivergentAtUse(U);
  };
  auto IsMoving = [&](Instruction *User) { return InGroup.contains(User); };
  int64_t Delta = 0;
  SmallPtrSet<Value *, 16> Seen;
  for (Instruction *I : Members) {
    // A result used outside the group is no longer live across the region.
    if (any_of(I->uses(), [&](const Use &U) {
          return !InGroup.contains(cast<Instruction>(U.getUser())) &&
                 IsDivergentUse(U);
        }))
      Delta -= SizeInBits(I);
    // An input not live into Target anyway now is.
    for (Use &U : I->operands()) {
      Value *Op = U.get();
      if (!isa<Instruction, Argument>(Op) || !Seen.insert(Op).second)
        continue;
      if (auto *OpI = dyn_cast<Instruction>(Op))
        if (InGroup.contains(OpI) || SinksElsewhere(OpI))
          continue;
      if (IsDivergentUse(U) && !isLiveInto(Op, IsMoving, Target, DT, LI))
        Delta += SizeInBits(Op);
    }
  }
  return Delta;
}

/// Sink groups of instructions out of \p BB when that does not increase the
/// number of live bits.
static bool processBlockLimitingLiveBits(BasicBlock &BB, DominatorTree &DT,
                                         LoopInfo &LI, AAResults &AA,
                                         const UniformityInfo *UI) {
  if (!DT.isReachableFromEntry(&BB))
    return false;

  // Bottom-up, so that the destinations of an instruction's users in BB are
  // known when it is visited.
  DenseMap<Instruction *, BasicBlock *> Dest;
  SmallPtrSet<Instruction *, 8> Stores;
  for (Instruction &I : llvm::reverse(BB)) {
    if (isa<PseudoProbeInst>(&I) || !isSafeToMove(&I, AA, Stores))
      continue;
    if (BasicBlock *Target = findDestination(&I, Dest, DT, LI))
      Dest[&I] = Target;
  }
  if (Dest.empty())
    return false;

  // Group the instructions with the same destination that are connected by
  // uses or by a shared input: independent computations that happen to sink to
  // the same block are decided separately, while instructions reading the same
  // value are decided together, since moving only some of them does not free
  // it. Members are in program order.
  EquivalenceClasses<Instruction *> Connected;
  DenseMap<std::pair<Value *, BasicBlock *>, Instruction *> FirstReader;
  for (Instruction &Inst : BB) {
    auto DI = Dest.find(&Inst);
    if (DI == Dest.end())
      continue;
    auto [I, Target] = *DI;
    Connected.insert(I);
    for (Value *Op : I->operands()) {
      if (!isa<Instruction, Argument>(Op))
        continue;
      if (auto *OpI = dyn_cast<Instruction>(Op)) {
        auto It = Dest.find(OpI);
        if (It != Dest.end() && It->second == Target) {
          Connected.unionSets(I, OpI);
          continue;
        }
      }
      auto [It, Inserted] = FirstReader.try_emplace({Op, Target}, I);
      if (!Inserted)
        Connected.unionSets(I, It->second);
    }
  }
  MapVector<Instruction *, SmallVector<Instruction *, 16>> Groups;
  for (Instruction &I : BB)
    if (Dest.count(&I))
      Groups[Connected.getLeaderValue(&I)].push_back(&I);
  // Decide the deepest destinations first: the users of a member sink at least
  // as deep as the member, so their groups are decided before the member's.
  SmallVector<Instruction *, 8> Order;
  for (auto &[Leader, Members] : Groups)
    Order.push_back(Leader);
  llvm::stable_sort(Order, [&](Instruction *A, Instruction *B) {
    return DT.getNode(Dest[A])->getLevel() > DT.getNode(Dest[B])->getLevel();
  });

  // Decide every group before moving any. A group's decision assumes that
  // the inputs computed by other groups sink too, and that its users in BB
  // sink with their groups, so rejecting a group can make others unprofitable
  // or impossible. Rejections only add to each other: when a group is
  // rejected, revisit the groups connected to it by a use, until none changes.
  DenseMap<Instruction *, SmallSetVector<Instruction *, 4>> Neighbors;
  for (auto &[Leader, Members] : Groups)
    for (Instruction *I : Members)
      for (Value *Op : I->operands())
        if (auto *OpI = dyn_cast<Instruction>(Op); OpI && Dest.count(OpI)) {
          Instruction *OpLeader = Connected.getLeaderValue(OpI);
          if (OpLeader != Leader) {
            Neighbors[Leader].insert(OpLeader);
            Neighbors[OpLeader].insert(Leader);
          }
        }
  SmallPtrSet<Instruction *, 8> Rejected;
  auto Stays = [&](Instruction *I) {
    return !Dest.count(I) || Rejected.contains(Connected.getLeaderValue(I));
  };
  auto SinksElsewhere = [&](Instruction *I) { return !Stays(I); };
  SmallSetVector<Instruction *, 8> Worklist(llvm::from_range,
                                            llvm::reverse(Order));
  while (!Worklist.empty()) {
    Instruction *Leader = Worklist.pop_back_val();
    BasicBlock *Target = Dest[Leader];
    SmallVector<Instruction *, 16> &Members = Groups[Leader];
    SmallPtrSet<Instruction *, 16> InGroup(llvm::from_range, Members);
    // A member with a user that stays in BB cannot move. A PHI uses its
    // operand in the incoming block, which findDestination accounted for.
    bool Blocked = any_of(Members, [&](Instruction *I) {
      return any_of(I->users(), [&](User *U) {
        auto *UserI = cast<Instruction>(U);
        return !isa<PHINode>(UserI) && UserI->getParent() == &BB &&
               !InGroup.contains(UserI) && Stays(UserI);
      });
    });
    if (!Blocked && liveBitsDelta(Members, InGroup, SinksElsewhere, Target, DT,
                                  LI, UI) <= 0)
      continue;
    LLVM_DEBUG(dbgs() << "Not sinking group of " << Members.size() << " into ";
               Target->printAsOperand(dbgs(), false);
               dbgs() << (Blocked ? ": a user stays\n"
                                  : ": keeps more bits live than it frees\n"));
    Rejected.insert(Leader);
    for (Instruction *N : Neighbors[Leader])
      if (!Rejected.contains(N))
        Worklist.insert(N);
  }

  bool MadeChange = false;
  for (Instruction *Leader : Order) {
    if (Rejected.contains(Leader))
      continue;
    BasicBlock *Target = Dest[Leader];
    SmallVector<Instruction *, 16> &Members = Groups[Leader];
    LLVM_DEBUG(dbgs() << "Sink group of " << Members.size() << " into ";
               Target->printAsOperand(dbgs(), false); dbgs() << "\n");
    BasicBlock::iterator InsertPt = Target->getFirstInsertionPt();
    for (Instruction *I : Members)
      I->moveBefore(InsertPt);
    NumSunk += Members.size();
    MadeChange = true;
  }
  return MadeChange;
}

static bool iterativelySinkInstructions(Function &F, DominatorTree &DT,
                                        LoopInfo &LI, AAResults &AA,
                                        bool LimitLiveBits,
                                        const UniformityInfo *UI) {
  bool MadeChange, EverMadeChange = false;

  do {
    MadeChange = false;
    LLVM_DEBUG(dbgs() << "Sinking iteration " << NumSinkIter << "\n");
    // Process all basic blocks.
    for (BasicBlock &I : F)
      MadeChange |= LimitLiveBits
                        ? processBlockLimitingLiveBits(I, DT, LI, AA, UI)
                        : ProcessBlock(I, DT, LI, AA);
    EverMadeChange |= MadeChange;
    NumSinkIter++;
  } while (MadeChange);

  return EverMadeChange;
}

PreservedAnalyses SinkingPass::run(Function &F, FunctionAnalysisManager &AM) {
  auto &DT = AM.getResult<DominatorTreeAnalysis>(F);
  auto &LI = AM.getResult<LoopAnalysis>(F);
  auto &AA = AM.getResult<AAManager>(F);
  const UniformityInfo *UI = nullptr;
  if (AvoidPostDominators &&
      AM.getResult<TargetIRAnalysis>(F).hasBranchDivergence(&F))
    UI = &AM.getResult<UniformityInfoAnalysis>(F);

  if (!iterativelySinkInstructions(F, DT, LI, AA, AvoidPostDominators, UI))
    return PreservedAnalyses::all();

  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

void SinkingPass::printPipeline(
    raw_ostream &OS, function_ref<StringRef(StringRef)> MapClassName2PassName) {
  static_cast<PassInfoMixin<SinkingPass> *>(this)->printPipeline(
      OS, MapClassName2PassName);
  if (AvoidPostDominators)
    OS << "<avoid-post-dominators>";
}

namespace {
  class SinkingLegacyPass : public FunctionPass {
    bool AvoidPostDominators;

  public:
    static char ID; // Pass identification
    SinkingLegacyPass(bool AvoidPostDominators = false)
        : FunctionPass(ID), AvoidPostDominators(AvoidPostDominators) {
      initializeSinkingLegacyPassPass(*PassRegistry::getPassRegistry());
    }

    bool runOnFunction(Function &F) override {
      auto &DT = getAnalysis<DominatorTreeWrapperPass>().getDomTree();
      auto &LI = getAnalysis<LoopInfoWrapperPass>().getLoopInfo();
      auto &AA = getAnalysis<AAResultsWrapperPass>().getAAResults();
      const UniformityInfo *UI = nullptr;
      if (AvoidPostDominators && getAnalysis<TargetTransformInfoWrapperPass>()
                                     .getTTI(F)
                                     .hasBranchDivergence(&F))
        UI = &getAnalysis<UniformityInfoWrapperPass>().getUniformityInfo();

      return iterativelySinkInstructions(F, DT, LI, AA, AvoidPostDominators,
                                         UI);
    }

    void getAnalysisUsage(AnalysisUsage &AU) const override {
      AU.setPreservesCFG();
      FunctionPass::getAnalysisUsage(AU);
      AU.addRequired<AAResultsWrapperPass>();
      AU.addRequired<DominatorTreeWrapperPass>();
      AU.addRequired<LoopInfoWrapperPass>();
      if (AvoidPostDominators) {
        AU.addRequired<TargetTransformInfoWrapperPass>();
        AU.addRequired<UniformityInfoWrapperPass>();
      }
    }
  };
} // end anonymous namespace

char SinkingLegacyPass::ID = 0;
INITIALIZE_PASS_BEGIN(SinkingLegacyPass, "sink", "Code sinking", false, false)
INITIALIZE_PASS_DEPENDENCY(LoopInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(DominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(AAResultsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(TargetTransformInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(UniformityInfoWrapperPass)
INITIALIZE_PASS_END(SinkingLegacyPass, "sink", "Code sinking", false, false)

FunctionPass *llvm::createSinkingPass(bool AvoidPostDominators) {
  return new SinkingLegacyPass(AvoidPostDominators);
}
