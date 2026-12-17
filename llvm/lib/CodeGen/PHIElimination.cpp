//===- PhiElimination.cpp - Eliminate PHI nodes by inserting copies -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass eliminates machine instruction PHI nodes by inserting copy
// instructions.  This destroys SSA information, but is the desired input for
// some register allocators.
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/PHIElimination.h"
#include "CodeGenOptions.h"
#include "PHIEliminationUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/CodeGen/LiveInterval.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineBranchProbabilityInfo.h"
#include "llvm/CodeGen/MachineDomTreeUpdater.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineInstrBundle.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/CodeGen/MachinePostDominators.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <iterator>
#include <utility>

using namespace llvm;

#define DEBUG_TYPE "phi-node-elimination"

namespace {

class PHIEliminationImpl {
  const CodeGenOptions *Opts = nullptr;
  MachineRegisterInfo *MRI = nullptr; // Machine register information
  SlotIndexes *SI = nullptr;
  LiveIntervals *LIS = nullptr;
  MachineLoopInfo *MLI = nullptr;
  MachineDominatorTree *MDT = nullptr;
  MachinePostDominatorTree *PDT = nullptr;
  const MachineBranchProbabilityInfo *MBPI = nullptr;
  MachineBlockFrequencyInfo *MBFI = nullptr;

  /// EliminatePHINodes - Eliminate phi nodes by inserting copy instructions
  /// in predecessor basic blocks.
  bool EliminatePHINodes(MachineFunction &MF, MachineBasicBlock &MBB);

  void LowerPHINode(MachineBasicBlock &MBB,
                    MachineBasicBlock::iterator LastPHIIt,
                    bool AllEdgesCritical);

  /// analyzePHINodes - Gather information about the PHI nodes in
  /// here. In particular, we want to map the number of uses of a virtual
  /// register which is used in a PHI node. We map that to the BB the
  /// vreg is coming from. This is used later to determine when the vreg
  /// is killed in the BB.
  void analyzePHINodes(const MachineFunction &MF);

  /// Split the edges out of an INLINEASM_BR in \p MBB that carry one of its
  /// outputs where the register allocators can't handle them.
  bool splitInlineAsmBrEdges(MachineFunction &MF, MachineBasicBlock &MBB,
                             MachineLoopInfo *MLI, MachineDomTreeUpdater &MDTU);

  /// Split critical edges where necessary for good coalescer performance.
  bool SplitPHIEdges(MachineFunction &MF, MachineBasicBlock &MBB,
                     MachineLoopInfo *MLI, MachineDomTreeUpdater &MDTU);

  /// Split the edge from \p From to \p To, keeping the analyses this pass
  /// updates current. Returns the new block, or null if it can't be split.
  MachineBasicBlock *splitEdge(MachineFunction &MF, MachineBasicBlock &From,
                               MachineBasicBlock &To, MachineLoopInfo *MLI,
                               MachineDomTreeUpdater &MDTU);

  void computeLiveOutSets(const MachineFunction &MF);

  bool isLiveOutPastPHIs(Register Reg, const MachineBasicBlock *MBB);

  using BBVRegPair = std::pair<unsigned, Register>;
  using VRegPHIUse = DenseMap<BBVRegPair, unsigned>;

  // Count the number of non-undef PHI uses of each register in each BB.
  VRegPHIUse VRegPHIUseCount;

  struct PHISrcLaneKill {
    LaneBitmask Lanes;
    SlotIndex Index;
  };

  using PHISrcLaneKillMap =
      DenseMap<BBVRegPair, SmallVector<PHISrcLaneKill, 2>>;

  // Copies are not always inserted in index order, so keep the kills sorted
  // to find the latest read of a lane by searching from the back.
  static void addPHISrcLaneKill(SmallVectorImpl<PHISrcLaneKill> &Kills,
                                LaneBitmask Lanes, SlotIndex Index) {
    auto It = Kills.end();
    if (!Kills.empty() && Index < Kills.back().Index) {
      It = upper_bound(Kills, Index,
                       [](SlotIndex Idx, const PHISrcLaneKill &Kill) {
                         return Idx < Kill.Index;
                       });
    }

    Kills.insert(It, {Lanes, Index});
  }

  // Index of each PHI source copy inserted in a BB, and the lanes of the
  // source register it reads.
  PHISrcLaneKillMap PHISrcLaneKills;

  // Defs of PHI sources which are implicit_def.
  SmallPtrSet<MachineInstr *, 4> ImpDefs;

  // Map reusable lowered PHI node -> incoming join register.
  using LoweredPHIMap =
      DenseMap<MachineInstr *, Register, MachineInstrExpressionTrait>;
  LoweredPHIMap LoweredPHIs;

  // A set of live-out regs for each MBB which is used to update LIS
  // efficiently also with large functions.
  std::vector<SparseBitVector<>> LiveOutSets;

public:
  PHIEliminationImpl(MachineFunctionPass *P) {
    auto *SIWrapper = P->getAnalysisIfAvailable<SlotIndexesWrapperPass>();
    auto *LISWrapper = P->getAnalysisIfAvailable<LiveIntervalsWrapperPass>();
    auto *MLIWrapper = P->getAnalysisIfAvailable<MachineLoopInfoWrapperPass>();
    auto *MDTWrapper =
        P->getAnalysisIfAvailable<MachineDominatorTreeWrapperPass>();
    auto *PDTWrapper =
        P->getAnalysisIfAvailable<MachinePostDominatorTreeWrapperPass>();
    auto *MBPIWrapper =
        P->getAnalysisIfAvailable<MachineBranchProbabilityInfoWrapperPass>();
    auto *MBFIWrapper =
        P->getAnalysisIfAvailable<MachineBlockFrequencyInfoWrapperPass>();

    SI = SIWrapper ? &SIWrapper->getSI() : nullptr;
    LIS = LISWrapper ? &LISWrapper->getLIS() : nullptr;
    MLI = MLIWrapper ? &MLIWrapper->getLI() : nullptr;
    MDT = MDTWrapper ? &MDTWrapper->getDomTree() : nullptr;
    PDT = PDTWrapper ? &PDTWrapper->getPostDomTree() : nullptr;
    MBPI = MBPIWrapper ? &MBPIWrapper->getMBPI() : nullptr;
    MBFI = MBFIWrapper ? &MBFIWrapper->getMBFI() : nullptr;
  }

  PHIEliminationImpl(MachineFunction &MF, MachineFunctionAnalysisManager &AM)
      : SI(AM.getCachedResult<SlotIndexesAnalysis>(MF)),
        LIS(AM.getCachedResult<LiveIntervalsAnalysis>(MF)),
        MLI(AM.getCachedResult<MachineLoopAnalysis>(MF)),
        MDT(AM.getCachedResult<MachineDominatorTreeAnalysis>(MF)),
        PDT(AM.getCachedResult<MachinePostDominatorTreeAnalysis>(MF)),
        MBPI(AM.getCachedResult<MachineBranchProbabilityAnalysis>(MF)),
        MBFI(AM.getCachedResult<MachineBlockFrequencyAnalysis>(MF)) {}

  bool run(MachineFunction &MF);
};

class PHIElimination : public MachineFunctionPass {
public:
  static char ID; // Pass identification, replacement for typeid

  PHIElimination() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    PHIEliminationImpl Impl(this);
    return Impl.run(MF);
  }

  MachineFunctionProperties getSetProperties() const override {
    return MachineFunctionProperties().setNoPHIs();
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override;
};

} // end anonymous namespace

PreservedAnalyses
PHIEliminationPass::run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM) {
  PHIEliminationImpl Impl(MF, MFAM);
  bool Changed = Impl.run(MF);
  if (!Changed)
    return PreservedAnalyses::all();
  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserve<LiveIntervalsAnalysis>();
  PA.preserve<SlotIndexesAnalysis>();
  PA.preserve<MachineDominatorTreeAnalysis>();
  PA.preserve<MachinePostDominatorTreeAnalysis>();
  PA.preserve<MachineLoopAnalysis>();
  PA.preserve<MachineBlockFrequencyAnalysis>();
  return PA;
}

STATISTIC(NumLowered, "Number of phis lowered");
STATISTIC(NumCriticalEdgesSplit, "Number of critical edges split");
STATISTIC(NumReused, "Number of reused lowered phis");

char PHIElimination::ID = 0;

char &llvm::PHIEliminationID = PHIElimination::ID;

INITIALIZE_PASS_BEGIN(PHIElimination, DEBUG_TYPE,
                      "Eliminate PHI nodes for register allocation", false,
                      false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(SlotIndexesWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineBranchProbabilityInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineBlockFrequencyInfoWrapperPass)
INITIALIZE_PASS_END(PHIElimination, DEBUG_TYPE,
                    "Eliminate PHI nodes for register allocation", false, false)

void PHIElimination::getAnalysisUsage(AnalysisUsage &AU) const {
  AU.addUsedIfAvailable<SlotIndexesWrapperPass>();
  AU.addUsedIfAvailable<LiveIntervalsWrapperPass>();
  AU.addUsedIfAvailable<MachineLoopInfoWrapperPass>();
  AU.addPreserved<SlotIndexesWrapperPass>();
  AU.addPreserved<LiveIntervalsWrapperPass>();
  AU.addPreserved<MachineDominatorTreeWrapperPass>();
  AU.addPreserved<MachinePostDominatorTreeWrapperPass>();
  AU.addPreserved<MachineLoopInfoWrapperPass>();
  AU.addPreserved<MachineBlockFrequencyInfoWrapperPass>();
  AU.addPreserved<MachineRegisterClassInfoWrapperPass>();
  MachineFunctionPass::getAnalysisUsage(AU);
}

bool PHIEliminationImpl::run(MachineFunction &MF) {
  Opts = &getCodeGenOptions(MF);
  MRI = &MF.getRegInfo();

  MachineDomTreeUpdater MDTU(MDT, PDT,
                             MachineDomTreeUpdater::UpdateStrategy::Lazy);

  bool Changed = false;

  // Split the edges that an INLINEASM_BR's outputs need split. Unlike the
  // splits below, these are needed for correctness, so they don't depend on
  // the option or on LiveIntervals.
  for (auto &MBB : MF)
    Changed |= splitInlineAsmBrEdges(MF, MBB, MLI, MDTU);

  // Split critical edges to help the coalescer.
  if (Opts->phi_elim_edge_splitting && LIS) {
    for (auto &MBB : MF)
      Changed |= SplitPHIEdges(MF, MBB, MLI, MDTU);
  }

  // This pass takes the function out of SSA form.
  MRI->leaveSSA();

  // Populate VRegPHIUseCount
  if (LIS)
    analyzePHINodes(MF);

  // Eliminate PHI instructions by inserting copies into predecessor blocks.
  for (auto &MBB : MF)
    Changed |= EliminatePHINodes(MF, MBB);

  // Remove dead IMPLICIT_DEF instructions.
  for (MachineInstr *DefMI : ImpDefs) {
    Register DefReg = DefMI->getOperand(0).getReg();
    if (MRI->use_nodbg_empty(DefReg)) {
      if (SI)
        SI->removeMachineInstrFromMaps(*DefMI);
      DefMI->eraseFromParent();
    }
  }

  // Clean up the lowered PHI instructions.
  for (auto &I : LoweredPHIs) {
    if (SI)
      SI->removeMachineInstrFromMaps(*I.first);
    MF.deleteMachineInstr(I.first);
  }

  LoweredPHIs.clear();
  ImpDefs.clear();
  VRegPHIUseCount.clear();
  PHISrcLaneKills.clear();

  MF.getProperties().setNoPHIs();

  return Changed;
}

/// Move debug instructions preceding \p Position to immediately after it.
static void moveDebugInstructionsAfter(MachineBasicBlock &MBB,
                                       MachineBasicBlock::iterator Position) {
  MachineBasicBlock::iterator InsertPt = std::next(Position);
  for (auto I = MBB.begin(); I != Position;) {
    if (!I->isDebugInstr()) {
      ++I;
      continue;
    }

    auto DebugBegin = I;
    I = skipDebugInstructionsForward(I, Position,
                                     /*SkipPseudoOp=*/false);
    MBB.splice(InsertPt, &MBB, DebugBegin, I);
  }
}

/// EliminatePHINodes - Eliminate phi nodes by inserting copy instructions in
/// predecessor basic blocks.
bool PHIEliminationImpl::EliminatePHINodes(MachineFunction &MF,
                                           MachineBasicBlock &MBB) {
  if (MBB.empty() || !MBB.front().isPHI())
    return false; // Quick exit for basic blocks without PHIs.

  // Ignore debug instructions when choosing the destination-copy position.
  // Move any skipped debug instructions after that position so they remain
  // after the destination copies. Do not change pseudo-probe placement.
  MachineBasicBlock::iterator LastPHIIt =
      prev_nodbg(MBB.SkipPHIsLabelsAndDebug(MBB.begin(), /*Reg=*/Register(),
                                            /*SkipPseudoOp=*/false),
                 MBB.begin(), /*SkipPseudoOp=*/false);
  moveDebugInstructionsAfter(MBB, LastPHIIt);

  // If all incoming edges are critical, we try to deduplicate identical PHIs so
  // that we generate fewer copies. If at any edge is non-critical, we either
  // have less than two predecessors (=> no PHIs) or a predecessor has only us
  // as a successor (=> identical PHI node can't occur in different block).
  bool AllEdgesCritical = MBB.pred_size() >= 2;
  for (MachineBasicBlock *Pred : MBB.predecessors()) {
    if (Pred->succ_size() < 2) {
      AllEdgesCritical = false;
      break;
    }
  }

  while (MBB.front().isPHI())
    LowerPHINode(MBB, LastPHIIt, AllEdgesCritical);

  return true;
}

/// Return true if all defs of VirtReg are implicit-defs.
/// This includes registers with no defs.
static bool isImplicitlyDefined(Register VirtReg,
                                const MachineRegisterInfo &MRI) {
  for (MachineInstr &DI : MRI.def_instructions(VirtReg))
    if (!DI.isImplicitDef())
      return false;
  return true;
}

/// Return true if all sources of the phi node are implicit_def's, or undef's.
static bool allPhiOperandsUndefined(const MachineInstr &MPhi,
                                    const MachineRegisterInfo &MRI) {
  for (unsigned I = 1, E = MPhi.getNumOperands(); I != E; I += 2) {
    const MachineOperand &MO = MPhi.getOperand(I);
    if (!isImplicitlyDefined(MO.getReg(), MRI) && !MO.isUndef())
      return false;
  }
  return true;
}
/// LowerPHINode - Lower the PHI node at the top of the specified block.
void PHIEliminationImpl::LowerPHINode(MachineBasicBlock &MBB,
                                      MachineBasicBlock::iterator LastPHIIt,
                                      bool AllEdgesCritical) {
  ++NumLowered;

  MachineBasicBlock::iterator AfterPHIsIt = std::next(LastPHIIt);

  // Unlink the PHI node from the basic block, but don't delete the PHI yet.
  MachineInstr *MPhi = MBB.remove(&*MBB.begin());

  unsigned NumSrcs = (MPhi->getNumOperands() - 1) / 2;
  Register DestReg = MPhi->getOperand(0).getReg();
  assert(MPhi->getOperand(0).getSubReg() == 0 && "Can't handle sub-reg PHIs");

  // Create a new register for the incoming PHI arguments.
  MachineFunction &MF = *MBB.getParent();
  Register IncomingReg;
  bool EliminateNow = true;    // delay elimination of nodes in LoweredPHIs
  bool reusedIncoming = false; // Is IncomingReg reused from an earlier PHI?

  // Insert a register to register copy at the top of the current block (but
  // after any remaining phi nodes) which copies the new incoming register
  // into the phi node destination.
  MachineInstr *PHICopy = nullptr;
  const TargetInstrInfo *TII = MF.getSubtarget().getInstrInfo();
  const TargetRegisterInfo &TRI = TII->getRegisterInfo();
  if (allPhiOperandsUndefined(*MPhi, *MRI))
    // If all sources of a PHI node are implicit_def or undef uses, just emit an
    // implicit_def instead of a copy.
    PHICopy = BuildMI(MBB, AfterPHIsIt, MPhi->getDebugLoc(),
                      TII->get(TargetOpcode::IMPLICIT_DEF), DestReg);
  else {
    // Can we reuse an earlier PHI node? This only happens for critical edges,
    // typically those created by tail duplication. Typically, an identical PHI
    // node can't occur, so avoid hashing/storing such PHIs, which is somewhat
    // expensive.
    Register *Entry = nullptr;
    if (AllEdgesCritical)
      Entry = &LoweredPHIs[MPhi];
    if (Entry && *Entry) {
      // An identical PHI node was already lowered. Reuse the incoming register.
      IncomingReg = *Entry;
      reusedIncoming = true;
      ++NumReused;
      LLVM_DEBUG(dbgs() << "Reusing " << printReg(IncomingReg) << " for "
                        << *MPhi);
    } else {
      const TargetRegisterClass *RC = MF.getRegInfo().getRegClass(DestReg);
      IncomingReg = MF.getRegInfo().createVirtualRegister(RC);
      if (Entry) {
        EliminateNow = false;
        *Entry = IncomingReg;
      }
    }

    // Give the target possiblity to handle special cases fallthrough otherwise
    PHICopy = TII->createPHIDestinationCopy(
        MBB, AfterPHIsIt, MPhi->getDebugLoc(), IncomingReg, DestReg);
  }

  if (MPhi->peekDebugInstrNum() && IncomingReg) {
    // If referred to by debug-info, store where this PHI was.
    MachineFunction *MF = MBB.getParent();
    unsigned ID = MPhi->peekDebugInstrNum();
    auto P = MachineFunction::DebugPHIRegallocPos(&MBB, IncomingReg, 0);
    auto Res = MF->DebugPHIPositions.insert({ID, P});
    assert(Res.second);
    (void)Res;
  }

  // Update LiveIntervals for the new copy or implicit def.
  SlotIndex DestCopyIndex;
  if (SI)
    DestCopyIndex = SI->insertMachineInstrInMaps(*PHICopy);

  if (LIS) {
    assert(DestCopyIndex.isValid() &&
           "Expected a valid SlotIndex if LIS is available.");
    SlotIndex MBBStartIndex = LIS->getMBBStartIdx(&MBB);
    if (IncomingReg) {
      // Add the region from the beginning of MBB to the copy instruction to
      // IncomingReg's live interval.
      LiveInterval &IncomingLI = LIS->getOrCreateEmptyInterval(IncomingReg);
      VNInfo *IncomingVNI = IncomingLI.getVNInfoAt(MBBStartIndex);
      if (!IncomingVNI)
        IncomingVNI =
            IncomingLI.getNextValue(MBBStartIndex, LIS->getVNInfoAllocator());
      IncomingLI.addSegment(LiveInterval::Segment(
          MBBStartIndex, DestCopyIndex.getRegSlot(), IncomingVNI));
    }

    LiveInterval &DestLI = LIS->getInterval(DestReg);
    assert(!DestLI.empty() && "PHIs should have non-empty LiveIntervals.");

    // Make sure the instruction's dead flag matches the dead range created
    // below.
    if (DestLI.endIndex().isDead())
      PHICopy->getOperand(0).setIsDead();

    SlotIndex NewStart = DestCopyIndex.getRegSlot();

    SmallVector<LiveRange *> ToUpdate({&DestLI});
    for (auto &SR : DestLI.subranges())
      ToUpdate.push_back(&SR);

    for (auto LR : ToUpdate) {
      auto DestSegment = LR->find(MBBStartIndex);
      assert(DestSegment != LR->end() &&
             "PHI destination must be live in block");

      if (LR->endIndex().isDead()) {
        // A dead PHI's live range begins and ends at the start of the MBB, but
        // the lowered copy, which will still be dead, needs to begin and end at
        // the copy instruction.
        VNInfo *OrigDestVNI = LR->getVNInfoAt(DestSegment->start);
        assert(OrigDestVNI && "PHI destination should be live at block entry.");
        LR->removeSegment(DestSegment->start, DestSegment->start.getDeadSlot());
        LR->createDeadDef(NewStart, LIS->getVNInfoAllocator());
        LR->removeValNo(OrigDestVNI);
        continue;
      }

      // Destination copies are not inserted in the same order as the PHI nodes
      // they replace. Hence the start of the live range may need to be adjusted
      // to match the actual slot index of the copy.
      if (DestSegment->start > NewStart) {
        VNInfo *VNI = LR->getVNInfoAt(DestSegment->start);
        assert(VNI && "value should be defined for known segment");
        LR->addSegment(
            LiveInterval::Segment(NewStart, DestSegment->start, VNI));
      } else if (DestSegment->start < NewStart) {
        assert(DestSegment->start >= MBBStartIndex);
        assert(DestSegment->end >= DestCopyIndex.getRegSlot());
        LR->removeSegment(DestSegment->start, NewStart);
      }
      VNInfo *DestVNI = LR->getVNInfoAt(NewStart);
      assert(DestVNI && "PHI destination should be live at its definition.");
      DestVNI->def = NewStart;
    }

    // Adjust the VRegPHIUseCount map to account for the removal of this PHI
    // node.
    for (unsigned i = 1; i != MPhi->getNumOperands(); i += 2) {
      if (!MPhi->getOperand(i).isUndef()) {
        --VRegPHIUseCount[BBVRegPair(
            MPhi->getOperand(i + 1).getMBB()->getNumber(),
            MPhi->getOperand(i).getReg())];
      }
    }
  }

  // Now loop over all of the incoming arguments, changing them to copy into the
  // IncomingReg register in the corresponding predecessor basic block.
  SmallPtrSet<MachineBasicBlock *, 8> MBBsInsertedInto;
  for (int i = NumSrcs - 1; i >= 0; --i) {
    Register SrcReg = MPhi->getOperand(i * 2 + 1).getReg();
    unsigned SrcSubReg = MPhi->getOperand(i * 2 + 1).getSubReg();
    bool SrcUndef = MPhi->getOperand(i * 2 + 1).isUndef() ||
                    isImplicitlyDefined(SrcReg, *MRI);
    assert(SrcReg.isVirtual() &&
           "Machine PHI Operands must all be virtual registers!");

    // Get the MachineBasicBlock equivalent of the BasicBlock that is the source
    // path the PHI.
    MachineBasicBlock &opBlock = *MPhi->getOperand(i * 2 + 2).getMBB();

    // Check to make sure we haven't already emitted the copy for this block.
    // This can happen because PHI nodes may have multiple entries for the same
    // basic block.
    if (!MBBsInsertedInto.insert(&opBlock).second)
      continue; // If the copy has already been emitted, we're done.

    MachineInstr *SrcRegDef = MRI->getVRegDef(SrcReg);
    if (SrcRegDef && TII->isUnspillableTerminator(SrcRegDef)) {
      assert(SrcRegDef->getOperand(0).isReg() &&
             SrcRegDef->getOperand(0).isDef() &&
             "Expected operand 0 to be a reg def!");
      // Now that the PHI's use has been removed (as the instruction was
      // removed) there should be no other uses of the SrcReg.
      assert(MRI->use_empty(SrcReg) &&
             "Expected a single use from UnspillableTerminator");
      SrcRegDef->getOperand(0).setReg(IncomingReg);

      if (LIS) {
        LiveInterval &SrcLI = LIS->getInterval(SrcReg);
        SlotIndex DefIdx = LIS->getInstructionIndex(*SrcRegDef).getRegSlot();
        LiveInterval &IncomingLI = LIS->getOrCreateEmptyInterval(IncomingReg);
        VNInfo *VNI =
            IncomingLI.getNextValue(DefIdx, LIS->getVNInfoAllocator());
        for (const LiveInterval::Segment &S : SrcLI)
          IncomingLI.addSegment(LiveInterval::Segment(S.start, S.end, VNI));
        LIS->removeInterval(SrcReg);
      }

      continue;
    }

    // Find a safe location to insert the copy, this may be the first terminator
    // in the block (or end()).
    MachineBasicBlock::iterator InsertPos =
        findPHICopyInsertPoint(&opBlock, &MBB, SrcReg);

    // Insert the copy.
    MachineInstr *NewSrcInstr = nullptr;
    if (!reusedIncoming && IncomingReg) {
      if (SrcUndef) {
        // The source register is undefined, so there is no need for a real
        // COPY, but we still need to ensure joint dominance by defs.
        // Insert an IMPLICIT_DEF instruction.
        NewSrcInstr =
            BuildMI(opBlock, InsertPos, MPhi->getDebugLoc(),
                    TII->get(TargetOpcode::IMPLICIT_DEF), IncomingReg);

        // Clean up the old implicit-def, if there even was one.
        if (MachineInstr *DefMI = MRI->getVRegDef(SrcReg))
          if (DefMI->isImplicitDef())
            ImpDefs.insert(DefMI);
      } else {
        // Delete the debug location, since the copy is inserted into a
        // different basic block.
        NewSrcInstr = TII->createPHISourceCopy(opBlock, InsertPos, nullptr,
                                               SrcReg, SrcSubReg, IncomingReg);
      }
    }

    BBVRegPair SrcKey(opBlock.getNumber(), SrcReg);
    bool IsLastPHIUse = !VRegPHIUseCount.lookup(SrcKey);

    if (SI && NewSrcInstr)
      SI->insertMachineInstrInMaps(*NewSrcInstr);

    if (LIS) {
      if (NewSrcInstr) {
        assert(
            SI &&
            "Expected SI to be available to insert new MI if LIS is available");
        LIS->addSegmentToEndOfBlock(IncomingReg, *NewSrcInstr);

        if (!SrcUndef && LIS->getInterval(SrcReg).hasSubRanges()) {
          addPHISrcLaneKill(
              PHISrcLaneKills[SrcKey], TRI.getSubRegIndexLaneMask(SrcSubReg),
              LIS->getInstructionIndex(*NewSrcInstr).getRegSlot());
        }
      }

      if (!SrcUndef && IsLastPHIUse) {
        LiveInterval &SrcLI = LIS->getInterval(SrcReg);

        bool isLiveOut = false;
        for (MachineBasicBlock *Succ : opBlock.successors()) {
          SlotIndex startIdx = LIS->getMBBStartIdx(Succ);
          VNInfo *VNI = SrcLI.getVNInfoAt(startIdx);

          // Definitions by other PHIs are not truly live-in for our purposes.
          if (VNI && VNI->def != startIdx) {
            isLiveOut = true;
            break;
          }
        }

        PHISrcLaneKillMap::iterator KillsIt = PHISrcLaneKills.end();
        if (SrcLI.hasSubRanges())
          KillsIt = PHISrcLaneKills.find(SrcKey);

        if (!isLiveOut) {
          auto RecordLaneKill = [&](MachineInstr &MI) {
            addPHISrcLaneKill(
                KillsIt->second,
                AnalyzeVirtRegLanesInBundle(MI, SrcReg, *MRI, TRI).first,
                LIS->getInstructionIndex(MI).getRegSlot());
          };

          // Each lane dies at its own last read, which can be earlier than the
          // last read of the whole register, so record a kill for every read
          // after the first inserted copy, not just for the last one. A copy
          // for a landing pad goes before the call, so this can include
          // ordinary instructions and the copies themselves.
          MachineBasicBlock::iterator ScanStart = InsertPos;
          if (KillsIt != PHISrcLaneKills.end()) {
            SlotIndex FirstCopyIndex = KillsIt->second.front().Index;
            if (InsertPos == opBlock.end() ||
                FirstCopyIndex <= SI->getIndexBefore(*InsertPos).getRegSlot()) {
              ScanStart = std::next(MachineBasicBlock::iterator(
                  LIS->getInstructionFromIndex(FirstCopyIndex)));
            }
          }

          MachineBasicBlock::iterator KillInst = opBlock.end();
          for (MachineBasicBlock::iterator MI = ScanStart; MI != opBlock.end();
               ++MI) {
            if (MI->isDebugInstr() ||
                !MI->readsRegister(SrcReg, /*TRI=*/nullptr))
              continue;
            KillInst = MI;
            if (KillsIt != PHISrcLaneKills.end())
              RecordLaneKill(*MI);
          }

          if (KillInst == opBlock.end()) {
            // No terminator uses the register.

            if (reusedIncoming || !IncomingReg) {
              // We may have to rewind a bit if we didn't just insert a copy.
              KillInst = InsertPos;
              while (KillInst != opBlock.begin()) {
                --KillInst;
                if (KillInst->isDebugInstr())
                  continue;
                if (KillInst->readsRegister(SrcReg, /*TRI=*/nullptr))
                  break;
              }
              if (KillsIt != PHISrcLaneKills.end())
                RecordLaneKill(*KillInst);
            } else {
              // We just inserted this copy, and its lanes are already recorded.
              KillInst = std::prev(InsertPos);
            }
          }
          assert(KillInst->readsRegister(SrcReg, /*TRI=*/nullptr) &&
                 "Cannot find kill instruction");

          SlotIndex LastUseIndex = LIS->getInstructionIndex(*KillInst);
          SlotIndex BlockEndIndex = LIS->getMBBEndIdx(&opBlock);
          SrcLI.removeSegment(LastUseIndex.getRegSlot(), BlockEndIndex);
          if (KillsIt != PHISrcLaneKills.end()) {
            for (LiveInterval::SubRange &SR : SrcLI.subranges()) {
              LiveQueryResult LRQ = SR.Query(LastUseIndex);
              if (!LRQ.valueOut())
                continue;

              // The segment can continue past this block when another
              // predecessor reads the lane; only trim the part in opBlock.
              SlotIndex EndIndex = std::min(LRQ.endPoint(), BlockEndIndex);
              for (const PHISrcLaneKill &Kill : reverse(KillsIt->second)) {
                if ((Kill.Lanes & SR.LaneMask).any()) {
                  if (Kill.Index < EndIndex)
                    SR.removeSegment(Kill.Index, EndIndex);
                  break;
                }
              }
            }
          }
        }

        if (KillsIt != PHISrcLaneKills.end())
          PHISrcLaneKills.erase(KillsIt);
      }
    }
  }

  // Really delete the PHI instruction now, if it is not in the LoweredPHIs map.
  if (EliminateNow) {
    if (SI)
      SI->removeMachineInstrFromMaps(*MPhi);
    MF.deleteMachineInstr(MPhi);
  }
}

/// analyzePHINodes - Gather information about the PHI nodes in here. In
/// particular, we want to map the number of uses of a virtual register which is
/// used in a PHI node. We map that to the BB the vreg is coming from. This is
/// used later to determine when the vreg is killed in the BB.
void PHIEliminationImpl::analyzePHINodes(const MachineFunction &MF) {
  for (const auto &MBB : MF) {
    for (const auto &BBI : MBB) {
      if (!BBI.isPHI())
        break;
      for (unsigned i = 1, e = BBI.getNumOperands(); i != e; i += 2) {
        if (!BBI.getOperand(i).isUndef()) {
          ++VRegPHIUseCount[BBVRegPair(
              BBI.getOperand(i + 1).getMBB()->getNumber(),
              BBI.getOperand(i).getReg())];
        }
      }
    }
  }
}

/// Nothing may follow an INLINEASM_BR in its block, so a PHI's copy of one of
/// its outputs, or an output's spill, goes in a successor instead. RegAllocFast
/// stores a spilled output at the top of every successor, as it has no
/// liveness to tell which ones read it, and InlineSpiller at the top of each
/// one that the output is live into. Either store must see only the asm's def,
/// so if an output is used, split each edge to a successor with another
/// predecessor. Also split each edge that a PHI takes an output along, even if
/// it isn't critical, so that the PHI's copy goes in a block of its own.
///
/// InlineAsmPrepare already splits a callbr's edges in IR, so this only splits
/// edges that MIR passes have made since. There's no other way to place the
/// copies and stores, so an edge that can't be split is a fatal error.
bool PHIEliminationImpl::splitInlineAsmBrEdges(MachineFunction &MF,
                                               MachineBasicBlock &MBB,
                                               MachineLoopInfo *MLI,
                                               MachineDomTreeUpdater &MDTU) {
  // Both reasons to split are about an output in a virtual register. An asm
  // without one, such as a static key, would otherwise scan the PHIs of an
  // indirect target that many asms share once for each of them.
  const MachineInstr *AsmBr = MBB.getInlineAsmBr();
  if (!AsmBr || none_of(AsmBr->all_defs(), [](const MachineOperand &MO) {
        return MO.getReg().isVirtual();
      }))
    return false;

  // An output can only be used in its own block around a loop, which also
  // makes it live out of the block.
  bool HasUsedOutput = AsmBr->hasVirtualDefUsedElsewhere(*MRI);

  // Find the edges first, since splitting one changes MBB's successors.
  SmallVector<MachineBasicBlock *, 4> SplitSuccs;
  for (MachineBasicBlock *Succ : MBB.successors()) {
    bool NeedsSplit = HasUsedOutput && Succ->pred_size() > 1;
    for (const MachineInstr &PHI : Succ->phis())
      for (unsigned I = 1, E = PHI.getNumOperands(); I != E && !NeedsSplit;
           I += 2)
        NeedsSplit = PHI.getOperand(I + 1).getMBB() == &MBB &&
                     AsmBr->definesRegister(PHI.getOperand(I).getReg(),
                                            /*TRI=*/nullptr);

    if (NeedsSplit)
      SplitSuccs.push_back(Succ);
  }

  for (MachineBasicBlock *Succ : SplitSuccs) {
    LLVM_DEBUG(dbgs() << "Splitting the edge that carries an INLINEASM_BR "
                      << "output from " << printMBBReference(MBB) << " to "
                      << printMBBReference(*Succ) << '\n');
    if (!splitEdge(MF, MBB, *Succ, MLI, MDTU))
      reportFatalInternalError(
          "cannot split an edge that carries an INLINEASM_BR output");
  }

  return !SplitSuccs.empty();
}

bool PHIEliminationImpl::SplitPHIEdges(MachineFunction &MF,
                                       MachineBasicBlock &MBB,
                                       MachineLoopInfo *MLI,
                                       MachineDomTreeUpdater &MDTU) {
  if (MBB.empty() || !MBB.front().isPHI() || MBB.isEHPad())
    return false; // Quick exit for basic blocks without PHIs.

  const MachineLoop *CurLoop = MLI ? MLI->getLoopFor(&MBB) : nullptr;
  bool IsLoopHeader = CurLoop && &MBB == CurLoop->getHeader();

  bool Changed = false;
  for (MachineBasicBlock::iterator BBI = MBB.begin(), BBE = MBB.end();
       BBI != BBE && BBI->isPHI(); ++BBI) {
    for (unsigned i = 1, e = BBI->getNumOperands(); i != e; i += 2) {
      Register Reg = BBI->getOperand(i).getReg();
      MachineBasicBlock *PreMBB = BBI->getOperand(i + 1).getMBB();
      // Is there a critical edge from PreMBB to MBB?
      if (PreMBB->succ_size() == 1)
        continue;

      // Don't split an edge to one of an INLINEASM_BR's indirect targets, not
      // even to split every critical edge. The asm would name the new block,
      // so nothing could remove it once the copy coalesces away, and a jump
      // would be left in it. splitInlineAsmBrEdges() has already split each
      // edge that carries an output, so the value comes from before the asm,
      // and the copy can go in front of it as for any other terminator.
      if (PreMBB->hasInlineAsmBrLabel(&MBB))
        continue;

      // Avoid splitting backedges of loops. It would introduce small
      // out-of-line blocks into the loop which is very bad for code placement.
      if (PreMBB == &MBB && !Opts->phi_elim_split_all_critical_edges)
        continue;
      const MachineLoop *PreLoop = MLI ? MLI->getLoopFor(PreMBB) : nullptr;
      if (IsLoopHeader && PreLoop == CurLoop &&
          !Opts->phi_elim_split_all_critical_edges)
        continue;

      // isLiveOutPastPHIs only returns true when the source register is
      // live-out for some other reason than a phi use. That means the copy we
      // will insert in PreMBB won't be a kill, and there is a risk it may not
      // be coalesced away.
      //
      // If the copy would be a kill, there is no need to split the edge.
      bool ShouldSplit = isLiveOutPastPHIs(Reg, PreMBB);
      if (!ShouldSplit && Opts->phi_elim_live_out_early_exit)
        continue;
      if (ShouldSplit) {
        LLVM_DEBUG(dbgs() << printReg(Reg) << " live-out before critical edge "
                          << printMBBReference(*PreMBB) << " -> "
                          << printMBBReference(MBB) << ": " << *BBI);
      }

      // If Reg is not live-in to MBB, it means it must be live-in to some
      // other PreMBB successor, and we can avoid the interference by splitting
      // the edge.
      //
      // If Reg *is* live-in to MBB, the interference is inevitable and a copy
      // is likely to be left after coalescing. If we are looking at a loop
      // exiting edge, split it so we won't insert code in the loop, otherwise
      // don't bother.
      ShouldSplit =
          ShouldSplit && !LIS->isLiveInToMBB(LIS->getInterval(Reg), &MBB);

      // Check for a loop exiting edge.
      if (!ShouldSplit && CurLoop != PreLoop) {
        LLVM_DEBUG({
          dbgs() << "Split wouldn't help, maybe avoid loop copies?\n";
          if (PreLoop)
            dbgs() << "PreLoop: " << *PreLoop;
          if (CurLoop)
            dbgs() << "CurLoop: " << *CurLoop;
        });
        // This edge could be entering a loop, exiting a loop, or it could be
        // both: Jumping directly form one loop to the header of a sibling
        // loop.
        // Split unless this edge is entering CurLoop from an outer loop.
        ShouldSplit = PreLoop && !PreLoop->contains(CurLoop);
      }
      if (!ShouldSplit && !Opts->phi_elim_split_all_critical_edges)
        continue;
      if (!splitEdge(MF, *PreMBB, MBB, MLI, MDTU)) {
        LLVM_DEBUG(dbgs() << "Failed to split critical edge.\n");
        continue;
      }

      Changed = true;
    }
  }
  return Changed;
}

MachineBasicBlock *PHIEliminationImpl::splitEdge(MachineFunction &MF,
                                                 MachineBasicBlock &From,
                                                 MachineBasicBlock &To,
                                                 MachineLoopInfo *MLI,
                                                 MachineDomTreeUpdater &MDTU) {
  // Only LiveIntervals' update reads the live-out sets.
  if (LIS && LiveOutSets.empty())
    computeLiveOutSets(MF);

  MachineBasicBlock *NewBB = From.SplitCriticalEdge(
      &To, {LIS, SI, MLI, LIS ? &LiveOutSets : nullptr}, &MDTU);
  if (!NewBB)
    return nullptr;

  // Patch up MBFI after split if it is available.
  if (MBFI) {
    assert(MBPI);
    MBFI->onEdgeSplit(From, *NewBB, *MBPI);
  }

  ++NumCriticalEdgesSplit;
  return NewBB;
}

void PHIEliminationImpl::computeLiveOutSets(const MachineFunction &MF) {
  LiveOutSets.resize(MF.getNumBlockIDs());
  for (unsigned Idx = 0, NumVRegs = MRI->getNumVirtRegs(); Idx != NumVRegs;
       ++Idx) {
    Register Reg = Register::index2VirtReg(Idx);
    if (!LIS->hasInterval(Reg))
      continue;
    for (const LiveRange::Segment &S : LIS->getInterval(Reg)) {
      for (const MachineBasicBlock *MBB = LIS->getMBBFromIndex(S.start);
           MBB && LIS->getMBBEndIdx(MBB) <= S.end; MBB = MBB->getNextNode())
        LiveOutSets[MBB->getNumber()].set(Idx);
    }
  }
}

bool PHIEliminationImpl::isLiveOutPastPHIs(Register Reg,
                                           const MachineBasicBlock *MBB) {
  // LiveIntervals considers uses in PHIs to be on the edge rather than in the
  // predecessor basic block, so that a register used only in a PHI is live out
  // of the block.
  const LiveInterval &LI = LIS->getInterval(Reg);
  for (const MachineBasicBlock *SI : MBB->successors())
    if (LIS->isLiveInToMBB(LI, SI))
      return true;
  return false;
}
