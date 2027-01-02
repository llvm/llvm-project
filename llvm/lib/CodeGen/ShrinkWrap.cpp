//===- ShrinkWrap.cpp - Compute safe point for prolog/epilog insertion ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass looks for safe point where the prologue and epilogue can be
// inserted.
// The safe point for the prologue (resp. epilogue) is called Save
// (resp. Restore).
// A point is safe for prologue (resp. epilogue) if and only if
// it 1) dominates (resp. post-dominates) all the frame related operations and
// between 2) two executions of the Save (resp. Restore) point there is an
// execution of the Restore (resp. Save) point.
//
// For instance, the following points are safe:
// for (int i = 0; i < 10; ++i) {
//   Save
//   ...
//   Restore
// }
// Indeed, the execution looks like Save -> Restore -> Save -> Restore ...
// And the following points are not:
// for (int i = 0; i < 10; ++i) {
//   Save
//   ...
// }
// for (int i = 0; i < 10; ++i) {
//   ...
//   Restore
// }
// Indeed, the execution looks like Save -> Save -> ... -> Restore -> Restore.
//
// This pass also ensures that the safe points are 3) cheaper than the regular
// entry and exits blocks.
//
// Property #1 is ensured via the use of MachineDominatorTree and
// MachinePostDominatorTree.
// Property #2 is ensured via property #1 and MachineLoopInfo, i.e., both
// points must be in the same loop.
// Property #3 is ensured via the MachineBlockFrequencyInfo.
//
// A single Save is enough for a single-entry function: it must dominate every
// frame-related operation. The Restore placement is more flexible:
//   case 1: a single Restore, when one block post-dominates every frame user;
//   case 2: several Restores, one per returning path that executes Save, when
//           no such block exists. This covers
//     case 2a: a path that exits through a noreturn block; it keeps its frame
//              and needs no epilogue;
//     case 2b: a function with several normal returns.
//
// If this pass found points matching all these properties, then
// MachineFrameInfo is updated with this information.
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/ShrinkWrap.h"
#include "CodeGenOptions.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/CodeGen/MachineOptimizationRemarkEmitter.h"
#include "llvm/CodeGen/MachinePostDominators.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/RegisterScavenging.h"
#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetLowering.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/InitializePasses.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/Pass.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include <cassert>
#include <memory>
#include <utility>

using namespace llvm;

#define DEBUG_TYPE "shrink-wrap"

STATISTIC(NumFunc, "Number of functions");
STATISTIC(NumCandidates, "Number of shrink-wrapping candidates");
STATISTIC(NumCandidatesDropped,
          "Number of shrink-wrapping candidates dropped because of frequency");

namespace {

struct RestorePlacement {
  MachineBasicBlock *Block;
  // When nonempty, restore on these incoming edges instead of in Block.
  SmallVector<MachineBasicBlock *, 2> FramedPreds;
};

/// Class to determine where the safe point to insert the
/// prologue and epilogue are.
/// Unlike the paper from Fred C. Chow, PLDI'88, that introduces the
/// shrink-wrapping term for prologue/epilogue placement, this pass
/// does not rely on expensive data-flow analysis. Instead we use the
/// dominance properties and loop information to decide which point
/// are safe for such insertion.
class ShrinkWrapImpl {
  /// Hold callee-saved information.
  const RegisterClassInfo *RCI = nullptr;
  MachineDominatorTree *MDT = nullptr;
  MachinePostDominatorTree *MPDT = nullptr;

  /// Current safe point found for the prologue.
  /// The prologue will be inserted before the first instruction
  /// in this basic block.
  MachineBasicBlock *Save = nullptr;

  /// Common post-dominator of all frame users. This is only the stopping
  /// point of the framed-region traversal, not necessarily a restore block.
  /// It becomes null when no common post-dominator exists (e.g. a
  /// non-returning exit), in which case restores are placed on individual
  /// paths.
  MachineBasicBlock *CommonRestore = nullptr;

  /// All blocks that use or define a callee-saved register or a frame index.
  /// Used to check that every one of them is enclosed by Save and the chosen
  /// restore placements.
  SmallVector<MachineBasicBlock *, 8> FrameUsers;

  /// Hold the information of the basic block frequency.
  /// Use to check the profitability of the new points.
  MachineBlockFrequencyInfo *MBFI = nullptr;

  /// Hold the loop information to keep Save and Restore outside loops.
  MachineLoopInfo *MLI = nullptr;

  // Emit remarks.
  MachineOptimizationRemarkEmitter *ORE = nullptr;

  /// Frequency of the Entry block.
  BlockFrequency EntryFreq;

  /// Current opcode for frame setup.
  unsigned FrameSetupOpcode = ~0u;

  /// Current opcode for frame destroy.
  unsigned FrameDestroyOpcode = ~0u;

  /// Stack pointer register, used by llvm.{savestack,restorestack}
  Register SP;

  /// Entry block.
  const MachineBasicBlock *Entry = nullptr;

  using SetOfRegs = SmallSetVector<unsigned, 16>;

  /// Registers that need to be saved for the current function.
  mutable SetOfRegs CurrentCSRs;

  /// Current MachineFunction.
  MachineFunction *MachineFunc = nullptr;

  /// Is `true` for the block numbers where we assume possible stack accesses
  /// or computation of stack-relative addresses on any CFG path including the
  /// block itself. Is `false` for basic blocks where we can guarantee the
  /// opposite. False positives won't lead to incorrect analysis results,
  /// therefore this approach is fair.
  BitVector StackAddressUsedBlockInfo;

  /// Check if \p MI uses or defines a callee-saved register or
  /// a frame index. If this is the case, this means \p MI must happen
  /// after Save and before Restore.
  bool useOrDefCSROrFI(const MachineInstr &MI, RegScavenger *RS,
                       bool StackAddressUsed) const;

  const SetOfRegs &getCurrentCSRs(RegScavenger *RS) const {
    if (CurrentCSRs.empty()) {
      BitVector SavedRegs;
      const TargetFrameLowering *TFI =
          MachineFunc->getSubtarget().getFrameLowering();

      TFI->determineCalleeSaves(*MachineFunc, SavedRegs, RS);

      for (int Reg = SavedRegs.find_first(); Reg != -1;
           Reg = SavedRegs.find_next(Reg))
        CurrentCSRs.insert((unsigned)Reg);
    }
    return CurrentCSRs;
  }

  /// Update the Save and CommonRestore points such that \p MBB is in
  /// the region that is dominated by Save and post-dominated by CommonRestore
  /// and Save and CommonRestore still match the safe point definition.
  /// Such point may not exist and Save and/or CommonRestore may be null after
  /// this call.
  void updateSaveRestorePoints(MachineBasicBlock &MBB);

  /// Check whether \p MBB can hold a restore point.
  bool canRestoreAt(const MachineBasicBlock &MBB, RegScavenger *RS) const;

  /// Find the Save and Restore placements without changing the CFG.
  bool performShrinkWrapping(
      const ReversePostOrderTraversal<MachineBasicBlock *> &RPOT,
      RegScavenger *RS, SmallVectorImpl<RestorePlacement> &Placements);

  /// Materialize the selected restore placements, splitting blocks as needed.
  /// If a target rejects a new block, undo all splits made for the plan.
  bool postShrinkWrapping(MachineFunction &MF,
                          ArrayRef<RestorePlacement> Placements,
                          SmallVectorImpl<MachineBasicBlock *> &RestoreBlocks);

  /// Initialize the pass for \p MF.
  void init(MachineFunction &MF) {
    Save = nullptr;
    CommonRestore = nullptr;
    FrameUsers.clear();
    EntryFreq = MBFI->getEntryFreq();
    const TargetSubtargetInfo &Subtarget = MF.getSubtarget();
    const TargetInstrInfo &TII = *Subtarget.getInstrInfo();
    FrameSetupOpcode = TII.getCallFrameSetupOpcode();
    FrameDestroyOpcode = TII.getCallFrameDestroyOpcode();
    SP = Subtarget.getTargetLowering()->getStackPointerRegisterToSaveRestore();
    Entry = &MF.front();
    CurrentCSRs.clear();
    MachineFunc = &MF;

    ++NumFunc;
  }

  /// Check whether or not Save is still interesting for shrink-wrapping.
  bool ArePointsInteresting() const { return Save != Entry && Save; }

public:
  ShrinkWrapImpl(const RegisterClassInfo *RCI, MachineDominatorTree *MDT,
                 MachinePostDominatorTree *MPDT,
                 MachineBlockFrequencyInfo *MBFI, MachineLoopInfo *MLI,
                 MachineOptimizationRemarkEmitter *ORE)
      : RCI(RCI), MDT(MDT), MPDT(MPDT), MBFI(MBFI), MLI(MLI), ORE(ORE) {}

  /// Check if shrink wrapping is enabled for this target and function.
  static bool isShrinkWrapEnabled(const MachineFunction &MF);

  bool run(MachineFunction &MF);
};

class ShrinkWrapLegacy : public MachineFunctionPass {
public:
  static char ID;

  ShrinkWrapLegacy() : MachineFunctionPass(ID) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<MachineBlockFrequencyInfoWrapperPass>();
    AU.addRequired<MachineDominatorTreeWrapperPass>();
    AU.addRequired<MachinePostDominatorTreeWrapperPass>();
    AU.addPreserved<MachineDominatorTreeWrapperPass>();
    AU.addPreserved<MachinePostDominatorTreeWrapperPass>();
    AU.addPreserved<MachineRegisterClassInfoWrapperPass>();
    AU.addRequired<MachineLoopInfoWrapperPass>();
    AU.addRequired<MachineOptimizationRemarkEmitterPass>();
    AU.addRequired<MachineRegisterClassInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }

  StringRef getPassName() const override { return "Shrink Wrapping analysis"; }

  /// Perform the shrink-wrapping analysis and update
  /// the MachineFrameInfo attached to \p MF with the results.
  bool runOnMachineFunction(MachineFunction &MF) override;
};

} // end anonymous namespace

char ShrinkWrapLegacy::ID = 0;

char &llvm::ShrinkWrapID = ShrinkWrapLegacy::ID;

INITIALIZE_PASS_BEGIN(ShrinkWrapLegacy, DEBUG_TYPE, "Shrink Wrap Pass", false,
                      false)
INITIALIZE_PASS_DEPENDENCY(MachineBlockFrequencyInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineDominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachinePostDominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineLoopInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineOptimizationRemarkEmitterPass)
INITIALIZE_PASS_DEPENDENCY(MachineRegisterClassInfoWrapperPass)
INITIALIZE_PASS_END(ShrinkWrapLegacy, DEBUG_TYPE, "Shrink Wrap Pass", false,
                    false)

bool ShrinkWrapImpl::useOrDefCSROrFI(const MachineInstr &MI, RegScavenger *RS,
                                     bool StackAddressUsed) const {
  /// Check if \p Op is known to access an address not on the function's stack .
  /// At the moment, accesses where the underlying object is a global, function
  /// argument, or jump table are considered non-stack accesses. Note that the
  /// caller's stack may get accessed when passing an argument via the stack,
  /// but not the stack of the current function.
  ///
  auto IsKnownNonStackPtr = [](MachineMemOperand *Op) {
    if (Op->getValue()) {
      SmallVector<const Value *, 2> Objs;
      getUnderlyingObjects(Op->getValue(), Objs);
      return !Objs.empty() && all_of(Objs, [](const Value *UO) {
        if (auto *Arg = dyn_cast<Argument>(UO))
          return !Arg->hasPassPointeeByValueCopyAttr();
        return isa<GlobalValue>(UO);
      });
    }
    if (const PseudoSourceValue *PSV = Op->getPseudoValue())
      return PSV->isJumpTable() || PSV->isConstantPool();
    return false;
  };
  // Load/store operations may access the stack indirectly when we previously
  // computed an address to a stack location.
  if (StackAddressUsed && MI.mayLoadOrStore() &&
      (MI.isCall() || MI.hasUnmodeledSideEffects() || MI.memoperands_empty() ||
       !all_of(MI.memoperands(), IsKnownNonStackPtr)))
    return true;

  if (MI.getOpcode() == FrameSetupOpcode ||
      MI.getOpcode() == FrameDestroyOpcode) {
    LLVM_DEBUG(dbgs() << "Frame instruction: " << MI << '\n');
    return true;
  }
  const MachineFunction *MF = MI.getParent()->getParent();
  const TargetRegisterInfo *TRI = MF->getSubtarget().getRegisterInfo();
  for (const MachineOperand &MO : MI.operands()) {
    bool UseOrDefCSR = false;
    if (MO.isReg()) {
      // Ignore instructions like DBG_VALUE which don't read/def the register.
      if (!MO.isDef() && !MO.readsReg())
        continue;
      Register PhysReg = MO.getReg();
      if (!PhysReg)
        continue;
      assert(PhysReg.isPhysical() && "Unallocated register?!");
      // The stack pointer is not normally described as a callee-saved register
      // in calling convention definitions, so we need to watch for it
      // separately. An SP mentioned by a call instruction, we can ignore,
      // though, as it's harmless and we do not want to effectively disable tail
      // calls by forcing the restore point to post-dominate them.
      // PPC's LR is also not normally described as a callee-saved register in
      // calling convention definitions, so we need to watch for it, too. An LR
      // mentioned implicitly by a return (or "branch to link register")
      // instruction we can ignore, otherwise we may pessimize shrinkwrapping.
      // PPC's Frame pointer (FP) is also not described as a callee-saved
      // register. Until the FP is assigned a Physical Register PPC's FP needs
      // to be checked separately.
      UseOrDefCSR = (!MI.isCall() && PhysReg == SP) ||
                    RCI->getLastCalleeSavedAlias(PhysReg) ||
                    (!MI.isReturn() &&
                     TRI->isNonallocatableRegisterCalleeSave(PhysReg)) ||
                    TRI->isVirtualFrameRegister(PhysReg);
    } else if (MO.isRegMask()) {
      // Check if this regmask clobbers any of the CSRs.
      for (unsigned Reg : getCurrentCSRs(RS)) {
        if (MO.clobbersPhysReg(Reg)) {
          UseOrDefCSR = true;
          break;
        }
      }
    }
    // Skip FrameIndex operands in DBG_VALUE instructions.
    if (UseOrDefCSR || (MO.isFI() && !MI.isDebugValue())) {
      LLVM_DEBUG(dbgs() << "Use or define CSR(" << UseOrDefCSR << ") or FI("
                        << MO.isFI() << "): " << MI << '\n');
      return true;
    }
  }
  return false;
}

static bool isAnalyzableBB(const TargetInstrInfo &TII,
                           MachineBasicBlock &Entry) {
  // Check if the block is analyzable.
  MachineBasicBlock *TBB = nullptr, *FBB = nullptr;
  SmallVector<MachineOperand, 4> Cond;
  return !TII.analyzeBranch(Entry, TBB, FBB, Cond);
}

/// Return true if \p MBB ends in a non-predicated return instruction.
static bool isUnconditionalReturn(const MachineBasicBlock &MBB,
                                  const TargetInstrInfo &TII) {
  return MBB.isReturnBlock() && !TII.isPredicated(MBB.back());
}

/// This function updates the branches post restore point split.
///
/// Restore point has been split.
/// Old restore point: MBB
/// New restore point: NMBB
/// Any basic block(say BBToUpdate) which had a fallthrough to MBB
/// previously should
/// 1. Fallthrough to NMBB iff NMBB is inserted immediately above MBB in the
/// block layout OR
/// 2. Branch unconditionally to NMBB iff NMBB is inserted at any other place.
static void updateTerminator(MachineBasicBlock *BBToUpdate,
                             MachineBasicBlock *NMBB,
                             const TargetInstrInfo *TII) {
  DebugLoc DL = BBToUpdate->findBranchDebugLoc();
  // if NMBB isn't the new layout successor for BBToUpdate, insert unconditional
  // branch to it
  if (!BBToUpdate->isLayoutSuccessor(NMBB))
    TII->insertUnconditionalBranch(*BBToUpdate, NMBB, DL);
}

/// This function splits the restore point and returns new restore point/BB.
///
/// FramedPreds: Predecessors of \p MBB that still have a frame.
///
/// Decision has been made to split the restore point.
/// old restore point: \p MBB
/// new restore point: \p NMBB
/// This function makes the necessary block layout changes so that
/// 1. \p NMBB points to \p MBB unconditionally
/// 2. All framed predecessors of \p MBB now point to \p NMBB.
static MachineBasicBlock *
tryToSplitRestore(MachineBasicBlock *MBB,
                  ArrayRef<MachineBasicBlock *> FramedPreds,
                  const TargetInstrInfo *TII) {
  MachineFunction *MF = MBB->getParent();

  // Record fallthrough edges that will need an explicit branch to NMBB.
  SmallPtrSet<MachineBasicBlock *, 8> MBBFallthrough;
  for (MachineBasicBlock *BB : FramedPreds)
    if (BB->getFallThrough(false) == MBB)
      MBBFallthrough.insert(BB);

  MachineBasicBlock *NMBB = MF->CreateMachineBasicBlock();
  // Insert this block at the end of the function. Inserting in between may
  // interfere with control flow optimizer decisions.
  MF->insert(MF->end(), NMBB);

  for (const MachineBasicBlock::RegisterMaskPair &LI : MBB->liveins())
    NMBB->addLiveIn(LI);

  TII->insertUnconditionalBranch(*NMBB, MBB, DebugLoc());

  for (MachineBasicBlock *Pred : FramedPreds)
    Pred->ReplaceUsesOfBlockWith(MBB, NMBB);

  NMBB->addSuccessor(MBB);

  for (MachineBasicBlock *BBToUpdate : MBBFallthrough)
    updateTerminator(BBToUpdate, NMBB, TII);

  return NMBB;
}

/// This function undoes the restore point split done earlier.
///
/// FramedPreds: The predecessors that were redirected to \p NMBB.
///
/// Restore point was split and the change needs to be unrolled. Make necessary
/// changes to reset restore point from \p NMBB to \p MBB.
static void rollbackRestoreSplit(MachineBasicBlock *NMBB, MachineBasicBlock *MBB,
                                 ArrayRef<MachineBasicBlock *> FramedPreds,
                                 const TargetInstrInfo *TII) {
  // For a BB, if NMBB is fallthrough in the current layout, then in the new
  // layout a. BB should fallthrough to MBB OR b. BB should undconditionally
  // branch to MBB
  SmallPtrSet<MachineBasicBlock *, 8> NMBBFallthrough;
  for (MachineBasicBlock *BB : FramedPreds)
    if (BB->getFallThrough(false) == NMBB)
      NMBBFallthrough.insert(BB);

  NMBB->removeSuccessor(MBB);
  for (MachineBasicBlock *Pred : FramedPreds)
    Pred->ReplaceUsesOfBlockWith(NMBB, MBB);

  NMBB->erase(NMBB->begin(), NMBB->end());
  NMBB->eraseFromParent();

  for (MachineBasicBlock *BBToUpdate : NMBBFallthrough)
    updateTerminator(BBToUpdate, MBB, TII);
}

// Materialize the selected edges only after all placements have been found.
// If a target rejects a new block, undo all splits for the plan.
bool ShrinkWrapImpl::postShrinkWrapping(
    MachineFunction &MF, ArrayRef<RestorePlacement> Placements,
    SmallVectorImpl<MachineBasicBlock *> &RestoreBlocks) {
  const TargetInstrInfo *TII = MF.getSubtarget().getInstrInfo();
  const TargetFrameLowering *TFI = MF.getSubtarget().getFrameLowering();
  for (const RestorePlacement &Placement : Placements) {
    if (Placement.FramedPreds.empty()) {
      RestoreBlocks.push_back(Placement.Block);
      continue;
    }
    MachineBasicBlock *MBB =
        tryToSplitRestore(Placement.Block, Placement.FramedPreds, TII);
    RestoreBlocks.push_back(MBB);
    if (!TFI->canUseAsEpilogue(*MBB)) {
      for (size_t I = RestoreBlocks.size(); I-- > 0;)
        if (!Placements[I].FramedPreds.empty())
          rollbackRestoreSplit(RestoreBlocks[I], Placements[I].Block,
                               Placements[I].FramedPreds, TII);
      return false;
    }
  }
  return true;
}

void ShrinkWrapImpl::updateSaveRestorePoints(MachineBasicBlock &MBB) {
  // Get rid of the easy cases first.
  if (!Save)
    Save = &MBB;
  else
    Save = MDT->findNearestCommonDominator(Save, &MBB);
  assert(Save);
  // Keep CommonRestore null once any frame user has no post-dominator.
  if (CommonRestore)
    CommonRestore = MPDT->getNode(&MBB)
                        ? MPDT->findNearestCommonDominator(CommonRestore, &MBB)
                        : nullptr;
  else if (FrameUsers.empty())
    CommonRestore = MPDT->getNode(&MBB) ? &MBB : nullptr;
  FrameUsers.push_back(&MBB);
}

bool ShrinkWrapImpl::canRestoreAt(const MachineBasicBlock &MBB,
                                  RegScavenger *RS) const {
  const TargetSubtargetInfo &Subtarget = MachineFunc->getSubtarget();
  const TargetInstrInfo &TII = *Subtarget.getInstrInfo();
  const TargetFrameLowering *TFI = Subtarget.getFrameLowering();
  const bool CanSplit =
      getCodeGenOptions(*MachineFunc).shrink_wrap_region_split;
  auto UsesFrame = [&](const MachineInstr &MI) {
    return useOrDefCSROrFI(MI, RS, /*StackAddressUsed=*/true);
  };
  if (MLI->getLoopFor(&MBB) || MBFI->getBlockFreq(&MBB) > EntryFreq ||
      (MBB.succ_empty() && !isUnconditionalReturn(MBB, TII)) ||
      MBB.isEHScopeReturnBlock())
    return false;
  if (MDT->dominates(Save, &MBB)) {
    // PEI restores before the first terminator, but these edges can leave
    // earlier in the block and still need the frame.
    return !MBB.hasEHPadSuccessor() && !MBB.mayHaveInlineAsmBr() &&
           none_of(MBB.terminators(), UsesFrame) &&
           TFI->canUseAsEpilogue(MBB);
  }
  // A shared block will execute entirely without a frame after the split.
  return CanSplit && !MBB.isEHPad() && !MBB.hasAddressTaken() &&
         none_of(MBB, UsesFrame);
}

static bool giveUpWithRemarks(MachineOptimizationRemarkEmitter *ORE,
                              StringRef RemarkName, StringRef RemarkMessage,
                              const DiagnosticLocation &Loc,
                              const MachineBasicBlock *MBB) {
  ORE->emit([&]() {
    return MachineOptimizationRemarkMissed(DEBUG_TYPE, RemarkName, Loc, MBB)
           << RemarkMessage;
  });

  LLVM_DEBUG(dbgs() << RemarkMessage << '\n');
  return false;
}

bool ShrinkWrapImpl::performShrinkWrapping(
    const ReversePostOrderTraversal<MachineBasicBlock *> &RPOT,
    RegScavenger *RS, SmallVectorImpl<RestorePlacement> &Placements) {
  for (MachineBasicBlock *MBB : RPOT) {
    LLVM_DEBUG(dbgs() << "Look into: " << printMBBReference(*MBB) << '\n');

    if (MBB->isEHFuncletEntry())
      return giveUpWithRemarks(ORE, "UnsupportedEHFunclets",
                               "EH Funclets are not supported yet.",
                               MBB->front().getDebugLoc(), MBB);

    if (MBB->isEHPad() || MBB->isInlineAsmBrIndirectTarget()) {
      // Push the prologue and epilogue outside of the region that may throw (or
      // jump out via inlineasm_br), by making sure that all the landing pads
      // are at least at the boundary of the save and restore points.  The
      // problem is that a basic block can jump out from the middle in these
      // cases, which we do not handle.
      updateSaveRestorePoints(*MBB);
      if (!ArePointsInteresting()) {
        LLVM_DEBUG(dbgs() << "EHPad/inlineasm_br prevents shrink-wrapping\n");
        return false;
      }
      continue;
    }

    bool StackAddressUsed = false;
    // Check if we found any stack accesses in the predecessors. We are not
    // doing a full dataflow analysis here to keep things simple but just
    // rely on a reverse portorder traversal (RPOT) to guarantee predecessors
    // are already processed except for loops (and accept the conservative
    // result for loops).
    for (const MachineBasicBlock *Pred : MBB->predecessors()) {
      if (StackAddressUsedBlockInfo.test(Pred->getNumber())) {
        StackAddressUsed = true;
        break;
      }
    }

    for (const MachineInstr &MI : *MBB) {
      if (useOrDefCSROrFI(MI, RS, StackAddressUsed)) {
        // Save point must dominate MI. Look for the proper basic block.
        updateSaveRestorePoints(*MBB);
        // If we are at a point where we cannot improve the placement of
        // save/restore instructions, just give up.
        if (!ArePointsInteresting()) {
          LLVM_DEBUG(dbgs() << "No Shrink wrap candidate found\n");
          return false;
        }
        // No need to look for other instructions, this basic block
        // will already be part of the handled region.
        StackAddressUsed = true;
        break;
      }
    }
    StackAddressUsedBlockInfo[MBB->getNumber()] = StackAddressUsed;
  }
  if (!ArePointsInteresting()) {
    // If the points are not interesting at this point, then Save is null
    // because we did not encounter any frame/CSR related code. Otherwise, we
    // would have returned from the previous loop.
    assert(!Save && "We miss a shrink-wrap opportunity?!");
    LLVM_DEBUG(dbgs() << "Nothing to shrink-wrap\n");
    return false;
  }

  LLVM_DEBUG(dbgs() << "\n ** Results **\nFrequency of the Entry: "
                    << EntryFreq.getFrequency() << '\n');

  const TargetFrameLowering *TFI =
      MachineFunc->getSubtarget().getFrameLowering();
  do {
    LLVM_DEBUG(dbgs() << "Shrink wrap candidates (#, Name, Freq):\nSave: "
                      << printMBBReference(*Save) << ' '
                      << printBlockFreq(*MBFI, *Save) << '\n');

    if (!MLI->getLoopFor(Save) && EntryFreq >= MBFI->getBlockFreq(Save) &&
        TFI->canUseAsPrologue(*Save))
      break;
    LLVM_DEBUG(
      dbgs() << "New point is too expensive or invalid for the target\n");
    Save = MDT->getNode(Save)->getIDom()->getBlock();
  } while (Save && Save != Entry);

  if (!ArePointsInteresting()) {
    ++NumCandidatesDropped;
    return false;
  }

  // Put one epilogue at a common post-dominator when all frame users share it.
  // This only picks where the framed-region traversal stops.
  while (CommonRestore && !canRestoreAt(*CommonRestore, RS)) {
    const auto *IDom = MPDT->getNode(CommonRestore)->getIDom();
    CommonRestore = IDom ? IDom->getBlock() : nullptr;
  }

  const TargetInstrInfo *TII = MachineFunc->getSubtarget().getInstrInfo();
  SmallPtrSet<MachineBasicBlock *, 16> Framed;
  SmallPtrSet<MachineBasicBlock *, 4> RestoreBoundaries;
  SmallVector<MachineBasicBlock *, 8> Worklist{Save};
  while (!Worklist.empty()) {
    MachineBasicBlock *MBB = Worklist.pop_back_val();
    if (!Framed.insert(MBB).second)
      continue;
    if (MBB->isMachineBlockAddressTaken() || MBB->isIRBlockAddressTaken())
      return false;
    const bool IsShared = !MDT->dominates(Save, MBB);
    // Stop at CommonRestore only when it post-dominates Save. Otherwise a
    // path from Save can bypass it and later merge into another restore
    // point, which would execute two epilogues.
    const bool IsCommonRestore =
        MBB == CommonRestore && MPDT->dominates(CommonRestore, Save);
    // A path leaving Save's dominated region cannot reach another frame
    // user without going through Save again, which would put Save in a loop.
    if (IsCommonRestore ||
        (MBB->succ_empty() && isUnconditionalReturn(*MBB, *TII)) ||
        (IsShared && !MBB->succ_empty())) {
      if (!IsCommonRestore && !canRestoreAt(*MBB, RS))
        return false;
      RestoreBoundaries.insert(MBB);
      continue;
    }

    // A non-returning exit can keep its frame only if all paths to it agree.
    if (IsShared ||
        any_of(MBB->terminators(), [](const MachineInstr &MI) {
          return MI.isReturn() || MI.isEHScopeReturn();
        }))
      return false;
    if (MBB->succ_empty()) {
      const BasicBlock *BB = MBB->getBasicBlock();
      if (!BB || !isa<UnreachableInst>(BB->getTerminator()) ||
          any_of(MBB->terminators(),
                 [](const MachineInstr &MI) { return MI.isIndirectBranch(); }))
        return false;
    }
    Worklist.append(MBB->succ_begin(), MBB->succ_end());
  }

  assert(all_of(FrameUsers, [&](const MachineBasicBlock *MBB) {
    return Framed.contains(MBB);
  }));

  // Keep the existing single-epilogue model for Windows unwind info.
  // Zero restore boundaries (all framed paths are noreturn) is also valid.
  if (MachineFunc->usesWindowsUnwindInfo() &&
      (RestoreBoundaries.size() > 1 ||
       (RestoreBoundaries.size() == 1 &&
        (!CommonRestore || !RestoreBoundaries.contains(CommonRestore)))))
    return false;

  for (MachineBasicBlock &MBB : *MachineFunc) {
    if (!RestoreBoundaries.contains(&MBB))
      continue;
    RestorePlacement Placement{&MBB, {}};
    if (!MDT->dominates(Save, &MBB)) {
      for (MachineBasicBlock *Pred : MBB.predecessors()) {
        if (!Framed.contains(Pred) || RestoreBoundaries.contains(Pred))
          continue;
        // ReplaceUsesOfBlockWith rewrites the trailing terminators.
        if (!isAnalyzableBB(*TII, *Pred))
          return false;
        Placement.FramedPreds.push_back(Pred);
      }
      assert(!Placement.FramedPreds.empty() && "No framed path to restore");
    }
    Placements.push_back(std::move(Placement));
  }
  return true;
}

bool ShrinkWrapImpl::run(MachineFunction &MF) {
  LLVM_DEBUG(dbgs() << "**** Analysing " << MF.getName() << '\n');

  init(MF);

  ReversePostOrderTraversal<MachineBasicBlock *> RPOT(&*MF.begin());
  if (containsIrreducibleCFG<MachineBasicBlock *>(RPOT, *MLI)) {
    // If MF is irreducible, a block may be in a loop without
    // MachineLoopInfo reporting it. I.e., we may use the
    // post-dominance property in loops, which lead to incorrect
    // results. Moreover, we may miss that the prologue and
    // epilogue are not in the same loop, leading to unbalanced
    // construction/deconstruction of the stack frame.
    return giveUpWithRemarks(ORE, "UnsupportedIrreducibleCFG",
                             "Irreducible CFGs are not supported yet.",
                             MF.getFunction().getSubprogram(), &MF.front());
  }

  const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
  std::unique_ptr<RegScavenger> RS(
      TRI->requiresRegisterScavenging(MF) ? new RegScavenger() : nullptr);

  // Initially, conservatively assume that stack addresses can be used in each
  // basic block and change the state only for those basic blocks for which we
  // were able to prove the opposite.
  StackAddressUsedBlockInfo.resize(MF.getNumBlockIDs(), true);
  SmallVector<RestorePlacement, 4> Placements;
  if (!performShrinkWrapping(RPOT, RS.get(), Placements))
    return false;

  SmallVector<MachineBasicBlock *, 4> RestoreBlocks;
  if (!postShrinkWrapping(MF, Placements, RestoreBlocks))
    return false;

  const bool Changed = any_of(Placements, [](const RestorePlacement &Placement) {
    return !Placement.FramedPreds.empty();
  });
  if (Changed) {
    MDT->recalculate(MF);
    MPDT->recalculate(MF);
  }

  LLVM_DEBUG({
    dbgs() << "Final shrink wrap candidates:\nSave: " << printMBBReference(*Save)
           << '\n';
    for (const MachineBasicBlock *MBB : RestoreBlocks)
      dbgs() << "Restore: " << printMBBReference(*MBB) << '\n';
  });

  MachineFrameInfo &MFI = MF.getFrameInfo();

  // List of CalleeSavedInfo for registers will be added during prologepilog
  // pass
  SaveRestorePoints SavePoints({{Save, {}}});
  SaveRestorePoints RestorePoints;
  for (MachineBasicBlock *MBB : RestoreBlocks)
    RestorePoints.try_emplace(MBB);

  MFI.setSavePoints(std::move(SavePoints));
  MFI.setRestorePoints(std::move(RestorePoints));
  ++NumCandidates;
  return Changed;
}

bool ShrinkWrapLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()) || MF.empty() ||
      !ShrinkWrapImpl::isShrinkWrapEnabled(MF))
    return false;

  const RegisterClassInfo *RCI =
      &getAnalysis<MachineRegisterClassInfoWrapperPass>().getRCI();
  MachineDominatorTree *MDT =
      &getAnalysis<MachineDominatorTreeWrapperPass>().getDomTree();
  MachinePostDominatorTree *MPDT =
      &getAnalysis<MachinePostDominatorTreeWrapperPass>().getPostDomTree();
  MachineBlockFrequencyInfo *MBFI =
      &getAnalysis<MachineBlockFrequencyInfoWrapperPass>().getMBFI();
  MachineLoopInfo *MLI = &getAnalysis<MachineLoopInfoWrapperPass>().getLI();
  MachineOptimizationRemarkEmitter *ORE =
      &getAnalysis<MachineOptimizationRemarkEmitterPass>().getORE();

  return ShrinkWrapImpl(RCI, MDT, MPDT, MBFI, MLI, ORE).run(MF);
}

PreservedAnalyses ShrinkWrapPass::run(MachineFunction &MF,
                                      MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  if (MF.empty() || !ShrinkWrapImpl::isShrinkWrapEnabled(MF))
    return PreservedAnalyses::all();

  const RegisterClassInfo &RCI =
      MFAM.getResult<MachineRegisterClassAnalysis>(MF);
  MachineDominatorTree &MDT = MFAM.getResult<MachineDominatorTreeAnalysis>(MF);
  MachinePostDominatorTree &MPDT =
      MFAM.getResult<MachinePostDominatorTreeAnalysis>(MF);
  MachineBlockFrequencyInfo &MBFI =
      MFAM.getResult<MachineBlockFrequencyAnalysis>(MF);
  MachineLoopInfo &MLI = MFAM.getResult<MachineLoopAnalysis>(MF);
  MachineOptimizationRemarkEmitter &ORE =
      MFAM.getResult<MachineOptimizationRemarkEmitterAnalysis>(MF);

  if (!ShrinkWrapImpl(&RCI, &MDT, &MPDT, &MBFI, &MLI, &ORE).run(MF))
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserve<MachineDominatorTreeAnalysis>();
  PA.preserve<MachinePostDominatorTreeAnalysis>();
  PA.preserve<MachineRegisterClassAnalysis>();
  return PA;
}

bool ShrinkWrapImpl::isShrinkWrapEnabled(const MachineFunction &MF) {
  const TargetFrameLowering *TFI = MF.getSubtarget().getFrameLowering();

  switch (getCodeGenOptions(MF).shrink_wrap) {
  case BoolOrDefault::Default:
    return TFI->enableShrinkWrapping(MF) &&
           (!MF.usesWindowsUnwindInfo() ||
            TFI->enableWindowsCFIShrinkWrapping(MF)) &&
           // Sanitizers look at the value of the stack at the location
           // of the crash. Since a crash can happen anywhere, the
           // frame must be lowered before anything else happen for the
           // sanitizers to be able to get a correct stack frame.
           !(MF.getFunction().hasFnAttribute(Attribute::SanitizeAddress) ||
             MF.getFunction().hasFnAttribute(Attribute::SanitizeThread) ||
             MF.getFunction().hasFnAttribute(Attribute::SanitizeConcurrency) ||
             MF.getFunction().hasFnAttribute(Attribute::SanitizeMemory) ||
             MF.getFunction().hasFnAttribute(Attribute::SanitizeType) ||
             MF.getFunction().hasFnAttribute(Attribute::SanitizeHWAddress));
  // If EnableShrinkWrap is set, it takes precedence on whatever the
  // target sets. The rational is that we assume we want to test
  // something related to shrink-wrapping.
  case BoolOrDefault::True:
    return true;
  case BoolOrDefault::False:
    return false;
  }
  llvm_unreachable("Invalid shrink-wrapping state");
}
