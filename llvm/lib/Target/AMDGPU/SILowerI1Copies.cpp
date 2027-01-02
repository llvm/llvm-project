//===-- SILowerI1Copies.cpp - Lower I1 Copies -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass lowers all occurrences of i1 values (with a vreg_1 register class)
// to lane masks (32 / 64-bit scalar registers). The pass assumes machine SSA
// form and a wave-level control flow graph.
//
// Before this pass, values that are semantically i1 and are defined and used
// within the same basic block are already represented as lane masks in scalar
// registers. However, values that cross basic blocks are always transferred
// between basic blocks in vreg_1 virtual registers and are lowered by this
// pass.
//
// The only instructions that use or define vreg_1 virtual registers are COPY,
// PHI, and IMPLICIT_DEF.
//
//===----------------------------------------------------------------------===//

#include "SILowerI1Copies.h"
#include "AMDGPU.h"
#include "llvm/CodeGen/GlobalISel/MIPatternMatch.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineIDFSSAUpdater.h"
#include "llvm/InitializePasses.h"

#define DEBUG_TYPE "si-i1-copies"

using namespace llvm;
using namespace MIPatternMatch;

static Register
insertUndefLaneMask(MachineBasicBlock *MBB, MachineRegisterInfo *MRI,
                    MachineRegisterInfo::VRegAttrs LaneMaskRegAttrs);

namespace {

class Vreg1LoweringHelper : public AMDGPU::PhiLoweringHelper {
public:
  Vreg1LoweringHelper(MachineFunction &MF, MachineDominatorTree &DT,
                      MachinePostDominatorTree &PDT);

private:
  DenseSet<Register> ConstrainRegs;

public:
  void markAsLaneMask(Register DstReg) const override;
  void getCandidatesForLowering(
      SmallVectorImpl<MachineInstr *> &Vreg1Phis) const override;
  void collectIncomingValuesFromPhi(
      const MachineInstr *MI,
      SmallVectorImpl<AMDGPU::Incoming> &Incomings) const override;
  void replaceDstReg(Register NewReg, Register OldReg,
                     MachineBasicBlock *MBB) override;
  void constrainAsLaneMask(AMDGPU::Incoming &In) override;

  bool lowerCopiesFromI1();
  bool lowerCopiesToI1();
  bool cleanConstrainRegs(bool Changed);
  bool isVreg1(Register Reg) const {
    return Reg.isVirtual() && MRI->getRegClass(Reg) == &AMDGPU::VReg_1RegClass;
  }
};

Vreg1LoweringHelper::Vreg1LoweringHelper(MachineFunction &MF,
                                         MachineDominatorTree &DT,
                                         MachinePostDominatorTree &PDT)
    : PhiLoweringHelper(MF, DT, PDT) {}

bool Vreg1LoweringHelper::cleanConstrainRegs(bool Changed) {
  assert(Changed || ConstrainRegs.empty());
  for (Register Reg : ConstrainRegs)
    MRI->constrainRegClass(Reg, TII->getRegisterInfo().getWaveMaskRegClass());
  ConstrainRegs.clear();

  return Changed;
}

} // end anonymous namespace

/// Return true if \p Latch -> \p Header is the only back-edge of a loop that
/// is left as a whole, so that EXEC is the same on every iteration at the
/// header and at the end of the latch.
///
/// This relies on the control flow being structurized: lanes can only leave a
/// loop at different times through SI_IF_BREAK/SI_LOOP on a back-edge, and a
/// divergent SI_IF/SI_ELSE region is closed by its SI_END_CF before any edge
/// leaves it. So if the only back-edge ends in a uniform branch, every exit,
/// including a uniform early exit, is taken by the whole wave, and EXEC at the
/// end of the latch is EXEC at the header.
static bool isExecInvariantBackEdge(const MachineBasicBlock &Latch,
                                    const MachineBasicBlock &Header,
                                    const MachineDominatorTree &DT,
                                    const SIInstrInfo &TII) {
  assert(Latch.isSuccessor(&Header) && "expected a CFG edge");
  return !TII.hasDivergentBranch(&Latch) &&
         all_of(Header.predecessors(),
                [&](const MachineBasicBlock *Pred) {
                  return Pred == &Latch || !DT.dominates(&Header, Pred);
                }) &&
         DT.dominates(&Header, &Latch);
}

namespace llvm {
namespace AMDGPU {

/// Helper class that determines the relationship between incoming values of a
/// phi in the control flow graph to determine where an incoming value can
/// simply be taken as a scalar lane mask as-is, and where it needs to be
/// merged with another, previously defined lane mask.
///
/// The approach is as follows:
///  - Determine all basic blocks which, starting from the incoming blocks,
///    a wave may reach before entering the def block (the block containing the
///    phi).
///  - If an incoming block has no predecessors in this set, we can take the
///    incoming value as a scalar lane mask as-is.
///  -- A special case of this is when the def block has a self-loop.
///  -- An edge from the def block to an incoming block does not count, since
///     it starts a new trip around a loop through the def block.
///  - Otherwise, the incoming value needs to be merged with a previously
///    defined lane mask.
///  - If there is a path into the set of reachable blocks that does _not_ go
///    through an incoming block where we can take the scalar lane mask as-is,
///    we need to invent an available value for the SSAUpdater. Choices are
///    0 and undef, with differing consequences for how to merge values etc.
///
/// TODO: We could use region analysis to quickly skip over SESE regions during
///       the traversal.
///
class PhiIncomingAnalysis {
  MachinePostDominatorTree &PDT;
  const SIInstrInfo *TII;

  // For each reachable basic block, whether it is a source in the induced
  // subgraph of the CFG.
  MapVector<MachineBasicBlock *, bool> ReachableMap;
  SmallVector<MachineBasicBlock *, 4> Stack;
  SmallVector<MachineBasicBlock *, 4> Predecessors;

public:
  PhiIncomingAnalysis(MachinePostDominatorTree &PDT, const SIInstrInfo *TII)
      : PDT(PDT), TII(TII) {}

  /// Returns whether \p MBB is a source in the induced subgraph of reachable
  /// blocks.
  bool isSource(MachineBasicBlock &MBB) const {
    return ReachableMap.find(&MBB)->second;
  }

  ArrayRef<MachineBasicBlock *> predecessors() const { return Predecessors; }

  void analyze(MachineBasicBlock &DefBlock,
               ArrayRef<AMDGPU::Incoming> Incomings) {
    assert(Stack.empty());
    ReachableMap.clear();
    Predecessors.clear();

    // Insert the def block first, so that it acts as an end point for the
    // traversal.
    ReachableMap.try_emplace(&DefBlock, false);

    for (auto Incoming : Incomings) {
      MachineBasicBlock *MBB = Incoming.Block;
      if (MBB == &DefBlock) {
        ReachableMap[&DefBlock] = true; // self-loop on DefBlock
        continue;
      }

      // If this block has a divergent terminator and the def block is its
      // post-dominator, the wave may first visit the other successors.
      if (TII->hasDivergentBranch(MBB) && PDT.dominates(&DefBlock, MBB))
        Stack.push_back(MBB);
    }

    while (!Stack.empty()) {
      MachineBasicBlock *MBB = Stack.pop_back_val();
      if (ReachableMap.try_emplace(MBB, false).second)
        append_range(Stack, MBB->successors());
    }

    // Insert remaining incoming blocks.
    for (auto Incoming : Incomings) {
      MachineBasicBlock *MBB = Incoming.Block;
      ReachableMap.try_emplace(MBB, false);
    }

    for (auto &[MBB, IsSource] : ReachableMap) {
      bool HaveReachablePred = false;
      for (MachineBasicBlock *Pred : MBB->predecessors()) {
        // An edge from the def block starts a new trip around a cycle through
        // the def block. Every lane that is active at the def block at the end
        // of that trip was active at the end of MBB, since MBB's terminator
        // cannot enable more lanes.
        if (Pred == &DefBlock) {
          assert(llvm::none_of(MBB->terminators(),
                               [](const MachineInstr &MI) {
                                 return MI.getOpcode() == AMDGPU::SI_ELSE;
                               }) &&
                 "SI_ELSE block in a cycle through the def block");
          continue;
        }
        if (ReachableMap.count(Pred)) {
          HaveReachablePred = true;
        } else {
          Stack.push_back(Pred);
        }
      }
      if (!HaveReachablePred)
        IsSource = true;
      if (HaveReachablePred) {
        for (MachineBasicBlock *UnreachablePred : Stack) {
          if (!llvm::is_contained(Predecessors, UnreachablePred))
            Predecessors.push_back(UnreachablePred);
        }
      }
      Stack.clear();
    }
  }
};

/// Helper class that detects loops which require us to lower an i1 COPY into
/// bitwise manipulation.
///
/// Unfortunately, we cannot use LoopInfo because LoopInfo does not distinguish
/// between loops with the same header. Consider this example:
///
///  A-+-+
///  | | |
///  B-+ |
///  |   |
///  C---+
///
/// A is the header of a loop containing A, B, and C as far as LoopInfo is
/// concerned. However, an i1 COPY in B that is used in C must be lowered to
/// bitwise operations to combine results from different loop iterations when
/// B has a divergent branch (since by default we will compile this code such
/// that threads in a wave are merged at the entry of C).
///
/// The following rule is implemented to determine whether bitwise operations
/// are required: use the bitwise lowering for a def in block B if a backward
/// edge to B is reachable without going through the nearest common
/// post-dominator of B and all uses of the def.
///
/// Back-edges of loops whose EXEC is the same on every iteration (see
/// isExecInvariantBackEdge) are not followed: all lanes run every iteration
/// and leave the loop together, so no lane can observe a value from an older
/// iteration.
///
/// TODO: This rule is conservative because it does not check whether the
///       relevant branches are actually divergent, apart from the case above.
///
/// The class is designed to cache the CFG traversal so that it can be re-used
/// for multiple defs within the same basic block.
///
/// TODO: We could use region analysis to quickly skip over SESE regions during
///       the traversal.
///
class LoopFinder {
  MachineDominatorTree &DT;
  MachinePostDominatorTree &PDT;
  const SIInstrInfo *TII;

  // All visited / reachable block, tagged by level (level 0 is the def block,
  // level 1 are all blocks reachable including but not going through the def
  // block's IPDOM, etc.).
  DenseMap<MachineBasicBlock *, unsigned> Visited;

  // Nearest common dominator of all visited blocks by level (level 0 is the
  // def block). Used for seeding the SSAUpdater.
  SmallVector<MachineBasicBlock *, 4> CommonDominators;

  // Post-dominator of all visited blocks.
  MachineBasicBlock *VisitedPostDom = nullptr;

  // Level at which a loop was found: 0 is not possible; 1 = a backward edge is
  // reachable without going through the IPDOM of the def block (if the IPDOM
  // itself has an edge to the def block, the loop level is 2), etc.
  unsigned FoundLoopLevel = ~0u;

  MachineBasicBlock *DefBlock = nullptr;
  SmallVector<MachineBasicBlock *, 4> Stack;
  SmallVector<MachineBasicBlock *, 4> NextLevel;

public:
  LoopFinder(MachineDominatorTree &DT, MachinePostDominatorTree &PDT,
             const SIInstrInfo *TII)
      : DT(DT), PDT(PDT), TII(TII) {}

  void initialize(MachineBasicBlock &MBB) {
    Visited.clear();
    CommonDominators.clear();
    Stack.clear();
    NextLevel.clear();
    VisitedPostDom = nullptr;
    FoundLoopLevel = ~0u;

    DefBlock = &MBB;
  }

  /// Check whether a backward edge can be reached without going through the
  /// given \p PostDom of the def block.
  ///
  /// Return the level of \p PostDom if a loop was found, or 0 otherwise.
  unsigned findLoop(MachineBasicBlock *PostDom) {
    MachineDomTreeNode *PDNode = PDT.getNode(DefBlock);

    if (!VisitedPostDom)
      advanceLevel();

    unsigned Level = 0;
    while (PDNode->getBlock() != PostDom) {
      if (PDNode->getBlock() == VisitedPostDom)
        advanceLevel();
      PDNode = PDNode->getIDom();
      Level++;
      if (FoundLoopLevel == Level)
        return Level;
    }

    return 0;
  }

  /// Add undef values dominating the loop and the optionally given additional
  /// blocks, so that the SSA updater doesn't have to search all the way to the
  /// function entry.
  void addLoopEntries(unsigned LoopLevel, MachineIDFSSAUpdater &SSAUpdater,
                      MachineRegisterInfo &MRI,
                      MachineRegisterInfo::VRegAttrs LaneMaskRegAttrs,
                      ArrayRef<AMDGPU::Incoming> Incomings = {}) {
    assert(LoopLevel < CommonDominators.size());

    MachineBasicBlock *Dom = CommonDominators[LoopLevel];
    for (auto &Incoming : Incomings)
      Dom = DT.findNearestCommonDominator(Dom, Incoming.Block);

    if (!inLoopLevel(*Dom, LoopLevel, Incomings)) {
      SSAUpdater.addAvailableValue(
          Dom, insertUndefLaneMask(Dom, &MRI, LaneMaskRegAttrs));
    } else {
      // The dominator is part of the loop or the given blocks, so add the
      // undef value to unreachable predecessors instead.
      for (MachineBasicBlock *Pred : Dom->predecessors()) {
        if (!inLoopLevel(*Pred, LoopLevel, Incomings))
          SSAUpdater.addAvailableValue(
              Pred, insertUndefLaneMask(Pred, &MRI, LaneMaskRegAttrs));
      }
    }
  }

private:
  bool inLoopLevel(MachineBasicBlock &MBB, unsigned LoopLevel,
                   ArrayRef<AMDGPU::Incoming> Incomings) const {
    auto DomIt = Visited.find(&MBB);
    if (DomIt != Visited.end() && DomIt->second <= LoopLevel)
      return true;

    for (auto &Incoming : Incomings)
      if (Incoming.Block == &MBB)
        return true;

    return false;
  }

  void advanceLevel() {
    MachineBasicBlock *VisitedDom;

    if (!VisitedPostDom) {
      VisitedPostDom = DefBlock;
      VisitedDom = DefBlock;
      Stack.push_back(DefBlock);
    } else {
      VisitedPostDom = PDT.getNode(VisitedPostDom)->getIDom()->getBlock();
      VisitedDom = CommonDominators.back();

      for (unsigned i = 0; i < NextLevel.size();) {
        if (PDT.dominates(VisitedPostDom, NextLevel[i])) {
          Stack.push_back(NextLevel[i]);

          NextLevel[i] = NextLevel.back();
          NextLevel.pop_back();
        } else {
          i++;
        }
      }
    }

    unsigned Level = CommonDominators.size();
    while (!Stack.empty()) {
      MachineBasicBlock *MBB = Stack.pop_back_val();
      if (!PDT.dominates(VisitedPostDom, MBB))
        NextLevel.push_back(MBB);

      Visited[MBB] = Level;
      VisitedDom = DT.findNearestCommonDominator(VisitedDom, MBB);

      for (MachineBasicBlock *Succ : MBB->successors()) {
        if (isExecInvariantBackEdge(*MBB, *Succ, DT, *TII))
          continue;

        if (Succ == DefBlock) {
          if (MBB == VisitedPostDom)
            FoundLoopLevel = std::min(FoundLoopLevel, Level + 1);
          else
            FoundLoopLevel = std::min(FoundLoopLevel, Level);
          continue;
        }

        if (Visited.try_emplace(Succ, ~0u).second) {
          if (MBB == VisitedPostDom)
            NextLevel.push_back(Succ);
          else
            Stack.push_back(Succ);
        }
      }
    }

    CommonDominators.push_back(VisitedDom);
  }
};

} // namespace AMDGPU
} // namespace llvm

Register llvm::AMDGPU::createLaneMaskReg(
    MachineRegisterInfo *MRI, MachineRegisterInfo::VRegAttrs LaneMaskRegAttrs) {
  return MRI->createVirtualRegister(LaneMaskRegAttrs);
}

static Register
insertUndefLaneMask(MachineBasicBlock *MBB, MachineRegisterInfo *MRI,
                    MachineRegisterInfo::VRegAttrs LaneMaskRegAttrs) {
  MachineFunction &MF = *MBB->getParent();
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo *TII = ST.getInstrInfo();
  Register UndefReg = AMDGPU::createLaneMaskReg(MRI, LaneMaskRegAttrs);
  BuildMI(*MBB, MBB->getFirstTerminator(), {}, TII->get(AMDGPU::IMPLICIT_DEF),
          UndefReg);
  return UndefReg;
}

#ifndef NDEBUG
static bool isVRegCompatibleReg(const SIRegisterInfo &TRI,
                                const MachineRegisterInfo &MRI,
                                Register Reg) {
  unsigned Size = TRI.getRegSizeInBits(Reg, MRI);
  return Size == 1 || Size == 32;
}
#endif

bool Vreg1LoweringHelper::lowerCopiesFromI1() {
  bool Changed = false;
  SmallVector<MachineInstr *, 4> DeadCopies;

  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (MI.getOpcode() != AMDGPU::COPY)
        continue;

      Register DstReg = MI.getOperand(0).getReg();
      Register SrcReg = MI.getOperand(1).getReg();
      if (!isVreg1(SrcReg))
        continue;

      if (isLaneMaskReg(DstReg) || isVreg1(DstReg))
        continue;

      Changed = true;

      // Copy into a 32-bit vector register.
      LLVM_DEBUG(dbgs() << "Lower copy from i1: " << MI);
      const DebugLoc &DL = MI.getDebugLoc();

      assert(isVRegCompatibleReg(TII->getRegisterInfo(), *MRI, DstReg));
      assert(!MI.getOperand(0).getSubReg());

      ConstrainRegs.insert(SrcReg);
      BuildMI(MBB, MI, DL, TII->get(AMDGPU::V_CNDMASK_B32_e64), DstReg)
          .addImm(0)
          .addImm(0)
          .addImm(0)
          .addImm(-1)
          .addReg(SrcReg);
      DeadCopies.push_back(&MI);
    }

    for (MachineInstr *MI : DeadCopies)
      MI->eraseFromParent();
    DeadCopies.clear();
  }
  return Changed;
}

AMDGPU::PhiLoweringHelper::PhiLoweringHelper(MachineFunction &MF,
                                             MachineDominatorTree &DT,
                                             MachinePostDominatorTree &PDT)
    : MF(MF), DT(DT), PDT(PDT), ST(&MF.getSubtarget<GCNSubtarget>()),
      LMC(&AMDGPU::LaneMaskConstants::get(*ST)) {
  MRI = &MF.getRegInfo();

  TII = ST->getInstrInfo();
}

void AMDGPU::PhiLoweringHelper::mergeIncomingLaneMasks(
    Register DstReg, MachineBasicBlock &MBB,
    SmallVectorImpl<Incoming> &Incomings, MachineIDFSSAUpdater &SSAUpdater,
    LoopFinder &LF, PhiIncomingAnalysis &PIA) {
  LF.initialize(MBB);

  // Sort the incomings such that incoming values that dominate other incoming
  // values are sorted earlier. This allows us to do some amount of on-the-fly
  // constant folding.
  // Incoming with smaller DFSNumIn goes first, DFSNumIn is 0 for entry block.
  llvm::sort(Incomings, [this](Incoming LHS, Incoming RHS) {
    return DT.getNode(LHS.Block)->getDFSNumIn() <
           DT.getNode(RHS.Block)->getDFSNumIn();
  });

  // Values in a loop that are observed outside the loop receive a simple but
  // conservatively correct treatment.
  SmallVector<MachineBasicBlock *, 4> DomBlocks = {&MBB};
  for (MachineInstr &Use : MRI->use_nodbg_instructions(DstReg))
    DomBlocks.push_back(Use.getParent());

  MachineBasicBlock *PostDomBound = PDT.findNearestCommonDominator(DomBlocks);

  // FIXME: This fails to find irreducible cycles. If we have a def (other
  // than a constant) in a pair of blocks that end up looping back to each
  // other, it will be mishandle. Due to structurization this shouldn't occur
  // in practice.
  unsigned FoundLoopLevel = LF.findLoop(PostDomBound);

  SSAUpdater.addUseBlock(&MBB);

  if (FoundLoopLevel) {
    LF.addLoopEntries(FoundLoopLevel, SSAUpdater, *MRI, LaneMaskRegAttrs,
                      Incomings);

    for (auto &Incoming : Incomings) {
      SSAUpdater.addUseBlock(Incoming.Block);
      Incoming.UpdatedReg = createLaneMaskReg(MRI, LaneMaskRegAttrs);
      SSAUpdater.addAvailableValue(Incoming.Block, Incoming.UpdatedReg);
    }

    SSAUpdater.calculate();

    for (auto &Incoming : Incomings) {
      MachineBasicBlock &IMBB = *Incoming.Block;
      buildMergeLaneMasksAtEnd(IMBB, Incoming.UpdatedReg,
                               SSAUpdater.getValueInMiddleOfBlock(&IMBB),
                               Incoming.Reg);
    }
  } else {
    // The value is not observed from outside a loop. Use a more accurate
    // lowering.
    PIA.analyze(MBB, Incomings);

    for (MachineBasicBlock *PredMBB : PIA.predecessors())
      SSAUpdater.addAvailableValue(
          PredMBB, insertUndefLaneMask(PredMBB, MRI, LaneMaskRegAttrs));

    for (auto &Incoming : Incomings) {
      MachineBasicBlock &IMBB = *Incoming.Block;
      if (PIA.isSource(IMBB)) {
        constrainAsLaneMask(Incoming);
        SSAUpdater.addAvailableValue(&IMBB, Incoming.Reg);
      } else {
        SSAUpdater.addUseBlock(&IMBB);
        Incoming.UpdatedReg = createLaneMaskReg(MRI, LaneMaskRegAttrs);
        SSAUpdater.addAvailableValue(&IMBB, Incoming.UpdatedReg);
      }
    }

    SSAUpdater.calculate();

    for (auto &Incoming : Incomings) {
      if (!Incoming.UpdatedReg.isValid())
        continue;

      MachineBasicBlock &IMBB = *Incoming.Block;
      buildMergeLaneMasksAtEnd(IMBB, Incoming.UpdatedReg,
                               SSAUpdater.getValueInMiddleOfBlock(&IMBB),
                               Incoming.Reg);
    }
  }
}

bool AMDGPU::PhiLoweringHelper::lowerPhis() {
  SmallVector<MachineInstr *, 4> Vreg1Phis;
  SmallVector<Incoming, 4> Incomings;

  getCandidatesForLowering(Vreg1Phis);
  if (Vreg1Phis.empty())
    return false;

  LoopFinder LF(DT, PDT, TII);
  PhiIncomingAnalysis PIA(PDT, TII);

  DT.updateDFSNumbers();
  for (MachineInstr *MI : Vreg1Phis) {
    MachineBasicBlock &MBB = *MI->getParent();
    LLVM_DEBUG(dbgs() << "Lower PHI: " << *MI);

    Register DstReg = MI->getOperand(0).getReg();
    markAsLaneMask(DstReg);
    initializeLaneMaskRegisterAttributes(DstReg);

    collectIncomingValuesFromPhi(MI, Incomings);

#ifndef NDEBUG
    PhiRegisters.insert(DstReg);
#endif

    MachineIDFSSAUpdater SSAUpdater(DT, MF, DstReg);
    mergeIncomingLaneMasks(DstReg, MBB, Incomings, SSAUpdater, LF, PIA);

    Register NewReg = SSAUpdater.getValueInMiddleOfBlock(&MBB);
    replaceDstReg(NewReg, DstReg, &MBB);
    MI->eraseFromParent();

    Incomings.clear();
  }
  return true;
}

bool Vreg1LoweringHelper::lowerCopiesToI1() {
  bool Changed = false;
  AMDGPU::LoopFinder LF(DT, PDT, TII);
  SmallVector<MachineInstr *, 4> DeadCopies;

  for (MachineBasicBlock &MBB : MF) {
    LF.initialize(MBB);

    for (MachineInstr &MI : MBB) {
      if (MI.getOpcode() != AMDGPU::IMPLICIT_DEF &&
          MI.getOpcode() != AMDGPU::COPY)
        continue;

      Register DstReg = MI.getOperand(0).getReg();
      if (!isVreg1(DstReg))
        continue;

      Changed = true;

      if (MRI->use_empty(DstReg)) {
        DeadCopies.push_back(&MI);
        continue;
      }

      LLVM_DEBUG(dbgs() << "Lower Other: " << MI);

      markAsLaneMask(DstReg);
      initializeLaneMaskRegisterAttributes(DstReg);

      if (MI.getOpcode() == AMDGPU::IMPLICIT_DEF)
        continue;

      const DebugLoc &DL = MI.getDebugLoc();
      Register SrcReg = MI.getOperand(1).getReg();
      assert(!MI.getOperand(1).getSubReg());

      if (!SrcReg.isVirtual() || (!isLaneMaskReg(SrcReg) && !isVreg1(SrcReg))) {
        assert(TII->getRegisterInfo().getRegSizeInBits(SrcReg, *MRI) == 32);
        Register TmpReg = AMDGPU::createLaneMaskReg(MRI, LaneMaskRegAttrs);
        BuildMI(MBB, MI, DL, TII->get(AMDGPU::V_CMP_NE_U32_e64), TmpReg)
            .addReg(SrcReg)
            .addImm(0);
        MI.getOperand(1).setReg(TmpReg);
        SrcReg = TmpReg;
      } else {
        // SrcReg needs to be live beyond copy.
        MI.getOperand(1).setIsKill(false);
      }

      // Defs in a loop that are observed outside the loop must be transformed
      // into appropriate bit manipulation.
      std::vector<MachineBasicBlock *> DomBlocks = {&MBB};
      for (MachineInstr &Use : MRI->use_nodbg_instructions(DstReg))
        DomBlocks.push_back(Use.getParent());

      MachineBasicBlock *PostDomBound =
          PDT.findNearestCommonDominator(DomBlocks);
      unsigned FoundLoopLevel = LF.findLoop(PostDomBound);
      if (FoundLoopLevel) {
        MachineIDFSSAUpdater SSAUpdater(DT, MF, DstReg);
        SSAUpdater.addUseBlock(&MBB);
        SSAUpdater.addAvailableValue(&MBB, DstReg);
        LF.addLoopEntries(FoundLoopLevel, SSAUpdater, *MRI, LaneMaskRegAttrs);

        SSAUpdater.calculate();
        buildMergeLaneMasks(MBB, MI, DL, DstReg,
                            SSAUpdater.getValueInMiddleOfBlock(&MBB), SrcReg);
        DeadCopies.push_back(&MI);
      }
    }

    for (MachineInstr *MI : DeadCopies)
      MI->eraseFromParent();
    DeadCopies.clear();
  }
  return Changed;
}

bool AMDGPU::PhiLoweringHelper::isConstantLaneMask(Register Reg,
                                                   bool &Val) const {
  const MachineInstr *MI = nullptr;
  for (;;) {
    MI = MRI->getVRegDef(Reg);
    if (!MI)
      return false;

    if (!MI->isCopy())
      break;

    const MachineOperand &Src = MI->getOperand(1);
    if (!Src.isReg() || Src.getSubReg() || !Src.getReg().isVirtual())
      return false;
    Reg = Src.getReg();
  }

  // Undef is 0: inactive bits in a merge are don't-care.
  if (mi_match(Reg, *MRI, m_GImplicitDef()) ||
      MI->getOpcode() == TargetOpcode::IMPLICIT_DEF) {
    Val = false;
    return true;
  }

  // i1 true sexts to -1, i.e. a full lane mask, not integer 1.
  int64_t Imm;
  if (!mi_match(Reg, *MRI, m_ICst(Imm))) {
    if (MI->getOpcode() != LMC->MovOpc || !MI->getOperand(1).isImm())
      return false;
    Imm = MI->getOperand(1).getImm();
  }

  if (Imm == 0) {
    Val = false;
    return true;
  }
  if (Imm == -1) {
    Val = true;
    return true;
  }

  return false;
}

static void instrDefsUsesSCC(const MachineInstr &MI, bool &Def, bool &Use) {
  Def = false;
  Use = false;

  for (const MachineOperand &MO : MI.operands()) {
    if (MO.isReg() && MO.getReg() == AMDGPU::SCC) {
      if (MO.isUse())
        Use = true;
      else
        Def = true;
    }
  }
}

/// Return a point at the end of the given \p MBB to insert SALU instructions
/// for lane mask calculation. Take terminators and SCC into account.
MachineBasicBlock::iterator
AMDGPU::PhiLoweringHelper::getSaluInsertionAtEnd(MachineBasicBlock &MBB) const {
  auto InsertionPt = MBB.getFirstTerminator();
  bool TerminatorsUseSCC = false;
  for (auto I = InsertionPt, E = MBB.end(); I != E; ++I) {
    bool DefsSCC;
    instrDefsUsesSCC(*I, DefsSCC, TerminatorsUseSCC);
    if (TerminatorsUseSCC || DefsSCC)
      break;
  }

  if (!TerminatorsUseSCC)
    return InsertionPt;

  while (InsertionPt != MBB.begin()) {
    InsertionPt--;

    bool DefSCC, UseSCC;
    instrDefsUsesSCC(*InsertionPt, DefSCC, UseSCC);
    if (DefSCC)
      return InsertionPt;
  }

  // We should have at least seen an IMPLICIT_DEF or COPY
  llvm_unreachable("SCC used by terminator but no def in block");
}

/// Build a lane mask merge at the end of \p MBB. Normally this is inserted at
/// getSaluInsertionAtEnd, but if the terminators use SCC then one of the input
/// lane masks might only be defined after the last SCC def. If so,
/// rematerialize it if it is a constant, otherwise insert the merge just
/// before the terminators and save and restore SCC around it.
void AMDGPU::PhiLoweringHelper::buildMergeLaneMasksAtEnd(MachineBasicBlock &MBB,
                                                         Register DstReg,
                                                         Register PrevReg,
                                                         Register CurReg) {
  MachineBasicBlock::iterator I = getSaluInsertionAtEnd(MBB);
  MachineBasicBlock::iterator FirstTerm = MBB.getFirstTerminator();
  SmallVector<MachineInstr *, 2> RematDefs;
  bool NeedSaveSCC = false;
  auto MakeAvailable = [&](Register &Reg) {
    MachineInstr *Def = MRI->getUniqueVRegDef(Reg);
    if (!Def || Def->getParent() != &MBB ||
        llvm::none_of(make_range(I, FirstTerm),
                      [&](const MachineInstr &MI) { return &MI == Def; }))
      return;
    bool Val;
    if (!isConstantLaneMask(Reg, Val)) {
      NeedSaveSCC = true;
      return;
    }
    Register NewReg = createLaneMaskReg(MRI, LaneMaskRegAttrs);
    if (Def->isImplicitDef())
      BuildMI(MBB, I, {}, TII->get(AMDGPU::IMPLICIT_DEF), NewReg);
    else
      BuildMI(MBB, I, {}, TII->get(LMC->MovOpc), NewReg).addImm(Val ? -1 : 0);
    RematDefs.push_back(MRI->getVRegDef(NewReg));
    Reg = NewReg;
  };
  MakeAvailable(PrevReg);
  MakeAvailable(CurReg);

  if (NeedSaveSCC) {
    Register SavedSCC = MRI->createVirtualRegister(&AMDGPU::SReg_32RegClass);
    BuildMI(MBB, FirstTerm, {}, TII->get(AMDGPU::S_CSELECT_B32), SavedSCC)
        .addImm(-1)
        .addImm(0);
    buildMergeLaneMasks(MBB, FirstTerm, {}, DstReg, PrevReg, CurReg);
    BuildMI(MBB, FirstTerm, {}, TII->get(AMDGPU::S_CMP_LG_U32))
        .addReg(SavedSCC)
        .addImm(0);
  } else {
    buildMergeLaneMasks(MBB, I, {}, DstReg, PrevReg, CurReg);
  }

  // The merge may not have needed the rematerialized constants.
  for (MachineInstr *MI : RematDefs)
    if (MRI->use_nodbg_empty(MI->getOperand(0).getReg()))
      MI->eraseFromParent();
}

// VReg_1 -> SReg_32 or SReg_64
void Vreg1LoweringHelper::markAsLaneMask(Register DstReg) const {
  MRI->setRegClass(DstReg, ST->getBoolRC());
}

void Vreg1LoweringHelper::getCandidatesForLowering(
    SmallVectorImpl<MachineInstr *> &Vreg1Phis) const {
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB.phis()) {
      if (isVreg1(MI.getOperand(0).getReg()))
        Vreg1Phis.push_back(&MI);
    }
  }
}

void Vreg1LoweringHelper::collectIncomingValuesFromPhi(
    const MachineInstr *MI,
    SmallVectorImpl<AMDGPU::Incoming> &Incomings) const {
  for (unsigned i = 1; i < MI->getNumOperands(); i += 2) {
    assert(i + 1 < MI->getNumOperands());
    Register IncomingReg = MI->getOperand(i).getReg();
    MachineBasicBlock *IncomingMBB = MI->getOperand(i + 1).getMBB();
    MachineInstr *IncomingDef = MRI->getVRegDef(IncomingReg);

    if (IncomingDef->getOpcode() == AMDGPU::COPY) {
      IncomingReg = IncomingDef->getOperand(1).getReg();
      assert(isLaneMaskReg(IncomingReg) || isVreg1(IncomingReg));
      assert(!IncomingDef->getOperand(1).getSubReg());
    } else if (IncomingDef->getOpcode() == AMDGPU::IMPLICIT_DEF) {
      continue;
    } else {
      assert(IncomingDef->isPHI() || PhiRegisters.count(IncomingReg));
    }

    Incomings.emplace_back(IncomingReg, IncomingMBB, Register());
  }
}

void Vreg1LoweringHelper::replaceDstReg(Register NewReg, Register OldReg,
                                        MachineBasicBlock *MBB) {
  MRI->replaceRegWith(NewReg, OldReg);
}

Register AMDGPU::PhiLoweringHelper::constrainOrCopyToLaneMask(Register Reg) {
  // Physregs (like VCC) and SDAG vreg_1 (no LLT) need no extra COPY.
  if (!Reg.isVirtual() || !MRI->getType(Reg).isValid())
    return Reg;
  // Already constrained to a wave-sized SGPR.
  if (MRI->getRegClassOrNull(Reg) && isLaneMaskReg(Reg))
    return Reg;

  Register LaneMask = AMDGPU::createLaneMaskReg(MRI, LaneMaskRegAttrs);
  MachineInstr *Def = MRI->getVRegDef(Reg);
  MachineBasicBlock *MBB = Def->getParent();
  BuildMI(*MBB, MBB->SkipPHIsAndLabels(std::next(Def->getIterator())),
          Def->getDebugLoc(), TII->get(AMDGPU::COPY), LaneMask)
      .addReg(Reg);
  return LaneMask;
}

void AMDGPU::PhiLoweringHelper::buildMergeLaneMasks(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator I, const DebugLoc &DL,
    Register DstReg, Register PrevReg, Register CurReg) {
  bool PrevVal = false;
  bool PrevConstant = isConstantLaneMask(PrevReg, PrevVal);
  bool CurVal = false;
  bool CurConstant = isConstantLaneMask(CurReg, CurVal);

  if (PrevConstant && CurConstant) {
    if (PrevVal == CurVal) {
      // G_CONSTANT i1 true is a 1-bit 1; materialize a wave-sized mask.
      if (MRI->getRegClassOrNull(CurReg)) {
        BuildMI(MBB, I, DL, TII->get(AMDGPU::COPY), DstReg).addReg(CurReg);
      } else {
        BuildMI(MBB, I, DL, TII->get(LMC->MovOpc), DstReg)
            .addImm(CurVal ? -1 : 0);
      }
    } else if (CurVal) {
      // COPY of EXEC coalesces on the SDAG path. GISel cannot select COPY from
      // a physreg into a generic s1, so materialize with S_MOV there.
      unsigned Opc = MRI->getType(DstReg).isValid()
                         ? LMC->MovOpc
                         : static_cast<unsigned>(AMDGPU::COPY);
      BuildMI(MBB, I, DL, TII->get(Opc), DstReg).addReg(LMC->ExecReg);
    } else {
      BuildMI(MBB, I, DL, TII->get(LMC->XorOpc), DstReg)
          .addReg(LMC->ExecReg)
          .addImm(-1)
          .setOperandDead(3);
    }
    return;
  }

  if (!PrevConstant)
    PrevReg = constrainOrCopyToLaneMask(PrevReg);
  if (!CurConstant)
    CurReg = constrainOrCopyToLaneMask(CurReg);

  Register PrevMaskedReg;
  Register CurMaskedReg;
  if (!PrevConstant) {
    if (CurConstant && CurVal) {
      PrevMaskedReg = PrevReg;
    } else {
      PrevMaskedReg = AMDGPU::createLaneMaskReg(MRI, LaneMaskRegAttrs);
      BuildMI(MBB, I, DL, TII->get(LMC->AndN2Opc), PrevMaskedReg)
          .addReg(PrevReg)
          .addReg(LMC->ExecReg)
          .setOperandDead(3);
    }
  }
  if (!CurConstant) {
    // TODO: check whether CurReg is already masked by EXEC
    if (PrevConstant && PrevVal) {
      CurMaskedReg = CurReg;
    } else {
      CurMaskedReg = AMDGPU::createLaneMaskReg(MRI, LaneMaskRegAttrs);
      BuildMI(MBB, I, DL, TII->get(LMC->AndOpc), CurMaskedReg)
          .addReg(CurReg)
          .addReg(LMC->ExecReg)
          .setOperandDead(3);
    }
  }

  if (PrevConstant && !PrevVal) {
    BuildMI(MBB, I, DL, TII->get(AMDGPU::COPY), DstReg)
        .addReg(CurMaskedReg);
  } else if (CurConstant && !CurVal) {
    BuildMI(MBB, I, DL, TII->get(AMDGPU::COPY), DstReg)
        .addReg(PrevMaskedReg);
  } else if (PrevConstant && PrevVal) {
    BuildMI(MBB, I, DL, TII->get(LMC->OrN2Opc), DstReg)
        .addReg(CurMaskedReg)
        .addReg(LMC->ExecReg)
        .setOperandDead(3);
  } else {
    BuildMI(MBB, I, DL, TII->get(LMC->OrOpc), DstReg)
        .addReg(PrevMaskedReg)
        .addReg(CurMaskedReg ? CurMaskedReg : LMC->ExecReg)
        .setOperandDead(3);
  }
}

void Vreg1LoweringHelper::constrainAsLaneMask(AMDGPU::Incoming &In) {}

/// Lower all instructions that def or use vreg_1 registers.
///
/// In a first pass, we lower COPYs from vreg_1 to vector registers, as can
/// occur around inline assembly. We do this first, before vreg_1 registers
/// are changed to scalar mask registers.
///
/// Then we lower all defs of vreg_1 registers. Phi nodes are lowered before
/// all others, because phi lowering looks through copies and can therefore
/// often make copy lowering unnecessary.
static bool runFixI1Copies(MachineFunction &MF, MachineDominatorTree &MDT,
                           MachinePostDominatorTree &MPDT) {
  // Only need to run this in SelectionDAG path.
  if (MF.getProperties().hasSelected())
    return false;

  Vreg1LoweringHelper Helper(MF, MDT, MPDT);
  bool Changed = false;
  Changed |= Helper.lowerCopiesFromI1();
  Changed |= Helper.lowerPhis();
  Changed |= Helper.lowerCopiesToI1();
  return Helper.cleanConstrainRegs(Changed);
}

PreservedAnalyses
SILowerI1CopiesPass::run(MachineFunction &MF,
                         MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  MachineDominatorTree &MDT = MFAM.getResult<MachineDominatorTreeAnalysis>(MF);
  MachinePostDominatorTree &MPDT =
      MFAM.getResult<MachinePostDominatorTreeAnalysis>(MF);
  bool Changed = runFixI1Copies(MF, MDT, MPDT);
  if (!Changed)
    return PreservedAnalyses::all();

  // TODO: Probably preserves most.
  return getMachineFunctionPassPreservedAnalyses().preserveSet<CFGAnalyses>();
}

class SILowerI1CopiesLegacy : public MachineFunctionPass {
public:
  static char ID;

  SILowerI1CopiesLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override { return "SI Lower i1 Copies"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    AU.addRequired<MachineDominatorTreeWrapperPass>();
    AU.addRequired<MachinePostDominatorTreeWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setIsSSA();
  }
};

bool SILowerI1CopiesLegacy::runOnMachineFunction(MachineFunction &MF) {
  MachineDominatorTree &MDT =
      getAnalysis<MachineDominatorTreeWrapperPass>().getDomTree();
  MachinePostDominatorTree &MPDT =
      getAnalysis<MachinePostDominatorTreeWrapperPass>().getPostDomTree();
  return runFixI1Copies(MF, MDT, MPDT);
}

INITIALIZE_PASS_BEGIN(SILowerI1CopiesLegacy, DEBUG_TYPE, "SI Lower i1 Copies",
                      false, false)
INITIALIZE_PASS_DEPENDENCY(MachineDominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachinePostDominatorTreeWrapperPass)
INITIALIZE_PASS_END(SILowerI1CopiesLegacy, DEBUG_TYPE, "SI Lower i1 Copies",
                    false, false)

char SILowerI1CopiesLegacy::ID = 0;

char &llvm::SILowerI1CopiesLegacyID = SILowerI1CopiesLegacy::ID;

FunctionPass *llvm::createSILowerI1CopiesLegacyPass() {
  return new SILowerI1CopiesLegacy();
}
