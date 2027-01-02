//===- AMDGPUBreakLoadClusterDeps.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// Post-RA pass that breaks false (WAR/WAW) anti-dependencies on the address
/// computation feeding clusterable memory loads, so that the downstream post-RA
/// load-clustering scheduler can issue the loads as a cluster and expose more
/// memory-level parallelism.
///
/// Register allocation may pack the per-subreg index/address computation of
/// several adjacent loads into a small set of registers (e.g. funneling every
/// extracted index through a single scratch VGPR, or reusing one address
/// register pair across two loads). Those reuses are anti-dependencies: they
/// serialize the address chains and pin the loads apart even though the loads
/// are semantically independent. The post-RA MachineScheduler's load-cluster
/// mutation cannot rename registers, so it cannot undo them.
///
/// For example, register allocation might funnel two independent address chains
/// through v0:
///
///     v0 = v_lshlrev_b32 2, v2      ; address for load A
///     v3 = global_load_dword v[0:1]
///     v0 = v_lshlrev_b32 2, v4      ; address for load B, reuses v0
///     v5 = global_load_dword v[0:1]
///
/// The second `v0 =` cannot run until load A has read v0, so the two loads stay
/// serialized. This pass renames load B's chain to a free register:
///
///     v0 = v_lshlrev_b32 2, v2      ; address for load A
///     v6 = v_lshlrev_b32 2, v4      ; address for load B, renamed
///     v3 = global_load_dword v[0:1]
///     v5 = global_load_dword v[6:7]
///
/// leaving the two loads independent so the load-cluster scheduler can issue
/// them as a burst.
///
/// This pass renames the reused registers on those address chains to free
/// registers scavenged from the function, bounded by the VGPR budget of the
/// current occupancy so it never spends registers that would drop the number of
/// concurrent waves. It performs no rescheduling itself: once the false
/// dependencies are gone the existing load-cluster scheduler does the reorder.
//===----------------------------------------------------------------------===//

#include "AMDGPUBreakLoadClusterDeps.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "MCTargetDesc/AMDGPUMCTargetDesc.h"
#include "SIMachineFunctionInfo.h"
#include "SIRegisterInfo.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterScavenging.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"

#include <algorithm>
#include <tuple>
#include <utility>
#include <vector>

using namespace llvm;

#define DEBUG_TYPE "amdgpu-break-load-cluster-deps"

// Register sets are BitVectors over register units, holding only the units of
// VGPRs.  Register units keep the 16-bit halves of a VGPR apart, so a write to
// one half is never mistaken for a write to the other.

namespace {

/// Target-independent-of-pass-manager implementation.
class AMDGPUBreakLoadClusterDepsImpl {
  const GCNSubtarget *ST = nullptr;
  const SIRegisterInfo *TRI = nullptr;
  const SIInstrInfo *TII = nullptr;
  MachineRegisterInfo *MRI = nullptr;
  unsigned OccupancyBudget;
  // Number of register units; the size of every register-set BitVector below.
  unsigned NumRegUnits = 0;

  // True if any unit set in \p A is not set in \p B (i.e. A \ B is
  // non-empty).
  static bool anySubregsOutside(const BitVector &A, const BitVector &B) {
    BitVector Tmp = A;
    Tmp.reset(B);
    return Tmp.any();
  }

  BitVector getVGPRUnits(Register Reg) const;
  // A register containing register unit \p Unit.
  MCRegister getUnitRoot(unsigned Unit) const {
    return *MCRegUnitRootIterator(static_cast<MCRegUnit>(Unit), TRI);
  }
  std::vector<std::vector<MachineInstr *>>
  getVecClusters(MachineBasicBlock &MBB);
  std::pair<BitVector, BitVector>
  getClusterConflicts(ArrayRef<MachineInstr *> ClusterLoads, unsigned LoadIdx,
                      BitVector &EarlierLoadRegs);
  std::pair<BitVector, BitVector> getUsesAndDefsFor(MachineInstr &MI) const;
  Register promoteToSuperRegister(MachineInstr &MI, Register SubReg, bool Defs,
                                  bool Uses);
  Register renameRegister(Register FromReg, Register ToReg, Register RenameReg);
  bool findReplaceRegisterOperand(MachineInstr &MI, unsigned OpNum,
                                  const BitVector &BannedRegs,
                                  bool MIMustBeKiller = false,
                                  ArrayRef<MachineInstr *> EarlierLoads = {});

  // The VGPR destination of a VMEM load is `vdst` (FLAT/global/scratch) or
  // `vdata` (MUBUF/MTBUF).  Return its operand index, or -1 if there is none.
  static int getLoadDestIdx(const MachineInstr &MI) {
    int Idx = AMDGPU::getNamedOperandIdx(MI.getOpcode(), AMDGPU::OpName::vdst);
    if (Idx == -1)
      Idx = AMDGPU::getNamedOperandIdx(MI.getOpcode(), AMDGPU::OpName::vdata);
    return Idx;
  }

  bool isVGPRLoad(MachineInstr &MI) const {
    // Exclude image (MIMG/VIMAGE/VSAMPLE) loads.  Their address operands are
    // per-coordinate VGPRs, not the reused address chain this pass targets, and
    // renaming them fights GCNNSAReassign, which deliberately picks the NSA
    // address-register layout (renaming forces the larger NSA encoding).
    if (!SIInstrInfo::isVMEM(MI) || SIInstrInfo::isImage(MI) || !MI.mayLoad())
      return false;

    // The data operand must be a real definition, i.e. a loaded/returned value.
    // This drops value-less atomics (e.g. a no-return cmpxchg/atomicrmw), whose
    // `vdata` is an input use rather than a result -- there is no loaded value
    // to cluster around, so renaming their address chain buys nothing.
    int DstIdx = getLoadDestIdx(MI);
    return DstIdx != -1 && MI.getOperand(DstIdx).isReg() &&
           MI.getOperand(DstIdx).isDef() &&
           TRI->isVGPR(*MRI, MI.getOperand(DstIdx).getReg());
  }

public:
  bool run(MachineFunction &MF);
  bool runOnMachineBasicBlock(MachineBasicBlock &MBB);
};

/// Legacy-PM wrapper.
class AMDGPUBreakLoadClusterDepsLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPUBreakLoadClusterDepsLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override {
    return "AMDGPU Break Load Cluster Dependencies";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // end anonymous namespace

// Return the register units covered by physical VGPR `Reg` (any width), or the
// empty set if `Reg` is not a VGPR.
inline BitVector
AMDGPUBreakLoadClusterDepsImpl::getVGPRUnits(Register Reg) const {
  BitVector ToReturn(NumRegUnits);
  if (!TRI->isVGPR(*MRI, Reg))
    return ToReturn;

  for (MCRegUnit Unit : TRI->regunits(Reg.asMCReg()))
    ToReturn.set(static_cast<unsigned>(Unit));
  return ToReturn;
}

// Return a pair of BitVectors set to the VGPR register units defined and used
// by the passed instruction.  The .first element of the pair is the set of
// units defined.  The .second element is the set of units used.
inline std::pair<BitVector, BitVector>
AMDGPUBreakLoadClusterDepsImpl::getUsesAndDefsFor(MachineInstr &MI) const {
  std::pair<BitVector, BitVector> ToReturn{BitVector(NumRegUnits),
                                           BitVector(NumRegUnits)};
  for (unsigned I = 0; I < MI.getNumOperands(); I++)
    if (MI.getOperand(I).isReg())
      (*(MI.getOperand(I).isDef() ? &ToReturn.first : &ToReturn.second)) |=
          getVGPRUnits(MI.getOperand(I).getReg());
  return ToReturn;
}

Register AMDGPUBreakLoadClusterDepsImpl::promoteToSuperRegister(
    MachineInstr &MI, Register SubReg, bool Defs, bool Uses) {
  for (MachineOperand &Operand : MI.operands())
    if (Operand.isReg() && (Defs || Operand.isUse()) &&
        (Uses || Operand.isDef()) &&
        TRI->isSuperRegister(SubReg, Operand.getReg()))
      SubReg = Operand.getReg();

  return SubReg;
}

Register AMDGPUBreakLoadClusterDepsImpl::renameRegister(Register FromReg,
                                                        Register ToReg,
                                                        Register RenameReg) {
  if (RenameReg == FromReg)
    return ToReg;
  if (unsigned Idx =
          TRI->getSubRegIndex(FromReg.asMCReg(), RenameReg.asMCReg()))
    return TRI->getSubReg(ToReg.asMCReg(), Idx);
  return RenameReg;
}

bool AMDGPUBreakLoadClusterDepsImpl::findReplaceRegisterOperand(
    MachineInstr &MI, unsigned OpNum, const BitVector &BannedRegs,
    bool MIMustBeKiller, ArrayRef<MachineInstr *> EarlierLoads) {
  MachineBasicBlock &MBB = *MI.getParent();
  MachineInstr *DefToRename = nullptr, *KillerIns = nullptr;
  Register OldReg = MI.getOperand(OpNum).getReg();
  BitVector OldRegClobbers = getVGPRUnits(OldReg);
  if (MI.getOperand(OpNum).isDef())
    DefToRename = &MI;
  else
    KillerIns = &MI;

  bool Changed = true;
  while (Changed) {
    Changed = false;

    // First, go forward from def to find the kill
    if (DefToRename) {
      BitVector ClobberedSubregs(NumRegUnits), DefinedSubregs(NumRegUnits);
      MachineInstr *NewKiller = KillerIns ? KillerIns : nullptr;
      Register OldOldReg = OldReg;
      for (MachineBasicBlock::iterator ForwardWalkIt =
               DefToRename->getIterator();
           anySubregsOutside(OldRegClobbers, ClobberedSubregs) &&
           ForwardWalkIt != MBB.end();
           ++ForwardWalkIt) {
        if (ForwardWalkIt->isDebugInstr())
          continue;

        auto Subregs = getUsesAndDefsFor(*ForwardWalkIt);
        BitVector UnclobberedSubregs = OldRegClobbers;
        UnclobberedSubregs.reset(ClobberedSubregs);
        if (Subregs.second.anyCommon(UnclobberedSubregs))
          NewKiller = &*ForwardWalkIt;

        // A component defined here for the first time is the producing def of
        // the renamed value, not a clobber that ends its live range.
        BitVector NewlyDefinedComponents = Subregs.first;
        NewlyDefinedComponents &= OldRegClobbers;
        NewlyDefinedComponents.reset(DefinedSubregs);
        BitVector NewlyClobbered = Subregs.first;
        NewlyClobbered.reset(NewlyDefinedComponents);
        ClobberedSubregs |= NewlyClobbered;
        DefinedSubregs |= NewlyDefinedComponents;

        // Handle promoting OldReg to a super-register of it
        Register NewOldReg =
            ForwardWalkIt != DefToRename
                ? promoteToSuperRegister(*std::prev(ForwardWalkIt), OldReg,
                                         true, false)
                : OldReg;
        NewOldReg =
            promoteToSuperRegister(*ForwardWalkIt, NewOldReg, false, true);
        if (NewOldReg != OldReg) {
          Changed = true;
          OldReg = NewOldReg;
          OldRegClobbers = getVGPRUnits(OldReg);
        }
      }

      if (NewKiller != KillerIns && NewKiller != DefToRename) {
        KillerIns = NewKiller;
        Changed = true;
      }

      // Are we live out with no true kill?  Fail: we can't do this with a
      // block-local analysis.
      if (OldOldReg == OldReg &&
          anySubregsOutside(OldRegClobbers, ClobberedSubregs)) {
        LiveRegUnits LRU(*TRI);
        LRU.addLiveOuts(MBB);
        if (!LRU.available(OldReg))
          return false;
      }
    }

    // Second, go backward from killer to find the def
    if (KillerIns) {
      BitVector ClobberedSubregs(NumRegUnits);
      MachineInstr *NewDef = DefToRename ? DefToRename : nullptr;
      bool PassedDefToRename = false;
      for (MachineBasicBlock::reverse_iterator RIt =
               std::next(MachineBasicBlock::reverse_iterator(
                   KillerIns->getReverseIterator()));
           RIt != MBB.rend(); ++RIt) {
        auto UsesAndDefs = getUsesAndDefsFor(*RIt);
        if (&*RIt == DefToRename)
          PassedDefToRename = true;
        BitVector WithDefs = ClobberedSubregs;
        if (RIt->modifiesRegister(OldReg, TRI))
          WithDefs |= UsesAndDefs.first;
        // If this instruction's defs complete OldReg, it becomes DefToRename.
        // DefToRename's uses are never renamed, so its reads don't matter.
        if (!anySubregsOutside(OldRegClobbers, WithDefs)) {
          NewDef = &*RIt;
          break;
        }

        // Otherwise it stays inside the window.  A pure in-place update
        // (v1 = v1 + x) only reads parts of OldReg it also writes; it reads
        // before it writes, so its read must not cancel its own def.  Any other
        // read of OldReg (e.g. v0 = load v[0:1]) may have its use renamed, so
        // the value it reads must be defined further back: that read cancels
        // every def found so far, including this instruction's own.
        bool ReadsOldReg =
            !PassedDefToRename && RIt->readsRegister(OldReg, TRI);
        BitVector ReadOldRegSubregs = UsesAndDefs.second;
        ReadOldRegSubregs &= OldRegClobbers;
        bool InPlaceUpdate =
            !anySubregsOutside(ReadOldRegSubregs, UsesAndDefs.first);
        if (ReadsOldReg && InPlaceUpdate)
          ClobberedSubregs.reset(UsesAndDefs.second);
        if (RIt->modifiesRegister(OldReg, TRI))
          ClobberedSubregs |= UsesAndDefs.first;
        if (ReadsOldReg && !InPlaceUpdate)
          ClobberedSubregs.reset(UsesAndDefs.second);
      }

      if (NewDef != DefToRename) {
        DefToRename = NewDef;
        Changed = true;
      }
    }
  }

  if (!DefToRename || !KillerIns || (MIMustBeKiller && KillerIns != &MI))
    return false;

  // Pre-mutation guards over the window [DefToRename, KillerIns].  Bail before
  // changing anything if the rename can't be done correctly.

  // Tied guard (conservative, whole footprint): a tied def/use pair is pinned
  // to a single physical register.  If it couples something we must rename (a
  // def, or a use reading the renamed value) with something we must not (a use
  // whose incoming value is defined before the window), no single register
  // satisfies both and renaming would silently corrupt the untouched side.  We
  // don't distinguish those cases, so bail on any tied operand overlapping
  // OldReg.
  for (MachineBasicBlock::iterator It = DefToRename->getIterator(),
                                   End = std::next(MachineBasicBlock::iterator(
                                       KillerIns->getIterator()));
       It != End; ++It)
    for (const MachineOperand &Operand : It->operands())
      if (Operand.isReg() && Operand.isTied() &&
          TRI->regsOverlap(Operand.getReg(), OldReg))
        return false;

  // Partial-overlap guard: registers of the same class can overlap OldReg
  // without either containing the other -- e.g. $vgpr12_vgpr13_vgpr14_vgpr15
  // and $vgpr14_vgpr15_vgpr16_vgpr17 share two subregs but neither is a
  // sub-register of the other.  A whole-operand rewrite can only remap an
  // operand that is contained in OldReg (a sub-register of it) or equals it; an
  // operand that overlaps OldReg yet has subregs beyond it cannot be renamed
  // correctly.  Bail.
  for (MachineBasicBlock::iterator It = DefToRename->getIterator(),
                                   End = std::next(MachineBasicBlock::iterator(
                                       KillerIns->getIterator()));
       It != End; ++It)
    for (const MachineOperand &Operand : It->operands())
      if (Operand.isReg() && !(&*It == KillerIns && Operand.isDef()) &&
          TRI->regsOverlap(Operand.getReg(), OldReg) &&
          anySubregsOutside(getVGPRUnits(Operand.getReg()),
                            OldRegClobbers))
        return false;

  // EarlierLoads are the cluster loads MI conflicts with.  A window that also
  // renames one of them carries the conflict along instead of removing it
  // (e.g. two loads reading v[5:6], with only v5 redefined between them: the
  // pair's def of v6 precedes the first load, so both loads would move to the
  // new pair together).
  for (MachineBasicBlock::iterator It = DefToRename->getIterator(),
                                   End = std::next(MachineBasicBlock::iterator(
                                       KillerIns->getIterator()));
       It != End; ++It)
    if (is_contained(EarlierLoads, &*It) &&
        any_of(It->operands(), [&](const MachineOperand &Operand) {
          return Operand.isReg() && TRI->regsOverlap(Operand.getReg(), OldReg);
        }))
      return false;

  // Now, perform the rename between (DefToRename, KillerIns)

  // Find a free register of OldReg's class: not live after KillerIns, not used
  // or defined in (DefToRename, KillerIns], not used by a sibling cluster load
  // (BannedRegs), and within the occupancy-derived VGPR budget.
  const TargetRegisterClass &DefinedRegClass =
      *TRI->getPhysRegBaseClass(OldReg);
  RegScavenger RS;
  RS.enterBasicBlockEnd(MBB);
  RS.backward(std::next(MachineBasicBlock::iterator(KillerIns)));
  // The scavenger only knows liveness, so mark what we can't use as used: the
  // 32-bit VGPRs at or above the budget, and the units in BannedRegs.  Marking
  // whole candidate tuples instead would also block every tuple that merely
  // overlaps them.
  for (MCPhysReg Reg : AMDGPU::VGPR_32RegClass)
    if (TRI->getHWRegIndex(Reg) >= OccupancyBudget)
      RS.setRegUsed(Reg);
  for (unsigned Unit : BannedRegs.set_bits())
    RS.setRegUsed(getUnitRoot(Unit));
  Register NewBaseReg = RS.scavengeRegisterBackwards(
      DefinedRegClass, std::next(MachineBasicBlock::iterator(DefToRename)),
      /*RestoreAfter=*/false, /*SPAdj=*/0, /*AllowSpill=*/false);
  if (!NewBaseReg)
    return false;

  auto renameRegisters = [&](bool DryRun) {
    BitVector RedefinedRegs(NumRegUnits);
    // Actually rename the register
    for (unsigned Op = 0; Op < DefToRename->getNumOperands(); Op++)
      if (DefToRename->getOperand(Op).isReg() &&
          DefToRename->getOperand(Op).isDef() &&
          TRI->regsOverlap(DefToRename->getOperand(Op).getReg(), OldReg)) {
        Register NewDef =
            renameRegister(OldReg, NewBaseReg,
                           DefToRename->getOperand(Op).getReg());
        if (!DryRun) {
          DefToRename->getOperand(Op).setReg(NewDef);
          // setReg clears the renamable flag; restore it since the dry run
          // already verified this operand was renamable.
          DefToRename->getOperand(Op).setIsRenamable(true);
        } else if (!DefToRename->getOperand(Op).isRenamable())
          return false;
        RedefinedRegs |= getVGPRUnits(NewDef);
      }
    for (MachineBasicBlock::iterator RenameIt =
             std::next(MachineBasicBlock::iterator(DefToRename->getIterator()));
         RenameIt != KillerIns; ++RenameIt)
      for (int Op = RenameIt->getNumOperands() - 1; Op >= 0; Op--)
        if (RenameIt->getOperand(Op).isReg() &&
            TRI->regsOverlap(RenameIt->getOperand(Op).getReg(), OldReg) &&
            (RenameIt->getOperand(Op).isDef() ||
             RedefinedRegs.anyCommon(getVGPRUnits(
                 renameRegister(OldReg, NewBaseReg,
                                RenameIt->getOperand(Op).getReg()))))) {
          Register NewReg =
              renameRegister(OldReg, NewBaseReg,
                             RenameIt->getOperand(Op).getReg());
          // A use is renamed once any part of it is redefined in the window,
          // so every part must be: an in-place update can read a register pair
          // only half of which was redefined earlier in the window.
          if (RenameIt->getOperand(Op).isUse() &&
              anySubregsOutside(getVGPRUnits(NewReg), RedefinedRegs))
            return false;
          if (!DryRun) {
            RenameIt->getOperand(Op).setReg(NewReg);
            RenameIt->getOperand(Op).setIsRenamable(true);
          } else if (!RenameIt->getOperand(Op).isRenamable())
            return false;

          if (RenameIt->getOperand(Op).isDef())
            RedefinedRegs |= getVGPRUnits(NewReg);
        }
    for (unsigned Op = 0; Op < KillerIns->getNumOperands(); Op++)
      if (KillerIns->getOperand(Op).isReg() &&
          KillerIns->getOperand(Op).isUse() &&
          TRI->regsOverlap(KillerIns->getOperand(Op).getReg(), OldReg)) {
        if (!DryRun) {
          KillerIns->getOperand(Op).setReg(
              renameRegister(OldReg, NewBaseReg,
                             KillerIns->getOperand(Op).getReg()));
          KillerIns->getOperand(Op).setIsRenamable(true);
        } else if (!KillerIns->getOperand(Op).isRenamable())
          return false;
      }

    return true;
  };

  if (!renameRegisters(true))
    return false;

  renameRegisters(false);
  return true;
}

std::vector<std::vector<MachineInstr *>>
AMDGPUBreakLoadClusterDepsImpl::getVecClusters(MachineBasicBlock &MBB) {
  std::vector<std::vector<MachineInstr *>> ToReturn;

  for (MachineBasicBlock::iterator It = MBB.begin(), End = MBB.end(); It != End;
       ++It) {
    MachineInstr &VecLoadIns = *It;
    if (!isVGPRLoad(VecLoadIns))
      continue;

    BitVector InsDefs, InsUses;
    std::tie(InsDefs, InsUses) = getUsesAndDefsFor(VecLoadIns);
    BitVector ClusterRAWHazards(NumRegUnits);
    std::vector<MachineInstr *> ClusterLoads;
    for (; It != End; ++It) {
      if (isVGPRLoad(*It)) {
        BitVector UsedVGPRs = getUsesAndDefsFor(*It).second;
        if (ClusterRAWHazards.anyCommon(UsedVGPRs))
          break;

        ClusterLoads.push_back(&*It);
        ClusterRAWHazards |=
            getVGPRUnits(It->getOperand(getLoadDestIdx(*It)).getReg());
      } else {
        // A value computed from a cluster load's result depends on that load
        // as much as the result itself does, so a load reading it cannot
        // issue with the cluster either.  Any other def ends the hazard.
        BitVector Defs, Uses;
        std::tie(Defs, Uses) = getUsesAndDefsFor(*It);
        if (Uses.anyCommon(ClusterRAWHazards))
          ClusterRAWHazards |= Defs;
        else
          ClusterRAWHazards.reset(Defs);
      }
    }

    if (ClusterLoads.size() > 1)
      ToReturn.push_back(ClusterLoads);
    --It;
  }

  return ToReturn;
}

// Return the registers of ClusterLoads[LoadIdx] whose sharing with an earlier
// load of the cluster actually holds the loads apart, i.e. those worth
// renaming.  The first set holds registers it reads:
//  - one that an earlier load read or wrote, and that a non-load redefined in
//    between: the false dependency on the address chain that this pass exists
//    to break.
// The second set holds registers it writes:
//  - one that an earlier load wrote, and whose loaded value was read in
//    between: the reader pins this load below the earlier one;
//  - with XNACK, one that an earlier load read: a replayed clause must not see
//    its inputs overwritten.
// Two loads merely reading the same register do not conflict.  Also set
// EarlierLoadRegs to every register the earlier loads read or wrote.
std::pair<BitVector, BitVector>
AMDGPUBreakLoadClusterDepsImpl::getClusterConflicts(
    ArrayRef<MachineInstr *> ClusterLoads, unsigned LoadIdx,
    BitVector &EarlierLoadRegs) {
  BitVector LoadUses(NumRegUnits), LoadDefs(NumRegUnits);
  // Parts of LoadUses/LoadDefs redefined by a non-load after a load touched
  // them.
  BitVector Redefined(NumRegUnits);
  // Parts of LoadDefs read since they were loaded.
  BitVector Consumed(NumRegUnits);
  MachineInstr &Load = *ClusterLoads[LoadIdx];
  unsigned NextLoad = 0;
  for (MachineBasicBlock::iterator It(ClusterLoads[0]); &*It != &Load; ++It) {
    if (It->isDebugInstr())
      continue;
    BitVector Defs, Uses;
    std::tie(Defs, Uses) = getUsesAndDefsFor(*It);
    // getVecClusters puts every VGPR load between the first and last load of
    // a cluster into the cluster, so cluster loads are met in order here.
    if (&*It == ClusterLoads[NextLoad]) {
      ++NextLoad;
      LoadUses |= Uses;
      LoadDefs |= Defs;
      Consumed.reset(Defs);
      continue;
    }
    Uses &= LoadDefs;
    Consumed |= Uses;
    BitVector Touched = LoadUses;
    Touched |= LoadDefs;
    Defs &= Touched;
    Redefined |= Defs;
  }
  EarlierLoadRegs = LoadUses;
  EarlierLoadRegs |= LoadDefs;

  BitVector InsDefs, InsUses;
  std::tie(InsDefs, InsUses) = getUsesAndDefsFor(Load);
  BitVector ReadConflicts = InsUses;
  ReadConflicts &= EarlierLoadRegs;
  ReadConflicts &= Redefined;
  BitVector WriteConflicts = InsDefs;
  WriteConflicts &= LoadDefs;
  WriteConflicts &= Consumed;
  if (ST->isXNACKEnabled()) {
    BitVector WARConflicts = InsDefs;
    WARConflicts &= LoadUses;
    WriteConflicts |= WARConflicts;
  }
  return {ReadConflicts, WriteConflicts};
}

// Scavenge free VGPRs and rename along each address def chain so the chains
// become register-disjoint, staying within the budget.  The downstream
// post-RA load-cluster scheduler then reorders the now independent loads into
// a cluster.
bool AMDGPUBreakLoadClusterDepsImpl::runOnMachineBasicBlock(
    MachineBasicBlock &MBB) {
  bool ToReturn = false;

  std::vector<std::vector<MachineInstr *>> VecClusters = getVecClusters(MBB);
  for (std::vector<MachineInstr *> &ClusterLoads : VecClusters) {
    for (unsigned LoadIdx = 0; LoadIdx < ClusterLoads.size(); ++LoadIdx) {
      MachineInstr &VecLoadIns = *ClusterLoads[LoadIdx];

      // If it's used or defined by a load that could be in our cluster, it's
      // _NOT_ free.
      BitVector EarlierLoadRegs, ReadConflicts, WriteConflicts;
      std::tie(ReadConflicts, WriteConflicts) =
          getClusterConflicts(ClusterLoads, LoadIdx, EarlierLoadRegs);
      auto getBannedRegs = [&]() {
        BitVector BannedRegs = EarlierLoadRegs;
        for (unsigned Later = LoadIdx + 1; Later < ClusterLoads.size();
             ++Later) {
          auto UsesAndDefs = getUsesAndDefsFor(*ClusterLoads[Later]);
          BannedRegs |= UsesAndDefs.first;
          BannedRegs |= UsesAndDefs.second;
        }
        return BannedRegs;
      };

      // Rename away conflicts with earlier loads of the cluster.  A conflict on
      // a register the load reads is removed by renaming the value it reads,
      // and one on a register it writes by renaming what it writes, so pick the
      // operand on the conflicting side.
      while (ReadConflicts.any() || WriteConflicts.any()) {
        bool OnRead = ReadConflicts.any();
        Register OldReg =
            getUnitRoot((OnRead ? ReadConflicts : WriteConflicts).find_first());
        unsigned OpNum;
        for (OpNum = 0; OpNum < VecLoadIns.getNumOperands(); OpNum++) {
          const MachineOperand &Operand = VecLoadIns.getOperand(OpNum);
          if (Operand.isReg() && Operand.isUse() == OnRead &&
              TRI->regsOverlap(OldReg, Operand.getReg()))
            break;
        }
        assert(OpNum != VecLoadIns.getNumOperands() &&
               "There should be a conflicting register operand.  Where is it?");
        if (!findReplaceRegisterOperand(
                VecLoadIns, OpNum, getBannedRegs(),
                /*MIMustBeKiller=*/false,
                ArrayRef(ClusterLoads).take_front(LoadIdx)))
          break;
        ToReturn = true;
        std::tie(ReadConflicts, WriteConflicts) =
            getClusterConflicts(ClusterLoads, LoadIdx, EarlierLoadRegs);
      }

      // A load that overwrites its own address only matters with XNACK: a
      // replayed clause must not see its inputs overwritten.
      if (!ST->isXNACKEnabled())
        continue;
      BitVector InsDefs, InsUses;
      std::tie(InsDefs, InsUses) = getUsesAndDefsFor(VecLoadIns);
      BitVector SelfConflicts = InsUses;
      SelfConflicts &= InsDefs;
      while (SelfConflicts.any()) {
        Register OldReg = getUnitRoot(SelfConflicts.find_first());
        unsigned OpNum;
        for (OpNum = 0; OpNum < VecLoadIns.getNumOperands(); OpNum++)
          if (VecLoadIns.getOperand(OpNum).isReg() &&
              VecLoadIns.getOperand(OpNum).isUse() &&
              TRI->regsOverlap(OldReg, VecLoadIns.getOperand(OpNum).getReg()))
            break;
        assert(OpNum != VecLoadIns.getNumOperands() &&
               "There should be a conflicting register operand.  Where is it?");
        BitVector SelfBannedRegs = getBannedRegs();
        SelfBannedRegs |= InsDefs;
        if (!findReplaceRegisterOperand(VecLoadIns, OpNum, SelfBannedRegs,
                                        true))
          break;
        ToReturn = true;

        std::tie(InsDefs, InsUses) = getUsesAndDefsFor(VecLoadIns);
        SelfConflicts = InsUses;
        SelfConflicts &= InsDefs;
      }
    }
  }

  return ToReturn;
}

bool AMDGPUBreakLoadClusterDepsImpl::run(MachineFunction &MF) {
  ST = &MF.getSubtarget<GCNSubtarget>();
  TRI = ST->getRegisterInfo();
  TII = ST->getInstrInfo();
  MRI = &MF.getRegInfo();
  NumRegUnits = TRI->getNumRegUnits();
  // getDynamicVGPRBlockSize() already returns 0 when dynamic VGPRs are
  // disabled, so no need to guard on isDynamicVGPREnabled().
  unsigned DynamicBlockSize =
      MF.getInfo<SIMachineFunctionInfo>()->getDynamicVGPRBlockSize();
  unsigned VGPRs =
      TRI->getNumUsedPhysRegs(*MRI, AMDGPU::VGPR_32RegClass, false);
  unsigned AGPRs =
      TRI->getNumUsedPhysRegs(*MRI, AMDGPU::AGPR_32RegClass, false);
  OccupancyBudget =
      ST->getMaxNumVGPRs(
          ST->getOccupancyWithNumVGPRs(
              AMDGPU::getTotalNumVGPRs(ST->hasGFX90AInsts(), AGPRs, VGPRs),
              DynamicBlockSize),
          DynamicBlockSize) -
      AGPRs;

  // The occupancy-derived budget above can exceed the function's own VGPR
  // limit (e.g. an "amdgpu-num-vgpr" attribute).  Cap it so a rename never
  // introduces a register beyond what the function is allowed to use.
  OccupancyBudget = std::min(OccupancyBudget, ST->getMaxNumVGPRs(MF));

  bool ToReturn = false;
  for (MachineBasicBlock &MBB : MF)
    ToReturn |= runOnMachineBasicBlock(MBB);

  return ToReturn;
}

bool AMDGPUBreakLoadClusterDepsLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  return AMDGPUBreakLoadClusterDepsImpl().run(MF);
}

PreservedAnalyses
AMDGPUBreakLoadClusterDepsPass::run(MachineFunction &MF,
                                    MachineFunctionAnalysisManager &MFAM) {
  if (!AMDGPUBreakLoadClusterDepsImpl().run(MF))
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

char AMDGPUBreakLoadClusterDepsLegacy::ID = 0;

char &llvm::AMDGPUBreakLoadClusterDepsID = AMDGPUBreakLoadClusterDepsLegacy::ID;

INITIALIZE_PASS(AMDGPUBreakLoadClusterDepsLegacy, DEBUG_TYPE,
                "AMDGPU Break Load Cluster Dependencies", false, false)
