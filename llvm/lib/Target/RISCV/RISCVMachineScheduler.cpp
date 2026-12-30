//===- RISCVMachineScheduler.cpp - MI Scheduler for RISC-V ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RISCVMachineScheduler.h"
#include "llvm/CodeGen/RegisterPressure.h"
#include "llvm/CodeGen/ScheduleDAG.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
#include <vector>

using namespace llvm;

#define DEBUG_TYPE "riscv-prera-sched-strategy"

/// Priority order among RISC-V register files when evaluating spill risk:
/// VR > GPR > FPR > MR.
static constexpr RISCVRegPressure::RegKind RegKindPriority[] = {
    RISCVRegPressure::VR,
    RISCVRegPressure::GPR,
    RISCVRegPressure::FPR,
    RISCVRegPressure::MR,
};

static bool isStrictlyWorseSpillOrConflict(const RISCVRegPressure &Before,
                                           const RISCVRegPressure &After,
                                           const RISCVRegFileInfo &RFI) {
  unsigned ConfBefore = Before.getTotalFixedConflicts();
  unsigned ConfAfter = After.getTotalFixedConflicts();
  if (ConfAfter != ConfBefore)
    return ConfAfter > ConfBefore;

  auto EffectiveDeficit = [&](const RISCVRegPressure &RP,
                              RISCVRegPressure::RegKind K) {
    unsigned Lim = RFI.getAllocatableLimit(K);
    unsigned RawOver = RP.getNumRegs(K) > Lim ? RP.getNumRegs(K) - Lim : 0;
    return std::max({RP.getAllocDeficit(K), RP.getFixedConflicts(K), RawOver});
  };

  unsigned DefBefore = 0;
  unsigned DefAfter = 0;
  for (RISCVRegPressure::RegKind K : RegKindPriority) {
    DefBefore += EffectiveDeficit(Before, K);
    DefAfter += EffectiveDeficit(After, K);
  }
  if (DefAfter != DefBefore)
    return DefAfter > DefBefore;

  unsigned VRDefBefore = EffectiveDeficit(Before, RISCVRegPressure::VR);
  unsigned VRDefAfter = EffectiveDeficit(After, RISCVRegPressure::VR);
  if (VRDefAfter != VRDefBefore)
    return VRDefAfter > VRDefBefore;

  unsigned TupBefore = Before.getTotalTuplesWeight();
  unsigned TupAfter = After.getTotalTuplesWeight();
  if (TupAfter != TupBefore)
    return TupAfter > TupBefore;

  return false;
}

RISCV::VSETVLIInfo
RISCVPreRAMachineSchedStrategy::getVSETVLIInfo(const MachineInstr *MI) const {
  unsigned TSFlags = MI->getDesc().TSFlags;
  if (!RISCVII::hasSEWOp(TSFlags))
    return RISCV::VSETVLIInfo();
  return VIA.computeInfoForInstr(*MI);
}

bool RISCVPreRAMachineSchedStrategy::tryVSETVLIInfo(
    const RISCV::VSETVLIInfo &TryInfo, const RISCV::VSETVLIInfo &CandInfo,
    SchedCandidate &TryCand, SchedCandidate &Cand, CandReason Reason) const {
  // Do not compare the vsetvli info changes between top and bottom
  // boundary.
  if (Cand.AtTop != TryCand.AtTop)
    return false;

  auto IsCompatible = [&](const RISCV::VSETVLIInfo &FirstInfo,
                          const RISCV::VSETVLIInfo &SecondInfo) {
    return FirstInfo.isValid() && SecondInfo.isValid() &&
           FirstInfo.isCompatible(RISCV::DemandedFields::all(), SecondInfo,
                                  Context->LIS);
  };

  // Try Cand first.
  // We prefer the top node as it is straightforward from the perspective of
  // vsetvli dataflow.
  if (Cand.AtTop && IsCompatible(CandInfo, TopInfo))
    return true;

  if (!Cand.AtTop && IsCompatible(CandInfo, BottomInfo))
    return true;

  // Then try TryCand.
  if (TryCand.AtTop && IsCompatible(TryInfo, TopInfo)) {
    TryCand.Reason = Reason;
    return true;
  }

  if (!TryCand.AtTop && IsCompatible(TryInfo, BottomInfo)) {
    TryCand.Reason = Reason;
    return true;
  }

  return false;
}

bool RISCVPreRAMachineSchedStrategy::tryCandidate(SchedCandidate &Cand,
                                                  SchedCandidate &TryCand,
                                                  SchedBoundary *Zone) const {
  //-------------------------------------------------------------------------//
  // Below is copied from `GenericScheduler::tryCandidate`.
  // FIXME: Is there a way to not replicate this?
  //-------------------------------------------------------------------------//
  // Initialize the candidate if needed.
  if (!Cand.isValid()) {
    TryCand.Reason = FirstValid;
    return true;
  }

  // Bias PhysReg Defs and copies to their uses and defined respectively.
  if (tryGreater(biasPhysReg(TryCand.SU, TryCand.AtTop),
                 biasPhysReg(Cand.SU, Cand.AtTop), TryCand, Cand, PhysReg))
    return TryCand.Reason != NoCand;

  // Avoid exceeding the target's limit.
  if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.Excess, Cand.RPDelta.Excess, TryCand, Cand,
                  RegExcess, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  // Avoid increasing the max critical pressure in the scheduled region.
  if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.CriticalMax, Cand.RPDelta.CriticalMax,
                  TryCand, Cand, RegCritical, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  // We only compare a subset of features when comparing nodes between
  // Top and Bottom boundary. Some properties are simply incomparable, in many
  // other instances we should only override the other boundary if something
  // is a clear good pick on one boundary. Skip heuristics that are more
  // "tie-breaking" in nature.
  bool SameBoundary = Zone != nullptr;
  if (SameBoundary) {
    // For loops that are acyclic path limited, aggressively schedule for
    // latency. Within an single cycle, whenever CurrMOps > 0, allow normal
    // heuristics to take precedence.
    if (Rem.IsAcyclicLatencyLimited && !Zone->getCurrMOps() &&
        tryLatency(TryCand, Cand, *Zone))
      return TryCand.Reason != NoCand;

    // Prioritize instructions that read unbuffered resources by stall cycles.
    if (tryLess(Zone->getLatencyStallCycles(TryCand.SU),
                Zone->getLatencyStallCycles(Cand.SU), TryCand, Cand, Stall))
      return TryCand.Reason != NoCand;
  }

  // Keep clustered nodes together to encourage downstream peephole
  // optimizations which may reduce resource requirements.
  //
  // This is a best effort to set things up for a post-RA pass. Optimizations
  // like generating loads of multiple registers should ideally be done within
  // the scheduler pass by combining the loads during DAG postprocessing.
  unsigned CandZoneCluster = Cand.AtTop ? TopClusterID : BotClusterID;
  unsigned TryCandZoneCluster = TryCand.AtTop ? TopClusterID : BotClusterID;
  bool CandIsClusterSucc =
      isTheSameCluster(CandZoneCluster, Cand.SU->ParentClusterIdx);
  bool TryCandIsClusterSucc =
      isTheSameCluster(TryCandZoneCluster, TryCand.SU->ParentClusterIdx);

  if (tryGreater(TryCandIsClusterSucc, CandIsClusterSucc, TryCand, Cand,
                 Cluster))
    return TryCand.Reason != NoCand;

  if (SameBoundary) {
    // Weak edges are for clustering and other constraints.
    if (tryLess(getWeakLeft(TryCand.SU, TryCand.AtTop),
                getWeakLeft(Cand.SU, Cand.AtTop), TryCand, Cand, Weak))
      return TryCand.Reason != NoCand;
  }

  // Avoid increasing the max pressure of the entire region.
  if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.CurrentMax, Cand.RPDelta.CurrentMax, TryCand,
                  Cand, RegMax, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  if (SameBoundary) {
    // Avoid critical resource consumption and balance the schedule.
    TryCand.initResourceDelta(DAG, SchedModel);
    if (tryLess(TryCand.ResDelta.CritResources, Cand.ResDelta.CritResources,
                TryCand, Cand, ResourceReduce))
      return TryCand.Reason != NoCand;
    if (tryGreater(TryCand.ResDelta.DemandedResources,
                   Cand.ResDelta.DemandedResources, TryCand, Cand,
                   ResourceDemand))
      return TryCand.Reason != NoCand;

    // Avoid serializing long latency dependence chains.
    // For acyclic path limited loops, latency was already checked above.
    if (!RegionPolicy.DisableLatencyHeuristic && TryCand.Policy.ReduceLatency &&
        !Rem.IsAcyclicLatencyLimited && tryLatency(TryCand, Cand, *Zone))
      return TryCand.Reason != NoCand;

    // Fall through to original instruction order.
    if ((Zone->isTop() && TryCand.SU->NodeNum < Cand.SU->NodeNum) ||
        (!Zone->isTop() && TryCand.SU->NodeNum > Cand.SU->NodeNum))
      TryCand.Reason = NodeOrder;
  }

  //-------------------------------------------------------------------------//
  // Below is RISC-V specific scheduling heuristics.
  //-------------------------------------------------------------------------//

  // Add RISC-V specific heuristic only when TryCand isn't selected or
  // selected as node order.
  if (TryCand.Reason != NodeOrder && TryCand.Reason != NoCand)
    return true;

  // TODO: We should not use `CandReason::Cluster` here, but is there a
  // mechanism to extend this enum?
  if (ST->enableVsetvliSchedHeuristic() &&
      tryVSETVLIInfo(getVSETVLIInfo(TryCand.SU->getInstr()),
                     getVSETVLIInfo(Cand.SU->getInstr()), TryCand, Cand,
                     Cluster))
    return TryCand.Reason != NoCand;

  return TryCand.Reason != NoCand;
}

void RISCVPreRAMachineSchedStrategy::enterMBB(MachineBasicBlock *MBB) {
  TopInfo = RISCV::VSETVLIInfo();
  BottomInfo = RISCV::VSETVLIInfo();
}

void RISCVPreRAMachineSchedStrategy::leaveMBB() {
  TopInfo = RISCV::VSETVLIInfo();
  BottomInfo = RISCV::VSETVLIInfo();
}

void RISCVPreRAMachineSchedStrategy::schedNode(SUnit *SU, bool IsTopNode) {
  GenericScheduler::schedNode(SU, IsTopNode);
  if (ST->enableVsetvliSchedHeuristic()) {
    MachineInstr *MI = SU->getInstr();
    const RISCV::VSETVLIInfo &Info = getVSETVLIInfo(MI);
    if (Info.isValid()) {
      if (IsTopNode)
        TopInfo = Info;
      else
        BottomInfo = Info;
      LLVM_DEBUG({
        dbgs() << "Previous scheduled Unit: \n";
        dbgs() << "  IsTop: " << IsTopNode << "\n";
        dbgs() << "  " << *SU << " - ";
        MI->dump();
        dbgs() << "  \n";
        Info.dump();
        dbgs() << "  \n";
      });
    }
  }
}

//===----------------------------------------------------------------------===//
// RISCVScheduleDAGMILive
//===----------------------------------------------------------------------===//

RISCVScheduleDAGMILive::RISCVScheduleDAGMILive(
    MachineSchedContext *C, std::unique_ptr<MachineSchedStrategy> S)
    : ScheduleDAGMILive(C, std::move(S)), ST(MF.getSubtarget<RISCVSubtarget>()),
      CLOpts(ST.getCLOpts()) {}

void RISCVScheduleDAGMILive::schedule() {
  if (!CLOpts.use_reg_pressure_tracker || !LIS || !ShouldTrackPressure) {
    ScheduleDAGMILive::schedule();
    return;
  }
  // Collect all scheduling regions; actual scheduling happens in
  // finalizeSchedule() with batch LiveIns and post-schedule pressure checks.
  Regions.push_back(std::pair(RegionBegin, RegionEnd));
}

DenseMap<MachineInstr *, RISCVLiveRegSet>
RISCVScheduleDAGMILive::getRegionLiveInMap() const {
  assert(!Regions.empty());
  std::vector<MachineInstr *> RegionFirstMIs;
  RegionFirstMIs.reserve(Regions.size());
  for (auto &[RegBegin, RegEnd] : reverse(Regions)) {
    auto NonDbg = skipDebugInstructionsForward(RegBegin, RegEnd);
    if (NonDbg != RegEnd)
      RegionFirstMIs.push_back(&*NonDbg);
  }
  return getRISCVLiveRegMap(RegionFirstMIs, /*After=*/false, *LIS, RFI);
}

RISCVRegPressure
RISCVScheduleDAGMILive::getRealRegPressure(unsigned RegionIdx) const {
  auto [RegBegin, RegEnd] = Regions[RegionIdx];
  if (RegBegin == RegEnd)
    return getRISCVRegPressure(MRI, LiveIns[RegionIdx], RFI,
                               CLOpts.rp_check_combinational_alloc);

  RISCVDownwardRPTracker RPTracker(*LIS);
  RPTracker.setCheckCombinational(CLOpts.rp_check_combinational_alloc);
  bool HasInstrs = RPTracker.reset(*RegBegin, RegEnd, RFI, &LiveIns[RegionIdx]);
  if (HasInstrs)
    RPTracker.advance(RegEnd);
  return RPTracker.moveMaxPressure();
}

void RISCVScheduleDAGMILive::computeBlockPressure(
    unsigned RegionIdx, const MachineBasicBlock *MBB) {
  RISCVDownwardRPTracker RPTracker(*LIS);
  RPTracker.setCheckCombinational(CLOpts.rp_check_combinational_alloc);

  const MachineBasicBlock *OnlySucc = nullptr;
  if (MBB->succ_size() == 1) {
    auto *Candidate = *MBB->succ_begin();
    if (!Candidate->empty() && Candidate->pred_size() == 1 &&
        !Candidate->isEHPad() && !Candidate->hasAddressTaken() &&
        !Candidate->isInlineAsmBrIndirectTarget() &&
        Candidate->livein_empty() && Candidate->phis().empty()) {
      SlotIndexes *Ind = LIS->getSlotIndexes();
      if (Ind->getMBBStartIdx(MBB) < Ind->getMBBStartIdx(Candidate))
        OnlySucc = Candidate;
    }
  }

  // Regions are collected bottom-up within each MBB. Find the first region in
  // MBB (highest index belonging to MBB).
  size_t CurRegion = RegionIdx;
  for (size_t E = Regions.size(); CurRegion != E; ++CurRegion)
    if (Regions[CurRegion].first->getParent() != MBB)
      break;
  --CurRegion;

  auto &FirstRgn = Regions[CurRegion];
  auto NonDbgFirst =
      skipDebugInstructionsForward(FirstRgn.first, FirstRgn.second);
  assert(NonDbgFirst != FirstRgn.second && "Empty non-debug region");
  MachineInstr *NonDbgMI = &*NonDbgFirst;
  auto EndNonDbg = skipDebugInstructionsForward(
      MachineBasicBlock::const_iterator(FirstRgn.second), MBB->end());

  auto LiveInIt = MBBLiveIns.find(MBB);
  if (LiveInIt != MBBLiveIns.end()) {
    RISCVLiveRegSet LiveIn = std::move(LiveInIt->second);
    MBBLiveIns.erase(LiveInIt);
    RPTracker.reset(*MBB->begin(), MBB->end(), RFI, &LiveIn);
  } else {
    RISCVLiveRegSet LRS = BBLiveInMap.lookup(NonDbgMI);
#ifdef EXPENSIVE_CHECKS
    assert(getRISCVLiveRegsBefore(*NonDbgMI, *LIS, RFI) == LRS);
#endif
    RPTracker.reset(*FirstRgn.first, MBB->end(), RFI, &LRS);
  }

  for (;;) {
    MachineBasicBlock::const_iterator I = RPTracker.getNext();

    if (I == NonDbgMI->getIterator()) {
      LiveIns[CurRegion] = RPTracker.getLiveRegs();
      RPTracker.resetMaxPressure();
    }

    if (I == EndNonDbg) {
      Pressure[CurRegion] = RPTracker.moveMaxPressure();
      if (CurRegion == RegionIdx)
        break;
      --CurRegion;
      auto &NextRgn = Regions[CurRegion];
      auto NextNonDbg =
          skipDebugInstructionsForward(NextRgn.first, NextRgn.second);
      assert(NextNonDbg != NextRgn.second && "Empty non-debug region");
      NonDbgMI = &*NextNonDbg;
      EndNonDbg = skipDebugInstructionsForward(
          MachineBasicBlock::const_iterator(NextRgn.second), MBB->end());
      continue;
    }

    if (I == MBB->end())
      break;

    RPTracker.advanceToNext();
    RPTracker.advanceBeforeNext();
  }

  if (OnlySucc) {
    if (RPTracker.getNext() != MBB->end())
      RPTracker.advance(MBB->end());
    MBBLiveIns[OnlySucc] = RPTracker.moveLiveRegs();
  }
}

void RISCVScheduleDAGMILive::modifyRegionSchedule(
    unsigned RegionIdx, ArrayRef<MachineInstr *> MIOrder) {
  assert(static_cast<size_t>(std::distance(Regions[RegionIdx].first,
                                           Regions[RegionIdx].second)) ==
             MIOrder.size() &&
         "instruction number mismatch");
  if (MIOrder.empty())
    return;

  LLVM_DEBUG(dbgs() << "Reverting scheduling for region " << RegionIdx << '\n');

  MachineBasicBlock::iterator RegEnd = Regions[RegionIdx].first;
  MachineBasicBlock *MBB = MIOrder.front()->getParent();
  for (MachineInstr *MI : MIOrder) {
    MachineBasicBlock::iterator MII = MI->getIterator();
    if (MII != RegEnd) {
      bool NonDebugReordered = !MI->isDebugInstr() &&
                               skipDebugInstructionsForward(RegEnd, MII) != MII;
      MBB->splice(RegEnd, MBB, MI);
      if (NonDebugReordered)
        LIS->handleMove(*MI, true);
    } else {
      if (!MI->isDebugInstr()) {
        SlotIndex MIIdx = LIS->getInstructionIndex(*MI);
        SlotIndex PrevIdx = LIS->getSlotIndexes()->getIndexBefore(*MI);
        if (PrevIdx >= MIIdx)
          LIS->handleMove(*MI, true);
      }
      ++RegEnd;
    }
  }

  assert(RegEnd == Regions[RegionIdx].second && "region end mismatch");
  Regions[RegionIdx].first = MIOrder.front();

  // Restore read-undef / dead flags after all instructions are back in their
  // final order and LiveIntervals reflect the reverted region.
  bool TrackLanes = ShouldTrackLaneMasks || MRI.subRegLivenessEnabled();
  for (MachineInstr *MI : MIOrder) {
    if (MI->isDebugInstr())
      continue;
    if (TrackLanes) {
      RegisterOperands::restoreLivenessFlags(*MI, *TRI, MRI, *LIS,
                                             /*TrackLaneMasks=*/true);
    } else {
      RegisterOperands RegOpers;
      RegOpers.collect(*MI, *TRI, MRI, /*TrackLaneMasks=*/false,
                       /*IgnoreDead=*/false);
      RegOpers.detectDeadDefs(*MI, *LIS, MRI);
    }
  }
}

bool RISCVScheduleDAGMILive::shouldRevertScheduling(
    const RISCVRegPressure &Before, const RISCVRegPressure &After) const {
  if (!CLOpts.rp_revert_schedule)
    return false;
  if (After == Before || !After.hasSpillRisk())
    return false;
  return isStrictlyWorseSpillOrConflict(Before, After, RFI);
}

void RISCVScheduleDAGMILive::scheduleRegionsWithRISCVRP() {
  RFI.init(MF, RegClassInfo);
  BBLiveInMap = getRegionLiveInMap();

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  if (CLOpts.print_max_rp_before_sched) {
    dumpMaxRISCVRegPressure(MF, RISCVRegPressure::VR, *LIS, MLI, &RFI);
    dumpMaxRISCVRegPressure(MF, RISCVRegPressure::GPR, *LIS, MLI, &RFI);
  }
#endif

  MachineBasicBlock *CurrentMBB = nullptr;
  for (unsigned RegionIdx = 0, E = Regions.size(); RegionIdx != E;
       ++RegionIdx) {
    RegionBegin = Regions[RegionIdx].first;
    RegionEnd = Regions[RegionIdx].second;
    if (RegionBegin == RegionEnd)
      continue;

    MachineBasicBlock *MBB = RegionBegin->getParent();
    if (MBB != CurrentMBB) {
      if (CurrentMBB)
        finishBlock();
      CurrentMBB = MBB;
      startBlock(CurrentMBB);
      computeBlockPressure(RegionIdx, CurrentMBB);
    }

    unsigned NumRegionInstrs = 0;
    for (auto I = RegionBegin; I != RegionEnd; ++I)
      if (!I->isDebugOrPseudoInstr())
        ++NumRegionInstrs;

    enterRegion(CurrentMBB, RegionBegin, RegionEnd, NumRegionInstrs);
    if (RegionBegin == std::prev(RegionEnd) || NumRegionInstrs < 2) {
      exitRegion();
      continue;
    }

    std::vector<MachineInstr *> Unsched;
    Unsched.reserve(static_cast<size_t>(std::distance(RegionBegin, RegionEnd)));
    for (auto &MI : *this)
      Unsched.push_back(&MI);

    RISCVRegPressure PressureBefore = Pressure[RegionIdx];
    LLVM_DEBUG(dbgs() << "Region " << RegionIdx
                      << " pressure before scheduling: "
                      << print(PressureBefore, &RFI));

    ScheduleDAGMILive::schedule();

    Regions[RegionIdx] = std::pair(RegionBegin, RegionEnd);

    RISCVRegPressure PressureAfter = getRealRegPressure(RegionIdx);
    LLVM_DEBUG(dbgs() << "Region " << RegionIdx
                      << " pressure after scheduling:  "
                      << print(PressureAfter, &RFI));

    if (shouldRevertScheduling(PressureBefore, PressureAfter)) {
      modifyRegionSchedule(RegionIdx, Unsched);
      std::tie(RegionBegin, RegionEnd) = Regions[RegionIdx];
    } else {
      Pressure[RegionIdx] = PressureAfter;
    }

    exitRegion();
  }

  if (CurrentMBB)
    finishBlock();

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  if (CLOpts.print_max_rp_after_sched) {
    dumpMaxRISCVRegPressure(MF, RISCVRegPressure::VR, *LIS, MLI, &RFI);
    dumpMaxRISCVRegPressure(MF, RISCVRegPressure::GPR, *LIS, MLI, &RFI);
  }
#endif
}

void RISCVScheduleDAGMILive::finalizeSchedule() {
  if (!CLOpts.use_reg_pressure_tracker || !LIS || Regions.empty())
    return;

  LiveIns.resize(Regions.size());
  Pressure.resize(Regions.size());

  scheduleRegionsWithRISCVRP();
}
