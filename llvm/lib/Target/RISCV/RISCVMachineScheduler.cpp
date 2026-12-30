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

/// Priority order among RISC-V register files when evaluating spill risk and
/// breaking pressure ties: VR > GPR > FPR > MR.
static constexpr RISCVRegPressure::RegKind RegKindPriority[] = {
    RISCVRegPressure::VR,
    RISCVRegPressure::GPR,
    RISCVRegPressure::FPR,
    RISCVRegPressure::MR,
};

static constexpr unsigned MinCriticalLimitForMargin = 2;
static constexpr unsigned MaxVRCriticalMargin = 4;
static constexpr unsigned MaxScalarCriticalMargin = 2;
static constexpr unsigned CriticalMarginDivisor = 4;

static unsigned getKindPriorityRank(RISCVRegPressure::RegKind Kind) {
  switch (Kind) {
  case RISCVRegPressure::VR:
    return 0;
  case RISCVRegPressure::GPR:
    return 1;
  case RISCVRegPressure::FPR:
    return 2;
  case RISCVRegPressure::MR:
    return 3;
  default:
    return RISCVRegPressure::TOTAL_KINDS;
  }
}

static unsigned getDefaultCriticalMargin(RISCVRegPressure::RegKind Kind,
                                         unsigned Limit) {
  if (Limit <= MinCriticalLimitForMargin)
    return 0;
  switch (Kind) {
  case RISCVRegPressure::VR:
    return std::min(MaxVRCriticalMargin, Limit / CriticalMarginDivisor);
  case RISCVRegPressure::GPR:
  case RISCVRegPressure::FPR:
    return std::min(MaxScalarCriticalMargin, Limit / CriticalMarginDivisor);
  case RISCVRegPressure::MR:
    return 1u;
  default:
    return 0;
  }
}

static MachineInstr *getLastMIForRegion(MachineBasicBlock::iterator RegionBegin,
                                        MachineBasicBlock::iterator RegionEnd) {
  assert(RegionBegin != RegionEnd && "Region must not be empty");
  auto It = skipDebugInstructionsBackward(std::prev(RegionEnd), RegionBegin);
  if (It->isDebugInstr())
    return nullptr;
  return &*It;
}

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

static bool tryRISCVMetric(int TryDelta, RISCVRegPressure::RegKind TryKind,
                           int CandDelta, RISCVRegPressure::RegKind CandKind,
                           GenericSchedulerBase::SchedCandidate &TryCand,
                           GenericSchedulerBase::SchedCandidate &Cand,
                           GenericSchedulerBase::CandReason Reason,
                           bool AvoidIncreaseAcrossBoundaries) {
  // Prefer a candidate that actively reduces pressure/conflicts over one that
  // does not, even across top/bottom boundaries.
  if (tryGreater(TryDelta < 0, CandDelta < 0, TryCand, Cand, Reason))
    return true;

  if (Cand.AtTop != TryCand.AtTop) {
    // For hard constraints (fixed conflicts & spill deficits), also avoid
    // picking a boundary that introduces new conflicts/spills over one that
    // does not.
    if (AvoidIncreaseAcrossBoundaries &&
        tryLess(TryDelta > 0, CandDelta > 0, TryCand, Cand, Reason))
      return true;
    return false;
  }

  // Same boundary: compare exact delta magnitude.
  if (tryLess(TryDelta, CandDelta, TryCand, Cand, Reason))
    return true;

  // Tie-break equal nonzero deltas by register file priority (VR > GPR > FPR >
  // MR). When decreasing (< 0), prefer relieving the higher-priority file; when
  // increasing (> 0), prefer avoiding the higher-priority file.
  if (TryDelta != 0 && TryKind != CandKind) {
    unsigned TryRank = getKindPriorityRank(TryKind);
    unsigned CandRank = getKindPriorityRank(CandKind);
    if (TryDelta < 0)
      return tryLess(static_cast<int>(TryRank), static_cast<int>(CandRank),
                     TryCand, Cand, Reason);
    return tryGreater(static_cast<int>(TryRank), static_cast<int>(CandRank),
                      TryCand, Cand, Reason);
  }

  return false;
}

//===----------------------------------------------------------------------===//
// RISCVPreRAMachineSchedStrategy
//===----------------------------------------------------------------------===//

RISCVPreRAMachineSchedStrategy::RISCVPreRAMachineSchedStrategy(
    const MachineSchedContext *C)
    : GenericScheduler(C), ST(&C->MF->getSubtarget<RISCVSubtarget>()),
      CLOpts(ST->getCLOpts()), VIA(ST, C->LIS), DownwardTracker(*C->LIS),
      UpwardTracker(*C->LIS), UseRISCVTrackers(CLOpts.use_reg_pressure_tracker),
      CheckCombinational(CLOpts.rp_check_combinational_alloc) {
  DownwardTracker.setCheckCombinational(CheckCombinational);
  UpwardTracker.setCheckCombinational(CheckCombinational);
}

void RISCVPreRAMachineSchedStrategy::initialize(ScheduleDAGMI *DAGIn) {
  GenericScheduler::initialize(DAGIn);

  TopEvalCache.clear();
  BotEvalCache.clear();

  if (!UseRISCVTrackers || !DAG->isTrackingPressure())
    return;

  if (!RFI || !RFI->isInitialized()) {
    OwnedRFI.init(DAG->MF, Context->RegClassInfo);
    RFI = &OwnedRFI;
  }

  // If RISCVScheduleDAGMILive did not pre-seed trackers (e.g. with a generic
  // ScheduleDAGMILive), initialize them directly from the region bounds.
  if (!TrackersReadyForRegion && DAG->begin() != DAG->end()) {
    MachineBasicBlock::iterator FirstNonDbg =
        skipDebugInstructionsForward(DAG->begin(), DAG->end());
    if (FirstNonDbg != DAG->end()) {
      RISCVLiveRegSet LiveIn =
          getRISCVLiveRegsBefore(*FirstNonDbg, *DAG->getLIS(), *RFI);
      DownwardTracker.reset(DAG->MF, LiveIn, *RFI);
      DownwardTracker.setRegionBegin(DAG->begin());
      if (MachineInstr *LastMI = getLastMIForRegion(DAG->begin(), DAG->end())) {
        RISCVLiveRegSet LiveOut =
            getRISCVLiveRegsAfter(*LastMI, *DAG->getLIS(), *RFI);
        UpwardTracker.reset(DAG->MF, LiveOut, *RFI);
      } else {
        UpwardTracker.reset(DAG->MF, LiveIn, *RFI);
      }
      RISCVDownwardRPTracker Scan(*DAG->getLIS());
      Scan.setCheckCombinational(CheckCombinational);
      Scan.advance(DAG->begin(), DAG->end(), *RFI, &LiveIn);
      RegionScheduledMaxRP = Scan.moveMaxPressure();
      TrackersReadyForRegion = true;
    }
  }

  for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K) {
    auto Kind = static_cast<RISCVRegPressure::RegKind>(K);
    unsigned Lim = RFI->getAllocatableLimit(Kind);
    unsigned Margin = getDefaultCriticalMargin(Kind, Lim);
    CriticalLimits[K] = Lim > Margin ? Lim - Margin : 0;
  }

  LLVM_DEBUG(
      dbgs() << "RISCV RP limits: GPR="
             << RFI->getAllocatableLimit(RISCVRegPressure::GPR) << "(crit "
             << CriticalLimits[RISCVRegPressure::GPR]
             << "), FPR=" << RFI->getAllocatableLimit(RISCVRegPressure::FPR)
             << "(crit " << CriticalLimits[RISCVRegPressure::FPR]
             << "), VR=" << RFI->getAllocatableLimit(RISCVRegPressure::VR)
             << "(crit " << CriticalLimits[RISCVRegPressure::VR]
             << "), MR=" << RFI->getAllocatableLimit(RISCVRegPressure::MR)
             << "(crit " << CriticalLimits[RISCVRegPressure::MR] << ")\n");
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

RISCVRPState
RISCVPreRAMachineSchedStrategy::getRISCVTrackerPressure(bool AtTop,
                                                        SUnit *SU) const {
  const MachineInstr *MI = SU->getInstr();
  if (AtTop)
    return DownwardTracker.bumpDownwardPressure(
        MI, static_cast<const RISCVRegisterInfo *>(TRI), DAG->top());
  return UpwardTracker.bumpUpwardPressure(*MI);
}

void RISCVPreRAMachineSchedStrategy::evaluateRISCVPressure(
    SUnit *SU, bool AtTop, RISCVPressureEval &Eval) const {
  Eval.reset();

  const RISCVRPTracker &Tracker =
      AtTop ? static_cast<const RISCVRPTracker &>(DownwardTracker)
            : static_cast<const RISCVRPTracker &>(UpwardTracker);
  RISCVRegPressure CurRP = Tracker.getPressure();
  RISCVRPState Spec = getRISCVTrackerPressure(AtTop, SU);

  Eval.Valid = true;

  auto AccumulatePeakDelta = [&](auto GetMetric, int &OutDelta,
                                 RISCVRegPressure::RegKind &OutPrimaryKind) {
    int TotalDelta = 0;
    for (RISCVRegPressure::RegKind K : RegKindPriority) {
      unsigned CurV = GetMetric(CurRP, K);
      unsigned PeakV = GetMetric(Spec.Peak, K);
      unsigned NewV = GetMetric(Spec.Cur, K);
      int DeltaK = 0;
      if (PeakV > CurV)
        DeltaK = static_cast<int>(PeakV - CurV);
      else if (NewV < CurV)
        DeltaK = -static_cast<int>(CurV - NewV);
      if (DeltaK != 0) {
        TotalDelta += DeltaK;
        if (OutPrimaryKind == RISCVRegPressure::TOTAL_KINDS)
          OutPrimaryKind = K;
      }
    }
    OutDelta = TotalDelta;
  };

  // 1) Fixed-register conflicts (e.g. VMV0 / $v0, GPRX1, MR0).
  AccumulatePeakDelta(
      [](const RISCVRegPressure &RP, RISCVRegPressure::RegKind K) {
        return RP.getFixedConflicts(K);
      },
      Eval.FixedConflictDelta, Eval.PrimaryConflictKind);

  // 2) Combinational allocatability deficit / spill risk.
  AccumulatePeakDelta(
      [](const RISCVRegPressure &RP, RISCVRegPressure::RegKind K) {
        return RP.getAllocDeficit(K);
      },
      Eval.AllocDeficitDelta, Eval.PrimaryExcessKind);

  // 3) Critical pressure (per-file when approaching register limits).
  int BestCritDelta = 0;
  bool HasCritDelta = false;
  for (RISCVRegPressure::RegKind K : RegKindPriority) {
    unsigned CritLim = CriticalLimits[K];
    unsigned CurN = CurRP.getNumRegs(K);
    unsigned PeakN = Spec.Peak.getNumRegs(K);
    unsigned NewN = Spec.Cur.getNumRegs(K);
    if (PeakN <= CritLim && CurN <= CritLim)
      continue;

    int DeltaK = 0;
    int PeakOver = PeakN > CritLim ? static_cast<int>(PeakN - CritLim) : 0;
    int CurOver = CurN > CritLim ? static_cast<int>(CurN - CritLim) : 0;
    if (PeakOver > CurOver)
      DeltaK = PeakOver - CurOver;
    else if (NewN < CurN && CurOver > 0)
      DeltaK = static_cast<int>(NewN) - static_cast<int>(CurN);

    if (DeltaK != 0 && (!HasCritDelta || (DeltaK < 0 && BestCritDelta >= 0) ||
                        (DeltaK > BestCritDelta && BestCritDelta >= 0))) {
      BestCritDelta = DeltaK;
      Eval.PrimaryCriticalKind = K;
      HasCritDelta = true;
    }
  }
  if (HasCritDelta)
    Eval.CriticalDelta = BestCritDelta;

  // 4) Tuple weight delta and partial-tuple opening delta (inactive lanes
  //    newly reserved when opening a tuple via a subregister operand).
  int TupleDelta = 0;
  for (RISCVRegPressure::RegKind K : RegKindPriority) {
    unsigned CurWT = CurRP.getTuplesWeight(K);
    unsigned PeakWT = Spec.Peak.getTuplesWeight(K);
    unsigned NewWT = Spec.Cur.getTuplesWeight(K);
    if (PeakWT > CurWT)
      TupleDelta += static_cast<int>(PeakWT - CurWT);
    else if (NewWT < CurWT)
      TupleDelta -= static_cast<int>(CurWT - NewWT);
  }
  Eval.TupleWeightDelta = TupleDelta;

  int PartialTupleDelta = 0;
  {
    const MachineInstr *MI = SU->getInstr();
    const RISCVLiveRegSet &CurLive = Tracker.getLiveRegs();
    SmallDenseMap<unsigned, LaneBitmask, 4> NewPartialMasks;
    for (const MachineOperand &MO : const_mi_bundle_ops(*MI)) {
      if (!MO.isReg() || !MO.getReg().isVirtual() || MO.getSubReg() == 0)
        continue;
      bool OpensReg =
          AtTop ? (MO.isDef() && !MO.isDead())
                : (MO.isUse() && MO.readsReg() && !MO.isInternalRead());
      if (!OpensReg)
        continue;
      Register Reg = MO.getReg();
      if (CurLive.VirtRegs.count(Reg.id()))
        continue;
      const RISCVRegClassAllocInfo &Info =
          RFI->getRCInfo(DAG->MRI.getRegClass(Reg));
      if (!Info.IsTuple || Info.Kind == RISCVRegPressure::TOTAL_KINDS ||
          Info.RegWeight <= 1)
        continue;
      NewPartialMasks[Reg.id()] |= TRI->getSubRegIndexLaneMask(MO.getSubReg());
    }
    for (const auto &[RegNum, Mask] : NewPartialMasks) {
      Register Reg(RegNum);
      const RISCVRegClassAllocInfo &Info =
          RFI->getRCInfo(DAG->MRI.getRegClass(Reg));
      LaneBitmask MaxMask = DAG->MRI.getMaxLaneMaskForVReg(Reg);
      LaneBitmask Covered = Mask & MaxMask;
      if (Covered != MaxMask) {
        unsigned ActLanes = llvm::popcount(
            static_cast<unsigned>(RFI->getRelMask(Info, Covered)));
        if (Info.RegWeight > ActLanes)
          PartialTupleDelta += static_cast<int>(Info.RegWeight - ActLanes);
      }
    }
  }
  Eval.PartialTupleDelta = PartialTupleDelta;

  // 5) Region max pressure delta (only when exceeding current scheduled max).
  for (RISCVRegPressure::RegKind K : RegKindPriority) {
    unsigned MaxSeen = RegionScheduledMaxRP.getNumRegs(K);
    unsigned PeakN = Spec.Peak.getNumRegs(K);
    if (PeakN > MaxSeen) {
      int DeltaK = static_cast<int>(PeakN - MaxSeen);
      if (Eval.PrimaryMaxKind == RISCVRegPressure::TOTAL_KINDS ||
          DeltaK > Eval.MaxDelta) {
        Eval.MaxDelta = DeltaK;
        Eval.PrimaryMaxKind = K;
      }
    }
  }
}

const RISCVPressureEval &
RISCVPreRAMachineSchedStrategy::getOrEvaluatePressure(SUnit *SU,
                                                      bool AtTop) const {
  auto &Cache = AtTop ? TopEvalCache : BotEvalCache;
  auto It = Cache.find(SU->NodeNum);
  if (It != Cache.end())
    return It->second;
  RISCVPressureEval &Eval = Cache[SU->NodeNum];
  evaluateRISCVPressure(SU, AtTop, Eval);
  return Eval;
}

bool RISCVPreRAMachineSchedStrategy::tryCandidate(SchedCandidate &Cand,
                                                  SchedCandidate &TryCand,
                                                  SchedBoundary *Zone) const {
  // Initialize the candidate if needed.
  if (!Cand.isValid()) {
    TryCand.Reason = FirstValid;
    return true;
  }

  bool UseCustomRP =
      UseRISCVTrackers && TrackersReadyForRegion && DAG->isTrackingPressure();
  const RISCVPressureEval *CandEval = nullptr;
  const RISCVPressureEval *TryEval = nullptr;
  if (UseCustomRP) {
    CandEval = &getOrEvaluatePressure(Cand.SU, Cand.AtTop);
    TryEval = &getOrEvaluatePressure(TryCand.SU, TryCand.AtTop);
    UseCustomRP = CandEval->Valid && TryEval->Valid;
  }

  // 1) Fixed-register conflicts (highest priority: prevents overlapping fixed
  //    registers such as VMV0 / $v0, GPRX1, MR0 even before biasPhysReg).
  if (UseCustomRP &&
      (TryEval->FixedConflictDelta != 0 || CandEval->FixedConflictDelta != 0)) {
    if (tryRISCVMetric(TryEval->FixedConflictDelta,
                       TryEval->PrimaryConflictKind,
                       CandEval->FixedConflictDelta,
                       CandEval->PrimaryConflictKind, TryCand, Cand, RegExcess,
                       /*AvoidIncreaseAcrossBoundaries=*/true))
      return TryCand.Reason != NoCand;
  }

  // 2) Bias PhysReg Defs and copies to their uses and defs respectively.
  if (tryGreater(biasPhysReg(TryCand.SU, TryCand.AtTop),
                 biasPhysReg(Cand.SU, Cand.AtTop), TryCand, Cand, PhysReg))
    return TryCand.Reason != NoCand;

  // 3) Avoid exceeding target register limits or combinational allocatability
  //    constraints (LMUL alignment, segment contiguity, NoV0, GPRPair, GPRC).
  if (UseCustomRP) {
    if (TryEval->AllocDeficitDelta != 0 || CandEval->AllocDeficitDelta != 0) {
      if (tryRISCVMetric(TryEval->AllocDeficitDelta, TryEval->PrimaryExcessKind,
                         CandEval->AllocDeficitDelta,
                         CandEval->PrimaryExcessKind, TryCand, Cand, RegExcess,
                         /*AvoidIncreaseAcrossBoundaries=*/true))
        return TryCand.Reason != NoCand;
      if (Cand.AtTop == TryCand.AtTop &&
          tryLess(TryEval->TupleWeightDelta, CandEval->TupleWeightDelta,
                  TryCand, Cand, RegExcess))
        return TryCand.Reason != NoCand;
    }

    // 4) Avoid increasing critical pressure when approaching register limits.
    if (TryEval->CriticalDelta != 0 || CandEval->CriticalDelta != 0) {
      if (tryRISCVMetric(TryEval->CriticalDelta, TryEval->PrimaryCriticalKind,
                         CandEval->CriticalDelta, CandEval->PrimaryCriticalKind,
                         TryCand, Cand, RegCritical,
                         /*AvoidIncreaseAcrossBoundaries=*/false))
        return TryCand.Reason != NoCand;
      if (Cand.AtTop == TryCand.AtTop &&
          tryLess(TryEval->TupleWeightDelta, CandEval->TupleWeightDelta,
                  TryCand, Cand, RegCritical))
        return TryCand.Reason != NoCand;
    }
  } else {
    if (DAG->isTrackingPressure() &&
        tryPressure(TryCand.RPDelta.Excess, Cand.RPDelta.Excess, TryCand, Cand,
                    RegExcess, TRI, DAG->MF))
      return TryCand.Reason != NoCand;

    if (DAG->isTrackingPressure() &&
        tryPressure(TryCand.RPDelta.CriticalMax, Cand.RPDelta.CriticalMax,
                    TryCand, Cand, RegCritical, TRI, DAG->MF))
      return TryCand.Reason != NoCand;
  }

  bool SameBoundary = Zone != nullptr;
  if (SameBoundary) {
    if (Rem.IsAcyclicLatencyLimited && !Zone->getCurrMOps() &&
        tryLatency(TryCand, Cand, *Zone))
      return TryCand.Reason != NoCand;

    if (tryLess(Zone->getLatencyStallCycles(TryCand.SU),
                Zone->getLatencyStallCycles(Cand.SU), TryCand, Cand, Stall))
      return TryCand.Reason != NoCand;
  }

  // Keep clustered nodes together.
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
    if (tryLess(getWeakLeft(TryCand.SU, TryCand.AtTop),
                getWeakLeft(Cand.SU, Cand.AtTop), TryCand, Cand, Weak))
      return TryCand.Reason != NoCand;
  }

  // Avoid increasing the max pressure of the entire region, and avoid opening
  // additional partially-live tuples when an already-open tuple or scalar
  // instruction can be scheduled instead.
  if (UseCustomRP) {
    if (TryEval->MaxDelta != 0 || CandEval->MaxDelta != 0) {
      if (tryRISCVMetric(TryEval->MaxDelta, TryEval->PrimaryMaxKind,
                         CandEval->MaxDelta, CandEval->PrimaryMaxKind, TryCand,
                         Cand, RegMax, /*AvoidIncreaseAcrossBoundaries=*/false))
        return TryCand.Reason != NoCand;
      if (Cand.AtTop == TryCand.AtTop &&
          tryLess(TryEval->TupleWeightDelta, CandEval->TupleWeightDelta,
                  TryCand, Cand, RegMax))
        return TryCand.Reason != NoCand;
    }
    if (Cand.AtTop == TryCand.AtTop &&
        (TryEval->PartialTupleDelta != 0 || CandEval->PartialTupleDelta != 0) &&
        tryLess(TryEval->PartialTupleDelta, CandEval->PartialTupleDelta,
                TryCand, Cand, RegMax))
      return TryCand.Reason != NoCand;
  } else if (DAG->isTrackingPressure() &&
             tryPressure(TryCand.RPDelta.CurrentMax, Cand.RPDelta.CurrentMax,
                         TryCand, Cand, RegMax, TRI, DAG->MF)) {
    return TryCand.Reason != NoCand;
  }

  if (SameBoundary) {
    TryCand.initResourceDelta(DAG, SchedModel);
    if (tryLess(TryCand.ResDelta.CritResources, Cand.ResDelta.CritResources,
                TryCand, Cand, ResourceReduce))
      return TryCand.Reason != NoCand;
    if (tryGreater(TryCand.ResDelta.DemandedResources,
                   Cand.ResDelta.DemandedResources, TryCand, Cand,
                   ResourceDemand))
      return TryCand.Reason != NoCand;

    if (!RegionPolicy.DisableLatencyHeuristic && TryCand.Policy.ReduceLatency &&
        !Rem.IsAcyclicLatencyLimited && tryLatency(TryCand, Cand, *Zone))
      return TryCand.Reason != NoCand;

    if ((Zone->isTop() && TryCand.SU->NodeNum < Cand.SU->NodeNum) ||
        (!Zone->isTop() && TryCand.SU->NodeNum > Cand.SU->NodeNum))
      TryCand.Reason = NodeOrder;
  }

  // RISC-V specific VSETVLI heuristic when TryCand isn't selected or only
  // selected by NodeOrder.
  if (TryCand.Reason != NodeOrder && TryCand.Reason != NoCand)
    return true;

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
  if (UseRISCVTrackers && TrackersReadyForRegion && DAG->isTrackingPressure()) {
    MachineInstr *MI = SU->getInstr();
    RISCVRegPressure PrevMax = RegionScheduledMaxRP;
    if (IsTopNode) {
      DownwardTracker.advance(*MI);
      RegionScheduledMaxRP =
          maxPerRegFile(RegionScheduledMaxRP, DownwardTracker.getMaxPressure());
    } else {
      UpwardTracker.recede(*MI);
      RegionScheduledMaxRP =
          maxPerRegFile(RegionScheduledMaxRP, UpwardTracker.getMaxPressure());
    }
    DownwardTracker.setRegionBegin(DAG->top());

    // Top downward evaluation depends on LIS indices (which bottom moves also
    // update), so always refresh TopEvalCache and invalidate TopCand on bottom
    // moves. Invalidate BotCand/BotEvalCache when Bot moved or region max grew.
    TopEvalCache.clear();
    if (!IsTopNode)
      TopCand.SU = nullptr;
    if (!IsTopNode || RegionScheduledMaxRP != PrevMax) {
      BotEvalCache.clear();
      BotCand.SU = nullptr;
    }
    if (RegionScheduledMaxRP != PrevMax)
      TopCand.SU = nullptr;
  }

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
  auto &S = static_cast<RISCVPreRAMachineSchedStrategy &>(*SchedImpl);
  if (!S.useRISCVTrackers() || !LIS || !ShouldTrackPressure) {
    ScheduleDAGMILive::schedule();
    return;
  }
  // Collect all scheduling regions; actual scheduling happens in
  // finalizeSchedule() with batch LiveIns/LiveOuts and post-schedule checks.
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

DenseMap<MachineInstr *, RISCVLiveRegSet>
RISCVScheduleDAGMILive::getRegionLiveOutMap() const {
  assert(!Regions.empty());
  std::vector<MachineInstr *> RegionLastMIs;
  RegionLastMIs.reserve(Regions.size());
  for (auto &[RegBegin, RegEnd] : reverse(Regions)) {
    if (RegBegin == RegEnd)
      continue;
    if (MachineInstr *LastMI = getLastMIForRegion(RegBegin, RegEnd))
      RegionLastMIs.push_back(LastMI);
  }
  return getRISCVLiveRegMap(RegionLastMIs, /*After=*/true, *LIS, RFI);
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
  auto &S = static_cast<RISCVPreRAMachineSchedStrategy &>(*SchedImpl);

  RFI.init(MF, RegClassInfo);
  BBLiveInMap = getRegionLiveInMap();
  auto LiveOutMap = getRegionLiveOutMap();
  LiveOuts.resize(Regions.size());
  for (unsigned I = 0, E = Regions.size(); I != E; ++I) {
    if (MachineInstr *LastMI =
            getLastMIForRegion(Regions[I].first, Regions[I].second))
      LiveOuts[I] = LiveOutMap.lookup(LastMI);
  }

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

    S.getDownwardTracker().reset(MF, LiveIns[RegionIdx], RFI);
    S.getDownwardTracker().setRegionBegin(RegionBegin);
    S.getUpwardTracker().reset(MF, LiveOuts[RegionIdx], RFI);
    S.setRegionPressureState(PressureBefore, &RFI);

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

    S.clearRegionTrackerState();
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
  auto &S = static_cast<RISCVPreRAMachineSchedStrategy &>(*SchedImpl);
  if (!S.useRISCVTrackers() || !LIS || Regions.empty())
    return;

  LiveIns.resize(Regions.size());
  Pressure.resize(Regions.size());

  scheduleRegionsWithRISCVRP();
}
