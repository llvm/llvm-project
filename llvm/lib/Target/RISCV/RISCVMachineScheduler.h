//===--- RISCVMachineScheduler.h - Custom RISC-V MI scheduler ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Custom RISC-V MI scheduler.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVMACHINESCHEDULER_H
#define LLVM_LIB_TARGET_RISCV_RISCVMACHINESCHEDULER_H

#include "RISCVRegPressure.h"
#include "RISCVSubtarget.h"
#include "RISCVVSETVLIInfoAnalysis.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineScheduler.h"
#include <array>
#include <memory>
#include <utility>

namespace llvm {

/// Summary of speculative RISCVRegPressure evaluation for a scheduling
/// candidate.
struct RISCVPressureEval {
  bool Valid = false;
  int FixedConflictDelta = 0;
  int AllocDeficitDelta = 0;
  int CriticalDelta = 0;
  int TupleWeightDelta = 0;
  int PartialTupleDelta = 0;
  int MaxDelta = 0;
  RISCVRegPressure::RegKind PrimaryConflictKind = RISCVRegPressure::TOTAL_KINDS;
  RISCVRegPressure::RegKind PrimaryExcessKind = RISCVRegPressure::TOTAL_KINDS;
  RISCVRegPressure::RegKind PrimaryCriticalKind = RISCVRegPressure::TOTAL_KINDS;
  RISCVRegPressure::RegKind PrimaryMaxKind = RISCVRegPressure::TOTAL_KINDS;

  void reset() { *this = RISCVPressureEval(); }
};

/// A GenericScheduler implementation for RISC-V pre-RA scheduling.
class RISCVPreRAMachineSchedStrategy : public GenericScheduler {
  const RISCVSubtarget *ST;
  const RISCVOptions &CLOpts;
  RISCV::RISCVVSETVLIInfoAnalysis VIA;
  RISCV::VSETVLIInfo TopInfo;
  RISCV::VSETVLIInfo BottomInfo;

  // RISC-V custom register pressure tracking state.
  const RISCVRegFileInfo *RFI = nullptr;
  RISCVRegFileInfo OwnedRFI;
  mutable RISCVDownwardRPTracker DownwardTracker;
  mutable RISCVUpwardRPTracker UpwardTracker;

  std::array<unsigned, RISCVRegPressure::TOTAL_KINDS> CriticalLimits = {};
  RISCVRegPressure RegionScheduledMaxRP;

  // Per-step candidate pressure evaluation caches (invalidated in schedNode).
  mutable SmallDenseMap<unsigned, RISCVPressureEval, 16> TopEvalCache;
  mutable SmallDenseMap<unsigned, RISCVPressureEval, 16> BotEvalCache;

  bool UseRISCVTrackers = false;
  bool CheckCombinational = true;
  bool TrackersReadyForRegion = false;

  RISCV::VSETVLIInfo getVSETVLIInfo(const MachineInstr *MI) const;
  bool tryVSETVLIInfo(const RISCV::VSETVLIInfo &TryInfo,
                      const RISCV::VSETVLIInfo &CandInfo,
                      SchedCandidate &TryCand, SchedCandidate &Cand,
                      CandReason Reason) const;

  RISCVRPState getRISCVTrackerPressure(bool AtTop, SUnit *SU) const;
  void evaluateRISCVPressure(SUnit *SU, bool AtTop,
                             RISCVPressureEval &Eval) const;
  const RISCVPressureEval &getOrEvaluatePressure(SUnit *SU, bool AtTop) const;

public:
  RISCVPreRAMachineSchedStrategy(const MachineSchedContext *C);

  void initialize(ScheduleDAGMI *DAG) override;
  void schedNode(SUnit *SU, bool IsTopNode) override;

  bool useRISCVTrackers() const { return UseRISCVTrackers; }

  RISCVDownwardRPTracker &getDownwardTracker() { return DownwardTracker; }
  RISCVUpwardRPTracker &getUpwardTracker() { return UpwardTracker; }

  void setRegionPressureState(const RISCVRegPressure &InitialMaxRP,
                              const RISCVRegFileInfo *ExtRFI) {
    RegionScheduledMaxRP = InitialMaxRP;
    RFI = ExtRFI;
    TrackersReadyForRegion = true;
  }

  void clearRegionTrackerState() { TrackersReadyForRegion = false; }

protected:
  bool tryCandidate(SchedCandidate &Cand, SchedCandidate &TryCand,
                    SchedBoundary *Zone) const override;
  void enterMBB(MachineBasicBlock *MBB) override;
  void leaveMBB() override;
};

using RISCVRegionBoundaries =
    std::pair<MachineBasicBlock::iterator, MachineBasicBlock::iterator>;

/// Custom ScheduleDAGMILive for RISC-V, modeled after GCNScheduleDAGMILive.
/// Collects scheduling regions, computes batch LiveIns and baseline real
/// RISCVRegPressure, and reverts region schedules that strictly worsen spill
/// or fixed-register conflict risk.
class RISCVScheduleDAGMILive final : public ScheduleDAGMILive {
  const RISCVSubtarget &ST;
  const RISCVOptions &CLOpts;
  RISCVRegFileInfo RFI;

  SmallVector<RISCVRegionBoundaries, 32> Regions;
  SmallVector<RISCVLiveRegSet, 32> LiveIns;
  SmallVector<RISCVLiveRegSet, 32> LiveOuts;
  SmallVector<RISCVRegPressure, 32> Pressure;

  DenseMap<const MachineBasicBlock *, RISCVLiveRegSet> MBBLiveIns;
  DenseMap<MachineInstr *, RISCVLiveRegSet> BBLiveInMap;

  DenseMap<MachineInstr *, RISCVLiveRegSet> getRegionLiveInMap() const;
  DenseMap<MachineInstr *, RISCVLiveRegSet> getRegionLiveOutMap() const;

  void computeBlockPressure(unsigned RegionIdx, const MachineBasicBlock *MBB);
  RISCVRegPressure getRealRegPressure(unsigned RegionIdx) const;

  void modifyRegionSchedule(unsigned RegionIdx,
                            ArrayRef<MachineInstr *> MIOrder);

  bool shouldRevertScheduling(const RISCVRegPressure &Before,
                              const RISCVRegPressure &After) const;

  void scheduleRegionsWithRISCVRP();

public:
  RISCVScheduleDAGMILive(MachineSchedContext *C,
                         std::unique_ptr<MachineSchedStrategy> S);

  void schedule() override;
  void finalizeSchedule() override;
};

} // end namespace llvm

#endif
