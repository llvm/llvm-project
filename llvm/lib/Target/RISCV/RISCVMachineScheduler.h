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
#include <memory>
#include <utility>

namespace llvm {

/// A GenericScheduler implementation for RISCV pre RA scheduling.
class RISCVPreRAMachineSchedStrategy : public GenericScheduler {
  const RISCVSubtarget *ST;
  RISCV::RISCVVSETVLIInfoAnalysis VIA;
  RISCV::VSETVLIInfo TopInfo;
  RISCV::VSETVLIInfo BottomInfo;

  RISCV::VSETVLIInfo getVSETVLIInfo(const MachineInstr *MI) const;
  bool tryVSETVLIInfo(const RISCV::VSETVLIInfo &TryInfo,
                      const RISCV::VSETVLIInfo &CandInfo,
                      SchedCandidate &TryCand, SchedCandidate &Cand,
                      CandReason Reason) const;

public:
  RISCVPreRAMachineSchedStrategy(const MachineSchedContext *C)
      : GenericScheduler(C), ST(&C->MF->getSubtarget<RISCVSubtarget>()),
        VIA(ST, C->LIS) {}

protected:
  bool tryCandidate(SchedCandidate &Cand, SchedCandidate &TryCand,
                    SchedBoundary *Zone) const override;
  void enterMBB(MachineBasicBlock *MBB) override;
  void leaveMBB() override;
  void schedNode(SUnit *SU, bool IsTopNode) override;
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
  SmallVector<RISCVRegPressure, 32> Pressure;

  DenseMap<const MachineBasicBlock *, RISCVLiveRegSet> MBBLiveIns;
  DenseMap<MachineInstr *, RISCVLiveRegSet> BBLiveInMap;

  DenseMap<MachineInstr *, RISCVLiveRegSet> getRegionLiveInMap() const;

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
