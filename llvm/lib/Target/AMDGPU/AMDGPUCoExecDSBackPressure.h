//===- AMDGPUCoExecDSBackPressure.h - DS read back-pressure -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Release cycles for DS reads in the CoExec scheduling strategy, derived from
/// the deadlines of their consumers and barriers.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUCOEXECDSBACKPRESSURE_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUCOEXECDSBACKPRESSURE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineScheduler.h"
#include <cstdint>
#include <limits>
#include <optional>

namespace llvm {

class SIInstrInfo;

/// Estimating the back-pressure on DS reads lets us schedule DS reads closer to
/// when they're actually needed, avoiding too early scheduling and increased
/// register pressure. A read has two kinds of deadlines:
/// - Consumer: its data consumers (mostly WMMAs) must not wait for it.
/// - Barrier: the nodes ordered after it (tensor loads, fences, barriers, the
///   next phase's reads) must not be delayed past their own latest issue
///   cycle, and it must complete in time for the fences after it, the next
///   loop iteration, and the region end.
///
/// The reads are packed backward from these deadlines under single issue and
/// the DS buffer, preferring free E-slots. Before its release cycle, a read
/// competes as if it stalled until then (tryEffectiveStall) and loses ties
/// (tryDSReadRelease); after it, the read wins ties. Regions without WMMAs
/// are left alone.
///
/// Terms:
/// - E-slot / I-slot: a stage of a WMMA window that admits DS but not
///   VALU/TRANS/WMMA, or that admits VALU/TRANS.
/// - E-slot work: other work that can issue in E-slots (SALU, VMEM, SMEM, DS
///   writes, ...) and so competes with DS reads for them.
/// - Phase: DS reads grouped by the fences and other non-data dependences
///   between them. A read's phase is the length of the longest such chain of
///   reads before it, so the reads of one phase are not ordered against each
///   other. A phase issues after the earlier phases and bounds their
///   deadlines.
class DSBackPressure {
public:
  /// Initialize the DS back pressure tracker for a scheduling region.
  void initRegion(ScheduleDAGMI *DAG, const SIInstrInfo &SII,
                  unsigned BufferSize, unsigned BufferCycles,
                  bool IsWholeLoopBody);
  bool isEnabled() const { return Enabled; }
  /// Recompute release cycles if a DS read is a candidate in \p Zone.
  void update(SchedBoundary &Zone);
  /// Inform the tracker that \p SU has been scheduled.
  void noteScheduled(const SUnit &SU);
  bool isDSRead(const SUnit &SU) const { return isA(SU, IsDSRead); }
  bool isWMMA(const SUnit &SU) const { return isA(SU, IsWMMA); }
  /// \returns the release cycle of DS read \p SU at the current pick, if
  /// computed.
  std::optional<unsigned> getRelease(const SUnit &SU) const;
  /// \returns true if DS read \p SU has a data consumer in the region.
  bool hasConsumer(const SUnit &SU) const {
    return isDSRead(SU) && Reads[Nodes[SU.NodeNum].Idx].HasConsumer;
  }

private:
  enum NodeFlag : uint8_t {
    IsDSRead = 1 << 0,
    IsWMMA = 1 << 1,
    IsVALU = 1 << 2,
    IsESlotWork = 1 << 3,
    IsFence = 1 << 4,
    IsDSWait = 1 << 5,
  };
  // Far from overflow for sums of latencies and slots and safe to use for
  // min/max operations.
  static constexpr int Inf = std::numeric_limits<int>::max() / 4;
  static constexpr unsigned NoFence = ~0u;
  struct NodeInfo {
    // Region constants (initRegion).
    uint8_t Flags = 0;
    /// Index into Reads or WMMAs.
    unsigned Idx = 0;
    // Per update, forward pass: lower bound on the issue cycle.
    int Earliest = 0;
    // Per update, backward walk: latest issue cycle; for a DS read, the
    // requirement it passes to earlier phases (packPhase).
    int Latest = 0;
  };

  struct ReadInfo {
    unsigned Node = 0;
    unsigned Latency = 0;
    /// Region constants: whether the read has an in-region data consumer,
    /// and the first fence after it through a non-data successor, before the
    /// next DS read (NoFence if none). Latest cannot decrease along a
    /// dependence path, so that fence has the least Latest of those fences;
    /// fences after the next read bound that read and, through it, this one.
    bool HasConsumer = false;
    unsigned Fence = NoFence;
    int Deadline = -Inf, Release = -Inf;
  };

  struct WMMAInfo {
    unsigned Node = 0;
    /// Cycles until the next WMMA may issue.
    unsigned Distance = 1;
    unsigned ISlots = 0;
    /// E-slots of the window, as a bit mask of stages.
    uint32_t ESlotMask = 0;
    int Forecast = 0;
  };

  /// The DS reads of one phase and the other nodes reached from them through
  /// non-data paths but not from a later phase's reads.
  struct PhaseInfo {
    /// Indices into Nodes, reverse topological order.
    SmallVector<unsigned, 0> Nodes;
    /// Indices into Reads, reverse topological order.
    SmallVector<unsigned, 0> Reads;
  };

  bool is(unsigned Node, uint8_t Flag) const {
    return Nodes[Node].Flags & Flag;
  }
  bool isA(const SUnit &SU, uint8_t Flag) const {
    return Enabled && SU.NodeNum < Nodes.size() && is(SU.NodeNum, Flag);
  }
  bool isInRegion(const SDep &Dep) const {
    return !Dep.isWeak() && Dep.getSUnit()->NodeNum < Nodes.size();
  }
  int getIssueCycle(unsigned Node) const {
    return static_cast<int>(DAG->SUnits[Node].TopReadyCycle);
  }
  /// Issue cycle if scheduled, else the expected issue cycle.
  int getIssueOrExpected(unsigned Node) const {
    return DAG->SUnits[Node].isScheduled ? getIssueCycle(Node)
                                         : getExpectedIssue(Node);
  }
  /// WMMA forecast, or the lower bound for other nodes.
  int getExpectedIssue(unsigned Node) const {
    return is(Node, IsWMMA) ? WMMAs[Nodes[Node].Idx].Forecast
                            : Nodes[Node].Earliest;
  }
  unsigned getVALURank(unsigned Node) const {
    return llvm::lower_bound(VALUDepths, int(DAG->SUnits[Node].getDepth())) -
           VALUDepths.begin();
  }
  /// \returns true if \p PredDep is an anti edge from a consumer of the value
  /// a loop-carried read (refill) overwrites. That consumer is where the next
  /// iteration consumes the refilled value.
  bool isRefillConsumer(const SDep &PredDep) const {
    return isInRegion(PredDep) && PredDep.getKind() == SDep::Anti &&
           !is(PredDep.getSUnit()->NodeNum, IsDSRead);
  }
  //
  // Helper
  //
  int getLatestFromSuccs(unsigned Node, bool SkipData) const;
  int getConsumerDeadline(unsigned Node) const;
  int getCompletionBound(const ReadInfo &Read, int DSWaitCycle) const;
  int getLatestIssue(ArrayRef<int> Planned, int Deadline) const;
  int getEarliestIssue(ArrayRef<int> Planned, int Earliest, int Cycle) const;

  //
  // initRegion steps.
  //
  void classifyNodes(const SIInstrInfo &SII);
  void assignPhases();
  void initWMMAWindows(const SIInstrInfo &SII);
  void initVALUDepths();
  void initReadFacts(bool IsWholeLoopBody);

  //
  // update() steps.
  //
  void computeForecast(int Cycle);
  void computeReleases(int Cycle);
  void packPhase(MutableArrayRef<unsigned> PhaseReads, int Cycle,
                 ArrayRef<int> Free, BitVector &Taken,
                 ArrayRef<int> EarlierAsap, int &MinSlack);

  ScheduleDAGMI *DAG = nullptr;
  bool Enabled = false;
  /// Whole single-block loop body with at least one refill.
  bool HasLoopRefills = false;
  // Number of DS operations that can be outstanding at the same time.
  unsigned BufferSize = 0;
  // How many cycles a DS operation is considered outstanding: the average
  // over the region's DS operations.
  unsigned BufferCycles = 0;
  int RegionEnd = 0;
  // Node information about all nodes in the region.
  SmallVector<NodeInfo, 0> Nodes;
  // Topological (top-down) iteration order of the nodes in the region.
  SmallVector<unsigned, 0> Topo;
  // Additional information about reads in the region.
  SmallVector<ReadInfo, 0> Reads;
  // WMMAs in the region, in ascending order of their static depth.
  SmallVector<WMMAInfo, 0> WMMAs;
  // The phases, earliest first.
  SmallVector<PhaseInfo, 0> Phases;
  // The last WMMA that was scheduled as index into the list of WMMA, -1 if
  // none.
  int LastWMMA = -1;
  // I-slots in the windows of the unscheduled WMMAs.
  unsigned RemainingISlots = 0;

  // Sum of distances over all unscheduled WMMAs, where the distance is the
  // number of cycles between a WMMA's start and the next possible WMMA.
  unsigned RemainingDistance = 0;
  /// VALU/TRANS work: distinct depths, and the number of unscheduled nodes
  /// per depth.
  SmallVector<int, 0> VALUDepths;
  SmallVector<unsigned, 0> NumVALUPerDepth;
  /// Unscheduled E-slot work.
  unsigned RemainingESlotWork = 0;
  /// Release cycles are current (no node scheduled since the update).
  bool Valid = false;
  unsigned NumScheduled = 0;
};

} // End namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUCOEXECDSBACKPRESSURE_H
