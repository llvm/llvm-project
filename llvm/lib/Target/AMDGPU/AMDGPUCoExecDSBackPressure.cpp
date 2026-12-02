//===- AMDGPUCoExecDSBackPressure.cpp - DS read back-pressure -------------===//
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

#include "AMDGPUCoExecDSBackPressure.h"
#include "AMDGPUCoExecInfo.h"
#include "SIInstrInfo.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/bit.h"
#include "llvm/CodeGen/ScheduleDAG.h"
#include "llvm/Support/AtomicOrdering.h"
#include "llvm/Support/Debug.h"

using namespace llvm;
using namespace llvm::AMDGPU;

#define DEBUG_TYPE "amdgpu-coexec-ds-bp"

// Above this many SUnits, DS back-pressure is off.
static constexpr unsigned MaxDSBPRegionSize = 5000;

// Safety margin (cycles) on the completion of loop-carried DS reads before the
// next iteration. It covers the model's optimism, e.g. DS operations already in
// flight; without it, loop headers wait for outstanding DS reads.
static constexpr int CompletionMargin = 32;

/// \returns true if \p MI waits for all outstanding DS operations.
static bool isDSWait(const MachineInstr &MI) {
  if (MI.getOpcode() == AMDGPU::S_WAIT_DSCNT)
    return true;
  if (MI.getOpcode() != AMDGPU::ATOMIC_FENCE || !MI.getOperand(0).isImm())
    return false;
  auto Ordering = static_cast<AtomicOrdering>(MI.getOperand(0).getImm());
  return Ordering == AtomicOrdering::Release ||
         Ordering == AtomicOrdering::AcquireRelease ||
         Ordering == AtomicOrdering::SequentiallyConsistent;
}

void DSBackPressure::initRegion(ScheduleDAGMI *SchedDAG, const SIInstrInfo &SII,
                                unsigned DSBufferSize, unsigned DSBufferCycles,
                                bool IsWholeLoopBody) {
  Enabled = false;
  Valid = false;
  DAG = SchedDAG;
  LastWMMA = -1;
  NumScheduled = 0;
  classifyNodes(SII);
  if (Reads.empty() || WMMAs.empty() || Nodes.size() > MaxDSBPRegionSize)
    return;

  // Perform a topological sort of the region and store the topological order
  // for future use.
  ScheduleDAGTopologicalSort TopoSort(DAG->SUnits, &DAG->ExitSU);
  TopoSort.InitDAGTopologicalSorting();
  Topo.assign(TopoSort.begin(), TopoSort.end());

  assignPhases();
  initWMMAWindows(SII);
  initVALUDepths();
  initReadFacts(IsWholeLoopBody);

  BufferSize = DSBufferSize;
  BufferCycles = DSBufferCycles;
  assert(BufferSize && BufferCycles && "DS HardwareUnit without a buffer");

  Enabled = true;
}

// Classify the nodes in the region by flavor and which co-execution stages they
// can or need to occupy.
void DSBackPressure::classifyNodes(const SIInstrInfo &SII) {
  Nodes.assign(DAG->SUnits.size(), NodeInfo());
  Reads.clear();
  WMMAs.clear();
  VALUDepths.clear();
  RemainingESlotWork = 0;
  for (SUnit &SU : DAG->SUnits) {
    const MachineInstr &MI = *SU.getInstr();
    NodeInfo &NI = Nodes[SU.NodeNum];
    InstructionFlavor Flavor = classifyFlavor(MI, SII);
    if (Flavor == InstructionFlavor::DS && MI.mayLoad() && !MI.mayStore()) {
      NI.Flags |= IsDSRead;
      NI.Idx = Reads.size();
      // Matches the latency of its data edges.
      Reads.push_back({SU.NodeNum, SII.getInstrLatency(nullptr, MI)});
    } else if (Flavor == InstructionFlavor::WMMA) {
      NI.Flags |= IsWMMA;
      WMMAs.emplace_back().Node = SU.NodeNum;
    } else if (Flavor == InstructionFlavor::Fence) {
      NI.Flags |= IsFence;
    } else {
      CoExecMaskT Mask = getCoExecMask(Flavor);
      if (any(Mask & (CoExecMask::VALU | CoExecMask::TRANS))) {
        NI.Flags |= IsVALU;
        VALUDepths.push_back(SU.getDepth());
      } else if (Mask != CoExecMask::CTRL) {
        NI.Flags |= IsESlotWork;
        ++RemainingESlotWork;
      }
    }
    if (isDSWait(MI))
      NI.Flags |= IsDSWait;
  }
}

// Data dependency edges are not the only dependencies we need to respect.
// There are also non-data dependencies, e.g., fences or memory order edges,
// that we need to respect.
// During the update, we need to compute the backpressure these edges apply to
// each read. To avoid needing a fix-point iteration, we organize the reads
// and non-data forward slice in phases. The phase is determined by the
// highest number of DS reads reaching a node on a non-data path through the
// DAG. DS reads within one phase are not bound by each other, so can be
// packed in one step.
void DSBackPressure::assignPhases() {
  SmallVector<int, 0> Phase(Nodes.size(), -1);
  int NumPhases = 0;
  for (unsigned Node : Topo) {
    int MaxWalkPhase = -1;
    for (const SDep &PredDep : DAG->SUnits[Node].Preds) {
      if (!isInRegion(PredDep))
        continue;
      unsigned Pred = PredDep.getSUnit()->NodeNum;
      if (!is(Pred, IsDSRead) || PredDep.getKind() != SDep::Data)
        MaxWalkPhase = std::max(MaxWalkPhase, Phase[Pred]);
    }
    Phase[Node] = is(Node, IsDSRead) ? MaxWalkPhase + 1 : MaxWalkPhase;
    NumPhases = std::max(NumPhases, Phase[Node] + 1);
  }
  // Use a reverse topological traversal so each phase stores nodes and reads in
  // reverse topological order.
  Phases.assign(NumPhases, PhaseInfo());
  for (unsigned Node : llvm::reverse(Topo)) {
    int NodePhase = Phase[Node];
    if (NodePhase < 0)
      continue;
    if (is(Node, IsDSRead))
      Phases[NodePhase].Reads.push_back(Nodes[Node].Idx);
    else
      Phases[NodePhase].Nodes.push_back(Node);
  }
}

// Capture information about co-execution slots for each WMMA.
// We need this information for two purposes: The available E-slots are used
// during packing of phases. The number of available I-slots lets us estimate
// whether VALU/TRANS work will potentially form gaps in the chain of WMMA.
void DSBackPressure::initWMMAWindows(const SIInstrInfo &SII) {
  // WMMAs in CoExec's target order (PrioritySUs / getNextTargetSU).
  llvm::sort(WMMAs, [&](const WMMAInfo &A, const WMMAInfo &B) {
    return std::make_pair(DAG->SUnits[A.Node].getDepth(), A.Node) <
           std::make_pair(DAG->SUnits[B.Node].getDepth(), B.Node);
  });
  RemainingISlots = RemainingDistance = 0;
  for (WMMAInfo &WI : WMMAs) {
    Nodes[WI.Node].Idx = &WI - WMMAs.begin();
    CoExecInfo Info = getCoExecInfo(*DAG->SUnits[WI.Node].getInstr(), SII);
    // Scaled variants admit the next WMMA before the occupancy ends.
    WI.Distance = std::max(Info.UnitOccupancy, 1u);
    for (unsigned Stage = 1; Stage < WI.Distance && Stage < Info.TotalWindow;
         ++Stage)
      if (any(Info.getMask(Stage) & CoExecMask::WMMA)) {
        WI.Distance = Stage;
        break;
      }
    assert(WI.Distance <= 32 && "E-slot mask too small");
    for (unsigned Stage = 1; Stage < WI.Distance; ++Stage) {
      CoExecMaskT Mask = Info.getMask(Stage);
      if (any(Mask & (CoExecMask::VALU | CoExecMask::TRANS)))
        ++WI.ISlots;
      else if (any(Mask & CoExecMask::DS))
        WI.ESlotMask |= uint32_t(1) << Stage;
    }
    RemainingISlots += WI.ISlots;
    RemainingDistance += WI.Distance;
  }
}

// The DAG depth of VALU/TRANS operation is relevant to predict potential gaps
// in WMMA chains. If the number of co-execution I-slots is insufficient, the
// scheduler will prefer VALU/TRANS work with lower depth over WMMA, so the
// depth lets us estimate gaps.
void DSBackPressure::initVALUDepths() {
  llvm::sort(VALUDepths);
  VALUDepths.erase(llvm::unique(VALUDepths), VALUDepths.end());
  NumVALUPerDepth.assign(VALUDepths.size(), 0);
  for (unsigned Node = 0, NumNodes = Nodes.size(); Node != NumNodes; ++Node)
    if (is(Node, IsVALU))
      ++NumVALUPerDepth[getVALURank(Node)];
}

// Consumers, first fences and loop refills of the reads.
void DSBackPressure::initReadFacts(bool IsWholeLoopBody) {
  // The first fence at or after each node, by topological position, up to the
  // next DS read: the read's own deadline covers the fences after it.
  const unsigned NumNodes = Nodes.size();
  SmallVector<unsigned, 0> TopoPos(NumNodes), FirstFence(NumNodes, NoFence);
  for (unsigned Pos = 0, End = Topo.size(); Pos != End; ++Pos)
    TopoPos[Topo[Pos]] = Pos;
  auto EarlierFence = [&](unsigned A, unsigned B) {
    if (A == NoFence || (B != NoFence && TopoPos[B] < TopoPos[A]))
      return B;
    return A;
  };
  for (unsigned Node : llvm::reverse(Topo)) {
    if (is(Node, IsFence))
      FirstFence[Node] = Node;
    else
      for (const SDep &SuccDep : DAG->SUnits[Node].Succs)
        if (isInRegion(SuccDep) && !is(SuccDep.getSUnit()->NodeNum, IsDSRead))
          FirstFence[Node] = EarlierFence(
              FirstFence[Node], FirstFence[SuccDep.getSUnit()->NodeNum]);
  }

  HasLoopRefills = false;
  for (ReadInfo &Read : Reads) {
    const SUnit &SU = DAG->SUnits[Read.Node];
    for (const SDep &SuccDep : SU.Succs) {
      if (!isInRegion(SuccDep))
        continue;
      if (SuccDep.getKind() == SDep::Data)
        Read.HasConsumer = true;
      else if (!is(SuccDep.getSUnit()->NodeNum, IsDSRead))
        Read.Fence =
            EarlierFence(Read.Fence, FirstFence[SuccDep.getSUnit()->NodeNum]);
    }
    if (IsWholeLoopBody && !Read.HasConsumer)
      // Check if there is any DS reads that prefetch data for the next
      // iteration.
      HasLoopRefills |= llvm::any_of(SU.Preds, [&](const SDep &PredDep) {
        return isRefillConsumer(PredDep);
      });
  }
}

void DSBackPressure::update(SchedBoundary &Zone) {
  Valid = false;
  if (!Enabled)
    return;
  auto IsRead = [&](SUnit *SU) { return isDSRead(*SU); };
  if (llvm::none_of(Zone.Available, IsRead) &&
      llvm::none_of(Zone.Pending, IsRead))
    return;
  int Cycle = Zone.getCurrCycle();
  computeForecast(Cycle);
  computeReleases(Cycle);
  Valid = true;
}

// Compute a lower-bound forecast for the schedule cycle of each operation.
// Next to providing deadline information for data consumers of DS reads, it
// also informs the barrier deadline through region end prediction and forward
// clamping for DS reads themselves.
void DSBackPressure::computeForecast(int Cycle) {
  // Compute a lower bound schedule cycle estimate for all operations by walking
  // the topological order from top to bottom. Operations that are already
  // scheduled will use their scheduled cycles as Earliest, for the remaining
  // nodes we forecast based on their predecessors and edge latencies.
  int MaxEarliest = -Inf;
  SmallVector<int, 0> AncestorDepth(Nodes.size(), -1);
  for (unsigned Node : Topo) {
    const SUnit &SU = DAG->SUnits[Node];
    if (SU.isScheduled) {
      Nodes[Node].Earliest = getIssueCycle(Node);
      continue;
    }
    //  No cycle floor for unscheduled DS reads, so that holding a read back
    //  does not delay its own deadline.
    int EarliestCycle = is(Node, IsDSRead) ? -Inf : Cycle;
    int AncDepth = -1;
    for (const SDep &PredDep : SU.Preds) {
      if (!isInRegion(PredDep))
        continue;
      unsigned Pred = PredDep.getSUnit()->NodeNum;
      EarliestCycle =
          std::max(EarliestCycle, Nodes[Pred].Earliest +
                                      static_cast<int>(PredDep.getLatency()));
      if (DAG->SUnits[Pred].isScheduled)
        continue;
      AncDepth = std::max(AncDepth, AncestorDepth[Pred]);
      // Exclude read depth to avoid circular dependency.
      if (!is(Pred, IsDSRead))
        AncDepth = std::max(AncDepth, int(DAG->SUnits[Pred].getDepth()));
    }
    Nodes[Node].Earliest = EarliestCycle;
    AncestorDepth[Node] = AncDepth;
    MaxEarliest = std::max(MaxEarliest, EarliestCycle);
  }

  // For WMMAs, we need to further adjust the forecast. If there is VALU/TRANS
  // work that doesn't fit into the co-execution I-slots, the scheduler will
  // pick all such work with lower depth before the next WMMA. This can
  // significantly delay WMMAs, so we need to adjust for it.
  SmallVector<unsigned, 0> VALUBelowRank(NumVALUPerDepth.size() + 1, 0);
  for (unsigned Rank = 0, NumRanks = NumVALUPerDepth.size(); Rank != NumRanks;
       ++Rank)
    VALUBelowRank[Rank + 1] = VALUBelowRank[Rank] + NumVALUPerDepth[Rank];

  auto VALUShallowerThan = [&](int Depth) {
    return VALUBelowRank[llvm::lower_bound(VALUDepths, Depth) -
                         VALUDepths.begin()];
  };
  // VALU/TRANS work that cannot go into any remaining I-slot.
  int Overflow = std::max(0, int(VALUBelowRank.back()) - int(RemainingISlots));

  // Chain in static-depth order. CoExec issues the VALU/TRANS work shallower
  // than W's deepest ancestor before W; what does not fit into the I-slots of
  // the WMMAs ahead forms a gap.
  int FirstWMMACycle = Cycle;
  if (LastWMMA >= 0) {
    const WMMAInfo &Last = WMMAs[LastWMMA];
    FirstWMMACycle =
        std::max(FirstWMMACycle, getIssueCycle(Last.Node) + int(Last.Distance));
  }
  int NextWMMACycle = FirstWMMACycle;
  unsigned DistanceAhead = 0, ISlotsAhead = 0;
  for (WMMAInfo &WI : WMMAs) {
    if (DAG->SUnits[WI.Node].isScheduled)
      continue;
    int AncDepth = AncestorDepth[WI.Node];
    int Work = AncDepth >= 0 ? VALUShallowerThan(AncDepth) : 0;
    int Gap = std::min(Overflow, std::max(0, Work - int(ISlotsAhead)));
    WI.Forecast = std::max({Nodes[WI.Node].Earliest, NextWMMACycle,
                            Cycle + int(DistanceAhead) + Gap});
    NextWMMACycle = WI.Forecast + WI.Distance;
    DistanceAhead += WI.Distance;
    ISlotsAhead += WI.ISlots;
  }

  int Unscheduled = int(Nodes.size()) - int(NumScheduled);
  RegionEnd = std::max({Cycle + Unscheduled, MaxEarliest + 1,
                        FirstWMMACycle + int(RemainingDistance)});
}

// Determine the cycle in which each DS read should be released for scheduling
// based on its deadline and available co-execution slots.
void DSBackPressure::computeReleases(int Cycle) {
  // Collect co-execution E-slots across the last and future WMMAs.
  SmallVector<int, 0> Free;
  auto AddWindow = [&](const WMMAInfo &WI, int Start) {
    for (uint32_t Mask = WI.ESlotMask; Mask; Mask &= Mask - 1)
      if (Start + llvm::countr_zero(Mask) >= Cycle)
        Free.push_back(Start + llvm::countr_zero(Mask));
  };
  if (LastWMMA >= 0)
    AddWindow(WMMAs[LastWMMA], getIssueCycle(WMMAs[LastWMMA].Node));
  for (const WMMAInfo &WI : WMMAs)
    if (!DAG->SUnits[WI.Node].isScheduled)
      AddWindow(WI, WI.Forecast);
  // Other E-slot work is preferred over DS reads by the scheduler, so deduct
  // enough slots for the remaining other E-slot work. This is an
  // over-approximation as that other work can also go into cycles outside
  // co-execution windows.
  Free.erase(Free.begin(),
             Free.begin() + std::min<size_t>(RemainingESlotWork, Free.size()));

  int DSWaitCycle = Inf;
  if (HasLoopRefills)
    for (unsigned Node = 0, NumNodes = Nodes.size(); Node != NumNodes; ++Node)
      if (is(Node, IsDSWait))
        DSWaitCycle = std::min(DSWaitCycle, getIssueOrExpected(Node));

  // Earliest issue of the unscheduled reads, phase by phase and by lower
  // bound within a phase.
  SmallVector<int, 0> Asap;
  SmallVector<unsigned, 0> PhaseStart, PhaseReads;
  for (const PhaseInfo &P : Phases) {
    PhaseStart.push_back(Asap.size());
    PhaseReads.clear();
    for (unsigned ReadIdx : P.Reads)
      if (!DAG->SUnits[Reads[ReadIdx].Node].isScheduled)
        PhaseReads.push_back(ReadIdx);
    llvm::sort(PhaseReads, [&](unsigned A, unsigned B) {
      unsigned NodeA = Reads[A].Node, NodeB = Reads[B].Node;
      return std::make_pair(Nodes[NodeA].Earliest, NodeA) <
             std::make_pair(Nodes[NodeB].Earliest, NodeB);
    });
    for (unsigned ReadIdx : PhaseReads)
      Asap.push_back(
          getEarliestIssue(Asap, Nodes[Reads[ReadIdx].Node].Earliest, Cycle));
  }

  BitVector Taken(Free.size());
  int MinSlack = Inf;
  // Iterate over the phases, latest phase first. First determine the deadline
  // of each read in the phase based on consumers, non-data successors and the
  // completion bound of the region. Then pack the reads in this phase to
  // determine their release cycle.
  for (unsigned Phase : llvm::reverse(llvm::seq<unsigned>(Phases.size()))) {
    const PhaseInfo &P = Phases[Phase];
    for (unsigned Node : P.Nodes)
      if (!DAG->SUnits[Node].isScheduled)
        Nodes[Node].Latest = getLatestFromSuccs(Node, /*SkipData=*/false);
    PhaseReads.clear();
    for (unsigned ReadIdx : P.Reads) {
      ReadInfo &Read = Reads[ReadIdx];
      if (DAG->SUnits[Read.Node].isScheduled)
        continue;
      Read.Deadline =
          std::min({getLatestFromSuccs(Read.Node, /*SkipData=*/true),
                    getConsumerDeadline(Read.Node),
                    getCompletionBound(Read, DSWaitCycle)});
      PhaseReads.push_back(ReadIdx);
    }
    if (PhaseReads.empty())
      continue;
    unsigned NumBefore = PhaseStart[Phase];
    // The earliest possible cycle of reads in the previous phases is relevant
    // as BufferSize many of them might still be outstanding.
    packPhase(PhaseReads, Cycle, Free, Taken,
              ArrayRef<int>(Asap).take_front(NumBefore).take_back(BufferSize),
              MinSlack);
    // Earlier phases without unscheduled reads bound no read.
    if (!NumBefore)
      break;
  }
}

// Get the latest cycle that Node can be scheduled to while still finishing
// before the latest cycle assigned to its consumers. Skip data dependencies if
// SkipData is true.
int DSBackPressure::getLatestFromSuccs(unsigned Node, bool SkipData) const {
  int Latest = RegionEnd - 1;
  for (const SDep &SuccDep : DAG->SUnits[Node].Succs)
    if (isInRegion(SuccDep) && !(SkipData && SuccDep.getKind() == SDep::Data))
      Latest = std::min(Latest, Nodes[SuccDep.getSUnit()->NodeNum].Latest -
                                    static_cast<int>(SuccDep.getLatency()));
  return Latest;
}

// Latest issue of the DS read Node that its data consumers allow.
int DSBackPressure::getConsumerDeadline(unsigned Node) const {
  int Deadline = Inf;
  for (const SDep &SuccDep : DAG->SUnits[Node].Succs)
    if (isInRegion(SuccDep) && SuccDep.getKind() == SDep::Data)
      Deadline =
          std::min(Deadline, getExpectedIssue(SuccDep.getSUnit()->NodeNum) -
                                 static_cast<int>(SuccDep.getLatency()));
  return Deadline;
}

// Latest issue of Read by completion: before the fences after it, and in a
// loop before the next iteration's first DS wait (DSWaitCycle) or first use;
// else, without consumers, by the region end.
int DSBackPressure::getCompletionBound(const ReadInfo &Read,
                                       int DSWaitCycle) const {
  // CoExec stalls a fence after the read until the read completes.
  int Latency = Read.Latency, Margin = CompletionMargin;
  int Bound = Read.Fence == NoFence ? Inf : Nodes[Read.Fence].Latest - Latency;
  if (DSWaitCycle != Inf)
    Bound = std::min(Bound, RegionEnd - (Latency - DSWaitCycle + Margin));
  if (Read.HasConsumer)
    return Bound;
  // If a DS read has no consumer in this region, it can preload data for the
  // next iteration. In that case it must finish early enough before the end of
  // the iteration for its first use in the next iteration.
  int Use = Inf;
  if (HasLoopRefills)
    for (const SDep &PredDep : DAG->SUnits[Read.Node].Preds)
      if (isRefillConsumer(PredDep))
        Use = std::min(Use, getIssueOrExpected(PredDep.getSUnit()->NodeNum));
  if (Use != Inf)
    return std::min(Bound, RegionEnd - (Latency - Use + Margin));
  return std::min(Bound, RegionEnd - Latency);
}

// Determine the latest possible issue for a DS read based on its deadline and
// later reads that have already been planned. This takes into account how many
// reads are outstanding.
int DSBackPressure::getLatestIssue(ArrayRef<int> Planned, int Deadline) const {
  int Latest = Deadline;
  if (!Planned.empty())
    Latest = std::min(Latest, Planned.back() - 1);
  if (Planned.size() >= BufferSize)
    Latest = std::min(Latest, Planned[Planned.size() - BufferSize] -
                                  static_cast<int>(BufferCycles));
  return Latest;
}

// Determine the earliest possible issue for a DS read based on the current
// cycle, its earliest cycle and earlier reads that have already been planned.
// This takes into account how many reads are outstanding.
int DSBackPressure::getEarliestIssue(ArrayRef<int> Planned, int Earliest,
                                     int Cycle) const {
  int Issue = std::max(Cycle, Earliest);
  if (!Planned.empty())
    Issue = std::max(Issue, Planned.back() + 1);
  if (Planned.size() >= BufferSize)
    Issue = std::max(Issue, Planned[Planned.size() - BufferSize] +
                                static_cast<int>(BufferCycles));
  return Issue;
}

// Determine the release cycle for each read in a phase, finding a free E-slot
// that fulfills its deadline requirements. Also adjust to not hold reads longer
// than later reads can absorb.
void DSBackPressure::packPhase(MutableArrayRef<unsigned> PhaseReads, int Cycle,
                               ArrayRef<int> Free, BitVector &Taken,
                               ArrayRef<int> EarlierAsap, int &MinSlack) {
  llvm::sort(PhaseReads, [&](unsigned A, unsigned B) {
    return std::make_pair(Reads[A].Deadline, Reads[A].Node) >
           std::make_pair(Reads[B].Deadline, Reads[B].Node);
  });
  // For each read in this phase (latest deadline first) calculate two values:
  // - Required: The deadline based on consumers and other requirements.
  // - Release: The best cycle to release this read so that it can execute in a
  //            free co-execution E-slot.
  SmallVector<int, 0> Releases, Required;
  size_t FreeEnd = Free.size();
  for (unsigned ReadIdx : PhaseReads) {
    ReadInfo &Read = Reads[ReadIdx];
    Required.push_back(getLatestIssue(Required, Read.Deadline));
    Nodes[Read.Node].Latest = Required.back();
    int Release = getLatestIssue(Releases, Read.Deadline);
    while (FreeEnd && (Free[FreeEnd - 1] > Release || Taken[FreeEnd - 1]))
      --FreeEnd;
    if (FreeEnd) {
      Taken.set(--FreeEnd);
      Release = Free[FreeEnd];
    }
    Releases.push_back(Release);
    Read.Release = Release;
  }

  // Backward packing so far focused on respecting the deadlines (backpressure).
  // However, a read is also bound by when it can start executing at all: not
  // before now, its operands or reads ahead of them. In addition, holding back
  // this read also delays later reads. MinSlack is the running minimum of the
  // slack between deadline and ASAP cycle for all reads after this one and
  // tells us how much delay they can absorb. We can't delay more than the later
  // reads can absorb.
  SmallVector<int, 0> Asap(EarlierAsap);
  for (unsigned ReadIdx : llvm::reverse(PhaseReads))
    Asap.push_back(
        getEarliestIssue(Asap, Nodes[Reads[ReadIdx].Node].Earliest, Cycle));
  // Latest deadline first, so MinSlack covers all the reads after each read.
  ArrayRef<int> PhaseAsap = ArrayRef<int>(Asap).drop_front(EarlierAsap.size());
  for (auto [ReadIdx, AsapCycle] :
       llvm::zip_equal(PhaseReads, llvm::reverse(PhaseAsap))) {
    ReadInfo &Read = Reads[ReadIdx];
    MinSlack = std::min(MinSlack, Read.Deadline - AsapCycle);
    Read.Release = std::min(Read.Release, AsapCycle + MinSlack);
  }
}

std::optional<unsigned> DSBackPressure::getRelease(const SUnit &SU) const {
  if (!Valid || !isDSRead(SU) || SU.isScheduled)
    return std::nullopt;
  return std::max(Reads[Nodes[SU.NodeNum].Idx].Release, 0);
}

void DSBackPressure::noteScheduled(const SUnit &SU) {
  if (!Enabled)
    return;
  unsigned Node = SU.NodeNum;
  if (is(Node, IsDSRead) && Valid) {
    LLVM_DEBUG({
      const ReadInfo &Read = Reads[Nodes[Node].Idx];
      dbgs() << "DSBP: read SU(" << Node << ") issue=" << getIssueCycle(Node)
             << " deadline=" << Read.Deadline << " release=" << Read.Release
             << "\n";
    });
  } else if (is(Node, IsWMMA)) {
    const WMMAInfo &WI = WMMAs[Nodes[Node].Idx];
    LastWMMA = Nodes[Node].Idx;
    RemainingISlots -= WI.ISlots;
    RemainingDistance -= WI.Distance;
    LLVM_DEBUG(dbgs() << "DSBP: WMMA SU(" << Node
                      << ") issue=" << getIssueCycle(Node)
                      << " forecast=" << WI.Forecast << "\n");
  } else if (is(Node, IsVALU)) {
    --NumVALUPerDepth[getVALURank(Node)];
  } else if (is(Node, IsESlotWork)) {
    --RemainingESlotWork;
  }
  ++NumScheduled;
  Valid = false;
}
