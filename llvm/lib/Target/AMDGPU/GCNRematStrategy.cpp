//===-- GCNRematStrategy.cpp - Rematerialization strategy -*- C++ -*-------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Implements the rematerialization strategy.
//
//===----------------------------------------------------------------------===//

#include "GCNRematStrategy.h"
#include "GCNRegPressure.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/RegisterPressure.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/MC/LaneBitmask.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "gcn-rematerialization-strategy"

using namespace llvm;
using RegSubRegPair = TargetInstrInfo::RegSubRegPair;
using RegisterIdx = Rematerializer::RegisterIdx;

static cl::opt<bool> RematExtendDeps(
    "amdgpu-remat-extend-deps", cl::Hidden,
    cl::desc("When reducing spilling, let Pre-RA rematerialization extend the "
             "live range of a rematerializable dependency up to the "
             "rematerialization points if its value still reaches them"),
    cl::init(true));

/// Determines whether the value of \p Reg at \p RefIdx is still the one
/// reaching \p UseIdx, even though \p Reg may no longer be live there. Unlike
/// Rematerializer::isRegIdenticalAtUses, this does not require \p Reg to be
/// live at \p UseIdx: a register whose live range ends early can be re-used at
/// \p UseIdx by extending it, whereas one that is redefined in between cannot.
///
/// Restricted to registers holding a single value defined in the same block as
/// \p UseIdx.
static bool isReachingDefUnclobberedAt(Register Reg, SlotIndex RefIdx,
                                       SlotIndex UseIdx,
                                       const LiveIntervals &LIS) {
  const LiveInterval &LI = LIS.getInterval(Reg);
  if (LI.getNumValNums() != 1)
    return false;
  for (const LiveInterval::SubRange &SR : LI.subranges()) {
    if (SR.getNumValNums() != 1)
      return false;
  }

  const VNInfo *VN = LI.getVNInfoAt(RefIdx);
  if (!VN || VN->isPHIDef() || VN->isUnused() || UseIdx < VN->def)
    return false;
  const MachineBasicBlock *DefMBB = LIS.getMBBFromIndex(VN->def);
  return DefMBB && DefMBB == LIS.getMBBFromIndex(UseIdx);
}

GCNRematStrategy::RematRegions::RematRegions(
    ArrayRef<RegionBoundaries> Regions,
    MutableArrayRef<GCNRPTracker::LiveRegSet> LiveIns,
    MutableArrayRef<GCNRPTracker::LiveRegSet> LiveOuts, LiveIntervals &LIS,
    const MachineBlockFrequencyInfo &MBFI, const MachineRegisterInfo &MRI)
    : Bounds(Regions), LiveIns(LiveIns), LiveOuts(LiveOuts),
      Frequencies(Regions.size(), 0), LIS(LIS), MRI(MRI) {
  assert(LiveIns.size() == Regions.size());
  assert(LiveOuts.size() == Regions.size());

  // Derive frequency of each region. Frequencies are scaled down if they are
  // high to avoid overflow/underflow when combining them.
  MinFreq = MBFI.getEntryFreq().getFrequency();
  MaxFreq = 0;
  RegionMBBs.reserve(Regions.size());
  for (unsigned RegionIdx : seq(Regions.size())) {
    MachineBasicBlock *MBB = Regions[RegionIdx].first->getParent();
    RegionMBBs.push_back(MBB);
    uint64_t BlockFreq = MBFI.getBlockFreq(MBB).getFrequency();
    Frequencies[RegionIdx] = BlockFreq;
    if (BlockFreq && BlockFreq < MinFreq)
      MinFreq = BlockFreq;
    else if (BlockFreq > MaxFreq)
      MaxFreq = BlockFreq;
  }
  if (!MinFreq)
    return;

  // Scale everything down if frequencies are high.
  if (MinFreq >= FreqScaleFactor * FreqScaleFactor) {
    for (uint64_t &Freq : Frequencies)
      Freq /= FreqScaleFactor;
    MinFreq /= FreqScaleFactor;
    MaxFreq /= FreqScaleFactor;
  }
}

GCNRegPressure GCNRematStrategy::RematRegions::computeMaxRegPressure(
    unsigned RegionIdx) const {
  assert(RegionIdx < Bounds.size() && "out of bounds");
  const auto &[Begin, End] = Bounds[RegionIdx];
  if (Begin == End)
    return llvm::getRegPressure(MRI, LiveIns[RegionIdx]);
  GCNDownwardRPTracker RPTracker(LIS);
  RPTracker.advance(Begin, End, &LiveIns[RegionIdx]);
  return RPTracker.moveMaxPressure();
}

void GCNRematStrategy::RematRegions::removeFromLiveMaps(
    Register Reg, const BitVector &LiveIn, const BitVector &LiveOut) {
  for (unsigned I : LiveIn.set_bits())
    LiveIns[I].erase(Reg);
  for (unsigned I : LiveOut.set_bits())
    LiveOuts[I].erase(Reg);
}

void GCNRematStrategy::RematRegions::addToLiveMaps(Register Reg,
                                                   LaneBitmask Mask,
                                                   const BitVector &LiveIn,
                                                   const BitVector &LiveOut) {
  std::pair<Register, LaneBitmask> LiveReg(Reg, Mask);
  for (unsigned I : LiveIn.set_bits())
    LiveIns[I].insert(LiveReg);
  for (unsigned I : LiveOut.set_bits())
    LiveOuts[I].insert(LiveReg);
}

BitVector
GCNRematStrategy::RematRegions::refreshLiveMaps(Register Reg,
                                                const BitVector &Regions) {
  const LiveInterval &LI = LIS.getInterval(Reg);
  BitVector NewlyLive(size());
  for (unsigned I : Regions.set_bits()) {
    auto [RegionBegin, RegionEnd] = Bounds[I];
    // Previous rematerializations may have left the region empty or with only
    // debug instructions.
    MachineBasicBlock::iterator FirstMI =
        skipDebugInstructionsForward(RegionBegin, RegionEnd);
    if (FirstMI == RegionEnd) {
      // Live-ins and live-outs of an empty region are the same: the registers
      // live just before the next non-debug instruction, or out of the block.
      MachineBasicBlock *MBB = RegionMBBs[I];
      MachineBasicBlock::iterator NextMI =
          skipDebugInstructionsForward(RegionEnd, MBB->end());
      SlotIndex Idx = NextMI == MBB->end()
                          ? LIS.getSlotIndexes()->getMBBLastIdx(MBB)
                          : LIS.getInstructionIndex(*NextMI).getBaseIndex();
      if (LaneBitmask Mask = getLiveLaneMask(LI, Idx, MRI); Mask.any()) {
        if (!LiveIns[I].contains(Reg) || !LiveOuts[I].contains(Reg))
          NewlyLive.set(I);
        LiveIns[I][Reg] = Mask;
        LiveOuts[I][Reg] = Mask;
      }
      continue;
    }
    SlotIndex LiveInIdx = LIS.getInstructionIndex(*FirstMI).getBaseIndex();
    if (LaneBitmask Mask = getLiveLaneMask(LI, LiveInIdx, MRI); Mask.any()) {
      if (!LiveIns[I].contains(Reg))
        NewlyLive.set(I);
      LiveIns[I][Reg] = Mask;
    }
    MachineInstr &LastMI =
        *skipDebugInstructionsBackward(std::prev(RegionEnd), RegionBegin);
    SlotIndex LiveOutIdx = LIS.getInstructionIndex(LastMI).getDeadSlot();
    if (LaneBitmask Mask = getLiveLaneMask(LI, LiveOutIdx, MRI); Mask.any()) {
      if (!LiveOuts[I].contains(Reg))
        NewlyLive.set(I);
      LiveOuts[I][Reg] = Mask;
    }
  }
  return NewlyLive;
}

GCNRematStrategy::RematTargets::RematTargets(
    unsigned MaxSGPRs, unsigned MaxVGPRs, bool SpillReduction,
    const MachineFunction &MF, const RematRegions &Regions,
    ArrayRef<GCNRegPressure> *MaxPressure)
    : ExcessRP(Regions.size()), Regions(Regions),
      SpillReduction(SpillReduction) {
  RPTargets.reserve(Regions.size());
  for (unsigned RegionIdx : seq(Regions.size())) {
    if (MaxPressure) {
      RPTargets.emplace_back(MaxSGPRs, MaxVGPRs, MF, (*MaxPressure)[RegionIdx]);
    } else {
      RPTargets.emplace_back(MaxSGPRs, MaxVGPRs, MF,
                             Regions.computeMaxRegPressure(RegionIdx));
    }
    if (!RPTargets.back().satisfied())
      ExcessRP.set(RegionIdx);
  }
}

void GCNRematStrategy::RematTargets::updateRPTargets(
    const BitVector &UpdateRegions, const GCNRegPressure &RPSave) {
  for (unsigned I : UpdateRegions.set_bits()) {
    RPTargets[I].saveRP(RPSave);
    if (ExcessRP[I] && RPTargets[I].satisfied()) {
      LLVM_DEBUG(dbgs() << "  [" << I << "] Target reached!\n");
      ExcessRP.reset(I);
    }
  }
}

void GCNRematStrategy::RematTargets::addRP(const BitVector &UpdateRegions,
                                           const GCNRegPressure &AddedRP) {
  for (unsigned I : UpdateRegions.set_bits()) {
    RPTargets[I].addRP(AddedRP);
    if (!ExcessRP[I] && !RPTargets[I].satisfied())
      ExcessRP.set(I);
  }
}

#if 0
void GCNRematStrategy::RematTargets::addRPMargin(
    const GCNRegPressure &MarginRP) {
  for (unsigned I : seq(RPTargets.size())) {
    if (!ExcessRP[I])
      continue;
    RPTargets[I].addRP(MarginRP);
  }
}
#endif

bool GCNRematStrategy::RematTargets::updateAndVerifyRPTargets(
    const BitVector &UpdateRegions) {
  bool TooOptimistic = false;
  for (unsigned RegionIdx : UpdateRegions.set_bits()) {
    GCNRPTarget &Target = RPTargets[RegionIdx];
    Target.setRP(Regions.computeMaxRegPressure(RegionIdx));

    // Since we were optimistic in assessing RP decreases in these regions, we
    // may need to remark the target as a target region if RP didn't decrease
    // as expected.
    if (!ExcessRP.test(RegionIdx) && !Target.satisfied()) {
      LLVM_DEBUG(dbgs() << "  [" << RegionIdx << "] Incorrect RP estimation\n");
      TooOptimistic = true;
      ExcessRP.set(RegionIdx);
    }
  }
  return TooOptimistic;
}

void GCNRematStrategy::RematCandidate::init(const RematRegions &RF,
                                            const Rematerializer &Remater,
                                            const MachineRegisterInfo &MRI) {
  const Rematerializer::Reg &Reg = Remater.getReg(RegIdx);
  Register DefReg = Reg.getDefReg();

  Live |= LiveIn;
  Live |= LiveOut;

  for (unsigned I : Live.set_bits()) {
    // If the register is both unused and live-through in the region, the
    // latter's RP is guaranteed to decrease.
    if (!LiveIn[I] || !LiveOut[I] || Reg.Uses.contains(I))
      UnpredictableRPSave.set(I);
  }
  RPSave.inc(DefReg, LaneBitmask::getNone(), Reg.Mask, MRI);

  // Estimate the difference in instruction execution frequency that will be
  // induced by the rematerialization. A rematerialization from the least
  // frequent region to the most frequent region should yield the greatest
  // frequency penalty (most negative frequency difference). When the register
  // has users in its defining region the original instruction(s) won't be
  // deleted so there is no frequency gain in the defining region.
  int64_t DefOrMin =
      Reg.hasUsersInDefRegion() ? 0 : RF.getFrequencyOrMin(Reg.DefRegion);
  int64_t UseOrMax = 0;
  for (const auto &[UseRegion, _] : Reg.Uses) {
    if (Reg.DefRegion == UseRegion)
      continue;
    UseOrMax += RF.getFrequencyOrMax(UseRegion);
  }
  FreqDiff = DefOrMin - UseOrMax;
}

void GCNRematStrategy::RematCandidate::update(const RematTargets &Targets) {
  MaxFreq = RegionImpact = 0;
  for (unsigned RegionIdx : Targets.ExcessRP.set_bits()) {
    if (!Live[RegionIdx])
      continue;

    // The rematerialization must contribute positively in at least one
    // register class with usage above the RP target for this region to
    // contribute to the score.
    const GCNRPTarget &RegionTarget = Targets.RPTargets[RegionIdx];
    const unsigned NumRegsBenefit = RegionTarget.getNumRegsBenefit(RPSave);
    if (!NumRegsBenefit)
      continue;

    // Regions in which RP is guaranteed to decrease have more weight.
    RegionImpact += (UnpredictableRPSave[RegionIdx] ? 1 : 2) * NumRegsBenefit;

    if (Targets.SpillReduction) {
      uint64_t Freq = Targets.Regions.getFrequency(RegionIdx);
      if (UnpredictableRPSave[RegionIdx]) {
        // Apply a frequency penalty in regions in which we are not sure that RP
        // will decrease.
        Freq /= 2;
      }
      MaxFreq = std::max(MaxFreq, Freq);
    }
  }
}

bool GCNRematStrategy::RematCandidate::maybeBeneficial(
    const RematTargets &Targets) const {
  for (unsigned I : Targets.ExcessRP.set_bits()) {
    if (Live[I] && Targets.RPTargets[I].isSaveBeneficial(RPSave))
      return true;
  }
  return false;
}

bool GCNRematStrategy::RematCandidate::depCostFitsTargets(
    const RematTargets &Targets) const {
  if (DepCost.getSGPRNum() <= RPSave.getSGPRNum())
    return true;
  // The candidate's own save may not be available at points where the
  // dependencies become live, so the full cost is checked against the target.
  for (unsigned I : Live.set_bits()) {
    const GCNRPTarget &Target = Targets.RPTargets[I];
    if (Target.getCurrentRP().getSGPRNum() + DepCost.getSGPRNum() >
        Target.getMaxSGPRs())
      return false;
  }
  return true;
}

void GCNRematStrategy::RematCandidate::rematerialize(
    Rematerializer &Remater) const {
  const Rematerializer::Reg &Reg = Remater.getReg(RegIdx);

  // All rematerializable dependencies are re-used for all rematerializations.
  Rematerializer::DependencyReuseInfo DRI;
  for (RegisterIdx DepRegIdx : Reg.Dependencies)
    DRI.reuse(DepRegIdx);

  // Rematerialize once per using region, except in the defining region.
  SmallVector<unsigned, 8> RematRegions;
  RematRegions.reserve(Reg.Uses.size());
  for (const auto &[UseRegion, _] : Reg.Uses) {
    if (Reg.DefRegion != UseRegion)
      RematRegions.push_back(UseRegion);
  }
  for (const unsigned UseRegion : RematRegions) {
    Rematerializer::DependencyReuseInfo RegionDRI(DRI);
    Remater.rematerializeToRegion(RegIdx, UseRegion, RegionDRI);
  }
}

void GCNRematStrategy::rematerializeFor(
    unsigned MaxSGPRs, unsigned MaxVGPRs, bool SpillReduction,
    BitVector &AffectedRegions, MutableArrayRef<GCNRegPressure> *MaxPressure) {
  assert(AffectedRegions.size() == Regions.size());
  assert(!MaxPressure || MaxPressure->size() == Regions.size());

  RematTargets Targets(MaxSGPRs, MaxVGPRs, SpillReduction, MF, Regions,
                       MaxPressure);
  if (Targets.allAchieved())
    return;
  if (!CandidatesCreated) {
    Remater.analyze();
    createCandidates();
  }

  LLVM_DEBUG({
    dbgs() << "Rematerializing across regions to reduce RP below target in "
              "function ";
    MF.getFunction().printAsOperand(dbgs(), /*PrintType=*/false);
    dbgs() << '\n'
           << Candidates.size()
           << " rematerialization candidates were identified in the function\n"
           << Targets.print() << '\n';
    MF.print(dbgs(), LIS.getSlotIndexes());
  });

  // Keep track of all useful candidates.
  SmallVector<unsigned, 8> CandidateOrder;
  for (auto [CandIdx, Cand] : enumerate(Candidates)) {
    Cand.update(Targets);
    if (!Cand.hasNullScore())
      CandidateOrder.push_back(CandIdx);
  }

  // Rematerialize registers in successive rounds until all RP targets are
  // satisifed or until we run out of rematerialization candidates.
  BitVector RecomputeRP(Regions.size());
  for (;;) {
    RecomputeRP.reset();

    // Sort candidates in increasing score order.
    sort(CandidateOrder, [&](unsigned LHSIndex, unsigned RHSIndex) {
      return Candidates[LHSIndex] < Candidates[RHSIndex];
    });

    LLVM_DEBUG({
      dbgs() << "==== NEW REMAT ROUND ====\n"
             << "Candidates with non-null score, in rematerialization order:\n";
      for (const RematCandidate &Cand : reverse(Candidates)) {
        dbgs() << "  " << Cand.print() << " | "
               << Remater.printRematReg(Cand.RegIdx) << '\n';
      }
      dbgs() << Targets.print();
    });

    // Rematerialize registers in decreasing score order until we estimate
    // that all RP targets are satisfied or until rematerialization candidates
    // are no longer useful to decrease RP.
    while (!CandidateOrder.empty()) {
      const RematCandidate &Cand = Candidates[CandidateOrder.back()];
      const Rematerializer::Reg &Reg = Remater.getReg(Cand.RegIdx);

      // When previous rematerializations in this round have already satisfied
      // RP targets in all regions this rematerialization can impact, we have a
      // good indication that our scores have diverged significantly from
      // reality, in which case we interrupt this round and re-score. This also
      // ensures that every rematerialization we perform is possibly impactful
      // in at least one target region.
      if (!Cand.maybeBeneficial(Targets)) {
        LLVM_DEBUG(dbgs() << "Interrupt round on stale score for "
                          << Cand.print() << " | "
                          << Remater.printRematReg(Cand.RegIdx));
        break;
      }
      CandidateOrder.pop_back();

#ifdef EXPENSIVE_CHECKS
      // All uses outside the defining region are known to be available / live
      // at the remat points. Thus, the uses should already be live in to
      // those using regions.
      const TargetRegisterInfo &TRI = *MRI.getTargetRegisterInfo();
      for (const MachineInstr *DefMI : Reg.Defs) {
        for (const MachineOperand &MO : DefMI->operands()) {
          // Exclude the defined register. We are rematerializing all
          // instructions defining it so we don't care that its value is
          // available at the remat point.
          if (!MO.isReg() || !MO.getReg() || !MO.readsReg() || MO.isDef())
            continue;

          Register UseReg = MO.getReg();
          if (!UseReg.isVirtual())
            continue;

          LiveInterval &LI = LIS.getInterval(UseReg);
          LaneBitmask LM = MRI.getMaxLaneMaskForVReg(MO.getReg());
          if (LI.hasSubRanges() && MO.getSubReg())
            LM = TRI.getSubRegIndexLaneMask(MO.getSubReg());

          for (const auto &[UseRegion, _] : Reg.Uses) {
            if (UseRegion == Reg.DefRegion)
              continue;
            LaneBitmask LiveInMask = Regions.getLiveIns(UseRegion).at(UseReg);
            LaneBitmask UncoveredLanes = LM & ~(LiveInMask & LM);
            // If this register has lanes not covered by the LiveIns, be sure
            // they do not map to any subrange. ref:
            // machine-scheduler-sink-trivial-remats.mir::omitted_subrange
            if (UncoveredLanes.any()) {
              assert(LI.hasSubRanges());
              for (LiveInterval::SubRange &SR : LI.subranges())
                assert((SR.LaneMask & UncoveredLanes).none());
            }
          }
        }
      }
#endif

      // Remove the register from all regions where it is a live-in or live-out,
      // then rematerialize the register.
      LLVM_DEBUG(dbgs() << "** REMAT " << Remater.printRematReg(Cand.RegIdx)
                        << '\n');
      Regions.removeFromLiveMaps(Reg.getDefReg(), Cand.LiveIn, Cand.LiveOut);
      if (Recorder) {
        Recorder->LiveMapUpdates.emplace_back(Cand.RegIdx, Cand.LiveIn,
                                              Cand.LiveOut);
      }
      Cand.rematerialize(Remater);

      // Adjust RP targets. The save is guaranteed in regions in which the
      // register is live-through and unused but optimistic in all other regions
      // where the register is live.
      Targets.updateRPTargets(Cand.Live, Cand.RPSave);
      RecomputeRP |= Cand.UnpredictableRPSave;
      AffectedRegions |= Cand.Live;
      if (Targets.allAchieved()) {
        LLVM_DEBUG(dbgs() << "All targets cleared, verifying...\n");
        break;
      }
    }

    if (!Targets.updateAndVerifyRPTargets(RecomputeRP) &&
        Targets.allAchieved()) {
      LLVM_DEBUG(dbgs() << "Objectives achieved!\n");
      break;
    }

    // Update the score of remaining candidates and filter out those that have
    // become useless from the vector. Candidates never become useful after
    // having been useless for a round, so we can freely drop them without
    // losing any future rematerialization opportunity.
    unsigned NumUsefulCandidates = 0;
    for (unsigned CandIdx : CandidateOrder) {
      RematCandidate &Candidate = Candidates[CandIdx];
      Candidate.update(Targets);
      if (!Candidate.hasNullScore())
        CandidateOrder[NumUsefulCandidates++] = CandIdx;
    }
    if (NumUsefulCandidates == 0) {
      LLVM_DEBUG(dbgs() << "Stop on exhausted rematerialization candidates\n");
      break;
    }
    CandidateOrder.truncate(NumUsefulCandidates);
  }

  // Only extend dependencies when rematerializations without extension were
  // not enough. Extended dependencies are not tracked by rollback, which is
  // only needed when targeting occupancy (i.e., not when reducing spilling).
  if (!Targets.allAchieved() && RematExtendDeps && SpillReduction &&
      !ExtendedCandidatesCreated) {
    createExtendedCandidates();
    LLVM_DEBUG(dbgs() << Candidates.size()
                      << " rematerialization candidates with extended "
                         "dependencies were identified in the function\n"
                      << Targets.print() << '\n');
    rematerializeExtendedRounds(Targets, AffectedRegions);
  }

  if (!MaxPressure)
    return;
  for (unsigned RegionIdx : AffectedRegions.set_bits())
    (*MaxPressure)[RegionIdx] = Targets.RPTargets[RegionIdx].getCurrentRP();
}

void GCNRematStrategy::rematerializeExtendedRounds(RematTargets &Targets,
                                                   BitVector &AffectedRegions) {
  // Keep track of all useful candidates. Whether the SGPR cost of extended
  // dependencies fits is only decided against targets at the start of this
  // phase, which can only become easier to meet, so that a candidate that is
  // dropped here would not have become useful later.
  SmallVector<unsigned, 8> CandidateOrder;
  for (auto [CandIdx, Cand] : enumerate(Candidates)) {
    if (!Cand.depCostFitsTargets(Targets)) {
      LLVM_DEBUG(dbgs() << "Not extending dependencies of "
                        << Remater.printID(Cand.RegIdx)
                        << ": their SGPR pressure exceeds the target\n");
      continue;
    }
    Cand.update(Targets);
    if (!Cand.hasNullScore())
      CandidateOrder.push_back(CandIdx);
  }
  if (CandidateOrder.empty()) {
    LLVM_DEBUG(dbgs() << "No useful rematerialization candidate\n");
    return;
  }

  // Rematerialize registers in successive rounds until all RP targets are
  // satisifed or until we run out of rematerialization candidates.
  BitVector RecomputeRP(Regions.size());
  for (;;) {
    RecomputeRP.reset();

    // Sort candidates in increasing score order.
    sort(CandidateOrder, [&](unsigned LHSIndex, unsigned RHSIndex) {
      return Candidates[LHSIndex] < Candidates[RHSIndex];
    });

    LLVM_DEBUG({
      dbgs() << "==== NEW REMAT ROUND ====\n"
             << "Candidates with non-null score, in rematerialization order:\n";
      for (const RematCandidate &Cand : reverse(Candidates)) {
        dbgs() << "  " << Cand.print() << " | "
               << Remater.printRematReg(Cand.RegIdx) << '\n';
      }
      dbgs() << Targets.print();
    });

    // Rematerialize registers in decreasing score order until we estimate
    // that all RP targets are satisfied or until rematerialization candidates
    // are no longer useful to decrease RP. Candidates that cannot be
    // rematerialized yet are deferred to the next round.
    SmallVector<unsigned, 4> Deferred;
    bool Rematerialized = false;
    while (!CandidateOrder.empty()) {
      const unsigned CandIdx = CandidateOrder.back();
      const RematCandidate &Cand = Candidates[CandIdx];

      // When previous rematerializations in this round have already satisfied
      // RP targets in all regions this rematerialization can impact, we have a
      // good indication that our scores have diverged significantly from
      // reality, in which case we interrupt this round and re-score. This also
      // ensures that every rematerialization we perform is possibly impactful
      // in at least one target region.
      if (!Cand.maybeBeneficial(Targets)) {
        LLVM_DEBUG(dbgs() << "Interrupt round on stale score for "
                          << Cand.print() << " | "
                          << Remater.printRematReg(Cand.RegIdx));
        break;
      }
      CandidateOrder.pop_back();

      // The first rematerializations in a group extend the group's
      // dependencies. They are done together, by members that can lead the
      // extension and whose combined save net of the dependencies' cost is
      // guaranteed to reduce RP in a region with excess RP. Members of the
      // group are added in rematerialization order until that holds.
      SmallVector<unsigned, 2> ToRemat({CandIdx});
      assert(Cand.GroupIdx != ~0u && "candidate should be part of a group");
      if (!GroupDepsExtended[Cand.GroupIdx]) {
        if (!Cand.CanLeadExtension) {
          Deferred.push_back(CandIdx);
          continue;
        }
        bool LeadersSave = leadersSaveInExcessRP(ToRemat, Targets);
        for (auto It = CandidateOrder.rbegin(), E = CandidateOrder.rend();
             !LeadersSave && It != E; ++It) {
          const unsigned OtherIdx = *It;
          const RematCandidate &Other = Candidates[OtherIdx];
          if (Other.GroupIdx != Cand.GroupIdx || !Other.CanLeadExtension ||
              !Other.maybeBeneficial(Targets))
            continue;
          ToRemat.push_back(OtherIdx);
          LeadersSave = leadersSaveInExcessRP(ToRemat, Targets);
        }
        if (!LeadersSave) {
          LLVM_DEBUG(dbgs() << "Defer " << Remater.printID(Cand.RegIdx)
                            << ": no region with excess RP through which its "
                               "group is live and unused benefits from the "
                               "net save\n");
          Deferred.push_back(CandIdx);
          continue;
        }
        if (ToRemat.size() > 1) {
          erase_if(CandidateOrder, [&](unsigned OtherIdx) {
            return is_contained(drop_begin(ToRemat), OtherIdx);
          });
        }
        LLVM_DEBUG({
          dbgs() << "Extending dependencies of group " << Cand.GroupIdx
                 << " with leaders";
          for (unsigned LeaderIdx : ToRemat)
            dbgs() << ' ' << Remater.printID(Candidates[LeaderIdx].RegIdx);
          dbgs() << '\n';
        });
        GroupDepsExtended.set(Cand.GroupIdx);
      }

      rematerializeCandidatesWithExtendedDeps(ToRemat, Targets, RecomputeRP,
                                              AffectedRegions);
      Rematerialized = true;
      if (Targets.allAchieved()) {
        LLVM_DEBUG(dbgs() << "All targets cleared, verifying...\n");
        break;
      }
    }
    CandidateOrder.append(Deferred);

    if (!Targets.updateAndVerifyRPTargets(RecomputeRP) &&
        Targets.allAchieved()) {
      LLVM_DEBUG(dbgs() << "Objectives achieved!\n");
      return;
    }
    if (!Rematerialized && CandidateOrder.size() == Deferred.size()) {
      LLVM_DEBUG(dbgs() << "Stop on candidates that cannot be "
                           "rematerialized yet\n");
      return;
    }

    // Update the score of remaining candidates and filter out those that have
    // become useless from the vector. Candidates never become useful after
    // having been useless for a round, so we can freely drop them without
    // losing any future rematerialization opportunity.
    unsigned NumUsefulCandidates = 0;
    for (unsigned CandIdx : CandidateOrder) {
      RematCandidate &Candidate = Candidates[CandIdx];
      Candidate.update(Targets);
      if (!Candidate.hasNullScore())
        CandidateOrder[NumUsefulCandidates++] = CandIdx;
    }
    if (NumUsefulCandidates == 0) {
      LLVM_DEBUG(dbgs() << "Stop on exhausted rematerialization candidates\n");
      return;
    }
    CandidateOrder.truncate(NumUsefulCandidates);
  }
}

void GCNRematStrategy::rematerializeCandidatesWithExtendedDeps(
    ArrayRef<unsigned> CandIdxs, RematTargets &Targets, BitVector &RecomputeRP,
    BitVector &AffectedRegions) {
  assert(!Recorder && "extended dependencies are not tracked by rollback");
  for (unsigned CandIdx : CandIdxs) {
    const RematCandidate &Cand = Candidates[CandIdx];
    const Rematerializer::Reg &Reg = Remater.getReg(Cand.RegIdx);

#ifdef EXPENSIVE_CHECKS
    // All uses outside the defining region are known to be available / live
    // at the remat points. Thus, the uses should already be live in to
    // those using regions.
    const TargetRegisterInfo &TRI = *MRI.getTargetRegisterInfo();
    for (const MachineInstr *DefMI : Reg.Defs) {
      for (const MachineOperand &MO : DefMI->operands()) {
        // Exclude the defined register. We are rematerializing all
        // instructions defining it so we don't care that its value is
        // available at the remat point.
        if (!MO.isReg() || !MO.getReg() || !MO.readsReg() || MO.isDef())
          continue;

        Register UseReg = MO.getReg();
        if (!UseReg.isVirtual())
          continue;
        // Extended dependencies only become live in the using regions
        // through the rematerialization.
        if (any_of(Cand.ExtendedDeps, [&](RegisterIdx DepRegIdx) {
              return Remater.getReg(DepRegIdx).getDefReg() == UseReg;
            }))
          continue;

        LiveInterval &LI = LIS.getInterval(UseReg);
        LaneBitmask LM = MRI.getMaxLaneMaskForVReg(MO.getReg());
        if (LI.hasSubRanges() && MO.getSubReg())
          LM = TRI.getSubRegIndexLaneMask(MO.getSubReg());

        for (const auto &[UseRegion, _] : Reg.Uses) {
          if (UseRegion == Reg.DefRegion)
            continue;
          LaneBitmask LiveInMask = Regions.getLiveIns(UseRegion).at(UseReg);
          LaneBitmask UncoveredLanes = LM & ~(LiveInMask & LM);
          // If this register has lanes not covered by the LiveIns, be sure
          // they do not map to any subrange. ref:
          // machine-scheduler-sink-trivial-remats.mir::omitted_subrange
          if (UncoveredLanes.any()) {
            assert(LI.hasSubRanges());
            for (LiveInterval::SubRange &SR : LI.subranges())
              assert((SR.LaneMask & UncoveredLanes).none());
          }
        }
      }
    }
#endif

    // Remove the register from all regions where it is a live-in or live-out,
    // then rematerialize the register.
    LLVM_DEBUG(dbgs() << "** REMAT " << Remater.printRematReg(Cand.RegIdx)
                      << '\n');
    Regions.removeFromLiveMaps(Reg.getDefReg(), Cand.LiveIn, Cand.LiveOut);
    Cand.rematerialize(Remater);
  }

  // Must happen before the saves are applied below.
  for (unsigned CandIdx : CandIdxs)
    updateExtendedDeps(Candidates[CandIdx], Targets);
  LLVM_DEBUG(dbgs() << "RP targets extended: " << Targets.print());

  // Adjust RP targets. The save is guaranteed in regions in which the
  // register is live-through and unused but optimistic in all other regions
  // where the register is live.
  for (unsigned CandIdx : CandIdxs) {
    const RematCandidate &Cand = Candidates[CandIdx];
    Targets.updateRPTargets(Cand.Live, Cand.RPSave);
    RecomputeRP |= Cand.UnpredictableRPSave;
    if (!Cand.ExtendedDeps.empty())
      RecomputeRP |= Cand.Live;
    AffectedRegions |= Cand.Live;
  }
  LLVM_DEBUG(dbgs() << "RP targets updated: " << Targets.print());
}

void GCNRematStrategy::createCandidates() {
  CandidatesCreated = true;
  // Set of registers already marked for potential remterialization; used to
  // avoid rematerialization chains.
  SmallSet<Register, 4> MarkedRegs;
  collectCandidates(/*CollectExtendDeps=*/false, MarkedRegs);
}

void GCNRematStrategy::createExtendedCandidates() {
  ExtendedCandidatesCreated = true;
  // Rematerializations performed so far, and the original registers they were
  // rematerialized from if still alive, must not be part of rematerialization
  // chains with new candidates.
  SmallSet<Register, 4> MarkedRegs;
  for (RegisterIdx RegIdx : seq(Remater.getNumRegs())) {
    if (!Remater.isRematerializedRegister(RegIdx))
      continue;
    const Rematerializer::Reg &RematReg = Remater.getReg(RegIdx);
    if (RematReg.isAlive())
      MarkedRegs.insert(RematReg.getDefReg());
    const Rematerializer::Reg &OriginReg =
        Remater.getReg(Remater.getOriginOf(RegIdx));
    if (OriginReg.isAlive())
      MarkedRegs.insert(OriginReg.getDefReg());
  }
  Candidates.clear();
  GroupDepsExtended.clear();
  collectCandidates(/*CollectExtendDeps=*/true, MarkedRegs);

  // Group candidates with the same extended dependencies and the same
  // live-ins/live-outs. Members of a group are live in the same regions, so
  // once one rematerialization extended the dependencies, they are already
  // live wherever the other members' rematerializations need them.
  SmallVector<unsigned> GroupFirstCand;
  for (unsigned CandIdx : seq<unsigned>(Candidates.size())) {
    RematCandidate &Cand = Candidates[CandIdx];
    assert(!Cand.ExtendedDeps.empty() && "expected extended dependencies");
    auto *GroupIt = find_if(GroupFirstCand, [&](unsigned FirstIdx) {
      const RematCandidate &First = Candidates[FirstIdx];
      return First.ExtendedDeps == Cand.ExtendedDeps &&
             First.LiveIn == Cand.LiveIn && First.LiveOut == Cand.LiveOut;
    });
    Cand.GroupIdx =
        static_cast<unsigned>(std::distance(GroupFirstCand.begin(), GroupIt));
    if (GroupIt == GroupFirstCand.end())
      GroupFirstCand.push_back(CandIdx);
  }
  GroupDepsExtended.resize(GroupFirstCand.size());
}

void GCNRematStrategy::collectCandidates(bool CollectExtendDeps,
                                         SmallSet<Register, 4> &MarkedRegs) {
  // Map registers to candidate indices. Use ~0u as null value since 0 is a
  // valid index.
  IndexedMap<unsigned, VirtReg2IndexFunctor> DefRegToCandIdx(~0u);
  DefRegToCandIdx.resize(MRI.getNumVirtRegs());
  const unsigned NumRegions = Regions.size();

  for (unsigned RegIdx = 0, E = Remater.getNumRegs(); RegIdx < E; ++RegIdx) {
    if (!Remater.isOriginalRegister(RegIdx))
      continue;
    const Rematerializer::Reg &CandReg = Remater.getReg(RegIdx);
    if (!CandReg.isAlive() || MarkedRegs.contains(CandReg.getDefReg()) ||
        !CandReg.hasUsersOutsideDefRegion())
      continue;

    // Rematerialization moves the defining instruction into the region of its
    // uses, which may sit under different control dependencies (e.g., across a
    // change of EXEC). Convergent operations must not be made control-dependent
    // on additional values, so they cannot be safely relocated this way. This
    // mirrors the check MachineSink performs before sinking an instruction.
    if (any_of(CandReg.Defs,
               [](const MachineInstr *DefMI) { return DefMI->isConvergent(); }))
      continue;

    // Rematerializing a load into multiple using regions duplicates the
    // memory access itself. Conservatively restrict rematerialization of loads
    // to a single region.
    if (CandReg.Uses.size() > 1 &&
        any_of(CandReg.Defs,
               [](const MachineInstr *DefMI) { return DefMI->mayLoad(); }))
      continue;

    // We further filter the registers that we can rematerialize based on our
    // current tracking capabilities in the strategy. This ensures that we are
    // not extending any live range while rematerializing (except for
    // dependencies under CollectExtendDeps), and that rematerializing any
    // register candidate will not affect other candidates.

    // All register dependencies should not already be considered
    // rematerializable.
    if (llvm::any_of(CandReg.Dependencies, [&](RegisterIdx DepRegIdx) {
          return MarkedRegs.contains(Remater.getReg(DepRegIdx).getDefReg());
        }))
      continue;

    SmallVector<RegisterIdx, 2> ExtendedDeps;
    if (!candidateHasValidUsers(RegIdx, MarkedRegs,
                                CollectExtendDeps ? &ExtendedDeps : nullptr))
      continue;
    // Registers which can be rematerialized without extending any live range
    // were already considered without extension.
    if (CollectExtendDeps && ExtendedDeps.empty())
      continue;

    // This is only relevant when CollectExtendDeps is true.
    GCNRegPressure DepCost;
    bool CanLeadExtension = true;
    if (!ExtendedDeps.empty()) {
      DepCost = getExtendedDepsCost(ExtendedDeps);
      if (!candidateSaveCoversExtendedDeps(RegIdx, DepCost)) {
        LLVM_DEBUG(dbgs() << "Not extending dependencies of "
                          << Remater.printID(RegIdx)
                          << ": their pressure exceeds the save\n");
        continue;
      }
      CanLeadExtension = candidateCanLeadExtension(RegIdx, ExtendedDeps);
      LLVM_DEBUG({
        if (!CanLeadExtension)
          dbgs() << "Dependencies of " << Remater.printID(RegIdx)
                 << " must be extended by another candidate first\n";
      });
      // Sorted to identify candidates with the same extended dependencies.
      sort(ExtendedDeps);
    }

    Register DefReg = CandReg.getDefReg();
    MarkedRegs.insert(DefReg);
    DefRegToCandIdx[DefReg] = static_cast<unsigned>(Candidates.size());
    RematCandidate &Cand = Candidates.emplace_back(RegIdx, NumRegions);

    // This is only relevant when CollectExtendDeps is true and ExtendedDeps is
    // not empty.
    Cand.ExtendedDeps = std::move(ExtendedDeps);
    Cand.DepCost = DepCost;
    Cand.CanLeadExtension = CanLeadExtension;
  }

  // Initialize the LiveIn and LiveOut sets of all candidates. This is more
  // efficient than querying those structures for each candidate separately.
  for (unsigned RegionIdx = 0; RegionIdx < NumRegions; ++RegionIdx) {
    for (const auto &[Reg, Mask] : Regions.getLiveIns(RegionIdx)) {
      if (Register::isPhysicalRegister(Reg))
        continue;
      unsigned CandIdx = DefRegToCandIdx[Reg];
      if (CandIdx != ~0u)
        Candidates[CandIdx].LiveIn.set(RegionIdx);
    }
    for (const auto &[Reg, Mask] : Regions.getLiveOuts(RegionIdx)) {
      if (Register::isPhysicalRegister(Reg))
        continue;
      unsigned CandIdx = DefRegToCandIdx[Reg];
      if (CandIdx != ~0u)
        Candidates[CandIdx].LiveOut.set(RegionIdx);
    }
  }

  for (RematCandidate &Cand : Candidates)
    Cand.init(Regions, Remater, MRI);
}

bool GCNRematStrategy::candidateHasValidUsers(
    RegisterIdx CandIdx, const SmallSet<Register, 4> &MarkedRegs,
    SmallVectorImpl<RegisterIdx> *ExtendedDeps) const {
  const Rematerializer::Reg &CandReg = Remater.getReg(CandIdx);
  SlotIndex RefIdx =
      LIS.getInstructionIndex(*CandReg.getLastDef()).getRegSlot(true);

  for (const auto &[UseRegion, Users] : CandReg.Uses) {
    // Users cannot themselves be rematerializable.
    if (llvm::any_of(Users, [&](const MachineInstr *UserMI) {
          assert(UserMI->getNumOperands() > 0 &&
                 "user must have at least one operand");
          // A user is rematerializable if its first register operand (its
          // register def) was marked already.
          const MachineOperand &DefMO = UserMI->getOperand(0);
          return DefMO.isReg() && MarkedRegs.contains(DefMO.getReg());
        }))
      return false;

    MachineInstr *FirstUseMI = CandReg.getRegionUseBounds(UseRegion, LIS).first;
    assert(FirstUseMI && "there must be a user in the region");
    SlotIndex FirstUseIdx =
        LIS.getInstructionIndex(*FirstUseMI).getRegSlot(true);

    // All dependencies must be available at the first use in the region, or
    // when allowed, have their live range extended there.
    for (RegisterIdx DepRegIdx : CandReg.Dependencies) {
      const Rematerializer::Reg &DepReg = Remater.getReg(DepRegIdx);
      Register DepDefReg = DepReg.getDefReg();
      if (Remater.isRegIdenticalAtUses(DepDefReg, DepReg.Mask, RefIdx,
                                       {FirstUseIdx}))
        continue;
      if (!ExtendedDeps ||
          !isReachingDefUnclobberedAt(DepDefReg, RefIdx, FirstUseIdx, LIS))
        return false;
      if (!is_contained(*ExtendedDeps, DepRegIdx))
        ExtendedDeps->push_back(DepRegIdx);
    }
    if (llvm::any_of(Remater.getUnrematableDeps(CandIdx),
                     [&](const std::pair<Register, LaneBitmask> &RegAndMask) {
                       const auto &[Reg, Mask] = RegAndMask;
                       return !Remater.isRegIdenticalAtUses(Reg, Mask, RefIdx,
                                                            {FirstUseIdx});
                     }))
      return false;
  }
  return true;
}

GCNRegPressure GCNRematStrategy::getExtendedDepsCost(
    ArrayRef<RegisterIdx> ExtendedDeps) const {
  GCNRegPressure Cost;
  for (RegisterIdx DepRegIdx : ExtendedDeps) {
    const Rematerializer::Reg &DepReg = Remater.getReg(DepRegIdx);
    Cost.inc(DepReg.getDefReg(), LaneBitmask::getNone(), DepReg.Mask, MRI);
  }
  return Cost;
}

bool GCNRematStrategy::candidateSaveCoversExtendedDeps(
    RegisterIdx CandIdx, const GCNRegPressure &DepCost) const {
  const Rematerializer::Reg &CandReg = Remater.getReg(CandIdx);
  GCNRegPressure Save;
  Save.inc(CandReg.getDefReg(), LaneBitmask::getNone(), CandReg.Mask, MRI);
  return Save.getArchVGPRNum() >= DepCost.getArchVGPRNum() &&
         Save.getAGPRNum() >= DepCost.getAGPRNum();
}

bool GCNRematStrategy::candidateCanLeadExtension(
    RegisterIdx CandIdx, ArrayRef<RegisterIdx> ExtendedDeps) const {
  const Rematerializer::Reg &CandReg = Remater.getReg(CandIdx);
  if (!CandReg.hasUsersInDefRegion())
    return true;
  SlotIndex RefIdx =
      LIS.getInstructionIndex(*CandReg.getLastDef()).getRegSlot(true);
  MachineInstr *LastUseMI =
      CandReg.getRegionUseBounds(CandReg.DefRegion, LIS).second;
  SlotIndex LastUseIdx = LIS.getInstructionIndex(*LastUseMI).getRegSlot(true);
  return all_of(ExtendedDeps, [&](RegisterIdx DepRegIdx) {
    const Rematerializer::Reg &DepReg = Remater.getReg(DepRegIdx);
    return Remater.isRegIdenticalAtUses(DepReg.getDefReg(), DepReg.Mask, RefIdx,
                                        {LastUseIdx});
  });
}

bool GCNRematStrategy::leadersSaveInExcessRP(
    ArrayRef<unsigned> LeaderIdxs, const RematTargets &Targets) const {
  assert(!LeaderIdxs.empty() && "no leader");
  const RematCandidate &First = Candidates[LeaderIdxs.front()];
  GCNRegPressure Save;
  BitVector Unpredictable(First.UnpredictableRPSave.size());
  for (unsigned CandIdx : LeaderIdxs) {
    const RematCandidate &Cand = Candidates[CandIdx];
    assert(Cand.GroupIdx == First.GroupIdx && "leaders from different groups");
    Save += Cand.RPSave;
    Unpredictable |= Cand.UnpredictableRPSave;
  }
  // In regions through which all leaders are live and unused, the dependencies
  // add at most their cost while the leaders' save is exact.
  for (unsigned I : Targets.ExcessRP.set_bits()) {
    if (First.Live[I] && !Unpredictable[I] &&
        Targets.RPTargets[I].isNetSaveBeneficial(Save, First.DepCost))
      return true;
  }
  return false;
}

void GCNRematStrategy::updateExtendedDeps(const RematCandidate &Cand,
                                          RematTargets &Targets) {
  // Extended dependencies are now live in regions where they previously
  // weren't. These are all within the candidate's original live range.
  // Live-ins seed RP recomputation so they have to be updated, and the
  // dependencies' pressure is added to RP targets in regions where they
  // became live-in or live-out.
  for (RegisterIdx DepRegIdx : Cand.ExtendedDeps) {
    const Rematerializer::Reg &DepReg = Remater.getReg(DepRegIdx);
    Register DepDefReg = DepReg.getDefReg();
    BitVector NewlyLive = Regions.refreshLiveMaps(DepDefReg, Cand.Live);
    if (NewlyLive.none())
      continue;
    GCNRegPressure DepRP;
    DepRP.inc(DepDefReg, LaneBitmask::getNone(), DepReg.Mask, MRI);
    LLVM_DEBUG({
      for (unsigned I : NewlyLive.set_bits())
        dbgs() << "  [" << I << "] Extending "
               << printReg(DepDefReg, MRI.getTargetRegisterInfo(), 0, &MRI)
               << '\n';
    });
    Targets.addRP(NewlyLive, DepRP);
  }
}

void GCNRematStrategy::rollbackRecordedRemats() {
  // Roll back changes made by the strategy.
  assert(Recorder && "recorder should be defined");
  Recorder->Listener.rollback(Remater);
  for (const auto &[RegIdx, LiveIn, LiveOut] : Recorder->LiveMapUpdates) {
    const Rematerializer::Reg &Reg = Remater.getReg(RegIdx);
    Regions.addToLiveMaps(Reg.getDefReg(), Reg.Mask, LiveIn, LiveOut);
  }
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
Printable GCNRematStrategy::RematCandidate::print() const {
  return Printable([&](raw_ostream &OS) {
    OS << '(' << MaxFreq << ", " << FreqDiff << ", " << RegionImpact << ')';
  });
}

Printable GCNRematStrategy::RematTargets::print() const {
  return Printable([&](raw_ostream &OS) {
    if (allAchieved()) {
      OS << "No target regions\n";
      return;
    }
    OS << "Target regions:\n";
    for (unsigned I : ExcessRP.set_bits())
      OS << "  [" << I << "] " << RPTargets[I] << '\n';
  });
}
#endif
