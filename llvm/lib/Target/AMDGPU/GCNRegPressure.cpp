//===- GCNRegPressure.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the GCNRegPressure class.
///
//===----------------------------------------------------------------------===//

#include "GCNRegPressure.h"
#include "AMDGPU.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/CodeGen/LiveIntervalUnion.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/RegisterPressure.h"

using namespace llvm;

#define DEBUG_TYPE "machine-scheduler"

static cl::opt<bool> TrackPhysRegInGCNTrackers(
    "amdgpu-track-physregs-in-gcn-trackers", cl::Hidden,
    cl::desc("Track physical registers (e.g. from inline asm) in the GCN "
             "Up/Down RP trackers."),
    cl::init(false));

bool llvm::isPhysRegTrackingEnabled() { return TrackPhysRegInGCNTrackers; }

bool GCNRPTracker::physRegTrackingEnabled() const {
  return isPhysRegTrackingEnabled();
}

bool llvm::isEqual(const GCNRPTracker::LiveRegSet &S1,
                   const GCNRPTracker::LiveRegSet &S2) {
  if (S1.size() != S2.size())
    return false;

  for (const auto &P : S1) {
    auto I = S2.find(P.first);
    if (I == S2.end() || I->second != P.second)
      return false;
  }
  return true;
}

///////////////////////////////////////////////////////////////////////////////
// GCNRegPressure

unsigned GCNRegPressure::getRegKind(const TargetRegisterClass *RC,
                                    const SIRegisterInfo *STI) {
  return STI->isSGPRClass(RC)
             ? SGPR
             : (STI->isAGPRClass(RC)
                    ? AGPR
                    : (STI->isVectorSuperClass(RC) ? AVGPR : VGPR));
}

void GCNRegPressure::inc(unsigned Reg,
                         LaneBitmask PrevMask,
                         LaneBitmask NewMask,
                         const MachineRegisterInfo &MRI) {
  unsigned NewNumCoveredRegs = SIRegisterInfo::getNumCoveredRegs(NewMask);
  unsigned PrevNumCoveredRegs = SIRegisterInfo::getNumCoveredRegs(PrevMask);
  if (NewNumCoveredRegs == PrevNumCoveredRegs)
    return;

  int Sign = 1;
  if (NewMask < PrevMask) {
    std::swap(NewMask, PrevMask);
    std::swap(NewNumCoveredRegs, PrevNumCoveredRegs);
    Sign = -1;
  }
  assert(PrevMask < NewMask && PrevNumCoveredRegs < NewNumCoveredRegs &&
         "prev mask should always be lesser than new");

  const TargetRegisterClass *RC = MRI.getRegClass(Reg);
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
  const SIRegisterInfo *STI = static_cast<const SIRegisterInfo *>(TRI);
  unsigned RegKind = getRegKind(RC, STI);
  if (TRI->getRegSizeInBits(*RC) != 32) {
    // Reg is from a tuple register class.
    if (PrevMask.none()) {
      unsigned TupleIdx = TOTAL_KINDS + RegKind;
      Value[TupleIdx] += Sign * TRI->getRegClassWeight(RC).RegWeight;
    }
    // Pressure scales with number of new registers covered by the new mask.
    // Note when true16 is enabled, we can no longer safely use the following
    // approach to calculate the difference in the number of 32-bit registers
    // between two masks:
    //
    // Sign *= SIRegisterInfo::getNumCoveredRegs(~PrevMask & NewMask);
    //
    // The issue is that the mask calculation `~PrevMask & NewMask` doesn't
    // properly account for partial usage of a 32-bit register when dealing with
    // 16-bit registers.
    //
    // Consider this example:
    // Assume PrevMask = 0b0010 and NewMask = 0b1111. Here, the correct register
    // usage difference should be 1, because even though PrevMask uses only half
    // of a 32-bit register, it should still be counted as a full register use.
    // However, the mask calculation yields `~PrevMask & NewMask = 0b1101`, and
    // calling `getNumCoveredRegs` returns 2 instead of 1. This incorrect
    // calculation can lead to integer overflow when Sign = -1.
    Sign *= NewNumCoveredRegs - PrevNumCoveredRegs;
  }
  Value[RegKind] += Sign;
}

unsigned GCNRegPressure::pressureSetToRegKind(unsigned PSetID) {
  switch (PSetID) {
  case AMDGPU::RegisterPressureSets::SReg_32:
    return SGPR;
  case AMDGPU::RegisterPressureSets::AGPR_32:
    return AGPR;
  case AMDGPU::RegisterPressureSets::VGPR_32:
    return VGPR;
  }
  llvm_unreachable("unexpected pressure set");
}

// Adjusts both raw count and tuple weight per unit. Raw count and
// tuple weight receive identical increments. This means 32-bit physical
// registers contribute to tuple weight (unlike virtual registers where only
// tuples > 32-bit contribute).
void GCNRegPressure::adjustPhysUnitPressure(MCRegUnit Unit, bool IsAdd,
                                            const SIRegisterInfo &SRI) {
  const int *PSetIDs = SRI.getRegUnitPressureSets(Unit);
  if (PSetIDs[0] == -1)
    return;
  assert(PSetIDs[1] == -1 && "expected single pressure set per unit");
  unsigned Kind = pressureSetToRegKind(PSetIDs[0]);
  int Delta = (IsAdd ? 1 : -1) * static_cast<int>(SRI.getRegUnitWeight(Unit));
  Value[Kind] += Delta;
  Value[TOTAL_KINDS + Kind] += Delta;
}

namespace {
struct RegExcess {
  unsigned SGPR = 0;
  unsigned VGPR = 0;
  unsigned ArchVGPR = 0;
  unsigned AGPR = 0;

  bool anyExcess() const { return SGPR || VGPR || ArchVGPR || AGPR; }
  bool hasVectorRegisterExcess() const { return VGPR || ArchVGPR || AGPR; }

  RegExcess(const MachineFunction &MF, const GCNRegPressure &RP)
      : RegExcess(MF, RP, GCNRPTarget(MF, RP)) {}
  RegExcess(const MachineFunction &MF, const GCNRegPressure &RP,
            const GCNRPTarget &Target) {
    unsigned MaxSGPRs = Target.getMaxSGPRs();
    unsigned MaxVGPRs = Target.getMaxVGPRs();

    const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
    SGPR = std::max(static_cast<int>(RP.getSGPRNum() - MaxSGPRs), 0);

    // The number of virtual VGPRs required to handle excess SGPR
    unsigned WaveSize = ST.getWavefrontSize();
    unsigned VGPRForSGPRSpills = divideCeil(SGPR, WaveSize);

    unsigned MaxArchVGPRs = ST.getAddressableNumArchVGPRs();

    // Unified excess pressure conditions, accounting for VGPRs used for SGPR
    // spills
    VGPR = std::max(static_cast<int>(RP.getVGPRNum(ST.hasGFX90AInsts()) +
                                     VGPRForSGPRSpills - MaxVGPRs),
                    0);

    unsigned ArchVGPRLimit = ST.hasGFX90AInsts() ? MaxArchVGPRs : MaxVGPRs;
    // Arch VGPR excess pressure conditions, accounting for VGPRs used for SGPR
    // spills
    ArchVGPR = std::max(static_cast<int>(RP.getArchVGPRNum() +
                                         VGPRForSGPRSpills - ArchVGPRLimit),
                        0);

    // AGPR excess pressure conditions
    AGPR = std::max(static_cast<int>(RP.getAGPRNum() - ArchVGPRLimit), 0);
  }
};
} // namespace

bool GCNRegPressure::less(const MachineFunction &MF, const GCNRegPressure &O,
                          unsigned MaxOccupancy) const {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  unsigned DynamicVGPRBlockSize =
      MF.getInfo<SIMachineFunctionInfo>()->getDynamicVGPRBlockSize();

  const auto SGPROcc = std::min(MaxOccupancy,
                                ST.getOccupancyWithNumSGPRs(getSGPRNum()));
  const auto VGPROcc = std::min(
      MaxOccupancy, ST.getOccupancyWithNumVGPRs(getVGPRNum(ST.hasGFX90AInsts()),
                                                DynamicVGPRBlockSize));
  const auto OtherSGPROcc = std::min(MaxOccupancy,
                                ST.getOccupancyWithNumSGPRs(O.getSGPRNum()));
  const auto OtherVGPROcc =
      std::min(MaxOccupancy,
               ST.getOccupancyWithNumVGPRs(O.getVGPRNum(ST.hasGFX90AInsts()),
                                           DynamicVGPRBlockSize));

  const auto Occ = std::min(SGPROcc, VGPROcc);
  const auto OtherOcc = std::min(OtherSGPROcc, OtherVGPROcc);

  // Give first precedence to the better occupancy.
  if (Occ != OtherOcc)
    return Occ > OtherOcc;

  unsigned MaxVGPRs = ST.getMaxNumVGPRs(MF);

  RegExcess Excess(MF, *this);
  RegExcess OtherExcess(MF, O);

  unsigned MaxArchVGPRs = ST.getAddressableNumArchVGPRs();

  bool ExcessRP = Excess.anyExcess();
  bool OtherExcessRP = OtherExcess.anyExcess();

  // Give second precedence to the reduced number of spills to hold the register
  // pressure.
  if (ExcessRP || OtherExcessRP) {
    // The difference in excess VGPR pressure, after including VGPRs used for
    // SGPR spills
    int VGPRDiff =
        ((OtherExcess.VGPR + OtherExcess.ArchVGPR + OtherExcess.AGPR) -
         (Excess.VGPR + Excess.ArchVGPR + Excess.AGPR));

    int SGPRDiff = OtherExcess.SGPR - Excess.SGPR;

    if (VGPRDiff != 0)
      return VGPRDiff > 0;
    if (SGPRDiff != 0) {
      unsigned PureExcessVGPR =
          std::max(static_cast<int>(getVGPRNum(ST.hasGFX90AInsts()) - MaxVGPRs),
                   0) +
          std::max(static_cast<int>(getVGPRNum(false) - MaxArchVGPRs), 0);
      unsigned OtherPureExcessVGPR =
          std::max(
              static_cast<int>(O.getVGPRNum(ST.hasGFX90AInsts()) - MaxVGPRs),
              0) +
          std::max(static_cast<int>(O.getVGPRNum(false) - MaxArchVGPRs), 0);

      // If we have a special case where there is a tie in excess VGPR, but one
      // of the pressures has VGPR usage from SGPR spills, prefer the pressure
      // with SGPR spills.
      if (PureExcessVGPR != OtherPureExcessVGPR)
        return SGPRDiff < 0;
      // If both pressures have the same excess pressure before and after
      // accounting for SGPR spills, prefer fewer SGPR spills.
      return SGPRDiff > 0;
    }
  }

  bool SGPRImportant = SGPROcc < VGPROcc;
  const bool OtherSGPRImportant = OtherSGPROcc < OtherVGPROcc;

  // If both pressures disagree on what is more important compare vgprs.
  if (SGPRImportant != OtherSGPRImportant) {
    SGPRImportant = false;
  }

  // Give third precedence to lower register tuple pressure.
  bool SGPRFirst = SGPRImportant;
  for (int I = 2; I > 0; --I, SGPRFirst = !SGPRFirst) {
    if (SGPRFirst) {
      auto SW = getSGPRTuplesWeight();
      auto OtherSW = O.getSGPRTuplesWeight();
      if (SW != OtherSW)
        return SW < OtherSW;
    } else {
      auto VW = getVGPRTuplesWeight();
      auto OtherVW = O.getVGPRTuplesWeight();
      if (VW != OtherVW)
        return VW < OtherVW;
    }
  }

  // Give final precedence to lower general RP.
  return SGPRImportant ? (getSGPRNum() < O.getSGPRNum()):
                         (getVGPRNum(ST.hasGFX90AInsts()) <
                          O.getVGPRNum(ST.hasGFX90AInsts()));
}

Printable llvm::print(const GCNRegPressure &RP, const GCNSubtarget *ST,
                      unsigned DynamicVGPRBlockSize) {
  return Printable([&RP, ST, DynamicVGPRBlockSize](raw_ostream &OS) {
    OS << "VGPRs: " << RP.getArchVGPRNum();
    if (unsigned NumAVGPRs = RP.getAVGPRNum())
      OS << " (AV: " << NumAVGPRs << ')';
    OS << " AGPRs: " << RP.getAGPRNum();
    if (ST)
      OS << "(O"
         << ST->getOccupancyWithNumVGPRs(RP.getVGPRNum(ST->hasGFX90AInsts()),
                                         DynamicVGPRBlockSize)
         << ')';
    OS << ", SGPRs: " << RP.getSGPRNum();
    if (ST)
      OS << "(O" << ST->getOccupancyWithNumSGPRs(RP.getSGPRNum()) << ')';
    OS << ", LVGPR WT: " << RP.getVGPRTuplesWeight()
       << ", LSGPR WT: " << RP.getSGPRTuplesWeight();
    if (ST)
      OS << " -> Occ: " << RP.getOccupancy(*ST, DynamicVGPRBlockSize);
    OS << '\n';
  });
}

static LaneBitmask getDefRegMask(const MachineOperand &MO,
                                 const MachineRegisterInfo &MRI) {
  assert(MO.isDef() && MO.isReg() && MO.getReg().isVirtual());

  // We don't rely on read-undef flag because in case of tentative schedule
  // tracking it isn't set correctly yet. This works correctly however since
  // use mask has been tracked before using LIS.
  return MO.getSubReg() == 0 ?
    MRI.getMaxLaneMaskForVReg(MO.getReg()) :
    MRI.getTargetRegisterInfo()->getSubRegIndexLaneMask(MO.getSubReg());
}

static void
collectVirtualRegUses(SmallVectorImpl<VRegMaskOrUnit> &VRegMaskOrUnits,
                      const MachineInstr &MI, const LiveIntervals &LIS,
                      const MachineRegisterInfo &MRI) {

  auto &TRI = *MRI.getTargetRegisterInfo();
  for (const auto &MO : MI.operands()) {
    if (!MO.isReg() || !MO.getReg().isVirtual())
      continue;
    if (!MO.isUse() || !MO.readsReg())
      continue;

    Register Reg = MO.getReg();
    auto I = llvm::find_if(VRegMaskOrUnits, [Reg](const VRegMaskOrUnit &RM) {
      return RM.VRegOrUnit.asVirtualReg() == Reg;
    });

    auto &P = I == VRegMaskOrUnits.end()
                  ? VRegMaskOrUnits.emplace_back(VirtRegOrUnit(Reg),
                                                 LaneBitmask::getNone())
                  : *I;

    P.LaneMask |= MO.getSubReg() ? TRI.getSubRegIndexLaneMask(MO.getSubReg())
                                 : MRI.getMaxLaneMaskForVReg(Reg);
  }

  SlotIndex InstrSI;
  for (auto &P : VRegMaskOrUnits) {
    auto &LI = LIS.getInterval(P.VRegOrUnit.asVirtualReg());
    if (!LI.hasSubRanges())
      continue;

    // For a tentative schedule LIS isn't updated yet but livemask should
    // remain the same on any schedule. Subreg defs can be reordered but they
    // all must dominate uses anyway.
    if (!InstrSI)
      InstrSI = LIS.getInstructionIndex(MI).getBaseIndex();

    P.LaneMask = getLiveLaneMask(LI, InstrSI, MRI, P.LaneMask);
  }
}

/// Mostly copy/paste from CodeGen/RegisterPressure.cpp
static LaneBitmask getLanesWithProperty(
    const LiveIntervals &LIS, const MachineRegisterInfo &MRI,
    bool TrackLaneMasks, Register Reg, SlotIndex Pos,
    function_ref<bool(const LiveRange &LR, SlotIndex Pos)> Property) {
  assert(Reg.isVirtual());
  const LiveInterval &LI = LIS.getInterval(Reg);
  LaneBitmask Result;
  if (TrackLaneMasks && LI.hasSubRanges()) {
    for (const LiveInterval::SubRange &SR : LI.subranges()) {
      if (Property(SR, Pos))
        Result |= SR.LaneMask;
    }
  } else if (Property(LI, Pos)) {
    Result =
        TrackLaneMasks ? MRI.getMaxLaneMaskForVReg(Reg) : LaneBitmask::getAll();
  }

  return Result;
}

/// Mostly copy/paste from CodeGen/RegisterPressure.cpp
/// Helper to find a vreg use between two indices {PriorUseIdx, NextUseIdx}.
/// The query starts with a lane bitmask which gets lanes/bits removed for every
/// use we find.
static LaneBitmask findUseBetween(unsigned Reg, LaneBitmask LastUseMask,
                                  SlotIndex PriorUseIdx, SlotIndex NextUseIdx,
                                  const MachineRegisterInfo &MRI,
                                  const SIRegisterInfo *TRI,
                                  const LiveIntervals *LIS,
                                  bool Upward = false) {
  for (const MachineOperand &MO : MRI.use_nodbg_operands(Reg)) {
    if (MO.isUndef())
      continue;
    const MachineInstr *MI = MO.getParent();
    SlotIndex InstSlot = LIS->getInstructionIndex(*MI).getRegSlot();
    bool InRange = Upward ? (InstSlot > PriorUseIdx && InstSlot <= NextUseIdx)
                          : (InstSlot >= PriorUseIdx && InstSlot < NextUseIdx);
    if (!InRange)
      continue;

    unsigned SubRegIdx = MO.getSubReg();
    LaneBitmask UseMask = TRI->getSubRegIndexLaneMask(SubRegIdx);
    LastUseMask &= ~UseMask;
    if (LastUseMask.none())
      return LaneBitmask::getNone();
  }
  return LastUseMask;
}

/// Physical register counterpart of findUseBetween(). Clears from \p Units the
/// register units read by an instruction in [PriorUseIdx, NextUseIdx).
/// The use list of each register overlapping \p Units is walked at most once,
/// and the walk stops as soon as no unit is left in \p Units.
static void clearUnitsReadBetween(BitVector &Units, SlotIndex PriorUseIdx,
                                  SlotIndex NextUseIdx,
                                  const MachineRegisterInfo &MRI,
                                  const SIRegisterInfo &TRI,
                                  const LiveIntervals &LIS) {
  SmallVector<unsigned, 8> Candidates(Units.set_bits());
  SmallDenseSet<MCPhysReg, 32> Visited;
  for (unsigned U : Candidates) {
    // A unit cleared by a read of another register needs no walk of its own:
    // every register containing a unit that is still set gets walked when
    // that unit is reached.
    if (!Units.test(U))
      continue;
    for (MCRegUnitRootIterator Root(static_cast<MCRegUnit>(U), &TRI);
         Root.isValid(); ++Root) {
      for (MCPhysReg Reg : TRI.superregs_inclusive(*Root)) {
        if (!Visited.insert(Reg).second)
          continue;
        for (const MachineOperand &MO : MRI.use_nodbg_operands(Reg)) {
          if (!MO.readsReg())
            continue;
          SlotIndex InstSlot =
              LIS.getInstructionIndex(*MO.getParent()).getRegSlot();
          if (InstSlot < PriorUseIdx || InstSlot >= NextUseIdx)
            continue;
          for (MCRegUnit RegUnit : TRI.regunits(Reg))
            Units.reset(static_cast<unsigned>(RegUnit));
          if (Units.none())
            return;
          break;
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////
// GCNRPTarget

GCNRPTarget::GCNRPTarget(const MachineFunction &MF, const GCNRegPressure &RP)
    : GCNRPTarget(RP, MF) {
  const Function &F = MF.getFunction();
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  setTarget(ST.getMaxNumSGPRs(F), ST.getMaxNumVGPRs(F));
}

GCNRPTarget::GCNRPTarget(unsigned NumSGPRs, unsigned NumVGPRs,
                         const MachineFunction &MF, const GCNRegPressure &RP)
    : GCNRPTarget(RP, MF) {
  setTarget(NumSGPRs, NumVGPRs);
}

GCNRPTarget::GCNRPTarget(unsigned Occupancy, const MachineFunction &MF,
                         const GCNRegPressure &RP)
    : GCNRPTarget(RP, MF) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  unsigned DynamicVGPRBlockSize =
      MF.getInfo<SIMachineFunctionInfo>()->getDynamicVGPRBlockSize();
  setTarget(ST.getMaxNumSGPRs(Occupancy, /*Addressable=*/false),
            ST.getMaxNumVGPRs(Occupancy, DynamicVGPRBlockSize));
}

void GCNRPTarget::setTarget(unsigned NumSGPRs, unsigned NumVGPRs) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  MaxSGPRs = std::min(ST.getAddressableNumSGPRs(), NumSGPRs);
  MaxVGPRs = std::min(ST.getAddressableNumArchVGPRs(), NumVGPRs);
  if (UnifiedRF) {
    unsigned DynamicVGPRBlockSize =
        MF.getInfo<SIMachineFunctionInfo>()->getDynamicVGPRBlockSize();
    MaxUnifiedVGPRs =
        std::min(ST.getAddressableNumVGPRs(DynamicVGPRBlockSize), NumVGPRs);
  } else {
    MaxUnifiedVGPRs = 0;
  }
}

bool GCNRPTarget::isSaveBeneficial(Register Reg) const {
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const TargetRegisterClass *RC = MRI.getRegClass(Reg);
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
  const SIRegisterInfo *SRI = static_cast<const SIRegisterInfo *>(TRI);

  RegExcess Excess(MF, RP, *this);

  if (SRI->isSGPRClass(RC))
    return Excess.SGPR;

  if (SRI->isAGPRClass(RC))
    return (UnifiedRF && Excess.VGPR) || Excess.AGPR;

  return (UnifiedRF && Excess.VGPR) || Excess.ArchVGPR;
}

bool GCNRPTarget::isSaveBeneficial(const GCNRegPressure &SaveRP) const {
  RegExcess Excess(MF, RP, *this);
  if (SaveRP.getSGPRNum() != 0 && Excess.SGPR != 0)
    return true;
  if (SaveRP.getArchVGPRNum() != 0 && Excess.ArchVGPR != 0)
    return true;
  if (SaveRP.getAGPRNum() != 0 && Excess.AGPR != 0)
    return true;
  if (UnifiedRF && Excess.VGPR != 0)
    return SaveRP.getArchVGPRNum() != 0 || SaveRP.getAGPRNum() != 0;
  return false;
}

unsigned GCNRPTarget::getNumRegsBenefit(const GCNRegPressure &SaveRP) const {
  RegExcess Excess(MF, RP, *this);
  const unsigned NumVGPRAboveAddrLimit =
      std::min(Excess.ArchVGPR, SaveRP.getArchVGPRNum()) +
      std::min(Excess.AGPR, SaveRP.getAGPRNum());
  unsigned NumRegsSaved =
      std::min(Excess.SGPR, SaveRP.getSGPRNum()) + NumVGPRAboveAddrLimit;

  if (UnifiedRF && Excess.VGPR) {
    // We have already accounted for excess pressure above addressive limits for
    // the individual VGPR classes. However for targets with unified RFs there
    // is also a unified VGPR pressure (ArchVGPR + AGPR combination) limit to
    // honor that may be more restrictive that the per-VGPR-class limits. We
    // must also be careful not to double-count VGPR saves that may contribute
    // to lowering pressure both above the addressable limit in their respective
    // class as well as in the unified VGPR limit.
    const unsigned VGPRSave = SaveRP.getArchVGPRNum() + SaveRP.getAGPRNum();
    if (NumVGPRAboveAddrLimit < VGPRSave)
      NumRegsSaved += std::min(Excess.VGPR, VGPRSave - NumVGPRAboveAddrLimit);
  }

  return NumRegsSaved;
}

bool GCNRPTarget::satisfied(const GCNRegPressure &TestRP) const {
  if (TestRP.getSGPRNum() > MaxSGPRs || TestRP.getVGPRNum(false) > MaxVGPRs)
    return false;
  if (UnifiedRF && TestRP.getVGPRNum(true) > MaxUnifiedVGPRs)
    return false;
  return true;
}

bool GCNRPTarget::hasVectorRegisterExcess() const {
  RegExcess Excess(MF, RP, *this);
  return Excess.hasVectorRegisterExcess();
}

///////////////////////////////////////////////////////////////////////////////
// GCNRPTracker

LaneBitmask llvm::getLiveLaneMask(unsigned Reg, SlotIndex SI,
                                  const LiveIntervals &LIS,
                                  const MachineRegisterInfo &MRI,
                                  LaneBitmask LaneMaskFilter) {
  return getLiveLaneMask(LIS.getInterval(Reg), SI, MRI, LaneMaskFilter);
}

bool GCNRPTracker::isUnitLiveAt(MCRegUnit Unit, SlotIndex SI) const {
  // Reserved units are not kept up to date, so only consult their cached range
  // and conservatively assume they are live otherwise.
  if (MRI->isReservedRegUnit(Unit)) {
    const LiveRange *LR = LIS.getCachedRegUnit(Unit);
    return !LR || LR->liveAt(SI);
  }
  return LIS.getRegUnit(Unit).liveAt(SI);
}

void GCNRPTracker::addUnitsAndIncPressure(MCRegister Reg,
                                          GCNRegPressure &Pressure) {
  assert(SRI && "SRI not initialized");
  for (MCRegUnit Unit : SRI->regunits(Reg)) {
    unsigned U = static_cast<unsigned>(Unit);
    if (!PhysLiveRegUnits.test(U)) {
      PhysLiveRegUnits.set(U);
      Pressure.inc(Unit, *SRI);
    }
  }
}

void GCNRPTracker::removeUnitsAndDecPressure(MCRegister Reg,
                                             GCNRegPressure &Pressure) {
  assert(SRI && "SRI not initialized");
  for (MCRegUnit Unit : SRI->regunits(Reg)) {
    unsigned U = static_cast<unsigned>(Unit);
    if (PhysLiveRegUnits.test(U)) {
      PhysLiveRegUnits.reset(U);
      Pressure.dec(Unit, *SRI);
    }
  }
}

void GCNRPTracker::removeKilledUnitsAndDecPressure(MCRegister Reg, SlotIndex SI,
                                                   GCNRegPressure &Pressure) {
  assert(SRI && "SRI not initialized");
  for (MCRegUnit Unit : SRI->regunits(Reg)) {
    unsigned U = static_cast<unsigned>(Unit);
    if (PhysLiveRegUnits.test(U) && !isUnitLiveAt(Unit, SI)) {
      PhysLiveRegUnits.reset(U);
      Pressure.dec(Unit, *SRI);
    }
  }
}

void llvm::addPhysRegPressure(GCNRegPressure &RP, const SIRegisterInfo &SRI,
                              const BitVector &PhysLiveUnits) {
  for (unsigned U : PhysLiveUnits.set_bits())
    RP.inc(static_cast<MCRegUnit>(U), SRI);
}

GCNRegPressure GCNRPTracker::constructPhysRegPressure() const {
  GCNRegPressure Res;
  addPhysRegPressure(Res, *SRI, PhysLiveRegUnits);
  return Res;
}

LaneBitmask llvm::getLiveLaneMask(const LiveInterval &LI, SlotIndex SI,
                                  const MachineRegisterInfo &MRI,
                                  LaneBitmask LaneMaskFilter) {
  LaneBitmask LiveMask;
  if (LI.hasSubRanges()) {
    for (const auto &S : LI.subranges())
      if ((S.LaneMask & LaneMaskFilter).any() && S.liveAt(SI)) {
        LiveMask |= S.LaneMask;
        assert(LiveMask == (LiveMask & MRI.getMaxLaneMaskForVReg(LI.reg())));
      }
  } else if (LI.liveAt(SI)) {
    LiveMask = MRI.getMaxLaneMaskForVReg(LI.reg());
  }
  LiveMask &= LaneMaskFilter;
  return LiveMask;
}

GCNRPTracker::LiveRegSet
llvm::getVirtLiveRegs(SlotIndex SI, const LiveIntervals &LIS,
                      const MachineRegisterInfo &MRI,
                      GCNRegPressure::RegKind RegKind) {
  GCNRPTracker::LiveRegSet VirtLiveRegs;
  for (unsigned I = 0, E = MRI.getNumVirtRegs(); I != E; ++I) {
    auto Reg = Register::index2VirtReg(I);
    if (RegKind != GCNRegPressure::TOTAL_KINDS &&
        GCNRegPressure::getRegKind(Reg, MRI) != RegKind)
      continue;
    if (!LIS.hasInterval(Reg))
      continue;
    auto LiveMask = getLiveLaneMask(Reg, SI, LIS, MRI);
    if (LiveMask.any())
      VirtLiveRegs[Reg] = LiveMask;
  }
  return VirtLiveRegs;
}

void GCNRPTracker::reset(const MachineInstr &MI, bool After) {
  const MachineRegisterInfo &MRI = MI.getMF()->getRegInfo();
  if (!MI.isDebugInstr()) {
    SlotIndex SI = LIS.getInstructionIndex(MI);
    if (After)
      SI = SI.getDeadSlot();
    reset(MRI, SI);
    return;
  }

  // Look for the first valid index after the provided debug MI.
  MachineBasicBlock::const_iterator It = MI.getIterator(),
                                    MBBEnd = MI.getParent()->end();
  MachineBasicBlock::const_iterator NonDbgMI =
      skipDebugInstructionsForward(It, MBBEnd);
  if (NonDbgMI == MBBEnd) {
    // There are no non-debug instruction between MI and the end of the
    // block, so we reset the tracker at the end of the block.
    reset(*MI.getParent(), /*End=*/true);
    return;
  }
  // MI is a debug instruction so register pressure before or after it is
  // identical. Since we moved forward to finding a non-debug instruction
  // in the block, we reset the tracker before that instruction i.e., at its
  // base index.
  reset(MRI, LIS.getInstructionIndex(*NonDbgMI));
}

void GCNRPTracker::reset(const MachineBasicBlock &MBB, bool End) {
  SlotIndex SI = End ? LIS.getSlotIndexes()->getMBBLastIdx(&MBB)
                     : LIS.getMBBStartIdx(&MBB);
  reset(MBB.getParent()->getRegInfo(), SI);
}

void GCNRPTracker::reset(const MachineRegisterInfo &MRI, SlotIndex SI) {
  this->MRI = &MRI;
  SRI = static_cast<const SIRegisterInfo *>(MRI.getTargetRegisterInfo());
  LastTrackedMI = nullptr;
  VirtLiveRegs = llvm::getVirtLiveRegs(SI, LIS, MRI);
  MaxPressure = CurPressure = getVirtRegPressure(MRI, VirtLiveRegs);

  // Always clear PhysLiveRegUnits even when physical tracking is disabled, to
  // avoid stale data if physical tracking was previously enabled.
  PhysLiveRegUnits.reset();
}

void GCNRPTracker::reset(const MachineRegisterInfo &MRI,
                         const LiveRegSet &VirtLiveRegs) {
  this->MRI = &MRI;
  SRI = static_cast<const SIRegisterInfo *>(MRI.getTargetRegisterInfo());
  LastTrackedMI = nullptr;
  if (&this->VirtLiveRegs != &VirtLiveRegs)
    this->VirtLiveRegs = VirtLiveRegs;
  MaxPressure = CurPressure = getVirtRegPressure(MRI, VirtLiveRegs);

  // Always clear PhysLiveRegUnits even when physical tracking is disabled, to
  // avoid stale data if physical tracking was previously enabled.
  PhysLiveRegUnits.reset();
}

void GCNRPTracker::reset(const MachineRegisterInfo &MRInfo,
                         const LiveRegSet &VirtLiveRegsSet,
                         const BitVector &PhysLiveUnits) {
  reset(MRInfo, VirtLiveRegsSet);
  initPhysLiveUnits(PhysLiveUnits);
}

void GCNRPTracker::initPhysLiveUnits(const BitVector &PhysLiveUnits) {
  if (!physRegTrackingEnabled())
    return;
  PhysLiveRegUnits = PhysLiveUnits;
  GCNRegPressure PhysPressure = constructPhysRegPressure();
  CurPressure += PhysPressure;
  MaxPressure = maxPerRegFile(MaxPressure, CurPressure);
}

/// Mostly copy/paste from CodeGen/RegisterPressure.cpp
LaneBitmask GCNRPTracker::getLastUsedLanes(Register Reg, SlotIndex Pos) const {
  return getLanesWithProperty(
      LIS, *MRI, true, Reg, Pos.getBaseIndex(),
      [](const LiveRange &LR, SlotIndex Pos) {
        const LiveRange::Segment *S = LR.getSegmentContaining(Pos);
        return S != nullptr && S->end == Pos.getRegSlot();
      });
}

////////////////////////////////////////////////////////////////////////////////
// GCNUpwardRPTracker

void GCNUpwardRPTracker::recede(const MachineInstr &MI) {
  assert(MRI && "call reset first");

  LastTrackedMI = &MI;

  if (MI.isDebugInstr())
    return;

  // Kill all defs.
  GCNRegPressure DefPressure, ECDefPressure;
  bool HasECDefs = false;
  BitVector DefUnits;
  for (const MachineOperand &MO : MI.all_defs()) {
    Register Reg = MO.getReg();

    if (Reg.isVirtual()) {
      LaneBitmask DefMask = getDefRegMask(MO, *MRI);

      // Treat a def as fully live at the moment of definition: keep a record.
      if (MO.isEarlyClobber()) {
        ECDefPressure.inc(Reg, LaneBitmask::getNone(), DefMask, *MRI);
        HasECDefs = true;
      } else
        DefPressure.inc(Reg, LaneBitmask::getNone(), DefMask, *MRI);

      auto I = VirtLiveRegs.find(Reg);
      if (I == VirtLiveRegs.end())
        continue;

      LaneBitmask &LiveMask = I->second;
      LaneBitmask PrevMask = LiveMask;
      LiveMask &= ~DefMask;
      CurPressure.inc(Reg, PrevMask, LiveMask, *MRI);
      if (LiveMask.none())
        VirtLiveRegs.erase(I);
    } else if (shouldTrackPhysReg(Reg)) {
      if (DefUnits.empty())
        DefUnits.resize(SRI->getNumRegUnits());
      for (MCRegUnit Unit : SRI->regunits(Reg.asMCReg())) {
        unsigned U = static_cast<unsigned>(Unit);
        if (DefUnits.test(U))
          continue;
        DefUnits.set(U);
        if (MO.isEarlyClobber())
          ECDefPressure.inc(Unit, *SRI);
        else
          DefPressure.inc(Unit, *SRI);
      }
      HasECDefs |= MO.isEarlyClobber();

      removeUnitsAndDecPressure(Reg.asMCReg(), CurPressure);
    }
  }

  // Update MaxPressure with defs pressure.
  DefPressure += CurPressure;
  if (HasECDefs)
    DefPressure += ECDefPressure;
  updateMaxPressure(DefPressure);

  // Make uses alive.
  SmallVector<VRegMaskOrUnit, 8> RegUses;
  collectVirtualRegUses(RegUses, MI, LIS, *MRI);
  for (const VRegMaskOrUnit &U : RegUses) {
    LaneBitmask &LiveMask = VirtLiveRegs[U.VRegOrUnit.asVirtualReg()];
    LaneBitmask PrevMask = LiveMask;
    LiveMask |= U.LaneMask;
    CurPressure.inc(U.VRegOrUnit.asVirtualReg(), PrevMask, LiveMask, *MRI);
  }

  if (physRegTrackingEnabled()) {
    for (const MachineOperand &MO : MI.all_uses()) {
      if (!MO.readsReg())
        continue;
      Register Reg = MO.getReg();
      if (!shouldTrackPhysReg(Reg))
        continue;
      addUnitsAndIncPressure(Reg.asMCReg(), CurPressure);
    }
  }

  // Update MaxPressure with uses plus early-clobber defs pressure.
  updateMaxPressure(HasECDefs ? CurPressure + ECDefPressure : CurPressure);

#ifndef NDEBUG
  auto VirtPressure = getVirtRegPressure(*MRI, VirtLiveRegs);
  auto PhysPressure = constructPhysRegPressure();
  assert(CurPressure == VirtPressure + PhysPressure ||
         (dbgs() << "Pressure mismatch in recede()\nMI: " << MI
                 << "Tracked: " << print(CurPressure) << "Expected: "
                 << print(VirtPressure + PhysPressure) << "Virt: "
                 << print(VirtPressure) << "Phys: " << print(PhysPressure),
          false));
#endif
}

////////////////////////////////////////////////////////////////////////////////
// GCNDownwardRPTracker

bool GCNDownwardRPTracker::reset(const MachineInstr &MI,
                                 MachineBasicBlock::const_iterator End,
                                 const LiveRegSet *VirtLiveRegsCopy,
                                 const MachineBasicBlock *SeedPhysMBB) {
  MBBEnd = MI.getParent()->end();
  assert((End == MBBEnd || End->getParent()->end() == MBBEnd) &&
         "end unrelated to MI block");
  NextMI = &MI;
  NextMI = skipDebugInstructionsForward(NextMI, End);

  // Do not use the MI to compute live registers when a set is provided.
  // Otherwise the first non-debug instruction after the provided one (or the
  // end of the block, if no such instruction exists) serves as the basis to
  // compute a live register set.
  if (VirtLiveRegsCopy)
    GCNRPTracker::reset(MI.getMF()->getRegInfo(), *VirtLiveRegsCopy);
  else if (NextMI != MBBEnd)
    GCNRPTracker::reset(*NextMI, /*After=*/false);
  else
    GCNRPTracker::reset(*MI.getParent(), /*End=*/true);

  if (SeedPhysMBB && physRegTrackingEnabled() &&
      MI.getMF()->getProperties().hasTracksLiveness())
    initPhysLiveUnitsFromRegMaskPairs(SeedPhysMBB->liveins());

  return NextMI != End;
}

bool GCNDownwardRPTracker::reset(const MachineInstr &MI,
                                 const LiveRegSet &VirtLiveRegs,
                                 const BitVector &PhysLiveUnits) {
  bool Result = reset(MI, MI.getParent()->end(), &VirtLiveRegs);
  initPhysLiveUnits(PhysLiveUnits);
  return Result;
}

void GCNDownwardRPTrackerBase::retireVirtReg(Register Reg, SlotIndex SI) {
  const LiveInterval &LI = LIS.getInterval(Reg);
  if (LI.hasSubRanges()) {
    auto It = VirtLiveRegs.end();
    for (const auto &S : LI.subranges()) {
      if (!S.liveAt(SI)) {
        if (It == VirtLiveRegs.end()) {
          It = VirtLiveRegs.find(Reg);
          if (It == VirtLiveRegs.end())
            llvm_unreachable("register isn't live");
        }
        auto PrevMask = It->second;
        It->second &= ~S.LaneMask;
        CurPressure.inc(Reg, PrevMask, It->second, *MRI);
      }
    }
    if (It != VirtLiveRegs.end() && It->second.none())
      VirtLiveRegs.erase(It);
  } else if (!LI.liveAt(SI)) {
    auto It = VirtLiveRegs.find(Reg);
    if (It == VirtLiveRegs.end())
      llvm_unreachable("register isn't live");
    CurPressure.inc(Reg, It->second, LaneBitmask::getNone(), *MRI);
    VirtLiveRegs.erase(It);
  }
}

void GCNDownwardRPTrackerBase::retireDeadUses(const MachineInstr &MI) {
  assert(MRI && "call reset first");

  if (MI.isPHI())
    return;

  // Mirror ECDefPressure handling from GCNUpwardRPTracker::recede().
  GCNRegPressure ECDefPressure;
  BitVector ECDefUnits;
  for (const MachineOperand &MO : MI.all_defs()) {
    Register Reg = MO.getReg();
    if (!MO.isEarlyClobber())
      continue;
    if (Reg.isVirtual()) {
      ECDefPressure.inc(Reg, LaneBitmask::getNone(), getDefRegMask(MO, *MRI),
                        *MRI);
    } else if (shouldTrackPhysReg(Reg)) {
      // Units that are already live are accounted in CurPressure.
      if (ECDefUnits.empty())
        ECDefUnits.resize(SRI->getNumRegUnits());
      for (MCRegUnit Unit : SRI->regunits(Reg.asMCReg())) {
        unsigned U = static_cast<unsigned>(Unit);
        if (!PhysLiveRegUnits.test(U) && !ECDefUnits.test(U)) {
          ECDefUnits.set(U);
          ECDefPressure.inc(Unit, *SRI);
        }
      }
    }
  }

  updateMaxPressure(CurPressure + ECDefPressure);

  SlotIndex SI = LIS.getInstructionIndex(MI).getDeadSlot();
  assert(SI.isValid());
  SmallSet<Register, 8> SeenRegs;
  for (const MachineOperand &MO : MI.all_uses()) {
    Register Reg = MO.getReg();
    if (Reg.isVirtual()) {
      if (MO.readsReg() && SeenRegs.insert(Reg).second)
        retireVirtReg(Reg, SI);
    } else if (shouldTrackPhysReg(Reg) && SeenRegs.insert(Reg).second) {
      removeKilledUnitsAndDecPressure(Reg.asMCReg(), SI, CurPressure);
    }
  }
}

void GCNDownwardRPTrackerBase::retireDeadDefs(const MachineInstr &MI,
                                              SlotIndex SI) {
  assert(MRI && "call reset first");

  SmallSet<Register, 8> SeenRegs;
  for (const MachineOperand &MO : MI.all_defs()) {
    Register Reg = MO.getReg();
    if (Reg.isVirtual()) {
      if (SeenRegs.insert(Reg).second)
        retireVirtReg(Reg, SI);
    } else if (shouldTrackPhysReg(Reg) && SeenRegs.insert(Reg).second) {
      removeKilledUnitsAndDecPressure(Reg.asMCReg(), SI, CurPressure);
    }
  }

  updateMaxPressure(CurPressure);
}

void GCNDownwardRPTrackerBase::addDefs(const MachineInstr &MI) {
  assert(MRI && "call reset first");

  // Add new registers or mask bits.
  for (const MachineOperand &MO : MI.all_defs()) {
    Register Reg = MO.getReg();

    if (Reg.isVirtual()) {
      auto &LiveMask = VirtLiveRegs[Reg];
      auto PrevMask = LiveMask;
      LiveMask |= getDefRegMask(MO, *MRI);
      CurPressure.inc(Reg, PrevMask, LiveMask, *MRI);
    } else if (shouldTrackPhysReg(Reg)) {
      // Dead flags on physical register defs are unreliable. Add every def and
      // let retireDeadDefs() drop the ones LIS reports dead.
      addUnitsAndIncPressure(Reg.asMCReg(), CurPressure);
    }
  }
  updateMaxPressure(CurPressure);
}

bool GCNDownwardRPTracker::advanceBeforeNext() {
  if (!LastTrackedMI.isValid())
    return NextMI == MBBEnd;
  assert(NextMI == MBBEnd || !NextMI->isDebugInstr());

  SlotIndex SI = NextMI == MBBEnd
                     ? LIS.getInstructionIndex(*LastTrackedMI).getDeadSlot()
                     : LIS.getInstructionIndex(*NextMI).getBaseIndex();
  assert(SI.isValid());
  GCNDownwardRPTrackerBase::retireDeadDefs(*LastTrackedMI, SI);
  LastTrackedMI = nullptr;
  return NextMI == MBBEnd;
}

void GCNDownwardRPTracker::advanceToNext() {
  LastTrackedMI = NextMI++;
  NextMI = skipDebugInstructionsForward(NextMI, MBBEnd);
  GCNDownwardRPTrackerBase::retireDeadUses(*LastTrackedMI);
  GCNDownwardRPTrackerBase::addDefs(*LastTrackedMI);
}

bool GCNDownwardRPTracker::advance() {
  if (NextMI == MBBEnd)
    return false;

  advanceBeforeNext();
  advanceToNext();
  return true;
}

bool GCNDownwardRPTracker::advance(MachineBasicBlock::const_iterator End) {
  bool AnyAdvance = false;
  while (NextMI != End && advance())
    AnyAdvance = true;
  return AnyAdvance;
}

bool GCNDownwardRPTracker::advance(MachineBasicBlock::const_iterator Begin,
                                   MachineBasicBlock::const_iterator End,
                                   const LiveRegSet *VirtLiveRegsCopy,
                                   const BitVector *PhysLiveUnits) {
  bool ResetStatus = reset(*Begin, End, VirtLiveRegsCopy);
  // Restore the physical snapshot regardless of the above status.
  if (PhysLiveUnits)
    initPhysLiveUnits(*PhysLiveUnits);
  return ResetStatus && GCNDownwardRPTracker::advance(End);
}

void GCNManualDownwardRPTracker::advance(const MachineInstr &MI) {
  GCNDownwardRPTrackerBase::retireDeadUses(MI);
  GCNDownwardRPTrackerBase::addDefs(MI);
  GCNDownwardRPTrackerBase::retireDeadDefs(
      MI, LIS.getInstructionIndex(MI).getDeadSlot());

  // Speculative queries (bumpDownwardPressure) must know the last scheduled
  // instruction to correctly estimate pressure change.
  LastTrackedMI = &MI;
}

Printable llvm::reportMismatch(const GCNRPTracker::LiveRegSet &LISLR,
                               const GCNRPTracker::LiveRegSet &TrackedLR,
                               const TargetRegisterInfo *TRI, StringRef Pfx) {
  return Printable([&LISLR, &TrackedLR, TRI, Pfx](raw_ostream &OS) {
    for (auto const &P : TrackedLR) {
      auto I = LISLR.find(P.first);
      if (I == LISLR.end()) {
        OS << Pfx << printReg(P.first, TRI) << ":L" << PrintLaneMask(P.second)
           << " isn't found in LIS reported set\n";
      } else if (I->second != P.second) {
        OS << Pfx << printReg(P.first, TRI)
           << " masks doesn't match: LIS reported " << PrintLaneMask(I->second)
           << ", tracked " << PrintLaneMask(P.second) << '\n';
      }
    }
    for (auto const &P : LISLR) {
      auto I = TrackedLR.find(P.first);
      if (I == TrackedLR.end()) {
        OS << Pfx << printReg(P.first, TRI) << ":L" << PrintLaneMask(P.second)
           << " isn't found in tracked set\n";
      }
    }
  });
}

GCNRegPressure GCNDownwardRPTrackerBase::bumpDownwardPressure(
    const MachineInstr *MI, const SIRegisterInfo *TRI) const {
  assert(!MI->isDebugOrPseudoInstr() && "Expect a nondebug instruction.");

  SlotIndex SlotIdx;
  SlotIdx = LIS.getInstructionIndex(*MI).getRegSlot();

  SlotIndex CurrIdx;
  const MachineBasicBlock *MBB = MI->getParent();
  MachineBasicBlock::const_iterator StartPos =
      LastTrackedMI.isValid() ? std::next(LastTrackedMI) : MBB->begin();
  MachineBasicBlock::const_iterator IdxPos =
      skipDebugInstructionsForward(StartPos, MBB->end());
  if (IdxPos == MBB->end()) {
    CurrIdx = LIS.getMBBEndIdx(MBB);
  } else {
    CurrIdx = LIS.getInstructionIndex(*IdxPos).getRegSlot();
  }

  // Account for register pressure similar to RegPressureTracker::recede().
  RegisterOperands RegOpers;
  RegOpers.collect(*MI, *TRI, *MRI, true, /*IgnoreDead=*/false);
  RegOpers.adjustLaneLiveness(LIS, *MRI, SlotIdx);
  GCNRegPressure TempPressure = CurPressure;
  // Tracks the live mask reported by the use loop for redefined registers.
  SmallDenseMap<Register, LaneBitmask, 8> PostUseMask;
  // Live physical units that LIS reports dead after MI.
  BitVector KilledUnits;

  // Process uses: decrement pressure for last-use lanes (virtual) or
  // killed units (physical).
  for (const VRegMaskOrUnit &Use : RegOpers.Uses) {
    if (Use.VRegOrUnit.isVirtualReg()) {
      Register Reg = Use.VRegOrUnit.asVirtualReg();
      LaneBitmask LastUseMask = getLastUsedLanes(Reg, SlotIdx);
      if (LastUseMask.none())
        continue;
      // The LastUseMask is queried from the liveness information of instruction
      // which may be further down the schedule. Some lanes may actually not be
      // last uses for the current position.
      // FIXME: allow the caller to pass in the list of vreg uses that remain
      // to be bottom-scheduled to avoid searching uses at each query.
      LastUseMask =
          findUseBetween(Reg, LastUseMask, CurrIdx, SlotIdx, *MRI, TRI, &LIS);
      if (LastUseMask.none())
        continue;

      auto It = VirtLiveRegs.find(Reg);
      LaneBitmask LiveMask =
          It != VirtLiveRegs.end() ? It->second : LaneBitmask(0);
      LaneBitmask NewMask = LiveMask & ~LastUseMask;
      PostUseMask[Reg] = NewMask;
      TempPressure.inc(Reg, LiveMask, NewMask, *MRI);
    } else if (physRegTrackingEnabled()) {
      MCRegUnit Unit = Use.VRegOrUnit.asMCRegUnit();
      unsigned U = static_cast<unsigned>(Unit);
      if (PhysLiveRegUnits.test(U) && !isUnitLiveAt(Unit, SlotIdx)) {
        if (KilledUnits.empty())
          KilledUnits.resize(SRI->getNumRegUnits());
        KilledUnits.set(U);
      }
    }
  }

  // As for virtual registers, a unit that LIS reports dead after MI is still
  // live if an unscheduled instruction above MI reads it.
  if (KilledUnits.any()) {
    clearUnitsReadBetween(KilledUnits, CurrIdx, SlotIdx, *MRI, *SRI, LIS);
    for (unsigned U : KilledUnits.set_bits())
      TempPressure.dec(static_cast<MCRegUnit>(U), *SRI);
  }

  // Process defs: increment pressure for new lanes (virtual) or
  // new units (physical).
  for (const VRegMaskOrUnit &Def : RegOpers.Defs) {
    if (Def.VRegOrUnit.isVirtualReg()) {
      Register Reg = Def.VRegOrUnit.asVirtualReg();
      auto PostIt = PostUseMask.find(Reg);
      LaneBitmask LiveMask;
      if (PostIt != PostUseMask.end()) {
        LiveMask = PostIt->second;
      } else {
        auto It = VirtLiveRegs.find(Reg);
        LiveMask = It != VirtLiveRegs.end() ? It->second : LaneBitmask(0);
      }

      LaneBitmask NewMask = LiveMask | Def.LaneMask;
      TempPressure.inc(Reg, LiveMask, NewMask, *MRI);
    } else if (physRegTrackingEnabled()) {
      MCRegUnit Unit = Def.VRegOrUnit.asMCRegUnit();
      unsigned U = static_cast<unsigned>(Unit);
      if (!PhysLiveRegUnits.test(U))
        TempPressure.inc(Unit, *SRI);
    }
  }

  return TempPressure;
}

bool GCNUpwardRPTracker::isValid() const {
  const auto &SI = LIS.getInstructionIndex(*LastTrackedMI).getBaseIndex();
  const auto LISLR = llvm::getVirtLiveRegs(SI, LIS, *MRI);
  const auto &TrackedLR = VirtLiveRegs;

  if (!isEqual(LISLR, TrackedLR)) {
    dbgs() << "\nGCNUpwardRPTracker error: Tracked and"
              " LIS reported livesets mismatch:\n"
           << print(LISLR, *MRI);
    reportMismatch(LISLR, TrackedLR, SRI);
    return false;
  }

  auto ComputedPressure =
      getVirtRegPressure(*MRI, LISLR) + constructPhysRegPressure();
  if (ComputedPressure != CurPressure) {
    dbgs() << "GCNUpwardRPTracker error: Pressure sets different\nTracked: "
           << print(CurPressure) << "Computed rpt: " << print(ComputedPressure);
    return false;
  }
  return true;
}

Printable llvm::print(const GCNRPTracker::LiveRegSet &VirtLiveRegs,
                      const MachineRegisterInfo &MRI) {
  return Printable([&VirtLiveRegs, &MRI](raw_ostream &OS) {
    const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
    for (unsigned I = 0, E = MRI.getNumVirtRegs(); I != E; ++I) {
      Register Reg = Register::index2VirtReg(I);
      auto It = VirtLiveRegs.find(Reg);
      if (It != VirtLiveRegs.end() && It->second.any())
        OS << ' ' << printReg(Reg, TRI) << ':' << PrintLaneMask(It->second);
    }
    OS << '\n';
  });
}

void GCNRegPressure::dump() const { dbgs() << print(*this); }

char llvm::GCNRegPressurePrinter::ID = 0;
char &llvm::GCNRegPressurePrinterID = GCNRegPressurePrinter::ID;

INITIALIZE_PASS(GCNRegPressurePrinter, "amdgpu-print-rp", "", true, true)

// Return lanemask of Reg's subregs that are live-through at [Begin, End] and
// are fully covered by Mask.
static LaneBitmask
getRegLiveThroughMask(const MachineRegisterInfo &MRI, const LiveIntervals &LIS,
                      Register Reg, SlotIndex Begin, SlotIndex End,
                      LaneBitmask Mask = LaneBitmask::getAll()) {

  auto IsInOneSegment = [Begin, End](const LiveRange &LR) -> bool {
    auto *Segment = LR.getSegmentContaining(Begin);
    return Segment && Segment->contains(End);
  };

  LaneBitmask LiveThroughMask;
  const LiveInterval &LI = LIS.getInterval(Reg);
  if (LI.hasSubRanges()) {
    for (auto &SR : LI.subranges()) {
      if ((SR.LaneMask & Mask) == SR.LaneMask && IsInOneSegment(SR))
        LiveThroughMask |= SR.LaneMask;
    }
  } else {
    LaneBitmask RegMask = MRI.getMaxLaneMaskForVReg(Reg);
    if ((RegMask & Mask) == RegMask && IsInOneSegment(LI))
      LiveThroughMask = RegMask;
  }

  return LiveThroughMask;
}

bool GCNRegPressurePrinter::runOnMachineFunction(MachineFunction &MF) {
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
  LiveIntervals &LIS = getAnalysis<LiveIntervalsWrapperPass>().getLIS();
  const bool UseDownwardTracker =
      MF.getSubtarget<GCNSubtarget>().getCLOpts().print_rp_downward;

  auto &OS = dbgs();

// Leading spaces are important for YAML syntax.
#define PFX "  "

  OS << "---\nname: " << MF.getName() << "\nbody:             |\n";

  auto printRP = [](const GCNRegPressure &RP) {
    return Printable([&RP](raw_ostream &OS) {
      OS << format(PFX "  %-5d", RP.getSGPRNum())
         << format(" %-5d", RP.getVGPRNum(false));
    });
  };

  auto ReportLISMismatchIfAny = [&](const GCNRPTracker::LiveRegSet &TrackedLR,
                                    const GCNRPTracker::LiveRegSet &LISLR) {
    if (LISLR != TrackedLR) {
      OS << PFX "  mis LIS: " << llvm::print(LISLR, MRI)
         << reportMismatch(LISLR, TrackedLR, TRI, PFX "    ");
    }
  };

  // Register pressure before and at an instruction (in program order).
  SmallVector<std::pair<GCNRegPressure, GCNRegPressure>, 16> RP;

  for (auto &MBB : MF) {
    RP.clear();
    RP.reserve(MBB.size());

    OS << PFX;
    MBB.printName(OS);
    OS << ":\n";

    SlotIndex MBBStartSlot = LIS.getSlotIndexes()->getMBBStartIdx(&MBB);
    SlotIndex MBBLastSlot = LIS.getSlotIndexes()->getMBBLastIdx(&MBB);

    GCNRPTracker::LiveRegSet VirtLiveIn, VirtLiveOut;
    GCNRegPressure RPAtMBBEnd;

    if (UseDownwardTracker) {
      if (MBB.empty()) {
        VirtLiveIn = VirtLiveOut = getVirtLiveRegs(MBBStartSlot, LIS, MRI);
        RPAtMBBEnd = getVirtRegPressure(MRI, VirtLiveIn);
        if (isPhysRegTrackingEnabled()) {
          const SIRegisterInfo *SRI = static_cast<const SIRegisterInfo *>(TRI);
          BitVector SeenUnits(SRI->getNumRegUnits());
          for (const auto &LI : MBB.liveins())
            if (MRI.isAllocatable(LI.PhysReg))
              for (MCRegUnit Unit : SRI->regunits(LI.PhysReg))
                if (!SeenUnits.test(static_cast<unsigned>(Unit))) {
                  SeenUnits.set(static_cast<unsigned>(Unit));
                  RPAtMBBEnd.inc(Unit, *SRI);
                }
        }
      } else {
        GCNDownwardRPTracker RPT(LIS, MRI);
        RPT.reset(MBB.front(), MBB.end(), /*VirtLiveRegs=*/nullptr, &MBB);

        VirtLiveIn = RPT.getVirtLiveRegs();

        while (!RPT.advanceBeforeNext()) {
          GCNRegPressure RPBeforeMI = RPT.getPressure();
          RPT.resetMaxPressure();
          RPT.advanceToNext();
          RP.emplace_back(RPBeforeMI, RPT.getMaxPressure());
        }

        VirtLiveOut = RPT.getVirtLiveRegs();
        RPAtMBBEnd = RPT.getPressure();
      }
    } else {
      GCNUpwardRPTracker RPT(LIS, MRI);
      RPT.reset(MRI, MBBLastSlot, &MBB);

      VirtLiveOut = RPT.getVirtLiveRegs();
      RPAtMBBEnd = RPT.getPressure();

      for (auto &MI : reverse(MBB)) {
        RPT.resetMaxPressure();
        RPT.recede(MI);
        if (!MI.isDebugInstr())
          RP.emplace_back(RPT.getPressure(), RPT.getMaxPressure());
      }

      VirtLiveIn = RPT.getVirtLiveRegs();
    }

    OS << PFX "  Live-in: " << llvm::print(VirtLiveIn, MRI);
    if (!UseDownwardTracker)
      ReportLISMismatchIfAny(VirtLiveIn,
                             getVirtLiveRegs(MBBStartSlot, LIS, MRI));

    OS << PFX "  SGPR  VGPR\n";
    int I = 0;
    for (auto &MI : MBB) {
      if (!MI.isDebugInstr()) {
        auto &[RPBeforeInstr, RPAtInstr] =
            RP[UseDownwardTracker ? I : (RP.size() - 1 - I)];
        ++I;
        OS << printRP(RPBeforeInstr) << '\n' << printRP(RPAtInstr) << "  ";
      } else
        OS << PFX "               ";
      MI.print(OS);
    }
    OS << printRP(RPAtMBBEnd) << '\n';

    OS << PFX "  Live-out:" << llvm::print(VirtLiveOut, MRI);
    if (UseDownwardTracker)
      ReportLISMismatchIfAny(VirtLiveOut,
                             getVirtLiveRegs(MBBLastSlot, LIS, MRI));

    GCNRPTracker::LiveRegSet LiveThrough;
    for (auto [Reg, Mask] : VirtLiveIn) {
      LaneBitmask MaskIntersection = Mask & VirtLiveOut.lookup(Reg);
      if (MaskIntersection.any()) {
        LaneBitmask LTMask = getRegLiveThroughMask(
            MRI, LIS, Reg, MBBStartSlot, MBBLastSlot, MaskIntersection);
        if (LTMask.any())
          LiveThrough[Reg] = LTMask;
      }
    }
    OS << PFX "  Live-thr:" << llvm::print(LiveThrough, MRI);
    OS << printRP(getVirtRegPressure(MRI, LiveThrough)) << '\n';
  }
  OS << "...\n";
  return false;

#undef PFX
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
LLVM_DUMP_METHOD void llvm::dumpMaxRegPressure(MachineFunction &MF,
                                               GCNRegPressure::RegKind Kind,
                                               LiveIntervals &LIS,
                                               const MachineLoopInfo *MLI) {

  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
  auto &OS = dbgs();
  const char *RegName = GCNRegPressure::getName(Kind);

  unsigned MaxNumRegs = 0;
  const MachineInstr *MaxPressureMI = nullptr;
  GCNUpwardRPTracker RPT(LIS, MRI);
  // The maximum pressure of the tracker pairs the VGPR and AVGPR components,
  // so take the maximum of Kind alone from each point.
  unsigned NumRegs = 0;
  RPT.setPressureCallback([&](const GCNRegPressure &RP) {
    NumRegs = std::max(NumRegs, RP.getNumRegs(Kind));
  });
  for (const MachineBasicBlock &MBB : MF) {
    RPT.reset(MRI, LIS.getSlotIndexes()->getMBBEndIdx(&MBB).getPrevSlot(),
              &MBB);
    NumRegs = RPT.getPressure().getNumRegs(Kind);
    for (const MachineInstr &MI : reverse(MBB)) {
      RPT.recede(MI);
      if (NumRegs > MaxNumRegs) {
        MaxNumRegs = NumRegs;
        MaxPressureMI = &MI;
      }
    }
  }

  SlotIndex MISlot = LIS.getInstructionIndex(*MaxPressureMI);

  // Max pressure can occur at either the early-clobber or register slot.
  // Choose the maximum liveset between both slots. This is ugly but this is
  // diagnostic code.
  SlotIndex ECSlot = MISlot.getRegSlot(true);
  SlotIndex RSlot = MISlot.getRegSlot(false);
  GCNRPTracker::LiveRegSet ECLiveSet = getVirtLiveRegs(ECSlot, LIS, MRI, Kind);
  GCNRPTracker::LiveRegSet RLiveSet = getVirtLiveRegs(RSlot, LIS, MRI, Kind);
  unsigned ECNumRegs = getVirtRegPressure(MRI, ECLiveSet).getNumRegs(Kind);
  unsigned RNumRegs = getVirtRegPressure(MRI, RLiveSet).getNumRegs(Kind);
  GCNRPTracker::LiveRegSet *LiveSet =
      ECNumRegs > RNumRegs ? &ECLiveSet : &RLiveSet;
  SlotIndex MaxPressureSlot = ECNumRegs > RNumRegs ? ECSlot : RSlot;
  assert(getVirtRegPressure(MRI, *LiveSet).getNumRegs(Kind) == MaxNumRegs);

  // Split live registers into single-def and multi-def sets.
  GCNRegPressure SDefPressure, MDefPressure;
  SmallVector<Register, 16> SDefRegs, MDefRegs;
  for (auto [Reg, LaneMask] : *LiveSet) {
    assert(GCNRegPressure::getRegKind(Reg, MRI) == Kind);
    LiveInterval &LI = LIS.getInterval(Reg);
    if (LI.getNumValNums() == 1 ||
        (LI.hasSubRanges() &&
         llvm::all_of(LI.subranges(), [](const LiveInterval::SubRange &SR) {
           return SR.getNumValNums() == 1;
         }))) {
      SDefPressure.inc(Reg, LaneBitmask::getNone(), LaneMask, MRI);
      SDefRegs.push_back(Reg);
    } else {
      MDefPressure.inc(Reg, LaneBitmask::getNone(), LaneMask, MRI);
      MDefRegs.push_back(Reg);
    }
  }
  unsigned SDefNumRegs = SDefPressure.getNumRegs(Kind);
  unsigned MDefNumRegs = MDefPressure.getNumRegs(Kind);
  assert(SDefNumRegs + MDefNumRegs == MaxNumRegs);

  auto printLoc = [&](const MachineBasicBlock *MBB, SlotIndex SI) {
    return Printable([&, MBB, SI](raw_ostream &OS) {
      OS << SI << ':' << printMBBReference(*MBB);
      if (MLI)
        if (const MachineLoop *ML = MLI->getLoopFor(MBB))
          OS << " (LoopHdr " << printMBBReference(*ML->getHeader())
             << ", Depth " << ML->getLoopDepth() << ")";
    });
  };

  auto PrintRegInfo = [&](Register Reg, LaneBitmask LiveMask) {
    GCNRegPressure RegPressure;
    RegPressure.inc(Reg, LaneBitmask::getNone(), LiveMask, MRI);
    OS << "  " << printReg(Reg, TRI) << ':'
       << TRI->getRegClassName(MRI.getRegClass(Reg)) << ", LiveMask "
       << PrintLaneMask(LiveMask) << " (" << RegPressure.getNumRegs(Kind) << ' '
       << RegName << "s)\n";

    // Use std::map to sort def/uses by SlotIndex.
    std::map<SlotIndex, const MachineInstr *> Instrs;
    for (const MachineInstr &MI : MRI.reg_nodbg_instructions(Reg)) {
      Instrs[LIS.getInstructionIndex(MI).getRegSlot()] = &MI;
    }

    for (const auto &[SI, MI] : Instrs) {
      OS << "    ";
      if (MI->definesRegister(Reg, TRI))
        OS << "def ";
      if (MI->readsRegister(Reg, TRI))
        OS << "use ";
      OS << printLoc(MI->getParent(), SI) << ": " << *MI;
    }
  };

  OS << "\n*** Register pressure info (" << RegName << "s) for " << MF.getName()
     << " ***\n";
  OS << "Max pressure is " << MaxNumRegs << ' ' << RegName << "s at "
     << printLoc(MaxPressureMI->getParent(), MaxPressureSlot) << ": "
     << *MaxPressureMI;

  OS << "\nLive registers with single definition (" << SDefNumRegs << ' '
     << RegName << "s):\n";

  // Sort SDefRegs by number of uses (smallest first)
  llvm::sort(SDefRegs, [&](Register A, Register B) {
    return std::distance(MRI.use_nodbg_begin(A), MRI.use_nodbg_end()) <
           std::distance(MRI.use_nodbg_begin(B), MRI.use_nodbg_end());
  });

  for (const Register Reg : SDefRegs) {
    PrintRegInfo(Reg, LiveSet->lookup(Reg));
  }

  OS << "\nLive registers with multiple definitions (" << MDefNumRegs << ' '
     << RegName << "s):\n";
  for (const Register Reg : MDefRegs) {
    PrintRegInfo(Reg, LiveSet->lookup(Reg));
  }
}
#endif

unsigned llvm::estimateGreedyVGPRPressure(
    MachineBasicBlock::const_iterator RegionBegin,
    MachineBasicBlock::const_iterator RegionEnd,
    const GCNRPTracker::LiveRegSet &LiveIns, const LiveIntervals &LIS,
    const MachineRegisterInfo &MRI, const SIRegisterInfo &TRI) {

  SetVector<const LiveInterval *> IntervalSet;
  IntervalSet.reserve(LiveIns.size());

  auto checkAndCollect = [&](Register VReg) {
    if (!VReg.isVirtual() || !LIS.hasInterval(VReg))
      return;

    const TargetRegisterClass *RC = MRI.getRegClass(VReg);
    if (!TRI.hasVGPRs(RC))
      return;

    const LiveInterval &LI = LIS.getInterval(VReg);
    IntervalSet.insert(&LI);
  };

  // Collect live-ins.
  for (const auto &[RegNum, LaneMask] : LiveIns) {
    checkAndCollect(Register(RegNum));
  }

  // Collect defs in region.
  for (MachineBasicBlock::const_iterator I = RegionBegin; I != RegionEnd; ++I) {
    for (const MachineOperand &MO : I->operands()) {
      if (!MO.isReg() || !MO.isDef())
        continue;
      checkAndCollect(MO.getReg());
    }
  }

  SmallVector<const LiveInterval *> Intervals = IntervalSet.takeVector();
  llvm::sort(Intervals, [](const LiveInterval *LHS, const LiveInterval *RHS) {
    return LHS->beginIndex() < RHS->beginIndex();
  });

  LiveIntervalUnion::Allocator Alloc;
  std::vector<LiveIntervalUnion> RegFile;
  unsigned MaxRegsUsed = 0;

  // Simulate greedy register allocation, assuming an unlimited number of
  // physical registers.
  for (const LiveInterval *LI : Intervals) {
    const TargetRegisterClass *RC = MRI.getRegClass(LI->reg());
    unsigned Width =
        std::max<unsigned>(1, TRI.getRegSizeInBits(*RC).getFixedValue() / 32);
    unsigned Alignment =
        std::max<unsigned>(1, TRI.getRegClassAlignmentNumBits(RC) / 32);

    unsigned Start = 0;
    while (true) {
      unsigned End = Start + Width;
      if (RegFile.size() < End)
        RegFile.resize(End, LiveIntervalUnion(Alloc));

      bool Fits = true;
      for (unsigned Idx = Start; Idx < End; Idx++) {
        LiveIntervalUnion::Query Q(*LI, RegFile[Idx]);
        if (Q.checkInterference()) {
          Start = alignTo(Idx + 1, Alignment);
          Fits = false;
          break;
        }
      }

      if (Fits) {
        for (unsigned Idx = Start; Idx < End; Idx++)
          RegFile[Idx].unify(*LI, *LI);
        MaxRegsUsed = std::max(MaxRegsUsed, End);
        break;
      }
    }
  }

  return MaxRegsUsed;
}
