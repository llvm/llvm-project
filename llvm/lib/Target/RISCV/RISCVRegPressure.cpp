//===- RISCVRegPressure.cpp - RISC-V Register Pressure Model --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements RISCVRegPressure, RISCVRegFileInfo (including fixed
/// register conflict detection and 32-bit bitmask combinational allocatability
/// checking), and liveness/pressure query helpers.
///
//===----------------------------------------------------------------------===//

#include "RISCVRegPressure.h"
#include "MCTargetDesc/RISCVMCTargetDesc.h"
#include "RISCV.h"
#include "RISCVSubtarget.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBundle.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterPressure.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MathExtras.h"
#include <tuple>

using namespace llvm;

#define DEBUG_TYPE "machine-scheduler"

/// Upper bound on branch-and-bound DFS nodes explored when the greedy fast path
/// does not already match the theoretical combinational deficit lower bound.
static constexpr unsigned MaxCombinationalSearchNodes = 256;

static_assert(RISCV::X31 == RISCV::X0 + RISCVRegPressure::MaxRegFileUnits - 1,
              "X* register list not consecutive");
static_assert(RISCV::X31_H ==
                  RISCV::X0_H + RISCVRegPressure::MaxRegFileUnits - 1,
              "X*_H register list not consecutive");
static_assert(RISCV::X31_W ==
                  RISCV::X0_W + RISCVRegPressure::MaxRegFileUnits - 1,
              "X*_W register list not consecutive");
static_assert(RISCV::F31_H ==
                  RISCV::F0_H + RISCVRegPressure::MaxRegFileUnits - 1,
              "F*_H register list not consecutive");
static_assert(RISCV::F31_F ==
                  RISCV::F0_F + RISCVRegPressure::MaxRegFileUnits - 1,
              "F*_F register list not consecutive");
static_assert(RISCV::F31_D ==
                  RISCV::F0_D + RISCVRegPressure::MaxRegFileUnits - 1,
              "F*_D register list not consecutive");
static_assert(RISCV::F31_Q ==
                  RISCV::F0_Q + RISCVRegPressure::MaxRegFileUnits - 1,
              "F*_Q register list not consecutive");
static_assert(RISCV::V31 == RISCV::V0 + RISCVRegPressure::MaxRegFileUnits - 1,
              "V* register list not consecutive");
static_assert(RISCV::M7 == RISCV::M0 + RISCVRegPressure::MaxMRUnits - 1,
              "M* register list not consecutive");

namespace {
/// One unpinned constrained/tuple item for combinational allocatability.
struct AllocItem {
  RegUnitBitmask ValidStartMask;
  TupleRelMask RelMask;
  uint8_t Width;
  uint8_t InitChoices;

  bool hasSameShape(const AllocItem &Other) const {
    return ValidStartMask == Other.ValidStartMask && RelMask == Other.RelMask;
  }
};

/// Per-register-file state gathered during evaluateAllocatability().
struct KindAllocState {
  std::array<uint8_t, RISCVRegPressure::MaxRegFileUnits> PinnedCount = {};
  RegUnitBitmask FixedMask = 0;
  unsigned Conflicts = 0;
  unsigned FreeSingles = 0;
  SmallVector<AllocItem, 8> ConstrainedItems;

  void addPinned(unsigned Unit) {
    if (PinnedCount[Unit]++ == 0)
      FixedMask |= (RegUnitBitmask(1) << Unit);
    else
      ++Conflicts;
  }
};

struct CollectedInstrDefs {
  VirtRegOverlayMap AllVirtDefs;
  VirtRegOverlayMap KillVirtDefs;
  VirtRegOverlayMap ECOnlyVirtDefs;
  std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> AllPhysDefs = {};
  std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> ECOnlyPhysDefs = {};
  bool HasECDefs = false;
  RegKindMask DefTouchedKinds = 0;
};
} // end anonymous namespace

/// Returns the index of the highest set bit in non-zero \p Mask.
static inline unsigned getHighestSetBit(RegUnitBitmask Mask) {
  assert(Mask != 0 && "Expected non-zero mask");
  return (RISCVRegPressure::MaxRegFileUnits - 1) - llvm::countl_zero(Mask);
}

/// Classifies a physical RegUnit root into (RegKind, UnitIdx).
static std::pair<RISCVRegPressure::RegKind, unsigned>
classifyRootRegister(MCRegister Root) {
  unsigned ID = Root.id();
  if (ID >= RISCV::X0_H && ID <= RISCV::X31_H)
    return {RISCVRegPressure::GPR, ID - RISCV::X0_H};
  if (ID >= RISCV::F0_H && ID <= RISCV::F31_H)
    return {RISCVRegPressure::FPR, ID - RISCV::F0_H};
  if (ID >= RISCV::V0 && ID <= RISCV::V31)
    return {RISCVRegPressure::VR, ID - RISCV::V0};
  if (ID >= RISCV::M0 && ID <= RISCV::M7)
    return {RISCVRegPressure::MR, ID - RISCV::M0};
  return {RISCVRegPressure::TOTAL_KINDS, 0};
}

/// Bit-parallel computation of all valid start indices b where
/// (ValidStartMask & (1u << b)) and ((RegUnitBitmask(RelMask) << b) & UsedMask)
/// == 0.
static inline RegUnitBitmask computeAvailStarts(RegUnitBitmask ValidStartMask,
                                                TupleRelMask RelMask,
                                                RegUnitBitmask UsedMask) {
  if (RelMask == 1u)
    return ValidStartMask & ~UsedMask;
  RegUnitBitmask Blocked = 0;
  RegUnitBitmask RM = RelMask;
  while (RM) {
    unsigned K = llvm::countr_zero(RM);
    Blocked |= (UsedMask >> K);
    RM &= RM - 1;
  }
  return ValidStartMask & ~Blocked;
}

/// Solves for the minimum unallocatable unit deficit when packing
/// \p Items and \p FreeSingles into \p AllocatableMask & ~FixedMask.
static unsigned solveCombinationalDeficit(RegUnitBitmask AllocatableMask,
                                          RegUnitBitmask FixedMask,
                                          SmallVectorImpl<AllocItem> &Items,
                                          unsigned FreeSingles) {
  RegUnitBitmask FreeMask = AllocatableMask & ~FixedMask;
  RegUnitBitmask BaseUsed = ~FreeMask;
  unsigned FreeUnits = llvm::popcount(FreeMask);

  // Drop items that have zero valid placements even on an empty free mask,
  // charging their width to MandatoryDeficit immediately.
  unsigned MandatoryDeficit = 0;
  unsigned TotalItemUnits = 0;
  SmallVector<AllocItem, 16> Active;
  Active.reserve(Items.size());
  for (AllocItem &It : Items) {
    RegUnitBitmask Avail =
        computeAvailStarts(It.ValidStartMask, It.RelMask, BaseUsed);
    if (Avail == 0) {
      MandatoryDeficit += It.Width;
      continue;
    }
    // Single-unit item whose valid set covers the entire FreeMask is an
    // unconstrained single and cannot cause fragmentation.
    if (It.RelMask == 1u && (It.ValidStartMask & FreeMask) == FreeMask) {
      ++FreeSingles;
      continue;
    }
    It.InitChoices = static_cast<uint8_t>(llvm::popcount(Avail));
    TotalItemUnits += It.Width;
    Active.push_back(It);
  }

  if (Active.empty()) {
    unsigned SingleOverflow =
        FreeSingles > FreeUnits ? FreeSingles - FreeUnits : 0;
    return MandatoryDeficit + SingleOverflow;
  }

  // Raw unit lower bound for Active + FreeSingles inside FreeMask.
  unsigned LowerBound = (TotalItemUnits + FreeSingles > FreeUnits)
                            ? (TotalItemUnits + FreeSingles - FreeUnits)
                            : 0;

  // Order most-constrained and widest items first (and group identical shapes
  // contiguously for symmetry breaking).
  llvm::sort(Active, [](const AllocItem &A, const AllocItem &B) {
    return std::tie(A.InitChoices, B.Width, A.ValidStartMask, B.RelMask) <
           std::tie(B.InitChoices, A.Width, B.ValidStartMask, B.RelMask);
  });

  // Step 1: Fast greedy pass.
  RegUnitBitmask GreedyUsed = BaseUsed;
  unsigned GreedySkipped = 0;
  for (const AllocItem &It : Active) {
    RegUnitBitmask Avail =
        computeAvailStarts(It.ValidStartMask, It.RelMask, GreedyUsed);
    if (Avail == 0) {
      GreedySkipped += It.Width;
      continue;
    }
    // For single-unit items with unit offset 0 that allow bit 0 (e.g., V0 when
    // not fixed), consume bit 0 first so NoV0 tuples keep upper registers
    // contiguous.
    unsigned Pick =
        (It.RelMask == 1u && (Avail & 1u)) ? 0u : getHighestSetBit(Avail);
    GreedyUsed |= (static_cast<RegUnitBitmask>(It.RelMask) << Pick);
  }
  unsigned GreedyFreeLeft = llvm::popcount(AllocatableMask & ~GreedyUsed);
  unsigned GreedySingleOverflow =
      FreeSingles > GreedyFreeLeft ? FreeSingles - GreedyFreeLeft : 0;
  unsigned BestDeficit = GreedySkipped + GreedySingleOverflow;

  // Fast exit when greedy already achieves the theoretical lower bound (which
  // covers 0-deficit feasible packings as well as tight overflow cases).
  if (BestDeficit <= LowerBound)
    return MandatoryDeficit + BestDeficit;

  // Step 2: Bounded exact branch-and-bound backtracking with symmetry breaking.
  const unsigned N = Active.size();
  SmallVector<unsigned, 16> SuffixUnits(N + 1, 0);
  for (int I = static_cast<int>(N) - 1; I >= 0; --I)
    SuffixUnits[I] = SuffixUnits[I + 1] + Active[I].Width;

  unsigned NodesLeft = MaxCombinationalSearchNodes;

  auto DFS = [&](auto &&Self, unsigned Idx, RegUnitBitmask UsedMask,
                 unsigned CurSkipped, unsigned PrevStart,
                 bool PrevSkipped) -> void {
    if (BestDeficit <= LowerBound || NodesLeft == 0)
      return;

    unsigned FreeLeft = llvm::popcount(AllocatableMask & ~UsedMask);
    if (Idx == N) {
      unsigned SingleOver = FreeSingles > FreeLeft ? FreeSingles - FreeLeft : 0;
      BestDeficit = std::min(BestDeficit, CurSkipped + SingleOver);
      return;
    }

    // Lower bound pruning using remaining units vs remaining free slots.
    unsigned RemNeed = SuffixUnits[Idx] + FreeSingles;
    unsigned MinRemDeficit = RemNeed > FreeLeft ? RemNeed - FreeLeft : 0;
    if (CurSkipped + MinRemDeficit >= BestDeficit)
      return;

    --NodesLeft;
    const AllocItem &It = Active[Idx];
    bool SameAsPrev = Idx > 0 && It.hasSameShape(Active[Idx - 1]);

    // If an identical item immediately before us was skipped, canonicalize by
    // skipping this one too to avoid duplicate states.
    if (SameAsPrev && PrevSkipped) {
      if (CurSkipped + It.Width < BestDeficit)
        Self(Self, Idx + 1, UsedMask, CurSkipped + It.Width, 0, true);
      return;
    }

    RegUnitBitmask Avail =
        computeAvailStarts(It.ValidStartMask, It.RelMask, UsedMask);
    if (SameAsPrev) {
      // Enforce strictly descending start indices for identical items.
      Avail &= (PrevStart == 0) ? RegUnitBitmask(0)
                                : ((RegUnitBitmask(1) << PrevStart) - 1u);
    }

    RegUnitBitmask Candidates = Avail;
    while (Candidates && BestDeficit > LowerBound && NodesLeft > 0) {
      unsigned B = getHighestSetBit(Candidates);
      Candidates &= ~(RegUnitBitmask(1) << B);
      RegUnitBitmask NextUsed =
          UsedMask | (static_cast<RegUnitBitmask>(It.RelMask) << B);
      Self(Self, Idx + 1, NextUsed, CurSkipped, B, false);
    }

    // Try skipping this item (representing spilling it) if doing so can still
    // improve BestDeficit.
    if (CurSkipped + It.Width < BestDeficit && BestDeficit > LowerBound &&
        NodesLeft > 0) {
      Self(Self, Idx + 1, UsedMask, CurSkipped + It.Width, 0, true);
    }
  };

  DFS(DFS, 0, BaseUsed, 0, RISCVRegPressure::MaxRegFileUnits, false);
  return MandatoryDeficit + BestDeficit;
}

static bool isPhysUnitUsed(MCRegUnit Unit, const LiveIntervals &LIS,
                           const MachineRegisterInfo &MRI,
                           const TargetRegisterInfo &TRI) {
  if (LIS.getCachedRegUnit(Unit))
    return true;
  for (MCRegUnitRootIterator Root(Unit, &TRI); Root.isValid(); ++Root)
    for (MCPhysReg Reg : TRI.superregs_inclusive(*Root))
      if (!MRI.reg_nodbg_empty(Reg))
        return true;
  return false;
}

static LaneBitmask getDefRegMask(const MachineOperand &MO,
                                 const MachineRegisterInfo &MRI) {
  assert(MO.isDef() && MO.isReg() && MO.getReg().isVirtual());
  return MO.getSubReg() == 0
             ? MRI.getMaxLaneMaskForVReg(MO.getReg())
             : MRI.getTargetRegisterInfo()->getSubRegIndexLaneMask(
                   MO.getSubReg());
}

static void
collectVirtualRegUses(SmallVectorImpl<VRegMaskOrUnit> &VRegMaskOrUnits,
                      const MachineInstr &MI, const LiveIntervals &LIS,
                      const MachineRegisterInfo &MRI) {
  auto &TRI = *MRI.getTargetRegisterInfo();
  for (const MachineOperand &MO : const_mi_bundle_ops(MI)) {
    if (!MO.isReg() || !MO.getReg().isVirtual())
      continue;
    if (!MO.isUse() || !MO.readsReg() || MO.isInternalRead())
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
    Register Reg = P.VRegOrUnit.asVirtualReg();
    if (!LIS.hasInterval(Reg)) {
      P.LaneMask = LaneBitmask::getNone();
      continue;
    }
    const LiveInterval &LI = LIS.getInterval(Reg);
    if (!LI.hasSubRanges())
      continue;

    if (!InstrSI)
      InstrSI = LIS.getInstructionIndex(MI).getBaseIndex();

    P.LaneMask = getRISCVLiveLaneMask(LI, InstrSI, MRI, P.LaneMask);
  }
}

static LaneBitmask getLanesWithProperty(
    const LiveIntervals &LIS, const MachineRegisterInfo &MRI,
    bool TrackLaneMasks, Register Reg, SlotIndex Pos,
    function_ref<bool(const LiveRange &LR, SlotIndex Pos)> Property) {
  assert(Reg.isVirtual());
  if (!LIS.hasInterval(Reg))
    return LaneBitmask::getNone();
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

static LaneBitmask findUseBetween(Register Reg, LaneBitmask LastUseMask,
                                  SlotIndex PriorUseIdx, SlotIndex NextUseIdx,
                                  const MachineRegisterInfo &MRI,
                                  const TargetRegisterInfo *TRI,
                                  const LiveIntervals *LIS) {
  for (const MachineOperand &MO : MRI.use_nodbg_operands(Reg)) {
    if (MO.isUndef())
      continue;
    const MachineInstr *MI = MO.getParent();
    if (!LIS->getSlotIndexes()->hasIndex(*MI))
      continue;
    SlotIndex InstSlot = LIS->getInstructionIndex(*MI).getRegSlot();
    if (!(InstSlot >= PriorUseIdx && InstSlot < NextUseIdx))
      continue;

    unsigned SubRegIdx = MO.getSubReg();
    LaneBitmask UseMask = SubRegIdx ? TRI->getSubRegIndexLaneMask(SubRegIdx)
                                    : MRI.getMaxLaneMaskForVReg(Reg);
    LastUseMask &= ~UseMask;
    if (LastUseMask.none())
      return LaneBitmask::getNone();
  }
  return LastUseMask;
}

static bool hasPhysUseBetween(MCRegUnit Unit, SlotIndex PriorUseIdx,
                              SlotIndex NextUseIdx,
                              const MachineRegisterInfo &MRI,
                              const TargetRegisterInfo *TRI,
                              const LiveIntervals *LIS) {
  for (MCRegUnitRootIterator Root(Unit, TRI); Root.isValid(); ++Root) {
    for (MCPhysReg SuperReg : TRI->superregs_inclusive(*Root)) {
      if (MRI.use_nodbg_empty(SuperReg))
        continue;
      for (const MachineOperand &MO : MRI.use_nodbg_operands(SuperReg)) {
        if (MO.isUndef())
          continue;
        const MachineInstr *MI = MO.getParent();
        if (!LIS->getSlotIndexes()->hasIndex(*MI))
          continue;
        SlotIndex InstSlot = LIS->getInstructionIndex(*MI).getRegSlot();
        if (InstSlot >= PriorUseIdx && InstSlot < NextUseIdx)
          return true;
      }
    }
  }
  return false;
}

/// Invokes \p Fn(Unit, Kind, Idx) for every currently live allocatable physical
/// register unit clobbered by a RegMask operand on \p MI.
template <typename FnTy>
static void forEachClobberedPhysUnit(
    const MachineInstr &MI,
    const std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> &PhysMasks,
    const TargetRegisterInfo *TRI, const RISCVRegFileInfo &RFI, FnTy &&Fn) {
  for (const MachineOperand &MO : const_mi_bundle_ops(MI)) {
    if (!MO.isRegMask())
      continue;
    for (unsigned U = 0, EU = TRI->getNumRegUnits(); U != EU; ++U) {
      MCRegUnit Unit = static_cast<MCRegUnit>(U);
      auto [Kind, Idx] = RFI.getUnitInfo(Unit);
      if (Kind == RISCVRegPressure::TOTAL_KINDS)
        continue;
      if (!(PhysMasks[Kind] & (RegUnitBitmask(1) << Idx)))
        continue;
      MCRegister Root = *MCRegUnitRootIterator(Unit, TRI);
      if (MO.clobbersPhysReg(Root))
        Fn(Unit, Kind, Idx);
    }
  }
}

/// Collects virtual and physical defs of \p MI, distinguishing early-clobbers
/// and read-undef subreg defs (killing the full virtual register upward while
/// only occupying the written subregister at the def slot).
static CollectedInstrDefs collectInstrDefs(const MachineInstr &MI,
                                           const LiveIntervals &LIS,
                                           const MachineRegisterInfo &MRI,
                                           const RISCVRegFileInfo &RFI,
                                           bool EarlyClobberOnly = false) {
  CollectedInstrDefs Defs;
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
  for (const MachineOperand &MO : const_mi_bundle_ops(MI)) {
    if (!MO.isReg() || !MO.getReg() || !MO.isDef())
      continue;
    if (EarlyClobberOnly && !MO.isEarlyClobber())
      continue;
    Register Reg = MO.getReg();
    if (Reg.isVirtual()) {
      if (!LIS.hasInterval(Reg))
        continue;
      const RISCVRegClassAllocInfo &Info = RFI.getRCInfo(MRI.getRegClass(Reg));
      if (Info.Kind == RISCVRegPressure::TOTAL_KINDS || Info.NumValidRegs == 0)
        continue;
      LaneBitmask DefMask = getDefRegMask(MO, MRI);
      Defs.AllVirtDefs[Reg] |= DefMask;
      Defs.KillVirtDefs[Reg] |=
          MO.isUndef() ? MRI.getMaxLaneMaskForVReg(Reg) : DefMask;
      if (MO.isEarlyClobber()) {
        Defs.ECOnlyVirtDefs[Reg] |= DefMask;
        Defs.HasECDefs = true;
      }
      Defs.DefTouchedKinds |= static_cast<RegKindMask>(1u << Info.Kind);
    } else {
      for (MCRegUnit Unit : TRI->regunits(Reg.asMCReg())) {
        auto [Kind, Idx] = RFI.getUnitInfo(Unit);
        if (Kind == RISCVRegPressure::TOTAL_KINDS)
          continue;
        RegUnitBitmask Bit = RegUnitBitmask(1) << Idx;
        Defs.AllPhysDefs[Kind] |= Bit;
        if (MO.isEarlyClobber()) {
          Defs.ECOnlyPhysDefs[Kind] |= Bit;
          Defs.HasECDefs = true;
        }
        Defs.DefTouchedKinds |= static_cast<RegKindMask>(1u << Kind);
      }
    }
  }
  return Defs;
}

/// Computes peak pressure when temporarily unioning \p VirtDefs and \p PhysDefs
/// on top of \p BaseLive / \p BaseOverlay / \p BasePhys without mutating
/// \p BaseLive.
static RISCVRegPressure computeOverlayDefsPeak(
    const RISCVLiveRegSet &BaseLive, const RISCVRegPressure &BaseRP,
    const VirtRegOverlayMap *BaseOverlay,
    const std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> &BasePhys,
    const VirtRegOverlayMap &VirtDefs,
    const std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> &PhysDefs,
    const MachineRegisterInfo &MRI, const RISCVRegFileInfo &RFI,
    bool CheckCombinational) {
  RISCVRegPressure Peak = BaseRP;
  VirtRegOverlayMap Overlay;
  if (BaseOverlay)
    Overlay = *BaseOverlay;
  std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> PeakPhys = BasePhys;
  RegKindMask Touched = 0;

  auto GetVirtMask = [&](unsigned RegNum) -> LaneBitmask {
    if (BaseOverlay) {
      auto OIt = BaseOverlay->find(RegNum);
      if (OIt != BaseOverlay->end())
        return OIt->second;
    }
    auto It = BaseLive.VirtRegs.find(RegNum);
    return It != BaseLive.VirtRegs.end() ? It->second : LaneBitmask::getNone();
  };

  for (const auto &[RegNum, DefMask] : VirtDefs) {
    LaneBitmask PrevMask = GetVirtMask(RegNum);
    LaneBitmask NewMask = PrevMask | DefMask;
    if (NewMask != PrevMask) {
      Register Reg(RegNum);
      Peak.inc(Reg, PrevMask, NewMask, MRI, RFI);
      Overlay[RegNum] = NewMask;
      Touched |= static_cast<RegKindMask>(
          1u << RFI.getRCInfo(MRI.getRegClass(Reg)).Kind);
    }
  }
  for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K) {
    RegUnitBitmask Added = PhysDefs[K] & ~PeakPhys[K];
    if (Added) {
      PeakPhys[K] |= Added;
      Peak.incPhysUnit(static_cast<RISCVRegPressure::RegKind>(K),
                       static_cast<int>(llvm::popcount(Added)));
      Touched |= static_cast<RegKindMask>(1u << K);
    }
  }
  if (Touched != 0)
    RFI.evaluateAllocatability(BaseLive, MRI, Peak, Touched, CheckCombinational,
                               &Overlay, &PeakPhys);
  return Peak;
}

//===----------------------------------------------------------------------===//
// RISCVLiveRegSet
//===----------------------------------------------------------------------===//

bool llvm::operator==(const RISCVLiveRegSet &S1, const RISCVLiveRegSet &S2) {
  if (S1.PhysMasks != S2.PhysMasks || S1.VirtRegs.size() != S2.VirtRegs.size())
    return false;
  for (const auto &[Reg, Mask] : S1.VirtRegs) {
    auto I = S2.VirtRegs.find(Reg);
    if (I == S2.VirtRegs.end() || I->second != Mask)
      return false;
  }
  return true;
}

//===----------------------------------------------------------------------===//
// RISCVRegFileInfo
//===----------------------------------------------------------------------===//

void RISCVRegFileInfo::init(const MachineFunction &MF,
                            const RegisterClassInfo *RCI) {
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const auto *TRI =
      static_cast<const RISCVRegisterInfo *>(MRI.getTargetRegisterInfo());
  const BitVector &Reserved = MRI.getReservedRegs();

  RegisterClassInfo LocalRCI;
  if (!RCI) {
    LocalRCI.runOnMachineFunction(MF);
    RCI = &LocalRCI;
  }

  AllocatableMask.fill(0);
  for (unsigned I = 0; I < RISCVRegPressure::MaxRegFileUnits; ++I) {
    // RISCVRegisterInfo::getReservedRegs() marks user-reserved GPRs and BP
    // starting at X0+I (not X0_H+I), while marking fixed regs (x0, sp, gp, tp,
    // fp, RVE) starting at X0_H+I. Check both to ensure reserved regs are never
    // treated as allocatable or queried via LIS.getRegUnit().
    RegUnitBitmask Bit = RegUnitBitmask(1) << I;
    if (!Reserved.test(RISCV::X0_H + I) && !Reserved.test(RISCV::X0_W + I) &&
        !Reserved.test(RISCV::X0 + I))
      AllocatableMask[RISCVRegPressure::GPR] |= Bit;
    if (!Reserved.test(RISCV::F0_H + I) && !Reserved.test(RISCV::F0_F + I) &&
        !Reserved.test(RISCV::F0_D + I) && !Reserved.test(RISCV::F0_Q + I))
      AllocatableMask[RISCVRegPressure::FPR] |= Bit;
    if (!Reserved.test(RISCV::V0 + I))
      AllocatableMask[RISCVRegPressure::VR] |= Bit;
  }
  for (unsigned I = 0; I < RISCVRegPressure::MaxMRUnits; ++I) {
    if (!Reserved.test(RISCV::M0 + I))
      AllocatableMask[RISCVRegPressure::MR] |= (RegUnitBitmask(1) << I);
  }
  for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K)
    AllocatableLimit[K] = llvm::popcount(AllocatableMask[K]);

  // Cache subregister lane masks.
  static constexpr std::array<unsigned, RISCVRegPressure::MaxVRTupleRegs>
      SubVrm1Idxs = {RISCV::sub_vrm1_0, RISCV::sub_vrm1_1, RISCV::sub_vrm1_2,
                     RISCV::sub_vrm1_3, RISCV::sub_vrm1_4, RISCV::sub_vrm1_5,
                     RISCV::sub_vrm1_6, RISCV::sub_vrm1_7};
  for (unsigned I = 0; I < RISCVRegPressure::MaxVRTupleRegs; ++I)
    SubVrm1Masks[I] = TRI->getSubRegIndexLaneMask(SubVrm1Idxs[I]);
  SubGprEvenMask = TRI->getSubRegIndexLaneMask(RISCV::sub_gpr_even);
  SubGprOddMask = TRI->getSubRegIndexLaneMask(RISCV::sub_gpr_odd);

  // Build MCRegUnit -> (RegKind, UnitIdx) table.
  unsigned NumUnits = TRI->getNumRegUnits();
  RegUnitMap.assign(NumUnits, RegUnitInfo{});
  for (unsigned U = 0; U < NumUnits; ++U) {
    MCRegUnit Unit = static_cast<MCRegUnit>(U);
    if (MRI.isReservedRegUnit(Unit))
      continue;
    MCRegUnitRootIterator Root(Unit, TRI);
    if (!Root.isValid())
      continue;
    auto [Kind, Idx] = classifyRootRegister(*Root);
    if (Kind != RISCVRegPressure::TOTAL_KINDS &&
        (AllocatableMask[Kind] & (RegUnitBitmask(1) << Idx)))
      RegUnitMap[U] = {static_cast<uint8_t>(Kind), static_cast<uint8_t>(Idx)};
  }

  // Build per-RegClass allocatability metadata.
  unsigned NumRCs = TRI->getNumRegClasses();
  RCInfo.assign(NumRCs, RISCVRegClassAllocInfo());
  for (unsigned ID = 0; ID < NumRCs; ++ID) {
    const TargetRegisterClass *RC = TRI->getRegClass(ID);
    RISCVRegPressure::RegKind Kind = RISCVRegPressure::getRegKind(RC, TRI);
    if (Kind == RISCVRegPressure::TOTAL_KINDS || !RC->isAllocatable())
      continue;

    RISCVRegClassAllocInfo &Info = RCInfo[ID];
    Info.Kind = Kind;
    Info.RegWeight = TRI->getRegClassWeight(RC).RegWeight;
    Info.IsTuple = RC->HasDisjunctSubRegs || Info.RegWeight > 1;

    RegUnitBitmask StartMask = 0;
    for (MCPhysReg PhysReg : RCI->getOrder(RC)) {
      bool AllUnitsAllocatable = true;
      for (MCRegUnit Unit : TRI->regunits(PhysReg)) {
        unsigned UIdx = static_cast<unsigned>(Unit);
        if (UIdx >= RegUnitMap.size() || RegUnitMap[UIdx].Kind != Kind) {
          AllUnitsAllocatable = false;
          break;
        }
      }
      if (!AllUnitsAllocatable)
        continue;
      unsigned Enc = TRI->getEncodingValue(PhysReg);
      assert(Enc < RISCVRegPressure::MaxRegFileUnits &&
             "RISC-V register encoding exceeds MaxRegFileUnits");
      StartMask |= (RegUnitBitmask(1) << Enc);
    }
    Info.ValidStartMask = StartMask;
    Info.NumValidRegs = static_cast<uint8_t>(llvm::popcount(StartMask));
    if (Info.NumValidRegs == 1)
      Info.SingletonIdx = static_cast<uint8_t>(llvm::countr_zero(StartMask));
    Info.IsFullFile = !Info.IsTuple && Info.NumValidRegs > 1 &&
                      StartMask == AllocatableMask[Kind];
  }

  Initialized = true;
}

TupleRelMask RISCVRegFileInfo::getRelMask(RISCVRegPressure::RegKind Kind,
                                          bool IsTuple,
                                          LaneBitmask Mask) const {
  if (Mask.none())
    return 0;
  if (!IsTuple)
    return 1u;
  if (Kind == RISCVRegPressure::VR) {
    TupleRelMask RM = 0;
    for (unsigned I = 0; I < RISCVRegPressure::MaxVRTupleRegs; ++I)
      if ((Mask & SubVrm1Masks[I]).any())
        RM |= static_cast<TupleRelMask>(1u << I);
    return RM;
  }
  if (Kind == RISCVRegPressure::GPR) {
    TupleRelMask RM = 0;
    if ((Mask & SubGprEvenMask).any())
      RM |= static_cast<TupleRelMask>(1u << 0);
    if ((Mask & SubGprOddMask).any())
      RM |= static_cast<TupleRelMask>(1u << 1);
    return RM;
  }
  return 1u;
}

void RISCVRegFileInfo::evaluateAllocatability(
    const RISCVLiveRegSet &LiveRegs, const MachineRegisterInfo &MRI,
    RISCVRegPressure &RP, RegKindMask KindMask, bool CheckCombinational,
    const VirtRegOverlayMap *VirtOverlay,
    const std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS>
        *PhysOverride) const {
  assert(Initialized && "RISCVRegFileInfo not initialized");

  // Fast-path skip for any requested register file that has zero live units.
  RegKindMask ActiveKindMask = 0;
  for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K) {
    if (!(KindMask & (1u << K)))
      continue;
    auto Kind = static_cast<RISCVRegPressure::RegKind>(K);
    if (RP.getNumRegs(Kind) == 0) {
      RP.setFixedConflicts(Kind, 0);
      RP.setAllocDeficit(Kind, 0);
      continue;
    }
    ActiveKindMask |= static_cast<RegKindMask>(1u << K);
  }
  if (ActiveKindMask == 0)
    return;

  std::array<KindAllocState, RISCVRegPressure::TOTAL_KINDS> States;

  const auto &PhysMasks = PhysOverride ? *PhysOverride : LiveRegs.PhysMasks;
  for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K) {
    if (!(ActiveKindMask & (1u << K)))
      continue;
    RegUnitBitmask PM = PhysMasks[K] & AllocatableMask[K];
    while (PM) {
      States[K].addPinned(llvm::countr_zero(PM));
      PM &= PM - 1;
    }
  }

  auto ProcessVirtReg = [&](Register Reg, LaneBitmask LiveMask) {
    if (LiveMask.none())
      return;
    const RISCVRegClassAllocInfo &Info = getRCInfo(MRI.getRegClass(Reg));
    unsigned K = Info.Kind;
    if (K == RISCVRegPressure::TOTAL_KINDS || !(ActiveKindMask & (1u << K)) ||
        Info.NumValidRegs == 0)
      return;

    if (Info.IsFullFile) {
      ++States[K].FreeSingles;
      return;
    }

    TupleRelMask RM =
        Info.IsTuple
            ? getRelMask(Info, LiveMask & MRI.getMaxLaneMaskForVReg(Reg))
            : TupleRelMask(1);
    if (RM == 0)
      return;

    if (Info.NumValidRegs == 1) {
      // Singleton class (e.g. VMV0, VRM*_with_*VMV0, GPRX1, GPRX5, GPRX7, MR0).
      RegUnitBitmask Bits = RM;
      while (Bits) {
        unsigned Unit = Info.SingletonIdx + llvm::countr_zero(Bits);
        if (Unit < RISCVRegPressure::MaxRegFileUnits)
          States[K].addPinned(Unit);
        Bits &= Bits - 1;
      }
      return;
    }

    States[K].ConstrainedItems.push_back(AllocItem{
        Info.ValidStartMask, RM, static_cast<uint8_t>(llvm::popcount(RM)), 0});
  };

  for (const auto &[RegNum, Mask] : LiveRegs.VirtRegs) {
    if (VirtOverlay && VirtOverlay->count(RegNum))
      continue;
    ProcessVirtReg(Register(RegNum), Mask);
  }
  if (VirtOverlay) {
    for (const auto &[RegNum, Mask] : *VirtOverlay)
      ProcessVirtReg(Register(RegNum), Mask);
  }

  for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K) {
    if (!(ActiveKindMask & (1u << K)))
      continue;
    auto Kind = static_cast<RISCVRegPressure::RegKind>(K);
    KindAllocState &S = States[K];
    RP.setFixedConflicts(Kind, S.Conflicts);

    RegUnitBitmask FreeMask = AllocatableMask[K] & ~S.FixedMask;
    unsigned FreeUnits = llvm::popcount(FreeMask);

    if (!CheckCombinational || S.ConstrainedItems.empty()) {
      unsigned UnpinnedUnits = S.FreeSingles;
      for (const AllocItem &It : S.ConstrainedItems)
        UnpinnedUnits += It.Width;
      unsigned Overflow =
          UnpinnedUnits > FreeUnits ? UnpinnedUnits - FreeUnits : 0;
      RP.setAllocDeficit(Kind, S.Conflicts + Overflow);
      continue;
    }

    unsigned Deficit = solveCombinationalDeficit(
        AllocatableMask[K], S.FixedMask, S.ConstrainedItems, S.FreeSingles);
    RP.setAllocDeficit(Kind, S.Conflicts + Deficit);
  }
}

//===----------------------------------------------------------------------===//
// RISCVRegPressure
//===----------------------------------------------------------------------===//

RISCVRegPressure::RegKind
RISCVRegPressure::getRegKind(const TargetRegisterClass *RC,
                             const RISCVRegisterInfo *TRI) {
  if (!RC || RC->getNumRegs() == 0)
    return TOTAL_KINDS;
  if (RISCVRegisterInfo::isRVVRegClass(RC))
    return VR;
  MCRegister FirstReg = *RC->begin();
  auto Units = TRI->regunits(FirstReg);
  if (Units.begin() == Units.end())
    return TOTAL_KINDS;
  MCRegUnitRootIterator Root(*Units.begin(), TRI);
  if (!Root.isValid())
    return TOTAL_KINDS;
  return classifyRootRegister(*Root).first;
}

static unsigned getNumCoveredRegs(const RISCVRegClassAllocInfo &Info,
                                  LaneBitmask Mask,
                                  const RISCVRegFileInfo &RFI) {
  if (Mask.none())
    return 0;
  if (!Info.IsTuple)
    return 1;
  return llvm::popcount(RFI.getRelMask(Info, Mask));
}

void RISCVRegPressure::inc(Register Reg, LaneBitmask PrevMask,
                           LaneBitmask NewMask, const MachineRegisterInfo &MRI,
                           const RISCVRegFileInfo &RFI) {
  assert(Reg.isVirtual());
  const RISCVRegClassAllocInfo &Info = RFI.getRCInfo(MRI.getRegClass(Reg));
  if (Info.Kind == TOTAL_KINDS || Info.NumValidRegs == 0)
    return;

  LaneBitmask MaxMask = MRI.getMaxLaneMaskForVReg(Reg);
  PrevMask &= MaxMask;
  NewMask &= MaxMask;

  unsigned PrevCovered = getNumCoveredRegs(Info, PrevMask, RFI);
  unsigned NewCovered = getNumCoveredRegs(Info, NewMask, RFI);
  if (NewCovered != PrevCovered)
    Regs[Info.Kind] +=
        static_cast<int>(NewCovered) - static_cast<int>(PrevCovered);

  if (Info.IsTuple) {
    if (PrevMask.none() && NewMask.any())
      TuplesWeight[Info.Kind] += Info.RegWeight;
    else if (PrevMask.any() && NewMask.none())
      TuplesWeight[Info.Kind] -= Info.RegWeight;
  }
}

Printable llvm::print(const RISCVRegPressure &RP, const RISCVRegFileInfo *RFI) {
  return Printable([&RP, RFI](raw_ostream &OS) {
    using RK = RISCVRegPressure;
    OS << "GPRs: " << RP.getNumRegs(RK::GPR);
    if (RFI && RFI->isInitialized())
      OS << '/' << RFI->getAllocatableLimit(RK::GPR);
    OS << ", FPRs: " << RP.getNumRegs(RK::FPR);
    if (RFI && RFI->isInitialized())
      OS << '/' << RFI->getAllocatableLimit(RK::FPR);
    OS << ", VRs: " << RP.getNumRegs(RK::VR);
    if (RFI && RFI->isInitialized())
      OS << '/' << RFI->getAllocatableLimit(RK::VR);
    if (RP.getNumRegs(RK::MR) || RP.getFixedConflicts(RK::MR) ||
        RP.getAllocDeficit(RK::MR))
      OS << ", MRs: " << RP.getNumRegs(RK::MR);
    OS << ", LVR WT: " << RP.getTuplesWeight(RK::VR)
       << ", LGPR WT: " << RP.getTuplesWeight(RK::GPR);
    if (RP.hasFixedConflict() || RP.hasAllocDeficit()) {
      OS << ", FixedConflict: [" << RP.getFixedConflicts(RK::GPR) << ','
         << RP.getFixedConflicts(RK::FPR) << ',' << RP.getFixedConflicts(RK::VR)
         << ',' << RP.getFixedConflicts(RK::MR) << ']';
      OS << ", AllocDeficit: [" << RP.getAllocDeficit(RK::GPR) << ','
         << RP.getAllocDeficit(RK::FPR) << ',' << RP.getAllocDeficit(RK::VR)
         << ',' << RP.getAllocDeficit(RK::MR) << ']';
    }
    OS << '\n';
  });
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
LLVM_DUMP_METHOD void RISCVRegPressure::dump() const { dbgs() << print(*this); }
#endif

//===----------------------------------------------------------------------===//
// Liveness & Pressure Query Helpers
//===----------------------------------------------------------------------===//

LaneBitmask llvm::getRISCVLiveLaneMask(const LiveInterval &LI, SlotIndex SI,
                                       const MachineRegisterInfo &MRI,
                                       LaneBitmask LaneMaskFilter) {
  LaneBitmask LiveMask;
  if (LI.hasSubRanges()) {
    for (const auto &S : LI.subranges()) {
      if ((S.LaneMask & LaneMaskFilter).any() && S.liveAt(SI)) {
        LiveMask |= S.LaneMask;
        assert(LiveMask == (LiveMask & MRI.getMaxLaneMaskForVReg(LI.reg())));
      }
    }
  } else if (LI.liveAt(SI)) {
    LiveMask = MRI.getMaxLaneMaskForVReg(LI.reg());
  }
  LiveMask &= LaneMaskFilter;
  return LiveMask;
}

RISCVLiveRegSet llvm::getRISCVLiveRegs(SlotIndex SI, LiveIntervals &LIS,
                                       const MachineRegisterInfo &MRI,
                                       const RISCVRegFileInfo &RFI,
                                       RISCVRegPressure::RegKind RegKind) {
  RISCVLiveRegSet LiveRegs;
  const TargetRegisterInfo &TRI = *MRI.getTargetRegisterInfo();

  for (unsigned I = 0, E = MRI.getNumVirtRegs(); I != E; ++I) {
    Register Reg = Register::index2VirtReg(I);
    if (!LIS.hasInterval(Reg))
      continue;
    const RISCVRegClassAllocInfo &Info = RFI.getRCInfo(MRI.getRegClass(Reg));
    if (Info.Kind == RISCVRegPressure::TOTAL_KINDS || Info.NumValidRegs == 0)
      continue;
    if (RegKind != RISCVRegPressure::TOTAL_KINDS && Info.Kind != RegKind)
      continue;
    LaneBitmask LiveMask = getRISCVLiveLaneMask(LIS.getInterval(Reg), SI, MRI);
    if (LiveMask.any())
      LiveRegs.VirtRegs[Reg] = LiveMask;
  }

  for (unsigned U = 0, EU = TRI.getNumRegUnits(); U != EU; ++U) {
    MCRegUnit Unit = static_cast<MCRegUnit>(U);
    auto [Kind, Idx] = RFI.getUnitInfo(Unit);
    if (Kind == RISCVRegPressure::TOTAL_KINDS)
      continue;
    if (RegKind != RISCVRegPressure::TOTAL_KINDS && Kind != RegKind)
      continue;
    if (!isPhysUnitUsed(Unit, LIS, MRI, TRI))
      continue;
    const LiveRange &LR = LIS.getRegUnit(Unit);
    if (LR.liveAt(SI))
      LiveRegs.PhysMasks[Kind] |= (RegUnitBitmask(1) << Idx);
  }

  return LiveRegs;
}

DenseMap<MachineInstr *, RISCVLiveRegSet>
llvm::getRISCVLiveRegMap(ArrayRef<MachineInstr *> Instrs, bool After,
                         LiveIntervals &LIS, const RISCVRegFileInfo &RFI) {
  DenseMap<MachineInstr *, RISCVLiveRegSet> LiveRegMap;
  if (Instrs.empty())
    return LiveRegMap;

  std::vector<SlotIndex> Indexes;
  Indexes.reserve(Instrs.size());
  auto &SII = *LIS.getSlotIndexes();
  for (MachineInstr *I : Instrs) {
    assert(!I->isDebugInstr() && "Expected non-debug instruction");
    SlotIndex SI = SII.getInstructionIndex(*I);
    Indexes.push_back(After ? SI.getDeadSlot() : SI.getBaseIndex());
  }
  llvm::sort(Indexes);
  Indexes.erase(std::unique(Indexes.begin(), Indexes.end()), Indexes.end());

  const MachineRegisterInfo &MRI = Instrs.front()->getMF()->getRegInfo();
  const TargetRegisterInfo &TRI = *MRI.getTargetRegisterInfo();
  SmallVector<SlotIndex, 32> LiveIdxs, SRLiveIdxs;

  for (unsigned I = 0, E = MRI.getNumVirtRegs(); I != E; ++I) {
    Register Reg = Register::index2VirtReg(I);
    if (!LIS.hasInterval(Reg))
      continue;
    const RISCVRegClassAllocInfo &Info = RFI.getRCInfo(MRI.getRegClass(Reg));
    if (Info.Kind == RISCVRegPressure::TOTAL_KINDS || Info.NumValidRegs == 0)
      continue;

    const LiveInterval &LI = LIS.getInterval(Reg);
    LiveIdxs.clear();
    if (!LI.findIndexesLiveAt(Indexes, std::back_inserter(LiveIdxs)))
      continue;
    if (!LI.hasSubRanges()) {
      LaneBitmask MaxMask = MRI.getMaxLaneMaskForVReg(Reg);
      for (SlotIndex SI : LiveIdxs)
        LiveRegMap[SII.getInstructionFromIndex(SI)].VirtRegs[Reg] = MaxMask;
    } else {
      for (const auto &S : LI.subranges()) {
        SRLiveIdxs.clear();
        S.findIndexesLiveAt(LiveIdxs, std::back_inserter(SRLiveIdxs));
        for (SlotIndex SI : SRLiveIdxs)
          LiveRegMap[SII.getInstructionFromIndex(SI)].VirtRegs[Reg] |=
              S.LaneMask;
      }
    }
  }

  for (unsigned U = 0, EU = TRI.getNumRegUnits(); U != EU; ++U) {
    MCRegUnit Unit = static_cast<MCRegUnit>(U);
    auto [Kind, Idx] = RFI.getUnitInfo(Unit);
    if (Kind == RISCVRegPressure::TOTAL_KINDS)
      continue;
    if (!isPhysUnitUsed(Unit, LIS, MRI, TRI))
      continue;
    const LiveRange &LR = LIS.getRegUnit(Unit);
    LiveIdxs.clear();
    if (!LR.findIndexesLiveAt(Indexes, std::back_inserter(LiveIdxs)))
      continue;
    for (SlotIndex SI : LiveIdxs)
      LiveRegMap[SII.getInstructionFromIndex(SI)].PhysMasks[Kind] |=
          (RegUnitBitmask(1) << Idx);
  }

  return LiveRegMap;
}

RISCVRegPressure llvm::getRISCVRegPressure(const MachineRegisterInfo &MRI,
                                           const RISCVLiveRegSet &LiveRegs,
                                           const RISCVRegFileInfo &RFI,
                                           bool CheckCombinational) {
  RISCVRegPressure Res;
  for (const auto &[RegNum, Mask] : LiveRegs.VirtRegs)
    Res.inc(Register(RegNum), LaneBitmask::getNone(), Mask, MRI, RFI);
  for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K) {
    auto Kind = static_cast<RISCVRegPressure::RegKind>(K);
    RegUnitBitmask PM = LiveRegs.PhysMasks[K] & RFI.getAllocatableMask(Kind);
    if (PM)
      Res.incPhysUnit(Kind, static_cast<int>(llvm::popcount(PM)));
  }
  RFI.evaluateAllocatability(LiveRegs, MRI, Res,
                             RISCVRegPressure::AllRegKindsMask,
                             CheckCombinational);
  return Res;
}

//===----------------------------------------------------------------------===//
// RISCVRPTracker
//===----------------------------------------------------------------------===//

void RISCVRPTracker::reset(const MachineFunction &MF, SlotIndex SI,
                           const RISCVRegFileInfo &ExtRFI) {
  assert(ExtRFI.isInitialized() && "RISCVRegFileInfo not initialized");
  MRI = &MF.getRegInfo();
  RFI = &ExtRFI;
  LastTrackedMI = nullptr;
  LiveRegs = getRISCVLiveRegs(SI, LIS, *MRI, *RFI);
  MaxPressure = CurPressure =
      getRISCVRegPressure(*MRI, LiveRegs, *RFI, CheckCombinational);
}

void RISCVRPTracker::reset(const MachineFunction &MF,
                           const LiveRegSet &LiveRegsIn,
                           const RISCVRegFileInfo &ExtRFI) {
  assert(ExtRFI.isInitialized() && "RISCVRegFileInfo not initialized");
  MRI = &MF.getRegInfo();
  RFI = &ExtRFI;
  LastTrackedMI = nullptr;
  if (&LiveRegs != &LiveRegsIn)
    LiveRegs = LiveRegsIn;
  MaxPressure = CurPressure =
      getRISCVRegPressure(*MRI, LiveRegs, *RFI, CheckCombinational);
}

LaneBitmask RISCVRPTracker::getLastUsedLanes(Register Reg,
                                             SlotIndex Pos) const {
  return getLanesWithProperty(
      LIS, *MRI, /*TrackLaneMasks=*/true, Reg, Pos.getBaseIndex(),
      [](const LiveRange &LR, SlotIndex P) {
        const LiveRange::Segment *S = LR.getSegmentContaining(P);
        return S != nullptr && S->end == P.getRegSlot();
      });
}

bool RISCVRPTracker::isLastUsedPhysUnit(MCRegUnit Unit, SlotIndex Pos) const {
  const LiveRange &LR = LIS.getRegUnit(Unit);
  SlotIndex Base = Pos.getBaseIndex();
  const LiveRange::Segment *S = LR.getSegmentContaining(Base);
  return S != nullptr && S->end == Base.getRegSlot();
}

//===----------------------------------------------------------------------===//
// RISCVUpwardRPTracker
//===----------------------------------------------------------------------===//

/// Shared upward transition kernel used by both in-place recede() and
/// zero-copy speculative bumpUpwardPressure().
template <typename GetVirtFn, typename SetVirtFn>
static void applyUpwardStep(
    const MachineInstr &MI, const CollectedInstrDefs &Defs,
    const RISCVLiveRegSet &BaseLive, RISCVRegPressure &CurRP,
    std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> &CurPhys,
    const VirtRegOverlayMap *OverlayPtr,
    const std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> *PhysPtr,
    GetVirtFn &&GetVirtMask, SetVirtFn &&SetVirtMask, const LiveIntervals &LIS,
    const MachineRegisterInfo &MRI, const RISCVRegFileInfo &RFI,
    bool CheckCombinational) {
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
  RegKindMask TouchedKinds = Defs.DefTouchedKinds;

  for (const auto &[RegNum, DefMask] : Defs.KillVirtDefs) {
    LaneBitmask PrevMask = GetVirtMask(RegNum);
    if (PrevMask.none())
      continue;
    LaneBitmask NewMask = PrevMask & ~DefMask;
    if (NewMask != PrevMask) {
      CurRP.inc(Register(RegNum), PrevMask, NewMask, MRI, RFI);
      SetVirtMask(RegNum, NewMask);
    }
  }

  for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K) {
    RegUnitBitmask Killed = CurPhys[K] & Defs.AllPhysDefs[K];
    if (Killed) {
      CurPhys[K] &= ~Killed;
      CurRP.incPhysUnit(static_cast<RISCVRegPressure::RegKind>(K),
                        -static_cast<int>(llvm::popcount(Killed)));
    }
  }

  forEachClobberedPhysUnit(
      MI, CurPhys, TRI, RFI,
      [&](MCRegUnit, RISCVRegPressure::RegKind Kind, unsigned Idx) {
        CurPhys[Kind] &= ~(RegUnitBitmask(1) << Idx);
        CurRP.incPhysUnit(Kind, -1);
        TouchedKinds |= static_cast<RegKindMask>(1u << Kind);
      });

  SmallVector<VRegMaskOrUnit, 8> RegUses;
  collectVirtualRegUses(RegUses, MI, LIS, MRI);
  for (const VRegMaskOrUnit &U : RegUses) {
    if (U.LaneMask.none())
      continue;
    Register Reg = U.VRegOrUnit.asVirtualReg();
    const RISCVRegClassAllocInfo &Info = RFI.getRCInfo(MRI.getRegClass(Reg));
    if (Info.Kind == RISCVRegPressure::TOTAL_KINDS || Info.NumValidRegs == 0)
      continue;
    LaneBitmask PrevMask = GetVirtMask(Reg);
    LaneBitmask NewMask = PrevMask | U.LaneMask;
    if (NewMask != PrevMask) {
      CurRP.inc(Reg, PrevMask, NewMask, MRI, RFI);
      SetVirtMask(Reg, NewMask);
      TouchedKinds |= static_cast<RegKindMask>(1u << Info.Kind);
    }
  }

  for (const MachineOperand &MO : const_mi_bundle_ops(MI)) {
    if (!MO.isReg() || !MO.getReg() || !MO.getReg().isPhysical())
      continue;
    if (!MO.isUse() || !MO.readsReg() || MO.isInternalRead())
      continue;
    for (MCRegUnit Unit : TRI->regunits(MO.getReg().asMCReg())) {
      auto [Kind, Idx] = RFI.getUnitInfo(Unit);
      if (Kind == RISCVRegPressure::TOTAL_KINDS)
        continue;
      RegUnitBitmask Bit = RegUnitBitmask(1) << Idx;
      if (!(CurPhys[Kind] & Bit)) {
        CurPhys[Kind] |= Bit;
        CurRP.incPhysUnit(Kind, 1);
        TouchedKinds |= static_cast<RegKindMask>(1u << Kind);
      }
    }
  }

  if (TouchedKinds != 0)
    RFI.evaluateAllocatability(BaseLive, MRI, CurRP, TouchedKinds,
                               CheckCombinational, OverlayPtr, PhysPtr);
}

void RISCVUpwardRPTracker::recede(const MachineInstr &MI) {
  assert(MRI && RFI && "call reset first");

  LastTrackedMI = &MI;
  if (MI.isDebugInstr())
    return;

  CollectedInstrDefs Defs = collectInstrDefs(MI, LIS, *MRI, *RFI);

  // Peak pressure at the def slot (including dead defs).
  if (Defs.DefTouchedKinds != 0)
    updateMaxPressure(computeOverlayDefsPeak(
        LiveRegs, CurPressure, /*BaseOverlay=*/nullptr, LiveRegs.PhysMasks,
        Defs.AllVirtDefs, Defs.AllPhysDefs, *MRI, *RFI, CheckCombinational));
  else
    updateMaxPressure(CurPressure);

  auto GetVirtMask = [&](unsigned RegNum) -> LaneBitmask {
    auto It = LiveRegs.VirtRegs.find(RegNum);
    return It != LiveRegs.VirtRegs.end() ? It->second : LaneBitmask::getNone();
  };
  auto SetVirtMask = [&](unsigned RegNum, LaneBitmask NewMask) {
    if (NewMask.none())
      LiveRegs.VirtRegs.erase(RegNum);
    else
      LiveRegs.VirtRegs[RegNum] = NewMask;
  };

  applyUpwardStep(MI, Defs, LiveRegs, CurPressure, LiveRegs.PhysMasks,
                  /*OverlayPtr=*/nullptr, /*PhysPtr=*/nullptr, GetVirtMask,
                  SetVirtMask, LIS, *MRI, *RFI, CheckCombinational);

  // Peak pressure at use + early-clobber slot.
  if (Defs.HasECDefs)
    updateMaxPressure(computeOverlayDefsPeak(
        LiveRegs, CurPressure, /*BaseOverlay=*/nullptr, LiveRegs.PhysMasks,
        Defs.ECOnlyVirtDefs, Defs.ECOnlyPhysDefs, *MRI, *RFI,
        CheckCombinational));
  else
    updateMaxPressure(CurPressure);

  assert(CurPressure ==
         getRISCVRegPressure(*MRI, LiveRegs, *RFI, CheckCombinational));
}

RISCVRPState
RISCVUpwardRPTracker::bumpUpwardPressure(const MachineInstr &MI) const {
  assert(MRI && RFI && "call reset first");
  if (MI.isDebugInstr())
    return {CurPressure, CurPressure};

  CollectedInstrDefs Defs = collectInstrDefs(MI, LIS, *MRI, *RFI);

  RISCVRegPressure Peak = CurPressure;
  if (Defs.DefTouchedKinds != 0)
    Peak = maxPerRegFile(Peak, computeOverlayDefsPeak(
                                   LiveRegs, CurPressure,
                                   /*BaseOverlay=*/nullptr, LiveRegs.PhysMasks,
                                   Defs.AllVirtDefs, Defs.AllPhysDefs, *MRI,
                                   *RFI, CheckCombinational));

  RISCVRegPressure NewCur = CurPressure;
  VirtRegOverlayMap CurOverlay;
  std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> CurPhys =
      LiveRegs.PhysMasks;

  auto GetVirtMask = [&](unsigned RegNum) -> LaneBitmask {
    auto OIt = CurOverlay.find(RegNum);
    if (OIt != CurOverlay.end())
      return OIt->second;
    auto It = LiveRegs.VirtRegs.find(RegNum);
    return It != LiveRegs.VirtRegs.end() ? It->second : LaneBitmask::getNone();
  };
  auto SetVirtMask = [&](unsigned RegNum, LaneBitmask NewMask) {
    CurOverlay[RegNum] = NewMask;
  };

  applyUpwardStep(MI, Defs, LiveRegs, NewCur, CurPhys, &CurOverlay, &CurPhys,
                  GetVirtMask, SetVirtMask, LIS, *MRI, *RFI,
                  CheckCombinational);

  Peak = maxPerRegFile(Peak, NewCur);

  if (Defs.HasECDefs)
    Peak = maxPerRegFile(
        Peak, computeOverlayDefsPeak(LiveRegs, NewCur, &CurOverlay, CurPhys,
                                     Defs.ECOnlyVirtDefs, Defs.ECOnlyPhysDefs,
                                     *MRI, *RFI, CheckCombinational));

  return {NewCur, Peak};
}

//===----------------------------------------------------------------------===//
// RISCVDownwardRPTracker
//===----------------------------------------------------------------------===//

void RISCVDownwardRPTracker::retireVirtReg(Register Reg, SlotIndex SI,
                                           RegKindMask &TouchedKinds) {
  if (!LIS.hasInterval(Reg))
    return;
  auto It = LiveRegs.VirtRegs.find(Reg);
  if (It == LiveRegs.VirtRegs.end())
    return;

  const RISCVRegClassAllocInfo &Info = RFI->getRCInfo(MRI->getRegClass(Reg));
  const LiveInterval &LI = LIS.getInterval(Reg);
  if (LI.hasSubRanges()) {
    for (const auto &S : LI.subranges()) {
      if (!S.liveAt(SI)) {
        LaneBitmask PrevMask = It->second;
        It->second &= ~S.LaneMask;
        if (It->second != PrevMask) {
          CurPressure.inc(Reg, PrevMask, It->second, *MRI, *RFI);
          if (Info.Kind != RISCVRegPressure::TOTAL_KINDS)
            TouchedKinds |= static_cast<RegKindMask>(1u << Info.Kind);
        }
      }
    }
    if (It->second.none())
      LiveRegs.VirtRegs.erase(It);
  } else if (!LI.liveAt(SI)) {
    CurPressure.inc(Reg, It->second, LaneBitmask::getNone(), *MRI, *RFI);
    if (Info.Kind != RISCVRegPressure::TOTAL_KINDS)
      TouchedKinds |= static_cast<RegKindMask>(1u << Info.Kind);
    LiveRegs.VirtRegs.erase(It);
  }
}

void RISCVDownwardRPTracker::retirePhysUnit(MCRegUnit Unit, SlotIndex SI,
                                            RegKindMask &TouchedKinds) {
  auto [Kind, Idx] = RFI->getUnitInfo(Unit);
  if (Kind == RISCVRegPressure::TOTAL_KINDS)
    return;
  RegUnitBitmask Bit = RegUnitBitmask(1) << Idx;
  if (!(LiveRegs.PhysMasks[Kind] & Bit))
    return;
  const LiveRange &LR = LIS.getRegUnit(Unit);
  if (!LR.liveAt(SI)) {
    LiveRegs.PhysMasks[Kind] &= ~Bit;
    CurPressure.incPhysUnit(Kind, -1);
    TouchedKinds |= static_cast<RegKindMask>(1u << Kind);
  }
}

void RISCVDownwardRPTracker::retireDeadUses(const MachineInstr &MI) {
  assert(MRI && RFI && "call reset first");

  if (MI.isPHI() || MI.isDebugInstr())
    return;

  const TargetRegisterInfo *TRI = MRI->getTargetRegisterInfo();

  // Mirror early-clobber peak handling from RISCVUpwardRPTracker::recede().
  CollectedInstrDefs ECDefs =
      collectInstrDefs(MI, LIS, *MRI, *RFI, /*EarlyClobberOnly=*/true);
  if (ECDefs.HasECDefs)
    updateMaxPressure(computeOverlayDefsPeak(
        LiveRegs, CurPressure, /*BaseOverlay=*/nullptr, LiveRegs.PhysMasks,
        ECDefs.AllVirtDefs, ECDefs.AllPhysDefs, *MRI, *RFI,
        CheckCombinational));
  else
    updateMaxPressure(CurPressure);

  SlotIndex SI = LIS.getInstructionIndex(MI).getDeadSlot();
  assert(SI.isValid());
  RegKindMask TouchedKinds = 0;
  SmallSet<Register, 8> SeenVRegs;
  SmallSet<unsigned, 8> SeenUnits;

  forEachClobberedPhysUnit(
      MI, LiveRegs.PhysMasks, TRI, *RFI,
      [&](MCRegUnit Unit, RISCVRegPressure::RegKind, unsigned) {
        retirePhysUnit(Unit, SI, TouchedKinds);
      });

  for (const MachineOperand &MO : const_mi_bundle_ops(MI)) {
    if (!MO.isReg() || !MO.getReg() || !MO.isUse() || !MO.readsReg() ||
        MO.isInternalRead())
      continue;
    Register Reg = MO.getReg();
    if (Reg.isVirtual()) {
      if (SeenVRegs.insert(Reg).second)
        retireVirtReg(Reg, SI, TouchedKinds);
    } else {
      for (MCRegUnit Unit : TRI->regunits(Reg.asMCReg())) {
        if (SeenUnits.insert(static_cast<unsigned>(Unit)).second)
          retirePhysUnit(Unit, SI, TouchedKinds);
      }
    }
  }

  if (TouchedKinds != 0)
    RFI->evaluateAllocatability(LiveRegs, *MRI, CurPressure, TouchedKinds,
                                CheckCombinational);
}

void RISCVDownwardRPTracker::retireDeadDefs(const MachineInstr &MI,
                                            SlotIndex SI) {
  assert(MRI && RFI && "call reset first");
  if (MI.isDebugInstr())
    return;

  const TargetRegisterInfo *TRI = MRI->getTargetRegisterInfo();
  RegKindMask TouchedKinds = 0;
  SmallSet<Register, 8> SeenVRegs;
  SmallSet<unsigned, 8> SeenUnits;

  for (const MachineOperand &MO : const_mi_bundle_ops(MI)) {
    if (!MO.isReg() || !MO.getReg() || !MO.isDef())
      continue;
    Register Reg = MO.getReg();
    if (Reg.isVirtual()) {
      if (SeenVRegs.insert(Reg).second)
        retireVirtReg(Reg, SI, TouchedKinds);
    } else {
      for (MCRegUnit Unit : TRI->regunits(Reg.asMCReg())) {
        if (SeenUnits.insert(static_cast<unsigned>(Unit)).second)
          retirePhysUnit(Unit, SI, TouchedKinds);
      }
    }
  }

  if (TouchedKinds != 0)
    RFI->evaluateAllocatability(LiveRegs, *MRI, CurPressure, TouchedKinds,
                                CheckCombinational);
  updateMaxPressure(CurPressure);
}

void RISCVDownwardRPTracker::addDefs(const MachineInstr &MI) {
  assert(MRI && RFI && "call reset first");
  if (MI.isDebugInstr())
    return;

  const TargetRegisterInfo *TRI = MRI->getTargetRegisterInfo();
  RegKindMask TouchedKinds = 0;

  for (const MachineOperand &MO : const_mi_bundle_ops(MI)) {
    if (!MO.isReg() || !MO.getReg() || !MO.isDef())
      continue;
    Register Reg = MO.getReg();
    if (Reg.isVirtual()) {
      if (!LIS.hasInterval(Reg))
        continue;
      const RISCVRegClassAllocInfo &Info =
          RFI->getRCInfo(MRI->getRegClass(Reg));
      if (Info.Kind == RISCVRegPressure::TOTAL_KINDS || Info.NumValidRegs == 0)
        continue;
      LaneBitmask &LiveMask = LiveRegs.VirtRegs[Reg];
      LaneBitmask PrevMask = LiveMask;
      LiveMask |= getDefRegMask(MO, *MRI);
      CurPressure.inc(Reg, PrevMask, LiveMask, *MRI, *RFI);
      TouchedKinds |= static_cast<RegKindMask>(1u << Info.Kind);
    } else {
      for (MCRegUnit Unit : TRI->regunits(Reg.asMCReg())) {
        auto [Kind, Idx] = RFI->getUnitInfo(Unit);
        if (Kind == RISCVRegPressure::TOTAL_KINDS)
          continue;
        RegUnitBitmask Bit = RegUnitBitmask(1) << Idx;
        if (!(LiveRegs.PhysMasks[Kind] & Bit)) {
          LiveRegs.PhysMasks[Kind] |= Bit;
          CurPressure.incPhysUnit(Kind, 1);
          TouchedKinds |= static_cast<RegKindMask>(1u << Kind);
        }
      }
    }
  }

  if (TouchedKinds != 0)
    RFI->evaluateAllocatability(LiveRegs, *MRI, CurPressure, TouchedKinds,
                                CheckCombinational);
  updateMaxPressure(CurPressure);
}

bool RISCVDownwardRPTracker::reset(const MachineInstr &MI,
                                   MachineBasicBlock::const_iterator End,
                                   const RISCVRegFileInfo &ExtRFI,
                                   const LiveRegSet *LiveRegsCopy) {
  MBBEnd = MI.getParent()->end();
  assert((End == MBBEnd || End->getParent()->end() == MBBEnd) &&
         "end unrelated to MI block");
  RegionBegin = &MI;
  NextMI = &MI;
  NextMI = skipDebugInstructionsForward(NextMI, End);

  if (LiveRegsCopy) {
    RISCVRPTracker::reset(*MI.getMF(), *LiveRegsCopy, ExtRFI);
  } else {
    SlotIndex SI = NextMI != MBBEnd
                       ? LIS.getInstructionIndex(*NextMI)
                       : LIS.getSlotIndexes()->getMBBLastIdx(MI.getParent());
    RISCVRPTracker::reset(*MI.getMF(), SI, ExtRFI);
  }
  return NextMI != End;
}

bool RISCVDownwardRPTracker::advanceBeforeNext() {
  if (!LastTrackedMI.isValid())
    return NextMI == MBBEnd;
  assert(NextMI == MBBEnd || !NextMI->isDebugInstr());

  SlotIndex SI = NextMI == MBBEnd
                     ? LIS.getInstructionIndex(*LastTrackedMI).getDeadSlot()
                     : LIS.getInstructionIndex(*NextMI).getBaseIndex();
  assert(SI.isValid());
  retireDeadDefs(*LastTrackedMI, SI);
  LastTrackedMI = nullptr;
  return NextMI == MBBEnd;
}

void RISCVDownwardRPTracker::advanceToNext() {
  LastTrackedMI = NextMI++;
  NextMI = skipDebugInstructionsForward(NextMI, MBBEnd);
  retireDeadUses(*LastTrackedMI);
  addDefs(*LastTrackedMI);
}

bool RISCVDownwardRPTracker::advance() {
  if (NextMI == MBBEnd)
    return false;

  advanceBeforeNext();
  advanceToNext();
  return true;
}

bool RISCVDownwardRPTracker::advance(MachineBasicBlock::const_iterator End) {
  bool AnyAdvance = false;
  while (NextMI != End && advance())
    AnyAdvance = true;
  if (LastTrackedMI.isValid())
    advanceBeforeNext();
  return AnyAdvance;
}

bool RISCVDownwardRPTracker::advance(MachineBasicBlock::const_iterator Begin,
                                     MachineBasicBlock::const_iterator End,
                                     const RISCVRegFileInfo &ExtRFI,
                                     const LiveRegSet *LiveRegsCopy) {
  if (!reset(*Begin, End, ExtRFI, LiveRegsCopy))
    return false;
  return advance(End);
}

void RISCVDownwardRPTracker::advance(const MachineInstr &MI) {
  if (MI.isDebugInstr()) {
    LastTrackedMI = &MI;
    return;
  }
  retireDeadUses(MI);
  addDefs(MI);
  retireDeadDefs(MI, LIS.getInstructionIndex(MI).getDeadSlot());
  LastTrackedMI = &MI;
}

RISCVRPState RISCVDownwardRPTracker::bumpDownwardPressure(
    const MachineInstr *MI, const RISCVRegisterInfo *TRI,
    MachineBasicBlock::const_iterator CurrentPos) const {
  assert(MRI && RFI && "call reset first");
  if (!MI || MI->isDebugInstr() || !LIS.getSlotIndexes()->hasIndex(*MI))
    return {CurPressure, CurPressure};

  SlotIndex SlotIdx = LIS.getInstructionIndex(*MI).getRegSlot();
  const MachineBasicBlock *MBB = MI->getParent();

  MachineBasicBlock::const_iterator StartPos;
  if (CurrentPos.isValid())
    StartPos = CurrentPos;
  else if (LastTrackedMI.isValid())
    StartPos = std::next(LastTrackedMI);
  else if (RegionBegin.isValid() && RegionBegin->getParent() == MBB)
    StartPos = RegionBegin;
  else
    StartPos = MBB->begin();

  MachineBasicBlock::const_iterator IdxPos =
      skipDebugInstructionsForward(StartPos, MBB->end());
  SlotIndex CurrIdx = IdxPos == MBB->end()
                          ? LIS.getMBBEndIdx(MBB)
                          : LIS.getInstructionIndex(*IdxPos).getRegSlot();

  // 1) Check early-clobber peak before retiring dead uses.
  RISCVRegPressure Peak = CurPressure;
  CollectedInstrDefs ECDefs =
      collectInstrDefs(*MI, LIS, *MRI, *RFI, /*EarlyClobberOnly=*/true);
  if (ECDefs.HasECDefs)
    Peak = computeOverlayDefsPeak(
        LiveRegs, CurPressure, /*BaseOverlay=*/nullptr, LiveRegs.PhysMasks,
        ECDefs.AllVirtDefs, ECDefs.AllPhysDefs, *MRI, *RFI, CheckCombinational);

  // 2) Collect operands and adjust lane liveness using LIS.
  RegisterOperands RegOpers;
  RegOpers.collect(*MI, *TRI, *MRI, /*TrackLaneMasks=*/true,
                   /*IgnoreDead=*/false);
  RegOpers.adjustLaneLiveness(LIS, *MRI, SlotIdx);

  RISCVRegPressure TempPressure = CurPressure;
  VirtRegOverlayMap CurOverlay;
  std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> CurPhys =
      LiveRegs.PhysMasks;
  RegKindMask TouchedKinds = 0;

  auto GetCurVirtMask = [&](unsigned RegNum) -> LaneBitmask {
    auto OIt = CurOverlay.find(RegNum);
    if (OIt != CurOverlay.end())
      return OIt->second;
    auto It = LiveRegs.VirtRegs.find(RegNum);
    return It != LiveRegs.VirtRegs.end() ? It->second : LaneBitmask::getNone();
  };

  // Retire last uses (virtual & physical).
  for (const VRegMaskOrUnit &Use : RegOpers.Uses) {
    if (Use.VRegOrUnit.isVirtualReg()) {
      Register Reg = Use.VRegOrUnit.asVirtualReg();
      const RISCVRegClassAllocInfo &Info =
          RFI->getRCInfo(MRI->getRegClass(Reg));
      if (Info.Kind == RISCVRegPressure::TOTAL_KINDS || Info.NumValidRegs == 0)
        continue;
      LaneBitmask LastUseMask = getLastUsedLanes(Reg, SlotIdx);
      if (LastUseMask.none())
        continue;
      LastUseMask =
          findUseBetween(Reg, LastUseMask, CurrIdx, SlotIdx, *MRI, TRI, &LIS);
      if (LastUseMask.none())
        continue;

      LaneBitmask LiveMask = GetCurVirtMask(Reg);
      LaneBitmask NewMask = LiveMask & ~LastUseMask;
      if (NewMask != LiveMask) {
        TempPressure.inc(Reg, LiveMask, NewMask, *MRI, *RFI);
        CurOverlay[Reg] = NewMask;
        TouchedKinds |= static_cast<RegKindMask>(1u << Info.Kind);
      }
    } else {
      MCRegUnit Unit = Use.VRegOrUnit.asMCRegUnit();
      auto [Kind, Idx] = RFI->getUnitInfo(Unit);
      if (Kind == RISCVRegPressure::TOTAL_KINDS)
        continue;
      RegUnitBitmask Bit = RegUnitBitmask(1) << Idx;
      if (!(CurPhys[Kind] & Bit))
        continue;
      if (!isLastUsedPhysUnit(Unit, SlotIdx))
        continue;
      if (hasPhysUseBetween(Unit, CurrIdx, SlotIdx, *MRI, TRI, &LIS))
        continue;
      CurPhys[Kind] &= ~Bit;
      TempPressure.incPhysUnit(Kind, -1);
      TouchedKinds |= static_cast<RegKindMask>(1u << Kind);
    }
  }

  // Retire physical registers clobbered by a RegMask if they have no
  // intervening use and are dead after MI.
  SlotIndex DeadSlot = SlotIdx.getDeadSlot();
  forEachClobberedPhysUnit(
      *MI, CurPhys, TRI, *RFI,
      [&](MCRegUnit Unit, RISCVRegPressure::RegKind Kind, unsigned Idx) {
        if (hasPhysUseBetween(Unit, CurrIdx, SlotIdx, *MRI, TRI, &LIS))
          return;
        if (!LIS.getRegUnit(Unit).liveAt(DeadSlot)) {
          CurPhys[Kind] &= ~(RegUnitBitmask(1) << Idx);
          TempPressure.incPhysUnit(Kind, -1);
          TouchedKinds |= static_cast<RegKindMask>(1u << Kind);
        }
      });

  auto ApplyDefOps =
      [&](ArrayRef<VRegMaskOrUnit> DefOps, RISCVRegPressure &TargetRP,
          VirtRegOverlayMap &Overlay,
          std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> &Phys,
          RegKindMask &Touched) {
        for (const VRegMaskOrUnit &Def : DefOps) {
          if (Def.VRegOrUnit.isVirtualReg()) {
            Register Reg = Def.VRegOrUnit.asVirtualReg();
            if (!LIS.hasInterval(Reg))
              continue;
            const RISCVRegClassAllocInfo &Info =
                RFI->getRCInfo(MRI->getRegClass(Reg));
            if (Info.Kind == RISCVRegPressure::TOTAL_KINDS ||
                Info.NumValidRegs == 0)
              continue;
            auto OIt = Overlay.find(Reg);
            LaneBitmask LiveMask =
                OIt != Overlay.end() ? OIt->second : GetCurVirtMask(Reg);
            LaneBitmask NewMask = LiveMask | Def.LaneMask;
            if (NewMask != LiveMask) {
              TargetRP.inc(Reg, LiveMask, NewMask, *MRI, *RFI);
              Overlay[Reg] = NewMask;
              Touched |= static_cast<RegKindMask>(1u << Info.Kind);
            }
          } else {
            MCRegUnit Unit = Def.VRegOrUnit.asMCRegUnit();
            auto [Kind, Idx] = RFI->getUnitInfo(Unit);
            if (Kind == RISCVRegPressure::TOTAL_KINDS)
              continue;
            RegUnitBitmask Bit = RegUnitBitmask(1) << Idx;
            if (!(Phys[Kind] & Bit)) {
              Phys[Kind] |= Bit;
              TargetRP.incPhysUnit(Kind, 1);
              Touched |= static_cast<RegKindMask>(1u << Kind);
            }
          }
        }
      };

  // Generate liveness for live defs.
  ApplyDefOps(RegOpers.Defs, TempPressure, CurOverlay, CurPhys, TouchedKinds);

  if (TouchedKinds != 0)
    RFI->evaluateAllocatability(LiveRegs, *MRI, TempPressure, TouchedKinds,
                                CheckCombinational, &CurOverlay, &CurPhys);

  Peak = maxPerRegFile(Peak, TempPressure);

  // Account for dead defs in Peak (they require physical registers at MI even
  // though they die immediately afterward).
  if (!RegOpers.DeadDefs.empty()) {
    RISCVRegPressure DeadPeak = TempPressure;
    VirtRegOverlayMap DeadOverlay = CurOverlay;
    std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> DeadPhys =
        CurPhys;
    RegKindMask DeadTouched = 0;

    ApplyDefOps(RegOpers.DeadDefs, DeadPeak, DeadOverlay, DeadPhys,
                DeadTouched);
    if (DeadTouched != 0) {
      RFI->evaluateAllocatability(LiveRegs, *MRI, DeadPeak, DeadTouched,
                                  CheckCombinational, &DeadOverlay, &DeadPhys);
      Peak = maxPerRegFile(Peak, DeadPeak);
    }
  }

  return {TempPressure, Peak};
}

//===----------------------------------------------------------------------===//
// RISCVRegPressurePrinter Pass
//===----------------------------------------------------------------------===//

static MCRegister getPhysRegForKindIdx(RISCVRegPressure::RegKind Kind,
                                       unsigned Idx) {
  switch (Kind) {
  case RISCVRegPressure::GPR:
    return RISCV::X0 + Idx;
  case RISCVRegPressure::FPR:
    return RISCV::F0_D + Idx;
  case RISCVRegPressure::VR:
    return RISCV::V0 + Idx;
  case RISCVRegPressure::MR:
    return RISCV::M0 + Idx;
  default:
    llvm_unreachable("Unexpected RegKind");
  }
}

static Printable printLiveRegSet(const RISCVRPTracker::LiveRegSet &LiveRegs,
                                 const MachineRegisterInfo &MRI) {
  return Printable([&LiveRegs, &MRI](raw_ostream &OS) {
    const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
    for (unsigned I = 0, E = MRI.getNumVirtRegs(); I != E; ++I) {
      Register Reg = Register::index2VirtReg(I);
      auto It = LiveRegs.VirtRegs.find(Reg);
      if (It != LiveRegs.VirtRegs.end() && It->second.any())
        OS << ' ' << printReg(Reg, TRI) << ':' << PrintLaneMask(It->second);
    }
    for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K) {
      RegUnitBitmask PM = LiveRegs.PhysMasks[K];
      while (PM) {
        unsigned Idx = llvm::countr_zero(PM);
        MCRegister Phys = getPhysRegForKindIdx(
            static_cast<RISCVRegPressure::RegKind>(K), Idx);
        OS << ' ' << printReg(Phys, TRI);
        PM &= PM - 1;
      }
    }
    OS << '\n';
  });
}

static Printable reportRISCVMismatch(const RISCVRPTracker::LiveRegSet &LISLR,
                                     const RISCVRPTracker::LiveRegSet &Tracked,
                                     const TargetRegisterInfo *TRI,
                                     StringRef Pfx = "  ") {
  return Printable([&LISLR, &Tracked, TRI, Pfx](raw_ostream &OS) {
    for (const auto &P : Tracked.VirtRegs) {
      auto I = LISLR.VirtRegs.find(P.first);
      if (I == LISLR.VirtRegs.end()) {
        OS << Pfx << printReg(P.first, TRI) << ":L" << PrintLaneMask(P.second)
           << " isn't found in LIS reported set\n";
      } else if (I->second != P.second) {
        OS << Pfx << printReg(P.first, TRI)
           << " masks doesn't match: LIS reported " << PrintLaneMask(I->second)
           << ", tracked " << PrintLaneMask(P.second) << '\n';
      }
    }
    for (const auto &P : LISLR.VirtRegs) {
      if (!Tracked.VirtRegs.count(P.first))
        OS << Pfx << printReg(P.first, TRI) << ":L" << PrintLaneMask(P.second)
           << " isn't found in tracked set\n";
    }
    for (unsigned K = 0; K < RISCVRegPressure::TOTAL_KINDS; ++K) {
      RegUnitBitmask Diff = LISLR.PhysMasks[K] ^ Tracked.PhysMasks[K];
      while (Diff) {
        unsigned Idx = llvm::countr_zero(Diff);
        MCRegister Phys = getPhysRegForKindIdx(
            static_cast<RISCVRegPressure::RegKind>(K), Idx);
        if (LISLR.PhysMasks[K] & (RegUnitBitmask(1) << Idx))
          OS << Pfx << printReg(Phys, TRI) << " isn't found in tracked set\n";
        else
          OS << Pfx << printReg(Phys, TRI)
             << " isn't found in LIS reported set\n";
        Diff &= Diff - 1;
      }
    }
  });
}

char RISCVRegPressurePrinter::ID = 0;
char &llvm::RISCVRegPressurePrinterID = RISCVRegPressurePrinter::ID;

INITIALIZE_PASS_BEGIN(RISCVRegPressurePrinter, "riscv-print-rp",
                      "RISC-V Register Pressure Printer", true, true)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_END(RISCVRegPressurePrinter, "riscv-print-rp",
                    "RISC-V Register Pressure Printer", true, true)

static LaneBitmask
getRegLiveThroughMask(const MachineRegisterInfo &MRI, const LiveIntervals &LIS,
                      Register Reg, SlotIndex Begin, SlotIndex End,
                      LaneBitmask Mask = LaneBitmask::getAll()) {
  auto IsInOneSegment = [Begin, End](const LiveRange &LR) -> bool {
    const auto *Segment = LR.getSegmentContaining(Begin);
    return Segment && Segment->contains(End);
  };

  LaneBitmask LiveThroughMask;
  const LiveInterval &LI = LIS.getInterval(Reg);
  if (LI.hasSubRanges()) {
    for (const auto &SR : LI.subranges()) {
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

bool RISCVRegPressurePrinter::runOnMachineFunction(MachineFunction &MF) {
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
  LiveIntervals &LIS = getAnalysis<LiveIntervalsWrapperPass>().getLIS();
  const auto &CLOpts = MF.getSubtarget<RISCVSubtarget>().getCLOpts();
  const bool UseDownwardTracker = CLOpts.print_rp_downward;
  const bool CheckCombinational = CLOpts.rp_check_combinational_alloc;

  RISCVRegFileInfo RFI;
  RFI.init(MF);

  raw_ostream &OS = dbgs();
  constexpr StringLiteral Pfx = "  ";

  OS << "---\nname: " << MF.getName() << "\nbody:             |\n";

  auto PrintRP = [&](const RISCVRegPressure &RP) {
    return Printable([&RP, Pfx](raw_ostream &OS) {
      using RK = RISCVRegPressure;
      OS << Pfx
         << format("  %-4u %-4u %-4u %-4u %-4u %-4u", RP.getNumRegs(RK::GPR),
                   RP.getNumRegs(RK::FPR), RP.getNumRegs(RK::VR),
                   RP.getTuplesWeight(RK::VR), RP.getTotalFixedConflicts(),
                   RP.getTotalAllocDeficit());
    });
  };

  auto ReportLISMismatchIfAny = [&](const RISCVRPTracker::LiveRegSet &TrackedLR,
                                    const RISCVRPTracker::LiveRegSet &LISLR) {
    if (LISLR != TrackedLR) {
      OS << Pfx << "  mis LIS: " << printLiveRegSet(LISLR, MRI)
         << reportRISCVMismatch(LISLR, TrackedLR, TRI, "      ");
    }
  };

  SmallVector<std::pair<RISCVRegPressure, RISCVRegPressure>, 16> RP;

  for (MachineBasicBlock &MBB : MF) {
    RP.clear();
    RP.reserve(MBB.size());

    OS << Pfx;
    MBB.printName(OS);
    OS << ":\n";

    SlotIndex MBBStartSlot = LIS.getSlotIndexes()->getMBBStartIdx(&MBB);
    SlotIndex MBBLastSlot = LIS.getSlotIndexes()->getMBBLastIdx(&MBB);

    RISCVRPTracker::LiveRegSet LiveIn, LiveOut;
    RISCVRegPressure RPAtMBBEnd;

    if (UseDownwardTracker) {
      if (MBB.empty()) {
        LiveIn = LiveOut = getRISCVLiveRegs(MBBStartSlot, LIS, MRI, RFI);
        RPAtMBBEnd = getRISCVRegPressure(MRI, LiveIn, RFI, CheckCombinational);
      } else {
        RISCVDownwardRPTracker RPT(LIS);
        RPT.setCheckCombinational(CheckCombinational);
        RPT.reset(MBB.front(), MBB.end(), RFI);

        LiveIn = RPT.getLiveRegs();

        while (!RPT.advanceBeforeNext()) {
          RISCVRegPressure RPBeforeMI = RPT.getPressure();
          RPT.resetMaxPressure();
          RPT.advanceToNext();
          RP.emplace_back(RPBeforeMI, RPT.getMaxPressure());
        }

        LiveOut = RPT.getLiveRegs();
        RPAtMBBEnd = RPT.getPressure();
      }
    } else {
      RISCVUpwardRPTracker RPT(LIS);
      RPT.setCheckCombinational(CheckCombinational);
      RPT.reset(MF, MBBLastSlot, RFI);

      LiveOut = RPT.getLiveRegs();
      RPAtMBBEnd = RPT.getPressure();

      for (MachineInstr &MI : reverse(MBB)) {
        RPT.resetMaxPressure();
        RPT.recede(MI);
        if (!MI.isDebugInstr())
          RP.emplace_back(RPT.getPressure(), RPT.getMaxPressure());
      }

      LiveIn = RPT.getLiveRegs();
    }

    OS << Pfx << "  Live-in: " << printLiveRegSet(LiveIn, MRI);
    if (!UseDownwardTracker)
      ReportLISMismatchIfAny(LiveIn,
                             getRISCVLiveRegs(MBBStartSlot, LIS, MRI, RFI));

    OS << Pfx << "  GPR  FPR  VR   VWT  FCNF ADEF\n";
    int I = 0;
    for (MachineInstr &MI : MBB) {
      if (!MI.isDebugInstr()) {
        auto &[RPBeforeInstr, RPAtInstr] =
            RP[UseDownwardTracker ? I : (RP.size() - 1 - I)];
        ++I;
        OS << PrintRP(RPBeforeInstr) << '\n' << PrintRP(RPAtInstr) << "  ";
      } else {
        OS << Pfx << "                                ";
      }
      MI.print(OS);
    }
    OS << PrintRP(RPAtMBBEnd) << '\n';

    OS << Pfx << "  Live-out:" << printLiveRegSet(LiveOut, MRI);
    if (UseDownwardTracker)
      ReportLISMismatchIfAny(LiveOut,
                             getRISCVLiveRegs(MBBLastSlot, LIS, MRI, RFI));

    RISCVRPTracker::LiveRegSet LiveThrough;
    for (auto [Reg, Mask] : LiveIn.VirtRegs) {
      LaneBitmask MaskIntersection = Mask & LiveOut.VirtRegs.lookup(Reg);
      if (MaskIntersection.any()) {
        LaneBitmask LTMask =
            getRegLiveThroughMask(MRI, LIS, Register(Reg), MBBStartSlot,
                                  MBBLastSlot, MaskIntersection);
        if (LTMask.any())
          LiveThrough.VirtRegs[Reg] = LTMask;
      }
    }
    for (unsigned U = 0, EU = TRI->getNumRegUnits(); U != EU; ++U) {
      MCRegUnit Unit = static_cast<MCRegUnit>(U);
      auto [Kind, Idx] = RFI.getUnitInfo(Unit);
      if (Kind == RISCVRegPressure::TOTAL_KINDS)
        continue;
      RegUnitBitmask Bit = RegUnitBitmask(1) << Idx;
      if ((LiveIn.PhysMasks[Kind] & LiveOut.PhysMasks[Kind] & Bit) == 0)
        continue;
      const LiveRange &LR = LIS.getRegUnit(Unit);
      const LiveRange::Segment *Seg = LR.getSegmentContaining(MBBStartSlot);
      if (Seg && Seg->contains(MBBLastSlot))
        LiveThrough.PhysMasks[Kind] |= Bit;
    }
    OS << Pfx << "  Live-thr:" << printLiveRegSet(LiveThrough, MRI);
    OS << PrintRP(
              getRISCVRegPressure(MRI, LiveThrough, RFI, CheckCombinational))
       << '\n';
  }
  OS << "...\n";
  return false;
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
LLVM_DUMP_METHOD void llvm::dumpMaxRISCVRegPressure(
    MachineFunction &MF, RISCVRegPressure::RegKind Kind, LiveIntervals &LIS,
    const MachineLoopInfo *MLI, const RISCVRegFileInfo *ExtRFI) {
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
  RISCVRegFileInfo LocalRFI;
  const RISCVRegFileInfo *RFI = ExtRFI;
  if (!RFI || !RFI->isInitialized()) {
    LocalRFI.init(MF);
    RFI = &LocalRFI;
  }

  auto &OS = dbgs();
  const char *RegName = RISCVRegPressure::getName(Kind);

  unsigned MaxNumRegs = 0;
  const MachineInstr *MaxPressureMI = nullptr;
  RISCVUpwardRPTracker RPT(LIS);
  for (const MachineBasicBlock &MBB : MF) {
    if (MBB.empty())
      continue;
    RPT.reset(MF, LIS.getSlotIndexes()->getMBBEndIdx(&MBB).getPrevSlot(), *RFI);
    for (const MachineInstr &MI : reverse(MBB)) {
      if (MI.isDebugInstr())
        continue;
      RPT.resetMaxPressure();
      RPT.recede(MI);
      unsigned InstrMax = RPT.getMaxPressure().getNumRegs(Kind);
      if (InstrMax > MaxNumRegs) {
        MaxNumRegs = InstrMax;
        MaxPressureMI = &MI;
      }
    }
  }

  if (!MaxPressureMI) {
    OS << "\n*** No " << RegName << " pressure in " << MF.getName() << " ***\n";
    return;
  }

  SlotIndex MISlot = LIS.getInstructionIndex(*MaxPressureMI);
  SlotIndex ECSlot = MISlot.getRegSlot(true);
  SlotIndex RSlot = MISlot.getRegSlot(false);
  auto ECLiveSet = getRISCVLiveRegs(ECSlot, LIS, MRI, *RFI, Kind);
  auto RLiveSet = getRISCVLiveRegs(RSlot, LIS, MRI, *RFI, Kind);
  unsigned ECNumRegs =
      getRISCVRegPressure(MRI, ECLiveSet, *RFI).getNumRegs(Kind);
  unsigned RNumRegs = getRISCVRegPressure(MRI, RLiveSet, *RFI).getNumRegs(Kind);
  auto *LiveSet = ECNumRegs > RNumRegs ? &ECLiveSet : &RLiveSet;
  SlotIndex MaxPressureSlot = ECNumRegs > RNumRegs ? ECSlot : RSlot;

  auto printLoc = [&](const MachineBasicBlock *MBB, SlotIndex SI) {
    return Printable([&, MBB, SI](raw_ostream &OS) {
      OS << SI << ':' << printMBBReference(*MBB);
      if (MLI)
        if (const MachineLoop *ML = MLI->getLoopFor(MBB))
          OS << " (LoopHdr " << printMBBReference(*ML->getHeader())
             << ", Depth " << ML->getLoopDepth() << ")";
    });
  };

  OS << "\n*** Register pressure info (" << RegName << "s) for " << MF.getName()
     << " ***\n";
  OS << "Max pressure is " << MaxNumRegs << ' ' << RegName << "s at "
     << printLoc(MaxPressureMI->getParent(), MaxPressureSlot) << ": "
     << *MaxPressureMI;

  for (auto [RegNum, LaneMask] : LiveSet->VirtRegs) {
    Register Reg(RegNum);
    RISCVRegPressure RP;
    RP.inc(Reg, LaneBitmask::getNone(), LaneMask, MRI, *RFI);
    OS << "  " << printReg(Reg, TRI) << ':'
       << TRI->getRegClassName(MRI.getRegClass(Reg)) << ", LiveMask "
       << PrintLaneMask(LaneMask) << " (" << RP.getNumRegs(Kind) << ' '
       << RegName << "s)\n";
  }
  RegUnitBitmask PM = LiveSet->PhysMasks[Kind];
  while (PM) {
    unsigned Idx = llvm::countr_zero(PM);
    MCRegister Phys = getPhysRegForKindIdx(Kind, Idx);
    OS << "  " << printReg(Phys, TRI) << " (fixed physical " << RegName
       << ")\n";
    PM &= PM - 1;
  }
}
#endif
