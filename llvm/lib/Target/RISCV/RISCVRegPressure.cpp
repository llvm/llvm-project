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
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/Support/Debug.h"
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
