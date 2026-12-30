//===- RISCVRegPressure.h - RISC-V Register Pressure Model ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file defines the RISCVRegPressure representation, RISCVRegFileInfo
/// metadata table, and 32-bit bitmask combinational allocatability solver for
/// RISC-V, modeling:
///   - Per-register-file tracking (GPR, FPR, VR, MR)
///   - LaneBitmask subregister liveness tracking for tuples (VRM2/4/8, VRN*M*,
///     GPRPair)
///   - Physical register unit tracking (e.g. $v0 mask conflicts, ABI physregs)
///   - Fixed / singleton register conflict detection (e.g. VMV0, GPRX1, MR0)
///   - Exact 32-bit bitmask combinational allocatability checking (alignment,
///     contiguity, NoV0/subset classes, reserved registers, and partial
///     subregister liveness)
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVREGPRESSURE_H
#define LLVM_LIB_TARGET_RISCV_RISCVREGPRESSURE_H

#include "RISCVRegisterInfo.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <utility>

namespace llvm {

class MachineFunction;
class MachineLoopInfo;
class MachineRegisterInfo;
class RISCVRegFileInfo;
class raw_ostream;
class SlotIndex;

/// 32-bit physical register unit bitmask within a single RISC-V register file.
using RegUnitBitmask = uint32_t;

/// Relative physical unit bitmask within a register tuple (up to LMUL=8 / NF=8,
/// where bit k indicates physical unit StartIdx + k is live).
using TupleRelMask = uint8_t;

/// Bitmask selecting a subset of RISCVRegPressure::RegKind register files.
using RegKindMask = uint8_t;

/// Stack-allocated virtual-register liveness overlay used for zero-copy
/// peak and speculative pressure evaluation.
using VirtRegOverlayMap = SmallDenseMap<unsigned, LaneBitmask, 8>;

/// Tracks RISC-V register pressure across all allocatable register files
/// (GPR, FPR, VR, MR), including active register units, tuple weights,
/// fixed-register conflicts, and combinational allocatability deficits.
struct RISCVRegPressure {
  enum RegKind : unsigned { GPR = 0, FPR = 1, VR = 2, MR = 3, TOTAL_KINDS = 4 };

  static constexpr RegKindMask AllRegKindsMask = (1u << TOTAL_KINDS) - 1;
  static constexpr unsigned MaxRegFileUnits = 32;
  static constexpr unsigned MaxMRUnits = 8;
  static constexpr unsigned MaxVRTupleRegs = 8;

  static_assert(MaxRegFileUnits <= std::numeric_limits<RegUnitBitmask>::digits,
                "RegUnitBitmask too narrow for RISC-V register files");
  static_assert(MaxVRTupleRegs <= std::numeric_limits<TupleRelMask>::digits,
                "TupleRelMask too narrow for maximum RVV tuple width");
  static_assert(TOTAL_KINDS <= std::numeric_limits<RegKindMask>::digits,
                "RegKindMask too narrow for RegKind");

  static constexpr const char *getName(RegKind Kind) {
    constexpr const char *Names[] = {"GPR", "FPR", "VR", "MR"};
    assert(Kind < TOTAL_KINDS);
    return Names[Kind];
  }

  RISCVRegPressure() = default;

  void clear() {
    Regs.fill(0);
    TuplesWeight.fill(0);
    FixedConflicts.fill(0);
    AllocDeficit.fill(0);
  }

  unsigned getNumRegs(RegKind Kind) const {
    assert(Kind < TOTAL_KINDS);
    return Regs[Kind];
  }

  unsigned getTuplesWeight(RegKind Kind) const {
    assert(Kind < TOTAL_KINDS);
    return TuplesWeight[Kind];
  }

  unsigned getTotalTuplesWeight() const {
    return TuplesWeight[GPR] + TuplesWeight[FPR] + TuplesWeight[VR] +
           TuplesWeight[MR];
  }

  unsigned getFixedConflicts(RegKind Kind) const {
    assert(Kind < TOTAL_KINDS);
    return FixedConflicts[Kind];
  }

  void setFixedConflicts(RegKind Kind, unsigned Val) {
    assert(Kind < TOTAL_KINDS);
    FixedConflicts[Kind] = Val;
  }

  unsigned getTotalFixedConflicts() const {
    return FixedConflicts[GPR] + FixedConflicts[FPR] + FixedConflicts[VR] +
           FixedConflicts[MR];
  }

  bool hasFixedConflict() const { return getTotalFixedConflicts() > 0; }

  unsigned getAllocDeficit(RegKind Kind) const {
    assert(Kind < TOTAL_KINDS);
    return AllocDeficit[Kind];
  }

  void setAllocDeficit(RegKind Kind, unsigned Val) {
    assert(Kind < TOTAL_KINDS);
    AllocDeficit[Kind] = Val;
  }

  unsigned getTotalAllocDeficit() const {
    return AllocDeficit[GPR] + AllocDeficit[FPR] + AllocDeficit[VR] +
           AllocDeficit[MR];
  }

  bool hasAllocDeficit() const { return getTotalAllocDeficit() > 0; }
  bool hasSpillRisk() const { return hasFixedConflict() || hasAllocDeficit(); }

  void inc(Register Reg, LaneBitmask PrevMask, LaneBitmask NewMask,
           const MachineRegisterInfo &MRI, const RISCVRegFileInfo &RFI);

  void incPhysUnit(RegKind Kind, int Delta) {
    assert(Kind < TOTAL_KINDS);
    assert(Delta >= 0 || Regs[Kind] >= static_cast<unsigned>(-Delta));
    Regs[Kind] += Delta;
  }

  bool operator==(const RISCVRegPressure &O) const {
    return Regs == O.Regs && TuplesWeight == O.TuplesWeight &&
           FixedConflicts == O.FixedConflicts && AllocDeficit == O.AllocDeficit;
  }

  bool operator!=(const RISCVRegPressure &O) const { return !(*this == O); }

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  LLVM_DUMP_METHOD void dump() const;
#endif

  static RegKind getRegKind(const TargetRegisterClass *RC,
                            const RISCVRegisterInfo *TRI);

private:
  /// Active physical/virtual register unit counts per register file.
  std::array<unsigned, TOTAL_KINDS> Regs = {};

  /// Sum of full tuple weights for all partially or fully live tuple vregs.
  std::array<unsigned, TOTAL_KINDS> TuplesWeight = {};

  /// Excess pinned demands on fixed physical register units per register file.
  std::array<unsigned, TOTAL_KINDS> FixedConflicts = {};

  /// Unallocatable unit deficit per register file from combinational
  /// allocatability analysis (fixed conflicts, raw overflow, alignment,
  /// contiguity, and subset constraints).
  std::array<unsigned, TOTAL_KINDS> AllocDeficit = {};

  friend RISCVRegPressure maxPerRegFile(const RISCVRegPressure &P1,
                                        const RISCVRegPressure &P2);
};

/// Returns the component-wise maximum of \p P1 and \p P2 for each register
/// file (units, tuple weights, fixed conflicts, and allocatability deficits).
inline RISCVRegPressure maxPerRegFile(const RISCVRegPressure &P1,
                                      const RISCVRegPressure &P2) {
  RISCVRegPressure Res;
  for (unsigned I = 0; I < RISCVRegPressure::TOTAL_KINDS; ++I) {
    Res.Regs[I] = std::max(P1.Regs[I], P2.Regs[I]);
    Res.TuplesWeight[I] = std::max(P1.TuplesWeight[I], P2.TuplesWeight[I]);
    Res.FixedConflicts[I] =
        std::max(P1.FixedConflicts[I], P2.FixedConflicts[I]);
    Res.AllocDeficit[I] = std::max(P1.AllocDeficit[I], P2.AllocDeficit[I]);
  }
  return Res;
}

/// Pair of resulting pressure after an instruction and peak pressure at the
/// instruction (accounting for early-clobber defs and dead defs).
struct RISCVRPState {
  RISCVRegPressure Cur;
  RISCVRegPressure Peak;
};

/// Live register set at a program point, tracking both virtual registers (with
/// precise LaneBitmasks) and allocatable physical register units (32-bit masks
/// per register file).
struct RISCVLiveRegSet {
  DenseMap<unsigned, LaneBitmask> VirtRegs;
  std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> PhysMasks = {};
};

bool operator==(const RISCVLiveRegSet &S1, const RISCVLiveRegSet &S2);

inline bool operator!=(const RISCVLiveRegSet &S1, const RISCVLiveRegSet &S2) {
  return !(S1 == S2);
}

/// Per-register-class cached metadata for fast O(1) pressure updates and
/// bitmask combinational allocatability checks.
struct RISCVRegClassAllocInfo {
  RISCVRegPressure::RegKind Kind = RISCVRegPressure::TOTAL_KINDS;
  RegUnitBitmask ValidStartMask = 0;
  uint16_t RegWeight = 0;
  uint8_t NumValidRegs = 0;
  uint8_t SingletonIdx = 0;
  bool IsTuple = false;
  bool IsFullFile = false;
};

/// Per-function cached register file layout, allocatable register masks,
/// register class allocatability info, and combinational allocatability solver.
class RISCVRegFileInfo {
  struct RegUnitInfo {
    uint8_t Kind = static_cast<uint8_t>(RISCVRegPressure::TOTAL_KINDS);
    uint8_t UnitIdx = 0;
  };

  std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> AllocatableMask =
      {};
  std::array<unsigned, RISCVRegPressure::TOTAL_KINDS> AllocatableLimit = {};
  SmallVector<RISCVRegClassAllocInfo, 0> RCInfo;
  /// Maps MCRegUnit -> (RegKind, UnitIdx in [0..MaxRegFileUnits-1]).
  /// Untracked/reserved units map to (TOTAL_KINDS, 0).
  SmallVector<RegUnitInfo, 0> RegUnitMap;
  std::array<LaneBitmask, RISCVRegPressure::MaxVRTupleRegs> SubVrm1Masks = {};
  LaneBitmask SubGprEvenMask;
  LaneBitmask SubGprOddMask;
  bool Initialized = false;

public:
  void init(const MachineFunction &MF, const RegisterClassInfo *RCI = nullptr);

  bool isInitialized() const { return Initialized; }

  const RISCVRegClassAllocInfo &getRCInfo(const TargetRegisterClass *RC) const {
    assert(Initialized && "RISCVRegFileInfo not initialized");
    assert(RC && RC->getID() < RCInfo.size());
    return RCInfo[RC->getID()];
  }

  std::pair<RISCVRegPressure::RegKind, unsigned>
  getUnitInfo(MCRegUnit Unit) const {
    assert(Initialized && "RISCVRegFileInfo not initialized");
    unsigned Idx = static_cast<unsigned>(Unit);
    if (Idx >= RegUnitMap.size())
      return {RISCVRegPressure::TOTAL_KINDS, 0};
    return {static_cast<RISCVRegPressure::RegKind>(RegUnitMap[Idx].Kind),
            RegUnitMap[Idx].UnitIdx};
  }

  unsigned getAllocatableLimit(RISCVRegPressure::RegKind Kind) const {
    assert(Kind < RISCVRegPressure::TOTAL_KINDS);
    return AllocatableLimit[Kind];
  }

  RegUnitBitmask getAllocatableMask(RISCVRegPressure::RegKind Kind) const {
    assert(Kind < RISCVRegPressure::TOTAL_KINDS);
    return AllocatableMask[Kind];
  }

  /// Returns the relative physical unit bitmask within a candidate register of
  /// \p Kind / \p IsTuple that is live according to \p Mask.
  TupleRelMask getRelMask(RISCVRegPressure::RegKind Kind, bool IsTuple,
                          LaneBitmask Mask) const;

  TupleRelMask getRelMask(const RISCVRegClassAllocInfo &Info,
                          LaneBitmask Mask) const {
    return getRelMask(Info.Kind, Info.IsTuple, Mask);
  }

  /// Evaluates fixed-register conflicts and combinational allocatability
  /// deficits for the register files selected in \p KindMask and stores the
  /// results into \p RP.
  ///
  /// When \p VirtOverlay or \p PhysOverride are non-null, they override entries
  /// in \p LiveRegs without copying \p LiveRegs.VirtRegs.
  void evaluateAllocatability(
      const RISCVLiveRegSet &LiveRegs, const MachineRegisterInfo &MRI,
      RISCVRegPressure &RP,
      RegKindMask KindMask = RISCVRegPressure::AllRegKindsMask,
      bool CheckCombinational = true,
      const VirtRegOverlayMap *VirtOverlay = nullptr,
      const std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS>
          *PhysOverride = nullptr) const;
};

//===----------------------------------------------------------------------===//
// RISCVRPTracker
//===----------------------------------------------------------------------===//

class RISCVRPTracker {
public:
  using LiveRegSet = RISCVLiveRegSet;

protected:
  LiveIntervals &LIS;
  LiveRegSet LiveRegs;
  RISCVRegPressure CurPressure, MaxPressure;
  MachineBasicBlock::const_iterator LastTrackedMI;
  const MachineRegisterInfo *MRI = nullptr;
  const RISCVRegFileInfo *RFI = nullptr;
  bool CheckCombinational = true;

  explicit RISCVRPTracker(LiveIntervals &LIS) : LIS(LIS) {}

  void updateMaxPressure(const RISCVRegPressure &RP) {
    MaxPressure = maxPerRegFile(MaxPressure, RP);
  }

  LaneBitmask getLastUsedLanes(Register Reg, SlotIndex Pos) const;
  bool isLastUsedPhysUnit(MCRegUnit Unit, SlotIndex Pos) const;

public:
  /// Resets tracker at the specified slot index \p SI.
  void reset(const MachineFunction &MF, SlotIndex SI,
             const RISCVRegFileInfo &ExtRFI);

  /// Resets tracker with the provided \p LiveRegs.
  void reset(const MachineFunction &MF, const LiveRegSet &LiveRegs,
             const RISCVRegFileInfo &ExtRFI);

  void setCheckCombinational(bool Enable) { CheckCombinational = Enable; }

  const LiveRegSet &getLiveRegs() const { return LiveRegs; }
  const RISCVRegPressure &getMaxPressure() const { return MaxPressure; }
  void resetMaxPressure() { MaxPressure = CurPressure; }
  RISCVRegPressure getPressure() const { return CurPressure; }
  LiveRegSet moveLiveRegs() { return std::move(LiveRegs); }
};

//===----------------------------------------------------------------------===//
// RISCVUpwardRPTracker
//===----------------------------------------------------------------------===//

class RISCVUpwardRPTracker : public RISCVRPTracker {
public:
  explicit RISCVUpwardRPTracker(LiveIntervals &LIS) : RISCVRPTracker(LIS) {}

  using RISCVRPTracker::reset;

  /// Move to the state of RP just before \p MI.
  void recede(const MachineInstr &MI);

  /// Speculatively computes the resulting and peak pressure if \p MI were
  /// bottom-scheduled next, without mutating this tracker or cloning LiveRegs.
  RISCVRPState bumpUpwardPressure(const MachineInstr &MI) const;
};

//===----------------------------------------------------------------------===//
// RISCVDownwardRPTracker
//===----------------------------------------------------------------------===//

/// Downward RP tracker advancing down the instruction stream.
class RISCVDownwardRPTracker : public RISCVRPTracker {
  MachineBasicBlock::const_iterator RegionBegin;
  MachineBasicBlock::const_iterator NextMI;
  MachineBasicBlock::const_iterator MBBEnd;

  void retireVirtReg(Register Reg, SlotIndex SI, RegKindMask &TouchedKinds);
  void retirePhysUnit(MCRegUnit Unit, SlotIndex SI, RegKindMask &TouchedKinds);
  void retireDeadUses(const MachineInstr &MI);
  void retireDeadDefs(const MachineInstr &MI, SlotIndex SI);
  void addDefs(const MachineInstr &MI);

public:
  explicit RISCVDownwardRPTracker(LiveIntervals &LIS) : RISCVRPTracker(LIS) {}

  using RISCVRPTracker::reset;

  void setRegionBegin(MachineBasicBlock::const_iterator Begin) {
    RegionBegin = Begin;
  }

  MachineBasicBlock::const_iterator getNext() const { return NextMI; }

  RISCVRegPressure moveMaxPressure() {
    RISCVRegPressure Res = MaxPressure;
    MaxPressure.clear();
    return Res;
  }

  bool reset(const MachineInstr &MI, MachineBasicBlock::const_iterator End,
             const RISCVRegFileInfo &ExtRFI,
             const LiveRegSet *LiveRegsCopy = nullptr);

  bool advanceBeforeNext();
  void advanceToNext();
  bool advance();
  bool advance(MachineBasicBlock::const_iterator End);
  bool advance(MachineBasicBlock::const_iterator Begin,
               MachineBasicBlock::const_iterator End,
               const RISCVRegFileInfo &ExtRFI,
               const LiveRegSet *LiveRegsCopy = nullptr);

  /// Manually advances to the state after \p MI (used by Pre-RA scheduling).
  void advance(const MachineInstr &MI);

  /// Speculatively computes the resulting and peak pressure if \p MI were
  /// top-scheduled next, without mutating this tracker or cloning LiveRegs.
  RISCVRPState
  bumpDownwardPressure(const MachineInstr *MI, const RISCVRegisterInfo *TRI,
                       MachineBasicBlock::const_iterator CurrentPos =
                           MachineBasicBlock::const_iterator()) const;
};

//===----------------------------------------------------------------------===//
// Liveness & Pressure Query Helpers / Printer Pass
//===----------------------------------------------------------------------===//

LaneBitmask
getRISCVLiveLaneMask(const LiveInterval &LI, SlotIndex SI,
                     const MachineRegisterInfo &MRI,
                     LaneBitmask LaneMaskFilter = LaneBitmask::getAll());

RISCVLiveRegSet getRISCVLiveRegs(
    SlotIndex SI, LiveIntervals &LIS, const MachineRegisterInfo &MRI,
    const RISCVRegFileInfo &RFI,
    RISCVRegPressure::RegKind RegKind = RISCVRegPressure::TOTAL_KINDS);

/// Computes a batch map MachineInstr* -> LiveRegSet (virtual + physical) for
/// all instructions in \p Instrs, either before (\p After == false) or after
/// (\p After == true) each instruction.
DenseMap<MachineInstr *, RISCVLiveRegSet>
getRISCVLiveRegMap(ArrayRef<MachineInstr *> Instrs, bool After,
                   LiveIntervals &LIS, const RISCVRegFileInfo &RFI);

inline RISCVLiveRegSet getRISCVLiveRegsAfter(const MachineInstr &MI,
                                             LiveIntervals &LIS,
                                             const RISCVRegFileInfo &RFI) {
  return getRISCVLiveRegs(LIS.getInstructionIndex(MI).getDeadSlot(), LIS,
                          MI.getMF()->getRegInfo(), RFI);
}

inline RISCVLiveRegSet getRISCVLiveRegsBefore(const MachineInstr &MI,
                                              LiveIntervals &LIS,
                                              const RISCVRegFileInfo &RFI) {
  return getRISCVLiveRegs(LIS.getInstructionIndex(MI).getBaseIndex(), LIS,
                          MI.getMF()->getRegInfo(), RFI);
}

RISCVRegPressure getRISCVRegPressure(const MachineRegisterInfo &MRI,
                                     const RISCVLiveRegSet &LiveRegs,
                                     const RISCVRegFileInfo &RFI,
                                     bool CheckCombinational = true);

Printable print(const RISCVRegPressure &RP,
                const RISCVRegFileInfo *RFI = nullptr);

struct RISCVRegPressurePrinter : public MachineFunctionPass {
  static char ID;

  RISCVRegPressurePrinter() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
void dumpMaxRISCVRegPressure(MachineFunction &MF,
                             RISCVRegPressure::RegKind Kind, LiveIntervals &LIS,
                             const MachineLoopInfo *MLI,
                             const RISCVRegFileInfo *ExtRFI = nullptr);
#endif

} // end namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_RISCVREGPRESSURE_H
