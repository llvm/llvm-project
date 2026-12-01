//===-- AMDGPUOptimizeVGPREncoding.cpp --------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// This pass is meant to run between register allocation and
/// virtual-to-physical register rewriting. On subtargets where the MSBs of some
/// VGPRs come from the processor's MODE, the pass tries to modify the existing
/// virtual-to-physical register mappings to reduce the number of MODE-setting
/// instructions that will need to be inserted in the program to honor MSB group
/// differences between physical VGPRs. The pass cannot cause extra spilling to
/// occur. It never splits or spills live intervals, never lowers achievable
/// occupancy, and never re-assigns to a callee-saved register that is not
/// already used in the function.
///
/// In the future, the intent is for this pass to also try to minimize VGPR bank
/// conflicts on subtargets where it is relevant.
//
//===----------------------------------------------------------------------===//

#include "AMDGPUOptimizeVGPREncoding.h"
#include "AMDGPU.h"
#include "AMDGPUTargetMachine.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "SIMachineFunctionInfo.h"
#include "SIRegisterInfo.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/CodeGen/LiveDebugVariables.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/LiveRegMatrix.h"
#include "llvm/CodeGen/LiveStacks.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/VirtRegMap.h"
#include "llvm/InitializePasses.h"
#include "llvm/MC/MCRegister.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include <cstring>
#include <functional>
#include <string>

using namespace llvm;

#define DEBUG_TYPE "amdgpu-optimize-vgpr-encoding"

static cl::opt<bool>
    DisablePass("amdgpu-disable-optimize-vgpr-encoding", cl::Hidden,
                       cl::init(false), cl::desc(""));

namespace {

/// MSB group, identified by an unsigned ID in [0, NumMSBGroups).
using MSBGroup = unsigned;
static constexpr unsigned NumMSBGroups = 4;
static constexpr unsigned DefaultGroup = 0;

/// Groups are 256 registers each.
static constexpr unsigned GroupSizeLog2 = 8;
static constexpr unsigned GroupSize = 1 << GroupSizeLog2;

/// Operand type where the MSB group is relevant, identified by an unsigned ID
/// in [0, NumOprdTypes).
using OprdType = unsigned;
static constexpr unsigned NumOprdTypes = 4;

/// An instruction that has at least one VGPR operand whose MSBs are provided by
/// MODE. Instructions are part of a list and refer to other "neighbor"
/// instructions through their respective index in this list. Two instructions
/// are neighbors if they have at least one VGPR operand in the same operand
/// type and no other instruction with such an operand in between them. Two
/// neighbor instructions whose respective VGPR in a shared operand type differ
/// in MSB group require at least one MODE-setting instruction to be placed
/// somewhere in between them.
struct ModeInstr {
  /// Sentinel value in previous/next index arrays to indicate the non-existence
  /// of a previous/next instruction.
  static constexpr unsigned NoIdx = ~0U;

  /// For each operand type, virtual or physical VGPR operand used by the
  /// instruction. A null register indicates the instruction has no VGPR operand
  /// of that type. For VOPD instructions, this holds VGPRs for the first of the
  /// two instructions which define a VGPR of each operand type.
  std::array<Register, NumOprdTypes> Oprds;
  /// For each operand type, indices of previous/next neighbor instructions with
  /// defined operands in the instruction list this instruction is a part of.
  /// \ref NoIdx indicates that there is no such previous or next instruction.
  std::array<unsigned, NumOprdTypes> Prev, Next;

  ModeInstr() {
    Oprds.fill(Register());
    Prev.fill(NoIdx);
    Next.fill(NoIdx);
  }
};

/// Summarizes MSB bits usage over a machine basic block.
class MBBModeUsage {
public:
  /// The machine basic block.
  const MachineBasicBlock &MBB;

  /// Iterates over \p MBB's instructions to find those for which MSB bits
  /// provided by MODE are relevant. Indices of virtual registers used at least
  /// once in an operand reading MSB bits are set in \p OptVirtRegs. Indices of
  /// those that cannot change MSB group throughout optimization are set in \p
  /// PinnedVirtRegs.
  MBBModeUsage(const MachineBasicBlock &MBB, BitVector &OptVirtRegs,
               BitVector &PinnedVirtRegs);

  /// Returns the list of MODE-using instructions in the block.
  ArrayRef<ModeInstr> getInstructions() const { return Instructions; }

  /// Returns the MODE-using instruction in the block at index \p Idx.
  const ModeInstr &getInstruction(unsigned Idx) const {
    assert(Idx < Instructions.size() && "out of bounds");
    return Instructions[Idx];
  }

  /// Returns the index of the first instruction from \p InstrIdx (included)
  /// with a MODE-reading operand of type \p Oprd in the block, or \ref
  /// ModeInstr::NoIdx if none exists.
  unsigned getFirstInstrFrom(unsigned InstrIdx, OprdType Oprd) const {
    return getInstrIdxImpl<false, false>(InstrIdx, Oprd);
  }

  /// Returns the index of the first instruction after \p InstrIdx (excluded)
  /// with a MODE-reading operand of type \p Oprd in the block, or \ref
  /// ModeInstr::NoIdx if none exists.
  unsigned getFirstInstrAfter(unsigned InstrIdx, OprdType Oprd) const {
    return getInstrIdxImpl<false, true>(InstrIdx, Oprd);
  }

  /// Returns the index of the last instruction until \p InstrIdx (included)
  /// with a MODE-reading operand of type \p Oprd in the block, or \ref
  /// ModeInstr::NoIdx if none exists.
  unsigned getLastInstrUntil(unsigned InstrIdx, OprdType Oprd) const {
    return getInstrIdxImpl<true, false>(InstrIdx, Oprd);
  }

  /// Returns the index of the last instruction before \p InstrIdx (excluded)
  /// with a MODE-reading operand of type \p Oprd in the block, or \ref
  /// ModeInstr::NoIdx if none exists.
  unsigned getLastInstrBefore(unsigned InstrIdx, OprdType Oprd) const {
    return getInstrIdxImpl<true, true>(InstrIdx, Oprd);
  }

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  Printable print(const VirtRegMap &VRM) const;
#endif

private:
  /// List of all instructions in the machine basic block which have at least
  /// one operand for which MSB bits provided by MODE are relevant, in program
  /// order.
  SmallVector<ModeInstr> Instructions;

  template <bool UsePrev, bool SkipCurrent>
  unsigned getInstrIdxImpl(unsigned InstrIdx, OprdType Oprd) const;
};

/// A virtual register whose assigned physical register's MSB group can be
/// optimized for. An optimizable register maintains a per-group score encoding
/// its current level of "neighboring-ness" to other registers in each MSB
/// group, with higher scores indicating a higher number of "neighbor" registers
/// currently in the corresponding MSB group. Two registers (virtual or
/// physical) are initially considered neighbors when they are used as operands
/// of the same type in two neighboring instructions (c.f. \ref ModeInstr). A
/// register's neighborhood---and therefore its score---changes throughout the
/// pass's lifetime to reflect the simulated placement of MODE-setting
/// instructions.
///
/// An optimizable register is said to be "pinned" when the MSB group of its
/// assigned physical register cannot change. Once a register is pinned it never
/// becomes unpinned. Score contributions from pinned and unpinned neighbors are
/// kept separate to enable identification of unoptimizable MSB group conflicts.
class OptReg {
public:
  using WeightedNeighbors = SmallDenseMap<OptReg *, unsigned, 4>;

  /// Abstract coordinates for an occurrence of this register.
  struct Coordinates {
    /// The index of the MBB.
    unsigned MBBIdx;
    /// The index of the MODE-using instruction.
    unsigned InstrIdx;
    /// The operand type.
    OprdType Oprd;
  };

  /// Creates a neighbor-less optimizable register for register \p VirtReg.
  /// Neighboring relations with other optimizable registers are
  /// created/destroyed through class methods.
  OptReg(Register VirtReg, const VirtRegMap &VRM);

  /// Returns the total number of occurrences of pinned neighbor registers in \p
  /// Group.
  unsigned getGroupPinnedScore(MSBGroup Group) const {
    return PinnedScore[Group];
  }

  /// Returns the total number of occurrences of neighbor registers in \p Group.
  unsigned getGroupScore(MSBGroup Group) const {
    return PinnedScore[Group] + Score[Group];
  }

  /// Returns the total number of occurrences of neighbor registers in this
  /// register's current MSB group.
  unsigned getCurrentGroupScore() const { return getGroupScore(MSB); }

  /// Returns a bitvector the size of the number of MSB groups whose set bits
  /// indicate the MSB groups in which this register currently has at least one
  /// pinned neighbor.
  SmallBitVector getPinGroups() const;

  /// Returns the register's current neighbors.
  const WeightedNeighbors &getNeighbors() const { return Neighbors; }

  /// Returns the list of coordinates corresponding to this register's
  /// occurrences.
  ArrayRef<Coordinates> getOccurrences() const { return Occurrences; }

  /// Returns the underlying virtual register.
  Register getVirt() const { return VirtReg; }

  /// Returns the underlying virtual register's index.
  unsigned getVirtIndex() const { return VirtReg.virtRegIndex(); }

  /// Returns the MSB group of this register's currently assigned physical
  /// register.
  MSBGroup getMSB() const { return MSB; }

  /// Returns whether the register is pinned.
  bool isPinned() const { return IsPinned; }

  // addOccurrence and record* methods used by OptimizableRegs to initialize the
  // occurrences and neighborhood of all optimizable registers at the beginning.

  /// Adds an occurrence of this register in operand type \p Oprd of instruction
  /// \p InstrIdx of MBB \p MBBIdx.
  void addOccurrence(unsigned MBBIndex, unsigned InstrIdx, OprdType Oprd) {
    Occurrences.push_back({MBBIndex, InstrIdx, Oprd});
  }

  /// Records an occurrence of \p NeighborReg as a neighbor.
  void recordNeighborOccurrence(OptReg &NeighborReg);

  /// Records an occurrence of physical register \p PhysReg as a neighbor.
  void recordPhysNeighborOccurrence(Register PhysReg, const VirtRegMap &VRM);

  /// Records an occurrence of this register at a block boundary. This adds a
  /// "pinned occurrence" of the default MSB group in which all MBBs start and
  /// end.
  void recordBlockBoundaryPin() { ++PinnedScore[DefaultGroup]; }

  // pinMSBGroup and remove* methods used by ModeSetOptimizer to progressively
  // simplify/destroy the neighborhood of all optimizable registers as it
  // simulates placement of MODE-setting instructions. remove* methods mirror
  // record* methods 1-to-1.

  /// Pins this register to the MSB group of its currently assigned physical
  /// register.
  void pinMSBGroup();

  /// Removes an occurrence of \p NeighborReg as a neighbor.
  void removeNeighborOccurrence(OptReg &NeighborReg);

  /// Removes an occurrence of physical register \p PhysReg as a neighbor.
  void removePhysNeighborOccurrence(Register PhysReg, const VirtRegMap &VRM);

  /// Removes an occurrence of this register at a block boundary. This removes a
  /// "pinned occurrence" of the default MSB group in which all MBBs start and
  /// end.
  void removeBlockBoundaryPin() {
    assert(PinnedScore[DefaultGroup] > 0 && "underflow");
    --PinnedScore[DefaultGroup];
  }

  /// Notifies the optimizable register that its assigned physical register has
  /// changed and that its new assignment belongs to MSB group \p NewGroup. It
  /// is illegal to change the MSB group of a pinned register.
  void notifyPhysAssignmentChanged(MSBGroup NewGroup);

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  Printable print(const VirtRegMap &VRM) const;
#endif

private:
  /// The virtual register.
  Register VirtReg;
  /// MSB group of the virtual register's current physical register assignment.
  MSBGroup MSB;
  /// Per-MSB group score, counting the number of occurrences of neighbor
  /// registers in each group, separated between occurrences of unpinned
  /// optimizable registers from the others (physical registers, pinned
  /// optimizable registers, and block boundaries). Reflects the register's
  /// current neighborhood.
  std::array<unsigned, NumMSBGroups> Score, PinnedScore;
  /// Maps neighboring optimizable registers to the number of times they occur
  /// in the neighborhood of one of this register's occurrences. Neighbors can
  /// be added or removed at will after construction, impacting the score.
  WeightedNeighbors Neighbors;
  /// Occurrences of this register in the function under consideration.
  /// Occurrences can be added after construction but cannot be removed.
  SmallVector<Coordinates> Occurrences;
  /// Whether the register is pinned to \ref MSB.
  bool IsPinned = false;
};

/// Manages all optimizable virtual registers for a function.
class OptimizableRegs {
public:
  /// Creates an \ref OptReg for each virtual register whose index is set in \p
  /// OptVirtRegs, immediately pinning those whose index is set in \p
  /// PinnedVirtRegs. Then derives neighborhood of all optimizable registers
  /// from MODE-using instructions in each block of \p ModeUsage.
  OptimizableRegs(const BitVector &OptVirtRegs, const BitVector &PinnedVirtRegs,
                  ArrayRef<MBBModeUsage> ModeUsage, const VirtRegMap &VRM);

  OptReg *operator[](Register Reg) {
    if (Reg.isPhysical())
      return nullptr;
    unsigned Idx = VirtRegToStorageIdx[Reg.virtRegIndex()];
    return Idx == NoIdx ? nullptr : &Storage[Idx];
  }
  OptReg &operator[](unsigned VirtRegIdx) {
    assert(OptVirtRegs.test(VirtRegIdx) && "invalid index");
    return Storage[VirtRegToStorageIdx[VirtRegIdx]];
  }

  /// Returns a bitvector whose set bits indicate indices of virtual registers
  /// which are optimizable i.e., for which (*this)[VirtReg] returns a valid
  /// \ref OptReg.
  const BitVector &getAllOptVirtRegs() const { return OptVirtRegs; }

  /// Returns the number of virtual registers, as reported by the MRI.
  unsigned getNumVirtRegs() const { return OptVirtRegs.size(); }

  using iterator = SmallVector<OptReg>::iterator;
  using const_iterator = SmallVector<OptReg>::const_iterator;
  iterator begin() { return Storage.begin(); }
  iterator end() { return Storage.end(); }
  const_iterator begin() const { return Storage.begin(); }
  const_iterator end() const { return Storage.end(); }

private:
  /// Sentinel value in \p VirtRegToStorageIdx to indicate the non-existence of
  /// a corresponding \ref OptReg.
  static constexpr unsigned NoIdx = ~0;

  /// Set bits indicate indices of virtual registers which are optimizable.
  BitVector OptVirtRegs;
  /// Backing storage for optimizable registers.
  SmallVector<OptReg, 0> Storage;
  /// Works as a map from virtual register indices to the index of the
  /// corresponding \ref OptReg in \ref Storage. A virtual register that is not
  /// optimizable "maps to" \ref NoIdx.
  SmallVector<unsigned, 0> VirtRegToStorageIdx;
};

/// Simulates placement of MODE-setting instructions as unoptimizable MSB group
/// conflicts are detected, driving optimization forward by progressively
/// pruning register neighborhoods and pinning optimizable registers once they
/// reach an "ideal" MSB group.
///
/// The detection and resolution of unoptimizable MSB group conflicts is this
/// class's main purpose. An optimizable register with non-null score
/// contributions from pinned neighbors in more than one MSB group will
/// necessarily require MODE-setting instructions around its occurrences that
/// neighbor pinned registers in all but one of those MSB groups. This is a
/// conflict in the sense that we would need the register to be in multiple MSB
/// groups at the same time to not need MODE-setting instructions. It is
/// unoptimizable by the pass because pinned neighbors are not allowed to change
/// MSB group, so no amount of register re-assignment can resolve it. The
/// objective is to detect those situations early so that no effort is made
/// attempting to optimize MSB conflicts at code locations where we are
/// guaranteed to be unable to solve them. The class resolves such conflicts by
/// simulating the placement of MODE-setting instructions around problematic
/// registers, effectively "breaking" their relationships with some pinned
/// neighbors until any remaining MSB group conflict becomes optimizable again,
/// at the known cost of "placed" MODE-setting instructions.
///
/// Resolving conflicts strictly lowers the per-group score of optimizable
/// registers that neighbor "placed" MODE-setting instructions. This ensures
/// forward progress (scores are lower bounded at 0) and can uncover new
/// optimization opportunities as register neighborhoods become smaller and some
/// registers reach an "ideal" MSB group that they can be pinned to.
///
/// FIXME: The current approach to determine where we place MODE-setting
/// instructions to resolve conflicts is correct, however when there are
/// multiple possible locations to choose from it does not attempt to analyze
/// the expected benefit of each. Picking the best location in such cases should
/// improve overall pass performance.
class ModeSetOptimizer {
public:
  /// Initializes the optimizer with all optimizable registers in \p OptRegs and
  /// all blocks in \p ModeUsage. Performs a first round of register pinning and
  /// conflict resolution on all registers.
  ModeSetOptimizer(OptimizableRegs &OptRegs, ArrayRef<MBBModeUsage> ModeUsage,
                   const VirtRegMap &VRM);

  /// Iteratively resolves MSB group conflicts by simulating placement of
  /// MODE-setting instructions and pins newly eligible registers until reaching
  /// a fixed-point. By the end there are no unoptimizable MSB group conflicts
  /// and all registers that would be eligible for pinning are pinned. Returns
  /// whether any register changed state.
  bool resolveConflictsAndPinRegs();

  /// Notifies the optimizer that \p Reg changed MSB group. Sets bits in \p
  /// ScoreChanged for all virtual register indices whose score was affected by
  /// the move. Tracks which registers can become eligible for pinning or may
  /// exhibit a conflict as a result of the change.
  void regChangedGroup(OptReg &Reg, BitVector &ScoreChanged);

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  Printable print(const VirtRegMap &VRM) const;
#endif

private:
  /// Result of BitVector::find* methods when no bit was found.
  static constexpr int NoBit = -1;

  /// Optimizable registers under consideration.
  OptimizableRegs &OptRegs;
  /// Set bits indicate registers which may be pinnable.
  BitVector CheckShouldBePinned;
  /// Set bits indicate registers which may have neighbors pinned in more than
  /// one MSB group.
  BitVector CheckResolveConflict;

  /// Simulated MODE-setting instruction placement in each machine basic block,
  /// in the same order as \ref ModeUsage. For any bitvector, a bit at position
  /// Idx means that there is a mode set placed in between instructions Idx - 1
  /// (or block entry when Idx == 0) and instruction Idx (or block exit when Idx
  /// == MBB.Instructions.size()).
  SmallVector<BitVector> ModeSetPlacement;
  /// MODE usage in all MBBs.
  ArrayRef<MBBModeUsage> ModeUsage;
  const VirtRegMap &VRM;

  /// Around an occurence of \p Reg at \p Position, resolves any conflict with a
  /// neighbor pinned outside MSB group \p PreferredGroup. \p PrevNeighbor
  /// determines whether the method looks at the neighbor before or after the
  /// position.
  template <bool PrevNeighbor>
  void resolveConflictWithNeighbor(OptReg &Reg, MSBGroup PreferredGroup,
                                   const OptReg::Coordinates &Position);

  /// Resolves conflicts for \p Reg, if any, and returns whether the register
  /// had conflicts.
  bool resolveConflictingPins(OptReg &Reg);

  /// Returns whether we consider that \p Reg should be pinned. Registers whose
  /// only remaining neighbors (pinned or not) are all currently in the MSB
  /// group the register is currently in should never change group again.
  bool shouldBePinned(const OptReg &Reg) const;

  /// Pins \p Reg if it is eligible according to \ref shouldBePinned. Returns
  /// whether the register was newly pinned.
  bool pinIfEligible(OptReg &Reg);

  /// Determines whether a MODE-setting instruction was already placed in block
  /// \p MBBIdx between the beginning of the block and MODE-using instruction \p
  /// InstrIdx.
  bool hasModeSetBefore(unsigned MBBIdx, unsigned InstrIdx) const {
    int FirstIdx = ModeSetPlacement[MBBIdx].find_first();
    return FirstIdx == NoBit ? false
                             : static_cast<unsigned>(FirstIdx) <= InstrIdx;
  }

  /// Determines whether a MODE-setting instruction was already placed in block
  /// \p MBBIdx between MODE-using instruction \p InstrIdx and the end of the
  /// block.
  bool hasModeSetAfter(unsigned MBBIdx, unsigned InstrIdx) const {
    int LastIdx = ModeSetPlacement[MBBIdx].find_last();
    return LastIdx == NoBit ? false : static_cast<unsigned>(LastIdx) > InstrIdx;
  }

  /// Determines whether a MODE-setting instruction was already placed in block
  /// \p MBBIdx between MODE-using instructions \p AfterIdx and \p BeforeIdx.
  bool hasModeSetBetween(unsigned MBBIdx, unsigned AfterIdx,
                         unsigned BeforeIdx) const {
    assert(AfterIdx < BeforeIdx && "inconsistent indices");
    // This looks in [AfterIdx + 1, BeforeIdx + 1) == [AfterIdx + 1, BeforeIdx].
    // This will therefore detect a bit before AfterIdx + 1 (equivalently, after
    // AfterIdx) and a bit before BeforeIdx.
    return ModeSetPlacement[MBBIdx].find_first_in(AfterIdx + 1,
                                                  BeforeIdx + 1) != NoBit;
  }

  /// Among the MSB groups with non-zero pin score of \p Reg, selects the most
  /// desirable one in which we would eventually like the register to end up.
  MSBGroup selectPreferredMSBGroup(const OptReg &Reg) const;

  /// Places a MODE-setting instruction just before MODE-using instruction \p
  /// InstrIdx in block \p MBBIdx.
  void placeJustBefore(unsigned MBBIdx, unsigned InstrIdx);

  /// Places a MODE-setting instruction just after MODE-using instruction \p
  /// InstrIdx in block \p MBBIdx.
  void placeJustAfter(unsigned MBBIdx, unsigned InstrIdx);

  /// Breaks neighbor relationship between MODE-using instructions \p AfterIdx
  /// and \p BeforeIdx in block \p MBBIdx and for operand type \p Oprd. Both \p
  /// AfterIdx and \p BeforeIdx can be \ref ModeInstr::NoIdx in which case they
  /// encode the default MSB group pin at, respectively, the entry and exit of
  /// the block.
  void breakNeighborRelationship(unsigned MBBIdx, unsigned AfterIdx,
                                 unsigned BeforeIdx, OprdType Oprd);
};

/// An optimizable virtual register we consider for re-assignment to a different
/// MSB group with higher score. Register candidates are weakly ordered,
/// "larger" candidates being considered more profitable to re-assign to target
/// MSB groups.
class OptRegCandidate {
public:
  /// Starting epoch when a candidate is created.
  static constexpr unsigned StartEpoch = 0;

  enum class PinState {
    /// Single pin in non-target group.
    PinInBadGroup = 0,
    /// No pins.
    NoPin = 1,
    /// Single pin in target group.
    TargetIsPin = 2
  };

  /// The optimizable register.
  OptReg &Reg;

  /// Set bits indicate MSB groups with the highest score and more desirable
  /// than the current one the register is in i.e., target groups. No targets
  /// mean the register is in the best group already.
  SmallBitVector Targets;

  /// State of pinned neighbors around the register. Only relevant when the
  /// candidate has at least one target.
  PinState NeighboringPins;

  /// The overall estimated benefit in re-assigning the register to one of the
  /// target groups. Higher is better. A negative benefit is still desirable.
  /// Only relevant when the candidate has at least one target.
  int Benefit;

  /// Creates the candidate for \p Reg.
  OptRegCandidate(OptReg &Reg) : Reg(Reg), Targets(NumMSBGroups) {
    assert(!Reg.isPinned() && "register cannot be pinned initially");
    recomputeTargets();
  }

  /// Re-computes the candidate's target groups and potential benefit.
  void recomputeTargets();

  /// Whether the candidate has a profitable re-assignment to any MSB group
  /// i.e., a re-assigment that will strictly increase the combined score of all
  /// optimizable registers.
  bool isProfitable() const { return Targets.any(); }

  /// Returns the current epoch.
  unsigned getEpoch() const { return Epoch; }

  /// Sets the epoch to \p NewEpoch, returning whether the epoch changed.
  bool setEpoch(unsigned NewEpoch) {
    assert(Epoch <= NewEpoch && "epoch must not decrease");
    const bool SameEpoch = Epoch == NewEpoch;
    Epoch = NewEpoch;
    return SameEpoch;
  }

  bool operator<(const OptRegCandidate &Other) const;

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  Printable print(const VirtRegMap &VRM) const;
#endif

private:
  /// Last epoch at which a re-assignment took place and during which the
  /// candidate was evaluated.
  unsigned Epoch = StartEpoch;
};

/// A minimal binary max-heap for \ref OptRegCandidate. All tree elements are
/// created at the beginning and never removed.
class MaxHeap {
public:
  /// Constructs the heap, creating a candidate for each unpinned optimizable
  /// register tracked by \p OptRegs.
  MaxHeap(OptimizableRegs &OptRegs);

  /// Returns the most profitable candidate, if any is profitable at all.
  OptRegCandidate *getMostProfitable() {
    if (HeapToSlot.empty())
      return nullptr;
    OptRegCandidate &TopCand = Slots[HeapToSlot.front()].Cand;
    return TopCand.isProfitable() ? &TopCand : nullptr;
  }

  /// If \p Reg is a candidate, update its score and re-sort the heap.
  void reorderIfExists(const OptReg &Reg);

  /// Returns whether the heap is empty.
  bool empty() const { return HeapToSlot.empty(); }

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  Printable print(const VirtRegMap &VRM, const LiveIntervals &LIS) const;
#endif

private:
  /// A register candidate along with its current heap index.
  struct Slot {
    OptRegCandidate Cand;
    unsigned HeapIdx;
    Slot(OptReg &Reg, unsigned HeapIdx) : Cand(Reg), HeapIdx(HeapIdx) {}
  };

  /// Storage for register candidates under consideration.
  SmallVector<Slot> Slots;
  /// The heap itself: a complete binary tree, breadth-first, holding indices in
  /// \ref Slots. The first element is the maximum.
  SmallVector<unsigned> HeapToSlot;
  /// Maps registers with a corresponding candidate to the latter's index in
  /// \ref Slots.
  DenseMap<const OptReg *, unsigned> OptRegToSlotIdx;

  /// Places slot with index \p SlotIdx at heap position \p HeapIdx, keeping the
  /// reverse mapping in sync.
  void place(unsigned HeapIdx, unsigned SlotIdx) {
    HeapToSlot[HeapIdx] = SlotIdx;
    Slots[SlotIdx].HeapIdx = HeapIdx;
  }

  /// Sifts the element at \p HeapIdx towards the root while it outranks its
  /// parent. Returns true if it moved at all.
  bool siftUp(unsigned HeapIdx);

  /// Sifts the element at \p HeapIdx towards the leaves while it is outranked
  /// by its children.
  bool siftDown(unsigned HeapIdx);
};

/// Handles re-assignment of virtual registers to physical registers.
class VirtRegReMap {
public:
  VirtRegReMap(LiveRegMatrix &LRM, LiveIntervals &LIS,
               const MachineFunction &MF, const VirtRegMap &VRM);

  /// Set bits in \p AntiHintUnits corresponding to register units for which \p
  /// VirtReg currently has an anti-hint. This depends on the current
  /// virtual-to-physical register assignment.
  void getAntiHintRegUnits(Register VirtReg, BitVector &AntiHintUnits) const;

  /// Returns whether any of the register units of \p PhysReg is set in \p
  /// AntiHintUnits.
  bool isAntiHinted(MCPhysReg PhysReg, const BitVector &AntiHintUnits) const {
    return any_of(TRI.regunits(PhysReg), [&AntiHintUnits](MCRegUnit Unit) {
      return AntiHintUnits.test(static_cast<unsigned>(Unit));
    });
  }

  /// Attempts to re-assign virtual register \p Reg to an available physical
  /// register in any of the MSB groups indicated by set bits in \p
  /// TargetGroups. Returns whether any re-assignment took place.
  bool tryReAssign(OptReg &Reg, const SmallBitVector &TargetGroups);

  /// Determines whether register \p PhysReg in class \p RC crosses an MSB group
  /// boundary.
  bool regCrossesGroupBoundary(MCRegister PhysReg,
                               const TargetRegisterClass &RC) const;

  /// Returns whether \p PhysReg overlaps a callee-saved register that was not
  /// used in the function when the pass started. Assigning to such a register
  /// would require it to be saved/restored in the prologue/epilogue.
  bool overlapsUnusedCSR(MCPhysReg PhysReg) const {
    return !UnusedCSRegs.empty() && UnusedCSRegs.test(PhysReg);
  }

private:
  LiveRegMatrix &LRM;
  LiveIntervals &LIS;
  RegisterClassInfo RCI;
  const VirtRegMap &VRM;
  const SIRegisterInfo &TRI;

  /// Set bits indicate physical registers overlapping a callee-saved register
  /// that is unused when the pass starts. Empty when the function is not
  /// callable.
  BitVector UnusedCSRegs;

  /// Number of VGPRs allowed to maintain the function's currently achievable
  /// occupancy. No re-assignment to a VGPR whose hardware index is at or above
  /// this budget should take place in order to avoid lowering function
  /// occupancy.
  unsigned VGPRBudget;
};

class AMDGPUOptimizeVGPREncoding {
public:
  AMDGPUOptimizeVGPREncoding(VirtRegMap &VRM, LiveIntervals &LIS,
                             LiveRegMatrix &LRM, bool PostRASchedEnabled)
      : VRM(VRM), LIS(LIS), LRM(LRM), PostRASchedEnabled(PostRASchedEnabled) {}

  bool run(MachineFunction &MF);

private:
  VirtRegMap &VRM;
  LiveIntervals &LIS;
  LiveRegMatrix &LRM;
  /// Whether the post-RA machine scheduler is part of the pass pipeline.
  bool PostRASchedEnabled;
};

} // namespace

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
static std::string printGroup(MSBGroup Group) {
  return "MSB#" + std::to_string(Group);
}

static std::string printOprdType(OprdType Oprd) {
  return "OpTy" + std::to_string(Oprd);
}
#endif

/// Returns \p Reg's MSB group. When \p Reg is virtual, \p VRM is used to
/// determine its current physical assignment.
static MSBGroup getVGPRGroup(Register Reg, const VirtRegMap &VRM) {
  const auto &TRI =
      *static_cast<const SIRegisterInfo *>(&VRM.getTargetRegInfo());
  MCRegister PhysReg = Reg.isVirtual() ? VRM.getPhys(Reg) : Reg.asMCReg();
  return TRI.getHWRegIndex(PhysReg) >> GroupSizeLog2;
}

/// Returns true if \p RC is confined to the first 256 VGPRs i.e., every
/// register it contains has a hardware index below 256 (MSB group 0).
static bool isLo256VGPRClass(const TargetRegisterClass *RC,
                             const SIRegisterInfo &TRI) {
  const TargetRegisterClass *Lo256RC =
      TRI.getAlignedLo256VGPRClassForBitWidth(TRI.getRegSizeInBits(*RC));
  return (Lo256RC && Lo256RC->hasSubClassEq(RC)) ||
         Lo256RC == &AMDGPU::VS_32_Lo256RegClass ||
         Lo256RC == &AMDGPU::VS_64_Lo256RegClass;
}

MBBModeUsage::MBBModeUsage(const MachineBasicBlock &MBB, BitVector &OptVirtRegs,
                           BitVector &PinnedVirtRegs)
    : MBB(MBB) {

  const MachineFunction &MF = *MBB.getParent();
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const SIInstrInfo &TII = *ST.getInstrInfo();
  const SIRegisterInfo &TRI = *ST.getRegisterInfo();

  std::array<unsigned, NumOprdTypes> PrevOprdIndex;
  PrevOprdIndex.fill(ModeInstr::NoIdx);

  // Identify instructions in the block for which VGPR MSBs are relevant.
  for (const MachineInstr &MI : MBB) {
    const MCInstrDesc &Desc = MI.getDesc();
    const auto [Table, VOPDTable] = AMDGPU::getVGPRLoweringOperandTables(Desc);
    if (!Table)
      continue;

    // Determines whether the MI's Name operand has its MSBs provided by MODE.
    // Returns the underlying machine operand (representing a VGPR) if it is
    // relevant, otherwise nullptr.
    auto GetRelevantMO =
        [&](const AMDGPU::OpName &Name) -> const MachineOperand * {
      if (Name == AMDGPU::OpName::NUM_OPERAND_NAMES)
        return nullptr;

      const MachineOperand *MO = TII.getNamedOperand(MI, Name);
      if (!MO || !MO->isReg())
        return nullptr;

      Register Reg = MO->getReg();
      const TargetRegisterClass *RC = TRI.getRegClassForReg(MRI, Reg);
      return (RC && SIRegisterInfo::isVGPRClass(RC)) ? MO : nullptr;
    };

    const unsigned InstrIdx = Instructions.size();

    // Sets the register as the operand of a particular type for the current MI.
    auto SetVGPROprd = [&](Register Reg, OprdType Oprd) -> void {
      // We need to create the MODE-using instruction if this is the first
      // MODE-using operand we are seeing for it.
      if (Instructions.size() == InstrIdx) {
        ModeInstr &Instr = Instructions.emplace_back();
        Instr.Prev = PrevOprdIndex;
        Instr.Oprds[Oprd] = Reg;
      } else {
        Instructions.back().Oprds[Oprd] = Reg;
      }

      // Update next index for all previous instructions that do not use that
      // operand type. The previous index for this operand type becomes ours for
      // further instructions.
      unsigned &PrevOprdIdx = PrevOprdIndex[Oprd];
      unsigned I = (PrevOprdIdx == ModeInstr::NoIdx) ? 0 : PrevOprdIdx;
      for (; I < InstrIdx; ++I)
        Instructions[I].Next[Oprd] = InstrIdx;
      PrevOprdIdx = InstrIdx;
    };

    for (OprdType Oprd : seq(NumOprdTypes)) {
      const MachineOperand *MO = GetRelevantMO(Table[Oprd]);
      if (!MO)
        continue;
      Register Reg = MO->getReg();

      // Tied src2 uses of VOP2 and 32-bit-encoded VOP3 only depend on the vdst
      // bit and are handled with the def, so they are not their own operand for
      // MSB group purposes.
      if (Table[Oprd] == AMDGPU::OpName::src2 && !MO->isDef() && MO->isTied() &&
          (SIInstrInfo::isVOP2(MI) ||
           (SIInstrInfo::isVOP3(MI) &&
            TII.hasVALU32BitEncoding(MI.getOpcode()))))
        continue;

      SetVGPROprd(Reg, Oprd);
      if (Reg.isPhysical())
        continue;

      const unsigned VirtRegIdx = Reg.virtRegIndex();
      OptVirtRegs.set(VirtRegIdx);

      // For VOPD instructions, we have to take into account that every operand
      // type would need to fall within the same group in both instructions.
      // This is outside current modelling capabilities so we just make those
      // registers pinned by default.
      if (VOPDTable || isLo256VGPRClass(TRI.getRegClassForReg(MRI, Reg), TRI))
        PinnedVirtRegs.set(VirtRegIdx);
    }

    // Pin MODE-using registers for VOPD instructions.
    if (!VOPDTable)
      continue;
    for (OprdType Oprd : seq(NumOprdTypes)) {
      const MachineOperand *MO = GetRelevantMO(VOPDTable[Oprd]);
      if (!MO)
        continue;
      Register Reg = MO->getReg();

      // In case the first operation did not use a MODE-using register for this
      // operand but the second operation does it is still useful to set the
      // operand for the current VOPD instruction. This lets other optimizable
      // registers know there is a pinned register in a particular MSB group at
      // this location.
      if (Instructions.size() == InstrIdx || !Instructions.back().Oprds[Oprd])
        SetVGPROprd(Reg, Oprd);

      if (Reg.isPhysical())
        continue;
      const unsigned VirtRegIdx = Reg.virtRegIndex();
      OptVirtRegs.set(VirtRegIdx);
      PinnedVirtRegs.set(VirtRegIdx);
    }
  }
}

template <bool UsePrev, bool SkipCurrent>
unsigned MBBModeUsage::getInstrIdxImpl(unsigned InstrIdx, OprdType Oprd) const {
  assert(InstrIdx < Instructions.size() && "out of bounds");
  const ModeInstr &Instr = Instructions[InstrIdx];
  if constexpr (!SkipCurrent) {
    if (Instr.Oprds[Oprd])
      return InstrIdx;
  }

  unsigned Idx;
  if constexpr (UsePrev)
    Idx = Instr.Prev[Oprd];
  else
    Idx = Instr.Next[Oprd];

  if (Idx == ModeInstr::NoIdx)
    return ModeInstr::NoIdx;
  assert(Instructions[Idx].Oprds[Oprd] && "reg must exist");
  return Idx;
}

OptReg::OptReg(Register VirtReg, const VirtRegMap &VRM)
    : VirtReg(VirtReg), MSB(getVGPRGroup(VirtReg, VRM)) {
  assert(VirtReg.isVirtual() && "optimizable register should be virtual");
  PinnedScore.fill(0);
  Score.fill(0);
}

SmallBitVector OptReg::getPinGroups() const {
  SmallBitVector Groups(NumMSBGroups);
  for (const auto [Group, Score] : enumerate(PinnedScore)) {
    if (Score != 0)
      Groups.set(Group);
  }
  return Groups;
}

void OptReg::pinMSBGroup() {
  if (IsPinned)
    return;

  IsPinned = true;
  for (const auto &[NeighborReg, NumOcc] : Neighbors) {
    assert(NeighborReg->Score[MSB] >= NumOcc);
    NeighborReg->Score[MSB] -= NumOcc;
    NeighborReg->PinnedScore[MSB] += NumOcc;
  }
}

void OptReg::recordNeighborOccurrence(OptReg &NeighborReg) {
  assert(&NeighborReg != this && "cannot be neighbor with itself");
  ++Neighbors.insert({&NeighborReg, 0}).first->getSecond();
  if (NeighborReg.isPinned())
    ++PinnedScore[NeighborReg.MSB];
  else
    ++Score[NeighborReg.MSB];
}

void OptReg::removeNeighborOccurrence(OptReg &NeighborReg) {
  // Update neighbors.
  auto Neighbor = Neighbors.find(&NeighborReg);
  assert(Neighbor != Neighbors.end() && "neighbor must exist");
  if (--Neighbor->getSecond() == 0)
    Neighbors.erase(&NeighborReg);

  // Update score.
  if (NeighborReg.isPinned()) {
    assert(PinnedScore[NeighborReg.MSB] > 0 && "underflow");
    --PinnedScore[NeighborReg.MSB];
  } else {
    assert(Score[NeighborReg.MSB] > 0 && "underflow");
    --Score[NeighborReg.MSB];
  }
}

void OptReg::recordPhysNeighborOccurrence(Register PhysReg,
                                          const VirtRegMap &VRM) {
  assert(PhysReg.isPhysical() && "must be physical register");
  ++PinnedScore[getVGPRGroup(PhysReg, VRM)];
}

void OptReg::removePhysNeighborOccurrence(Register PhysReg,
                                          const VirtRegMap &VRM) {
  assert(PhysReg.isPhysical() && "must be physical register");
  MSBGroup PhysGroup = getVGPRGroup(PhysReg, VRM);
  assert(PinnedScore[PhysGroup] > 0 && "underflow");
  --PinnedScore[PhysGroup];
}

void OptReg::notifyPhysAssignmentChanged(MSBGroup NewGroup) {
  if (MSB == NewGroup)
    return;
  assert(!IsPinned && "pinned register cannot change MSB group");

  for (const auto &[NeighborReg, NumOcc] : Neighbors) {
    assert(NeighborReg->Score[MSB] >= NumOcc);
    NeighborReg->Score[MSB] -= NumOcc;
    NeighborReg->Score[NewGroup] += NumOcc;
  }
  MSB = NewGroup;
}

OptimizableRegs::OptimizableRegs(const BitVector &OptVirtRegs,
                                 const BitVector &PinnedVirtRegs,
                                 ArrayRef<MBBModeUsage> ModeUsage,
                                 const VirtRegMap &VRM)
    : OptVirtRegs(OptVirtRegs), VirtRegToStorageIdx(OptVirtRegs.size(), NoIdx) {
  assert(OptVirtRegs.size() == PinnedVirtRegs.size() &&
         "inconsistent bitvector sizes");

  // Create initial tracking data for all optimizable virtual registers.
  Storage.reserve(OptVirtRegs.size());
  for (unsigned VirtRegIdx : OptVirtRegs.set_bits()) {
    VirtRegToStorageIdx[VirtRegIdx] = Storage.size();

    Register VirtReg = Register::index2VirtReg(VirtRegIdx);
    OptReg &Reg = Storage.emplace_back(VirtReg, VRM);
    if (PinnedVirtRegs.test(VirtRegIdx))
      Reg.pinMSBGroup();
  }

  // Identify the neighborhood and occurrences of each register. This
  // initializes the score of all optimizable registers.
  for (const auto &[MBBIdx, BlockUsage] : enumerate(ModeUsage)) {
    ArrayRef<ModeInstr> Instructions = BlockUsage.getInstructions();
    if (Instructions.empty())
      continue;

    for (OprdType Oprd : seq(NumOprdTypes)) {
      OptReg *PreviousOptReg = nullptr;
      unsigned InstrIdx = BlockUsage.getFirstInstrFrom(0, Oprd);

      while (InstrIdx != ModeInstr::NoIdx) {
        const ModeInstr &CurrentInstr = Instructions[InstrIdx];
        Register Reg = CurrentInstr.Oprds[Oprd];

        OptReg *CurrentOptReg = (*this)[Reg];
        if (CurrentOptReg) {
          assert(Reg.isVirtual() && "only virtregs are optimizable");
          CurrentOptReg->addOccurrence(MBBIdx, InstrIdx, Oprd);

          if (!PreviousOptReg) {
            unsigned PrevIdx = CurrentInstr.Prev[Oprd];
            if (PrevIdx == ModeInstr::NoIdx) {
              // This is the first operand of that type in the block. Every
              // block starts with all operand types in the default group. We
              // model this by incrementing the default's group pinned score for
              // the first register.
              CurrentOptReg->recordBlockBoundaryPin();
            } else {
              // The register immediately preceding this was a physical one.
              Register PhysReg = Instructions[PrevIdx].Oprds[Oprd];
              CurrentOptReg->recordPhysNeighborOccurrence(PhysReg, VRM);
            }
          } else if (CurrentOptReg != PreviousOptReg) {
            // The two virtual registers are neighbors.
            CurrentOptReg->recordNeighborOccurrence(*PreviousOptReg);
            PreviousOptReg->recordNeighborOccurrence(*CurrentOptReg);
          }
        } else if (PreviousOptReg) {
          // We have a virtual register followed by a physical one on the same
          // operand stream. We just need to update the former's pin score.
          PreviousOptReg->recordPhysNeighborOccurrence(Reg, VRM);
          PreviousOptReg = nullptr;
        }

        PreviousOptReg = CurrentOptReg;
        InstrIdx = CurrentInstr.Next[Oprd];
      }

      if (PreviousOptReg) {
        // This is the last operand of that type in the block. Every block
        // ends with all operand types in the default group. We model this
        // by incrementing the default's group pinned score for the last
        // register.
        PreviousOptReg->recordBlockBoundaryPin();
      }
    }
  }
}

ModeSetOptimizer::ModeSetOptimizer(OptimizableRegs &OptRegs,
                                   ArrayRef<MBBModeUsage> ModeUsage,
                                   const VirtRegMap &VRM)
    : OptRegs(OptRegs), CheckShouldBePinned(OptRegs.getAllOptVirtRegs()),
      CheckResolveConflict(OptRegs.getAllOptVirtRegs()),
      ModeSetPlacement(ModeUsage.size()), ModeUsage(ModeUsage), VRM(VRM) {
  for (const auto &[MBB, Placement] : zip_equal(ModeUsage, ModeSetPlacement))
    Placement.resize(MBB.getInstructions().size() + 1);

  // We initially check all registers for conflicts and pin-eligibility.
  resolveConflictsAndPinRegs();
}

MSBGroup ModeSetOptimizer::selectPreferredMSBGroup(const OptReg &Reg) const {
  // Initially favor the current group the register is in. This is guaranteed to
  // change if the register has no pinned neighbors in this MSB group.
  MSBGroup BestGroup = Reg.getMSB();
  unsigned MaxPinnedScore = Reg.getGroupPinnedScore(BestGroup),
           MaxTotalScore = Reg.getGroupScore(BestGroup);

  for (MSBGroup Group : seq(NumMSBGroups)) {
    if (Group == Reg.getMSB())
      continue;

    // Select the MSB group with the highest number of pinned neighbors.
    unsigned PinnedScore = Reg.getGroupPinnedScore(Group);
    if (PinnedScore < MaxPinnedScore)
      continue;

    // Among MSB groups with the same number of pinned neighbors, favor the one
    // with highest number of unpinned neighbors.
    unsigned TotalScore = Reg.getGroupScore(Group);
    if (PinnedScore == MaxPinnedScore && MaxTotalScore >= TotalScore)
      continue;

    BestGroup = Group;
    MaxPinnedScore = PinnedScore;
    MaxTotalScore = TotalScore;
  }
  return BestGroup;
}

void ModeSetOptimizer::placeJustBefore(unsigned MBBIdx, unsigned InstrIdx) {
  const MBBModeUsage &MBB = ModeUsage[MBBIdx];
  for (OprdType Oprd : seq(NumOprdTypes)) {
    breakNeighborRelationship(MBBIdx, MBB.getLastInstrBefore(InstrIdx, Oprd),
                              MBB.getFirstInstrFrom(InstrIdx, Oprd), Oprd);
  }
  ModeSetPlacement[MBBIdx].set(InstrIdx);
  LLVM_DEBUG(dbgs() << "  | Placed MODE-set before MODE-using instruction "
                    << InstrIdx << " in MBB#"
                    << ModeUsage[MBBIdx].MBB.getNumber() << '\n');
}

void ModeSetOptimizer::placeJustAfter(unsigned MBBIdx, unsigned InstrIdx) {
  const MBBModeUsage &MBB = ModeUsage[MBBIdx];
  for (OprdType Oprd : seq(NumOprdTypes)) {
    breakNeighborRelationship(MBBIdx, MBB.getLastInstrUntil(InstrIdx, Oprd),
                              MBB.getFirstInstrAfter(InstrIdx, Oprd), Oprd);
  }
  ModeSetPlacement[MBBIdx].set(InstrIdx + 1);
  LLVM_DEBUG(dbgs() << "  | Placed MODE-set after MODE-using instruction "
                    << InstrIdx << " in MBB#"
                    << ModeUsage[MBBIdx].MBB.getNumber() << '\n');
}

void ModeSetOptimizer::breakNeighborRelationship(unsigned MBBIdx,
                                                 unsigned AfterIdx,
                                                 unsigned BeforeIdx,
                                                 OprdType Oprd) {
  if (AfterIdx == ModeInstr::NoIdx && BeforeIdx == ModeInstr::NoIdx)
    return;

  ArrayRef<ModeInstr> Instructions = ModeUsage[MBBIdx].getInstructions();
  if (AfterIdx == ModeInstr::NoIdx) {
    // This may break the relationship between an optimizable register and the
    // entry block pin.
    Register BeforeReg = Instructions[BeforeIdx].Oprds[Oprd];
    if (OptRegs[BeforeReg] && !hasModeSetBefore(MBBIdx, BeforeIdx)) {
      OptRegs[BeforeReg]->removeBlockBoundaryPin();
      CheckShouldBePinned.set(BeforeReg.virtRegIndex());
    }
    return;
  }
  if (BeforeIdx == ModeInstr::NoIdx) {
    // This may break the relationship between an optimizable register and the
    // exit block pin.
    Register AfterReg = Instructions[AfterIdx].Oprds[Oprd];
    if (OptRegs[AfterReg] && !hasModeSetAfter(MBBIdx, AfterIdx)) {
      OptRegs[AfterReg]->removeBlockBoundaryPin();
      CheckShouldBePinned.set(AfterReg.virtRegIndex());
    }
    return;
  }
  assert(AfterIdx < BeforeIdx && "incoherent indices");

  // The two neighbor registers on that operand lane are already not neighbors
  // if there is a MODE-setting instruction between them.
  if (hasModeSetBetween(MBBIdx, AfterIdx, BeforeIdx))
    return;

  // A register is never considered a neighbor to itself.
  Register AfterReg = Instructions[AfterIdx].Oprds[Oprd];
  Register BeforeReg = Instructions[BeforeIdx].Oprds[Oprd];
  assert(AfterReg && BeforeReg && "register operands must exist");
  if (AfterReg == BeforeReg)
    return;

  // Notify registers that one occurrence of their neighborhood relationship is
  // broken. Optimizable registers which have their score affected by the
  // break may become pinnable.
  OptReg *AfterOptReg = OptRegs[AfterReg];
  OptReg *BeforeOptReg = OptRegs[BeforeReg];
  if (AfterOptReg && BeforeOptReg) {
    AfterOptReg->removeNeighborOccurrence(*BeforeOptReg);
    BeforeOptReg->removeNeighborOccurrence(*AfterOptReg);
    CheckShouldBePinned.set(AfterReg.virtRegIndex());
    CheckShouldBePinned.set(BeforeReg.virtRegIndex());
  } else if (AfterOptReg) {
    AfterOptReg->removePhysNeighborOccurrence(BeforeReg, VRM);
    CheckShouldBePinned.set(AfterReg.virtRegIndex());
  } else if (BeforeOptReg) {
    BeforeOptReg->removePhysNeighborOccurrence(AfterReg, VRM);
    CheckShouldBePinned.set(BeforeReg.virtRegIndex());
  }
}

template <bool PrevNeighbor>
void ModeSetOptimizer::resolveConflictWithNeighbor(
    OptReg &Reg, MSBGroup PreferredGroup, const OptReg::Coordinates &Position) {
  const auto &[MBBIdx, InstrIdx, Oprd] = Position;
  const MBBModeUsage &MBB = ModeUsage[MBBIdx];

  // Get the neighbor's index.
  unsigned NeighborIdx;
  if constexpr (PrevNeighbor)
    NeighborIdx = MBB.getLastInstrBefore(InstrIdx, Oprd);
  else
    NeighborIdx = MBB.getFirstInstrAfter(InstrIdx, Oprd);

  // We place MODE-setting instructions between us and conflicting neighbors.
  constexpr auto PlaceAround = PrevNeighbor ? &ModeSetOptimizer::placeJustBefore
                                            : &ModeSetOptimizer::placeJustAfter;

  if (NeighborIdx == ModeInstr::NoIdx) {
    // This indicates that we neighbor the block's boundary which generates a
    // pin to the default MSB group.
    if (PreferredGroup == DefaultGroup)
      return;

    // A MODE-set between the register and the block boundary avoids a conflict.
    constexpr auto HasModeSetBetween = PrevNeighbor
                                           ? &ModeSetOptimizer::hasModeSetBefore
                                           : &ModeSetOptimizer::hasModeSetAfter;
    if ((this->*HasModeSetBetween)(MBBIdx, InstrIdx))
      return;

    LLVM_DEBUG(dbgs() << "    Resolving default pin for " << printOprdType(Oprd)
                      << " in MBB#" << MBB.MBB.getNumber() << '\n');
    (this->*PlaceAround)(MBBIdx, InstrIdx);
    return;
  }

  // A MODE-set between the register and its neighbor avoids a conflict.
  const auto &[AfterIdx, BeforeIdx] =
      PrevNeighbor ? std::pair<unsigned, unsigned>{NeighborIdx, InstrIdx}
                   : std::pair<unsigned, unsigned>{InstrIdx, NeighborIdx};
  if (hasModeSetBetween(MBBIdx, AfterIdx, BeforeIdx))
    return;

  // A neighbor register pinned in a non-preferred group constitutes a conflict.
  // Physical registers are pinned by definition.
  Register NeighborReg = MBB.getInstructions()[NeighborIdx].Oprds[Oprd];
  MSBGroup NeighborGroup = getVGPRGroup(NeighborReg, VRM);
  if (PreferredGroup == NeighborGroup)
    return;
  OptReg *NeighborOptReg = OptRegs[NeighborReg];
  if (NeighborOptReg && !NeighborOptReg->isPinned())
    return;

  LLVM_DEBUG(dbgs() << "    Resolving conflict with neighbor "
                    << printReg(NeighborReg, &VRM.getTargetRegInfo(), 0,
                                &VRM.getRegInfo())
                    << " for operand type " << printOprdType(Oprd) << " in MBB#"
                    << MBB.MBB.getNumber() << '\n');
  (this->*PlaceAround)(MBBIdx, InstrIdx);
}

bool ModeSetOptimizer::resolveConflictingPins(OptReg &Reg) {
  if (Reg.getPinGroups().count() <= 1)
    return false;

  LLVM_DEBUG(dbgs() << "  Resolving conflicts for " << Reg.print(VRM) << '\n');

  // Only one MSB group with pinned neighbors must remain.
  MSBGroup PreferredGroup = selectPreferredMSBGroup(Reg);
  assert(PreferredGroup < NumMSBGroups && "invalid group");
  LLVM_DEBUG(dbgs() << "    Preferred group is " << printGroup(PreferredGroup)
                    << '\n');

  for (const OptReg::Coordinates &Position : Reg.getOccurrences()) {
    resolveConflictWithNeighbor</*IsNeighborBefore=*/true>(Reg, PreferredGroup,
                                                           Position);
    resolveConflictWithNeighbor</*IsNeighborBefore=*/false>(Reg, PreferredGroup,
                                                            Position);
  }

  LLVM_DEBUG(dbgs() << "  | New register score: " << Reg.print(VRM) << '\n');

  // It is possible that the number of pinned groups was reduced to zero when
  // all of the preferred group's pins were close to other groups' respective
  // pins.
  assert(Reg.getPinGroups().count() <= 1 && "at most one pin");
  return true;
}

bool ModeSetOptimizer::shouldBePinned(const OptReg &Reg) const {
  for (MSBGroup Group : seq(NumMSBGroups)) {
    if (Reg.getGroupScore(Group) == 0)
      continue;
    if (Group != Reg.getMSB())
      return false;
  }
  return true;
}

bool ModeSetOptimizer::pinIfEligible(OptReg &Reg) {
  if (Reg.isPinned() || !shouldBePinned(Reg))
    return false;
  Reg.pinMSBGroup();
  // Neighbors of registers which became pinned may now have conflicts.
  for (const auto &[NeighborReg, _] : Reg.getNeighbors())
    CheckResolveConflict.set(NeighborReg->getVirtIndex());
  return true;
}

void ModeSetOptimizer::regChangedGroup(OptReg &Reg, BitVector &ScoreChanged) {
  // The candidate register and its neighbors had their score changed; they may
  // also be eligible for pinning.
  pinIfEligible(Reg);
  LLVM_DEBUG({
    if (Reg.isPinned())
      dbgs() << "  | Pinned " << Reg.print(VRM) << '\n';
  });
  ScoreChanged.set(Reg.getVirtIndex());

  for (const auto &[NeighborReg, _] : Reg.getNeighbors()) {
    ScoreChanged.set(NeighborReg->getVirtIndex());
    if (!pinIfEligible(*NeighborReg))
      continue;
    LLVM_DEBUG(dbgs() << "  | Pinned " << NeighborReg->print(VRM) << '\n');

    // Pinning a register impacts its neighbors' respective score. However, they
    // cannot become newly pinnable themselves because pin-eligibility is
    // independent of whether score contributions come from pinned or unpinned
    // neighbors.
    for (const auto &[SecondDegNeighbor, _] : NeighborReg->getNeighbors())
      ScoreChanged.set(SecondDegNeighbor->getVirtIndex());
  }

  // A score change may mean the register now has a conflict.
  CheckResolveConflict |= ScoreChanged;
}

bool ModeSetOptimizer::resolveConflictsAndPinRegs() {
  LLVM_DEBUG(dbgs() << "* Resolving conflicts and pins:\n");
  bool AnyChange = false;
  do {
    // Pin eligible registers.
    for (unsigned VirtRegIdx : CheckShouldBePinned.set_bits()) {
      if (!pinIfEligible(OptRegs[VirtRegIdx]))
        continue;
      LLVM_DEBUG(dbgs() << "  Pinned " << OptRegs[VirtRegIdx].print(VRM)
                        << '\n');
      AnyChange = true;
    }
    CheckShouldBePinned.reset();

    // Conflict resolution.
    for (unsigned VirtRegIdx : CheckResolveConflict.set_bits())
      AnyChange |= resolveConflictingPins(OptRegs[VirtRegIdx]);
    CheckResolveConflict.reset();
  } while (CheckShouldBePinned.any());
  return AnyChange;
}

bool OptRegCandidate::operator<(const OptRegCandidate &Other) const {
  // Registers without targets are not useful candidates. Pinned registers have
  // no targets by construction so they get caught here as well.
  if (Other.Targets.none())
    return Targets.none();
  if (Targets.none())
    return true;

  // Earlier/Smaller epoch wins.
  if (Epoch != Other.Epoch)
    return Other.Epoch < Epoch;

  // Bigger pin-state wins. This generally favors MSB group changes toward
  // groups with bigger number of pinned neighbors in.
  if (NeighboringPins != Other.NeighboringPins)
    return NeighboringPins < Other.NeighboringPins;

  // Higher benefit wins.
  if (Benefit != Other.Benefit)
    return Benefit < Other.Benefit;

  // Break ties with unique virtual register index.
  return Reg.getVirtIndex() < Other.Reg.getVirtIndex();
}

void OptRegCandidate::recomputeTargets() {
  Targets.reset();
  if (Reg.isPinned())
    return;

  SmallBitVector PinGroups = Reg.getPinGroups();
  if (PinGroups.count() > 1) {
    // Registers with unresolved conflicts should not be re-assigned until we
    // have resolved them.
    return;
  }
  const unsigned CurrentScore = Reg.getCurrentGroupScore();

  // The overall benefit of moving MSB group reflects the distribution of scores
  // over all MSB groups. We want to favor registers with highly unbalanced
  // per-group score, at the extreme registers whose neighborhood is entirely
  // assigned to a single MSB group. On the contrary, registers whose
  // neighborhood is roughly evenly split between all MSB groups are not that
  // profitable to re-assign, even if an MSB group with a higher score than the
  // current one the register is in exists.
  Benefit = CurrentScore;
  unsigned MaxGroupScore = CurrentScore;
  for (MSBGroup Group : seq(NumMSBGroups)) {
    if (Group == Reg.getMSB())
      continue;
    const unsigned GroupScore = Reg.getGroupScore(Group);
    if (GroupScore > MaxGroupScore) {
      // The current best groups' score was counted positively once before, but
      // we now want to count it negatively.
      Benefit -= MaxGroupScore * 2;
      // The new highest group score is counted positively.
      Benefit += GroupScore;
      // This group becomes the only target.
      Targets.reset();
      Targets.set(Group);
      MaxGroupScore = GroupScore;
      continue;
    }
    // GroupScore <= MaxGroupScore

    Benefit -= GroupScore;
    // This group is a good target only when it has the highest score we have
    // seen so far and that score is above the current group's score.
    if (GroupScore != CurrentScore && GroupScore == MaxGroupScore)
      Targets.set(Group);
  }
  assert(!Targets.test(Reg.getMSB()) && "current group cannot be target");
  if (Targets.none())
    return;

  // We want to favor registers which would benefit from being re-assigned to
  // the single MSB group in which they have pinned neighbors (if there is
  // one), as this is likely to resolve conflicts in the future without having
  // to place MODE-setting instructions.
  if (PinGroups.none()) {
    NeighboringPins = PinState::NoPin;
  } else {
    const MSBGroup SinglePin = PinGroups.find_first();
    NeighboringPins = (SinglePin == Reg.getMSB() || !Targets.test(SinglePin))
                          ? PinState::PinInBadGroup
                          : PinState::TargetIsPin;
  }
}

MaxHeap::MaxHeap(OptimizableRegs &OptRegs) {
  for (OptReg &Reg : OptRegs) {
    if (Reg.isPinned())
      continue;

    const unsigned SlotIdx = Slots.size();
    const unsigned HeapIdx = HeapToSlot.size();
    Slots.emplace_back(Reg, HeapIdx);
    HeapToSlot.push_back(SlotIdx);
    OptRegToSlotIdx.insert({&Reg, SlotIdx});
    siftUp(HeapIdx);
  }
}

void MaxHeap::reorderIfExists(const OptReg &Reg) {
  auto Cand = OptRegToSlotIdx.find(&Reg);
  if (Cand == OptRegToSlotIdx.end())
    return;
  Slot &S = Slots[Cand->second];
  S.Cand.recomputeTargets();

  // Re-order the tree around the updated slot.
  if (!siftUp(S.HeapIdx))
    siftDown(S.HeapIdx);
}

bool MaxHeap::siftUp(unsigned HeapIdx) {
  const unsigned SlotIdx = HeapToSlot[HeapIdx];
  bool Moved = false;
  while (HeapIdx != 0) {
    const unsigned Parent = (HeapIdx - 1) / 2;
    if (!(Slots[HeapToSlot[Parent]].Cand < Slots[SlotIdx].Cand))
      break;
    place(HeapIdx, HeapToSlot[Parent]);
    HeapIdx = Parent;
    Moved = true;
  }
  if (Moved)
    place(HeapIdx, SlotIdx);
  return Moved;
}

bool MaxHeap::siftDown(unsigned HeapIdx) {
  const unsigned HeapSize = HeapToSlot.size();
  const unsigned SlotIdx = HeapToSlot[HeapIdx];
  bool Moved = false;
  while (true) {
    const unsigned Left = 2 * HeapIdx + 1;
    const unsigned Right = Left + 1;

    unsigned LargestHeapIdx = HeapIdx;
    unsigned LargestSlotIdx = SlotIdx;
    if (Left < HeapSize &&
        Slots[LargestSlotIdx].Cand < Slots[HeapToSlot[Left]].Cand) {
      LargestHeapIdx = Left;
      LargestSlotIdx = HeapToSlot[Left];
    }
    if (Right < HeapSize &&
        Slots[LargestSlotIdx].Cand < Slots[HeapToSlot[Right]].Cand)
      LargestHeapIdx = Right;

    if (LargestHeapIdx == HeapIdx)
      break;
    place(HeapIdx, HeapToSlot[LargestHeapIdx]);
    HeapIdx = LargestHeapIdx;
    Moved = true;
  }
  if (Moved)
    place(HeapIdx, SlotIdx);
  return Moved;
}

/// Returns the number of 32-bit lanes of registers in \p RC.
static unsigned getNumLanes(const TargetRegisterClass &RC) {
  return divideCeil(RC.getSizeInBits(), 32);
}

VirtRegReMap::VirtRegReMap(LiveRegMatrix &LRM, LiveIntervals &LIS,
                           const MachineFunction &MF, const VirtRegMap &VRM)
    : LRM(LRM), LIS(LIS), VRM(VRM),
      TRI(*static_cast<const SIRegisterInfo *>(&VRM.getTargetRegInfo())) {
  RCI.runOnMachineFunction(MF);

  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIMachineFunctionInfo &MFI = *MF.getInfo<SIMachineFunctionInfo>();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const unsigned DynamicVGPRBlockSize = MFI.getDynamicVGPRBlockSize();

  // The function's current occupancy is the lowest of the recorded occupancy
  // and the one allowed by non-reserved VGPRs currently in use, which may
  // already exceed the recorded occupancy's budget.
  unsigned Occupancy =
      std::min(MFI.getOccupancy(),
               ST.getOccupancyWithNumVGPRs(
                   TRI.getNumNeededRegs(AMDGPU::VGPR_32RegClass, RCI, LRM, MRI),
                   DynamicVGPRBlockSize));
  VGPRBudget = ST.getMaxNumVGPRs(Occupancy, DynamicVGPRBlockSize);

  // Unused callee-saved registers in callable functions must not be
  // re-assigned to, since that would introduce extra saves/restores in the
  // prologue/epilogue. Mark every register overlapping one so that checking a
  // candidate is a single lookup.
  const MCPhysReg *CSRList = MRI.getCalleeSavedRegs();
  if (CSRList && *CSRList) {
    UnusedCSRegs.resize(TRI.getNumRegs());
    for (; *CSRList; ++CSRList) {
      MCRegister CSR = *CSRList;
      if (MRI.isPhysRegUsed(CSR, /*SkipRegMaskTest=*/true) ||
          LRM.isPhysRegUsed(CSR))
        continue;
      for (MCRegAliasIterator AI(CSR, &TRI, /*IncludeSelf=*/true); AI.isValid();
           ++AI)
        UnusedCSRegs.set(*AI);
    }
  }
}

void VirtRegReMap::getAntiHintRegUnits(Register VirtReg,
                                       BitVector &AntiHintUnits) const {
  assert(VirtReg.isVirtual() && "expected virtreg");
  AntiHintUnits.resize(TRI.getNumRegUnits());
  const MachineRegisterInfo &MRI = VRM.getRegInfo();
  SmallVector<MCPhysReg> AntiHints;
  for (Register VirtReg : MRI.getRegAllocationAntiHints(VirtReg)) {
    assert(VirtReg.isVirtual() && "expected virtreg");
    MCRegister PhysReg = VRM.getPhys(VirtReg);
    // It is possible the virtual register is no longer part of the MIR.
    if (!PhysReg.isValid())
      continue;
    for (MCRegUnit Unit : TRI.regunits(PhysReg))
      AntiHintUnits.set(static_cast<unsigned>(Unit));
  }
}

bool VirtRegReMap::tryReAssign(OptReg &Reg,
                               const SmallBitVector &TargetGroups) {
  assert(!TargetGroups.test(Reg.getMSB()) && "target is current MSB group");

  Register VirtReg = Reg.getVirt();
  const LiveInterval &LI = LIS.getInterval(VirtReg);
  MCRegister OriginalPhys = VRM.getPhys(VirtReg);
  const MachineRegisterInfo &MRI = VRM.getRegInfo();
  const TargetRegisterClass *RC = MRI.getRegClass(VirtReg);
  const unsigned NumLanes = getNumLanes(*RC);

  // When the currently assigned physical register crosses into the next MSB
  // group and that group is a target group, we have to unassign the original
  // interval as to not cause spurious interferences with candidate physical
  // registers at the beginning of the next group. This avoids
  // unassigning/re-assigning the same physical register in most failed
  // re-assignments.
  const bool UnassignOriginalReg = regCrossesGroupBoundary(OriginalPhys, *RC) &&
                                   TargetGroups.test(Reg.getMSB() + 1);
  if (UnassignOriginalReg)
    LRM.unassign(LI);

  // Do not re-assign to a physical register that an anti-hinted virtual
  // register is currently assigned to.
  BitVector AntiHintUnits;
  getAntiHintRegUnits(VirtReg, AntiHintUnits);

  for (MCPhysReg CandPhysReg : RCI.getOrder(RC)) {
    // The candidate must be in the current occupancy's VGPR budget.
    if (TRI.getHWRegIndex(CandPhysReg) + NumLanes > VGPRBudget)
      continue;

    // The candidate must be in the target group, not anti-hinted, and available
    // over the register's live interval.
    MSBGroup CandGroup = getVGPRGroup(CandPhysReg, VRM);
    if (!TargetGroups.test(CandGroup) || overlapsUnusedCSR(CandPhysReg) ||
        isAntiHinted(CandPhysReg, AntiHintUnits) ||
        LRM.checkInterference(LI, CandPhysReg) != LiveRegMatrix::IK_Free)
      continue;

    if (!UnassignOriginalReg)
      LRM.unassign(LI);
    LRM.assign(LI, CandPhysReg);
    Reg.notifyPhysAssignmentChanged(getVGPRGroup(CandPhysReg, VRM));
    return true;
  }

  // We failed to find a register.
  if (UnassignOriginalReg)
    LRM.assign(LI, OriginalPhys);
  return false;
}

bool VirtRegReMap::regCrossesGroupBoundary(
    MCRegister PhysReg, const TargetRegisterClass &RC) const {
  const unsigned NumLanes = getNumLanes(RC);
  if (NumLanes == 1)
    return false;

  unsigned Idx = TRI.getHWRegIndex(PhysReg);
  MSBGroup PhysRegGroup = Idx >> GroupSizeLog2;
  return Idx + NumLanes > (PhysRegGroup + 1) * GroupSize;
}

bool AMDGPUOptimizeVGPREncoding::run(MachineFunction &MF) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  if (DisablePass || !ST.hasVGPRMSBs())
    return false;
  // Only run when the function is not re-scheduled after register allocation.
  if (PostRASchedEnabled && AMDGPU::isPostRASchedulingEnabled(MF))
    return false;

  LLVM_DEBUG(dbgs() << "*** AMDGPUOptimizeVGPREncoding on " << MF.getName()
                    << " ***\n");
  const MachineRegisterInfo &MRI = VRM.getRegInfo();

  // Analyze MODE-usage in each block, keeping track of which virtual registers
  // are used in relevant instruction operands.
  BitVector OptVirtRegs(MRI.getNumVirtRegs()), Pinned(MRI.getNumVirtRegs());
  SmallVector<MBBModeUsage> ModeUsage;
  ModeUsage.reserve(MF.getNumBlockIDs());
  for (const MachineBasicBlock &MBB : MF)
    ModeUsage.emplace_back(MBB, OptVirtRegs, Pinned);
  LLVM_DEBUG({
    dbgs() << "* Per-block MODE-usage:\n";
    for (const MBBModeUsage &MBB : ModeUsage) {
      dbgs() << "  MBB #" << MBB.MBB.getNumber() << ":\n" << MBB.print(VRM);
    }
  });

  OptimizableRegs OptRegs(OptVirtRegs, Pinned, ModeUsage, VRM);
  ModeSetOptimizer Optimizer(OptRegs, ModeUsage, VRM);
  VirtRegReMap VRRM(LRM, LIS, MF, VRM);

  bool Changed = false;
  do {
    LLVM_DEBUG(dbgs() << Optimizer.print(VRM));

    // Constructs a max-heap with all remaining unpinned registers that are
    // candidates for re-assignment.
    //
    // FIXME: There is no need to re-construct the heap every time, we can just
    // let pinned registers fall to the bottom of it since they have no target
    // MSB group by construction.
    MaxHeap AllCandidates(OptRegs);
    LLVM_DEBUG(dbgs() << AllCandidates.print(VRM, LIS));

    // Incremented at each successful register re-assignment, which may unblock
    // previously failed attempts at re-assigning.
    unsigned Epoch = OptRegCandidate::StartEpoch + 1;

    // Keeps track of which optimizable virtual registers have their score
    // changed by re-assignments.
    BitVector ScoreChanged(OptRegs.getNumVirtRegs());

    // Only accepting profitable candidates guarantees forward progress
    // because re-assigning to target groups increases the combined score, which
    // is upper-bounded by the number of neighboring relationships between all
    // registers (itself only decreasing after initialization).
    while (OptRegCandidate *Candidate = AllCandidates.getMostProfitable()) {
      OptReg &Reg = Candidate->Reg;
      LLVM_DEBUG({
        dbgs() << "  Attempting re-assignment of " << Candidate->print(VRM)
               << '\n';
        for (const auto &[NeighborReg, _] : Reg.getNeighbors())
          dbgs() << "    " << NeighborReg->print(VRM) << '\n';
      });

      // This catches a second evaluation of the same candidate under the same
      // exact conditions, which would fail again.
      if (Candidate->setEpoch(Epoch)) {
        LLVM_DEBUG(dbgs() << "  | No more useful candidates!\n");
        break;
      }
      ScoreChanged.reset();

      // The candidate's epoch changed.
      ScoreChanged.set(Candidate->Reg.getVirtIndex());

      // Attempts re-assignment to a better MSB group.
      if (VRRM.tryReAssign(Reg, Candidate->Targets)) {
        LLVM_DEBUG(dbgs() << "  | SUCCESS: Assigned to free physical register "
                          << printReg(VRM.getPhys(Reg.getVirt()),
                                      ST.getRegisterInfo(), 0, &MF.getRegInfo())
                          << '\n');
        ++Epoch;
        Optimizer.regChangedGroup(Reg, ScoreChanged);
      }

      // Optimizable registers whose score changed need to be re-ordered within
      // the max-heap.
      for (unsigned VirtRegIdx : ScoreChanged.set_bits())
        AllCandidates.reorderIfExists(OptRegs[VirtRegIdx]);
    }
    Changed |= (Epoch != OptRegCandidate::StartEpoch + 1);
  } while (Optimizer.resolveConflictsAndPinRegs());

  LLVM_DEBUG(dbgs() << Optimizer.print(VRM));
  return Changed;
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)

Printable MBBModeUsage::print(const VirtRegMap &VRM) const {
  // 16 characters is enough for a virtual register with 9 digits, or to
  // display the beginning of a wide physical register.
  static constexpr unsigned ColumnWidth = 16;

  return Printable([&](raw_ostream &OS) {
    const MachineRegisterInfo &MRI = VRM.getRegInfo();

    // Display operand type names.
    OS << "    [  ";
    for (OprdType Oprd : seq(NumOprdTypes)) {
      SmallString<ColumnWidth> Buf;
      raw_svector_ostream OprdStream(Buf);
      OprdStream << printOprdType(Oprd);
      StringRef OprdStr = OprdStream.str();
      OprdStr = OprdStr.take_front(ColumnWidth - 2);
      OS << OprdStr << indent(ColumnWidth - OprdStr.size());
    }
    OS << "  ]\n";

    for (const ModeInstr &Instr : Instructions) {
      OS << "    [  ";
      for (const auto &[Oprd, Reg] : enumerate(Instr.Oprds)) {
        if (!Reg) {
          OS << '|' << indent(ColumnWidth - 1);
          // No operand of that type for that instruction means no MSB
          // requirement.
          continue;
        }

        SmallString<ColumnWidth> Buf;
        raw_svector_ostream RegStream(Buf);
        RegStream << printReg(Reg, &VRM.getTargetRegInfo(), 0, &MRI);
        StringRef RegStr = RegStream.str();
        RegStr = RegStr.take_front(ColumnWidth);
        OS << RegStr << indent(ColumnWidth - RegStr.size());
      }
      OS << "  ]\n";
    }
  });
}

Printable OptReg::print(const VirtRegMap &VRM) const {
  return Printable([&](raw_ostream &OS) {
    const auto &TRI =
        *static_cast<const SIRegisterInfo *>(&VRM.getTargetRegInfo());
    const MachineRegisterInfo &MRI = VRM.getRegInfo();
    OS << printReg(VirtReg, &TRI, 0, &MRI) << '/'
       << printReg(VRM.getPhys(VirtReg), &TRI, 0, &MRI) << '/'
       << printGroup(getVGPRGroup(VirtReg, VRM));
    if (isPinned())
      OS << " (pinned)";
    OS << " [";
    for (MSBGroup Group : seq(NumMSBGroups)) {
      OS << (Group == MSB ? '+' : '-') << Score[Group] << '('
         << PinnedScore[Group] << ')';
      if (Group != NumMSBGroups - 1)
        OS << ", ";
    }
    OS << ']';
  });
}

Printable ModeSetOptimizer::print(const VirtRegMap &VRM) const {
  return Printable([&](raw_ostream &OS) {
    OS << "* Optimization status:\n  Optimizable registers:\n";
    for (const OptReg &Reg : OptRegs) {
      OS << "    " << Reg.print(VRM) << '\n';
      for (const auto &[NeighborReg, NumOcc] : Reg.getNeighbors())
        OS << "      [" << NumOcc << "] " << NeighborReg->print(VRM) << '\n';
    }

    OS << "  MODE-set placement:\n";
    unsigned NumModeSetPlaced = 0;
    for (const auto &[MBBIdx, MBB] : enumerate(ModeUsage)) {
      unsigned NumModeSetInBlock = ModeSetPlacement[MBBIdx].count();
      if (NumModeSetInBlock == 0)
        continue;
      OS << "    MBB #" << MBB.MBB.getNumber() << " has " << NumModeSetInBlock
         << " simulated MODE-sets\n";
      NumModeSetPlaced += NumModeSetInBlock;
    }
    OS << "  " << NumModeSetPlaced
       << " simulated MODE-sets were placed in total\n";
  });
}

Printable OptRegCandidate::print(const VirtRegMap &VRM) const {
  return Printable([&](raw_ostream &OS) {
    OS << Reg.print(VRM);
    if (Targets.none()) {
      OS << " has no targets";
      return;
    }

    auto PrintMoveScore = [&](MSBGroup MSB) {
      OS << printGroup(MSB) << "(+"
         << Reg.getGroupScore(MSB) - Reg.getCurrentGroupScore() << ')';
    };

    OS << " move to ";
    for (MSBGroup Dst : drop_end(Targets.set_bits())) {
      PrintMoveScore(Dst);
      OS << " / ";
    }
    PrintMoveScore(Targets.find_last());
    OS << " with benefit " << Benefit << " (";
    switch (NeighboringPins) {
    case PinState::PinInBadGroup:
      OS << "bad pin";
      break;
    case PinState::NoPin:
      OS << "no pin";
      break;
    case PinState::TargetIsPin:
      OS << "move to pin";
      break;
    }
    OS << ") @ " << "epoch " << Epoch;
  });
}

Printable MaxHeap::print(const VirtRegMap &VRM,
                         const LiveIntervals &LIS) const {
  return Printable([&](raw_ostream &OS) {
    auto PrintRegsList = [&](ArrayRef<const OptRegCandidate *> Cands,
                             StringRef Name) {
      OS << "      " << Name << " (" << Cands.size() << " registers):\n";
      for (const OptRegCandidate *Cand : Cands)
        OS << "        " << Cand->print(VRM) << '\n';
    };

    auto PrintRegs = [&](ArrayRef<const OptRegCandidate *> Cands) -> void {
      using PinState = OptRegCandidate::PinState;
      // Group candidates per pin state.
      SmallDenseMap<PinState, SmallVector<const OptRegCandidate *>, 4>
          CandsPerPinState;
      SmallVector<const OptRegCandidate *> NoTargets;
      for (const OptRegCandidate *Cand : Cands) {
        if (Cand->Targets.any())
          CandsPerPinState[Cand->NeighboringPins].push_back(Cand);
        else
          NoTargets.push_back(Cand);
      }
      PrintRegsList(CandsPerPinState[PinState::TargetIsPin], "Good pin");
      PrintRegsList(CandsPerPinState[PinState::NoPin], "No pin");
      PrintRegsList(CandsPerPinState[PinState::PinInBadGroup], "Bad pin");
      PrintRegsList(NoTargets, "No target");
    };

    // Group candidates per MBB for displaying.
    DenseMap<const MachineBasicBlock *, SmallVector<const OptRegCandidate *>>
        CandsPerMBB;
    for (const Slot &S : Slots) {
      const OptRegCandidate &Cand = S.Cand;
      const MachineBasicBlock *MBB =
          LIS.intervalIsInOneMBB(LIS.getInterval(Cand.Reg.getVirt()));
      CandsPerMBB[MBB].push_back(&Cand);
    }

    OS << "* Starting re-assignment phase:\n  Candidates:\n";
    OS << "    Global (" << CandsPerMBB[nullptr].size() << " registers):\n";
    PrintRegs(CandsPerMBB[nullptr]);
    for (const auto &[MBB, Cands] : CandsPerMBB) {
      if (!MBB)
        continue;
      OS << "    MBB #" << MBB->getNumber() << " (" << Cands.size()
         << " registers)\n";
      PrintRegs(Cands);
    }
  });
}

#endif

namespace {
class AMDGPUOptimizeVGPREncodingLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPUOptimizeVGPREncodingLegacy(bool PostRASchedEnabled = false)
      : MachineFunctionPass(ID), PostRASchedEnabled(PostRASchedEnabled) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override {
    return "AMDGPU Optimize VGPR Encoding";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.addRequired<VirtRegMapWrapperLegacy>();
    AU.addRequired<LiveRegMatrixWrapperLegacy>();
    AU.addRequired<SlotIndexesWrapperPass>();
    AU.addPreserved<LiveIntervalsWrapperPass>();
    AU.addPreserved<VirtRegMapWrapperLegacy>();
    AU.addPreserved<LiveRegMatrixWrapperLegacy>();
    AU.addPreserved<SlotIndexesWrapperPass>();
    AU.addPreserved<LiveDebugVariablesWrapperLegacy>();
    AU.addPreserved<LiveStacksWrapperLegacy>();
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

private:
  /// Whether the post-RA machine scheduler is part of the pass pipeline.
  bool PostRASchedEnabled;
};
} // namespace

INITIALIZE_PASS_BEGIN(AMDGPUOptimizeVGPREncodingLegacy, DEBUG_TYPE,
                      "AMDGPU Optimize VGPR Encoding", false, false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(VirtRegMapWrapperLegacy)
INITIALIZE_PASS_DEPENDENCY(LiveRegMatrixWrapperLegacy)
INITIALIZE_PASS_DEPENDENCY(SlotIndexesWrapperPass)
INITIALIZE_PASS_END(AMDGPUOptimizeVGPREncodingLegacy, DEBUG_TYPE,
                    "AMDGPU Optimize VGPR Encoding", false, false)

char AMDGPUOptimizeVGPREncodingLegacy::ID = 0;

char &llvm::AMDGPUOptimizeVGPREncodingLegacyID =
    AMDGPUOptimizeVGPREncodingLegacy::ID;

bool AMDGPUOptimizeVGPREncodingLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;

  VirtRegMap &VRM = getAnalysis<VirtRegMapWrapperLegacy>().getVRM();
  LiveIntervals &LIS = getAnalysis<LiveIntervalsWrapperPass>().getLIS();
  LiveRegMatrix &LRM = getAnalysis<LiveRegMatrixWrapperLegacy>().getLRM();
  return AMDGPUOptimizeVGPREncoding(VRM, LIS, LRM, PostRASchedEnabled).run(MF);
}

FunctionPass *
llvm::createAMDGPUOptimizeVGPREncodingLegacyPass(bool PostRASchedEnabled) {
  return new AMDGPUOptimizeVGPREncodingLegacy(PostRASchedEnabled);
}

PreservedAnalyses
AMDGPUOptimizeVGPREncodingPass::run(MachineFunction &MF,
                                    MachineFunctionAnalysisManager &MFAM) {

  VirtRegMap &VRM = MFAM.getResult<VirtRegMapAnalysis>(MF);
  LiveIntervals &LIS = MFAM.getResult<LiveIntervalsAnalysis>(MF);
  LiveRegMatrix &LRM = MFAM.getResult<LiveRegMatrixAnalysis>(MF);
  if (!AMDGPUOptimizeVGPREncoding(VRM, LIS, LRM, PostRASchedEnabled).run(MF))
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<LiveIntervalsAnalysis>();
  PA.preserve<SlotIndexesAnalysis>();
  PA.preserve<LiveDebugVariablesAnalysis>();
  PA.preserve<LiveStacksAnalysis>();
  PA.preserve<VirtRegMapAnalysis>();
  PA.preserve<LiveRegMatrixAnalysis>();
  return PA;
}
