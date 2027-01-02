//===-- SIModeRegister.cpp - Mode Register --------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// This pass inserts changes to the Mode register settings as required.
/// It deals with the Double Precision Floating Point rounding mode setting
/// and, in functions with saturating FP8/BF8 conversions, the FP16_OVFL bit.
///
//===----------------------------------------------------------------------===//
//
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include <optional>
#include <queue>

#define DEBUG_TYPE "si-mode-register"

STATISTIC(NumSetregInserted, "Number of setreg of mode register inserted.");

using namespace llvm;

struct Status {
  // Mask is a bitmask where a '1' indicates the corresponding Mode bit has a
  // known value
  unsigned Mask = 0;
  unsigned Mode = 0;

  Status() = default;

  Status(unsigned NewMask, unsigned NewMode) : Mask(NewMask), Mode(NewMode) {
    Mode &= Mask;
  };

  // merge two status values such that only values that don't conflict are
  // preserved
  Status merge(const Status &S) const {
    return Status((Mask | S.Mask), ((Mode & ~S.Mask) | (S.Mode & S.Mask)));
  }

  // merge an unknown value by using the unknown value's mask to remove bits
  // from the result
  Status mergeUnknown(unsigned newMask) {
    return Status(Mask & ~newMask, Mode & ~newMask);
  }

  // intersect two Status values to produce a mode and mask that is a subset
  // of both values
  Status intersect(const Status &S) const {
    unsigned NewMask = (Mask & S.Mask) & (Mode ^ ~S.Mode);
    unsigned NewMode = (Mode & NewMask);
    return Status(NewMask, NewMode);
  }

  // produce the delta required to change the Mode to the required Mode
  Status delta(const Status &S) const {
    return Status((S.Mask & (Mode ^ S.Mode)) | (~Mask & S.Mask), S.Mode);
  }

  bool operator==(const Status &S) const {
    return (Mask == S.Mask) && (Mode == S.Mode);
  }

  bool operator!=(const Status &S) const { return !(*this == S); }

  bool isCompatible(Status &S) {
    return ((Mask & S.Mask) == S.Mask) && ((Mode & S.Mask) == S.Mode);
  }

  // True if no bit known in both has different values, e.g. {FP16_OVFL=0} and
  // {DP_ROUND=RNE, FP16_OVFL=0} combine.
  bool isCombinable(Status &S) { return !(Mask & S.Mask & (Mode ^ S.Mode)); }
};

// A setreg Phase 1 needs past the block's FirstInsertionPoint.
struct PendingSetreg {
  MachineInstr *InsertionPoint;

  // The block local mode where the setreg's group starts and ends.
  Status Start;
  Status End;

  // The starting mode used by Phase 1 without predecessor information.
  Status IPChange;
};

class BlockData {
public:
  // The Status that represents the mode register settings required by the
  // FirstInsertionPoint (if any) in this block. Calculated in Phase 1.
  Status Require;

  // The Status that represents the net changes to the Mode register made by
  // this block, Calculated in Phase 1.
  Status Change;

  // The Status that represents the mode register settings on exit from this
  // block. Calculated in Phase 2.
  std::optional<Status> Exit;

  // The Status that represents the intersection of exit Mode register settings
  // from all predecessor blocks. Calculated in Phase 2, and used by Phase 3.
  Status Pred;

  // In Phase 1 we record the first instruction that has a mode requirement,
  // which is used in Phase 3 if we need to insert a mode change.
  MachineInstr *FirstInsertionPoint = nullptr;

  // Call and return sites, each paired with the block local mode changes that
  // precede it. Phase 3 merges the pair with Pred to get the mode at the site.
  SmallVector<std::pair<MachineInstr *, Status>, 2> BoundarySites;

  // Phase 3 inserts these once Pred is known, so a field Pred already holds
  // is not set again.
  SmallVector<PendingSetreg, 2> PendingSetregs;

  BlockData() = default;
};

namespace {

class SIModeRegister {
public:
  std::vector<std::unique_ptr<BlockData>> BlockInfo;
  std::queue<MachineBasicBlock *> Phase2List;

  // The default mode register setting currently only caters for the floating
  // point double precision rounding mode.
  // We currently assume the default rounding mode is Round to Nearest
  // NOTE: this should come from a per function rounding mode setting once such
  // a setting exists.
  unsigned DefaultMode = FP_ROUND_ROUND_TO_NEAREST;
  Status DefaultStatus =
      Status(FP_ROUND_MODE_DP(0x3), FP_ROUND_MODE_DP(DefaultMode));

  bool Changed = false;

  // Set during Phase 1. A restore at a boundary would undo an explicit request,
  // so the mixed case is not handled.
  bool AnyNonDefaultMode = false;
  bool AnyWritesTrackedMode = false;

  // Set in functions with conversions that need FP16_OVFL set. Every other
  // instruction that reads the Mode register then needs FP16_OVFL clear.
  bool TrackFP16Ovfl = false;

  bool run(MachineFunction &MF);

  void processBlockPhase1(MachineBasicBlock &MBB, const SIInstrInfo *TII);

  void processBlockPhase2(MachineBasicBlock &MBB, const SIInstrInfo *TII);

  void processBlockPhase3(MachineBasicBlock &MBB, const SIInstrInfo *TII);

  Status getInstructionMode(MachineInstr &MI, const SIInstrInfo *TII);

  Status getRoundingMode(MachineInstr &MI, const SIInstrInfo *TII);

  Status getOverflowMode(MachineInstr &MI, const SIInstrInfo *TII);

  void insertSetreg(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                    const SIInstrInfo *TII, Status InstrMode);
};

class SIModeRegisterLegacy : public MachineFunctionPass {
public:
  static char ID;

  SIModeRegisterLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};
} // End anonymous namespace.

INITIALIZE_PASS(SIModeRegisterLegacy, DEBUG_TYPE,
                "Insert required mode register values", false, false)

char SIModeRegisterLegacy::ID = 0;

char &llvm::SIModeRegisterID = SIModeRegisterLegacy::ID;

FunctionPass *llvm::createSIModeRegisterPass() {
  return new SIModeRegisterLegacy();
}

static bool isFPTruncRoundPseudo(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case AMDGPU::FPTRUNC_ROUND_F16_F32_PSEUDO:
  case AMDGPU::FPTRUNC_ROUND_F16_F32_PSEUDO_fake16_e32:
  case AMDGPU::FPTRUNC_ROUND_F16_F32_PSEUDO_t16_e64:
  case AMDGPU::FPTRUNC_ROUND_F32_F64_PSEUDO:
  case AMDGPU::FPTRUNC_ROUND_F16_F32_SALU_PSEUDO:
    return true;
  default:
    return false;
  }
}

// Returns the real opcode of a conversion that needs FP16_OVFL set, e.g.
// V_CVT_PK_FP8_F32_sat_t16_e64 -> V_CVT_PK_FP8_F32_t16_e64.
static std::optional<unsigned> getFP16OvflRealOpc(unsigned Opc) {
  const AMDGPU::FP16OvflSatMappingInfo *Info =
      AMDGPU::getFP16OvflSatMappingInfo(Opc);
  return Info ? std::optional<unsigned>(Info->RealOpcode) : std::nullopt;
}

// True if MF has a conversion that needs FP16_OVFL set.
static bool hasFP16OvflConv(const MachineFunction &MF) {
  return any_of(MF, [](const MachineBasicBlock &MBB) {
    return any_of(MBB, [](const MachineInstr &MI) {
      return getFP16OvflRealOpc(MI.getOpcode()).has_value();
    });
  });
}

// The opcodes for which getInstructionMode below returns a non-default Status.
static bool mayNeedNonDefaultMode(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case AMDGPU::V_INTERP_P1LL_F16:
  case AMDGPU::V_INTERP_P1LV_F16:
  case AMDGPU::V_INTERP_P2_F16:
    return true;
  default:
    return isFPTruncRoundPseudo(MI) || getFP16OvflRealOpc(MI.getOpcode());
  }
}

// Returns the {offset, mask} of the mode field an explicit setreg writes.
static std::optional<std::pair<unsigned, unsigned>>
getModeSetregField(const MachineInstr &MI, const SIInstrInfo *TII) {
  if (!SIInstrInfo::isSSetReg(MI.getOpcode()))
    return std::nullopt;
  using namespace AMDGPU::Hwreg;
  int64_t Dst = TII->getNamedOperand(MI, AMDGPU::OpName::simm16)->getImm();
  auto [Id, Offset, Width] = HwregEncoding::decode(Dst);
  if (Id != ID_MODE)
    return std::nullopt;
  return std::make_pair(Offset, maskTrailingOnes<unsigned>(Width) << Offset);
}

// The wave-ending opcodes are isReturn too, but have no caller to restore for.
static bool isReturnToCaller(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case AMDGPU::S_ENDPGM:
  case AMDGPU::S_ENDPGM_SAVED:
  case AMDGPU::S_ENDPGM_ORDERED_PS_DONE:
    return false;
  default:
    return MI.isReturn();
  }
}

// Determine the Mode register setting required for this instruction.
// Instructions which don't use the Mode register return a null Status.
Status SIModeRegister::getInstructionMode(MachineInstr &MI,
                                          const SIInstrInfo *TII) {
  Status Rounding = getRoundingMode(MI, TII);
  return Rounding.merge(getOverflowMode(MI, TII));
}

// Determine the double precision rounding mode required for this instruction.
Status SIModeRegister::getRoundingMode(MachineInstr &MI,
                                       const SIInstrInfo *TII) {
  unsigned Opcode = MI.getOpcode();
  if (TII->usesFPDPRounding(MI) || isFPTruncRoundPseudo(MI)) {
    switch (Opcode) {
    case AMDGPU::V_INTERP_P1LL_F16:
    case AMDGPU::V_INTERP_P1LV_F16:
    case AMDGPU::V_INTERP_P2_F16:
      // f16 interpolation instructions need double precision round to zero
      return Status(FP_ROUND_MODE_DP(3),
                    FP_ROUND_MODE_DP(FP_ROUND_ROUND_TO_ZERO));
    case AMDGPU::FPTRUNC_ROUND_F16_F32_PSEUDO: {
      unsigned Mode = static_cast<unsigned>(MI.getOperand(2).getImm());
      MI.removeOperand(2);
      MI.setDesc(TII->get(AMDGPU::V_CVT_F16_F32_e32));
      return Status(FP_ROUND_MODE_DP(3), FP_ROUND_MODE_DP(Mode));
    }
    case AMDGPU::FPTRUNC_ROUND_F16_F32_PSEUDO_fake16_e32: {
      unsigned Mode = static_cast<unsigned>(MI.getOperand(2).getImm());
      MI.removeOperand(2);
      MI.setDesc(TII->get(AMDGPU::V_CVT_F16_F32_fake16_e32));
      return Status(FP_ROUND_MODE_DP(3), FP_ROUND_MODE_DP(Mode));
    }
    case AMDGPU::FPTRUNC_ROUND_F16_F32_PSEUDO_t16_e64: {
      unsigned Mode = static_cast<unsigned>(MI.getOperand(6).getImm());
      MI.removeOperand(6);
      MI.setDesc(TII->get(AMDGPU::V_CVT_F16_F32_t16_e64));
      return Status(FP_ROUND_MODE_DP(3), FP_ROUND_MODE_DP(Mode));
    }
    case AMDGPU::FPTRUNC_ROUND_F32_F64_PSEUDO: {
      unsigned Mode = static_cast<unsigned>(MI.getOperand(2).getImm());
      MI.removeOperand(2);
      MI.setDesc(TII->get(AMDGPU::V_CVT_F32_F64_e32));
      return Status(FP_ROUND_MODE_DP(3), FP_ROUND_MODE_DP(Mode));
    }
    case AMDGPU::FPTRUNC_ROUND_F16_F32_SALU_PSEUDO: {
      unsigned Mode = static_cast<unsigned>(MI.getOperand(2).getImm());
      MI.removeOperand(2);
      MI.setDesc(TII->get(AMDGPU::S_CVT_F16_F32));
      return Status(FP_ROUND_MODE_DP(3), FP_ROUND_MODE_DP(Mode));
    }
    default:
      return DefaultStatus;
    }
  }
  return Status();
}

// Determine the FP16_OVFL setting required for this instruction.
Status SIModeRegister::getOverflowMode(MachineInstr &MI,
                                       const SIInstrInfo *TII) {
  using AMDGPU::Hwreg::FP16_OVFL_MASK;
  if (std::optional<unsigned> RealOpc = getFP16OvflRealOpc(MI.getOpcode())) {
    assert(TrackFP16Ovfl && "FP16_OVFL conversion on unsupported target");
    MI.setDesc(TII->get(*RealOpc));
    return Status(FP16_OVFL_MASK, FP16_OVFL_MASK);
  }

  // FP16_OVFL may clamp the result of any other instruction that reads the
  // Mode register, e.g. v_pk_add_bf16. WMMA does not read it and ignores
  // FP16_OVFL on the targets with these conversions.
  if (TrackFP16Ovfl && MI.readsRegister(AMDGPU::MODE, /*TRI=*/nullptr))
    return Status(FP16_OVFL_MASK, 0);
  return Status();
}

// Insert a setreg instruction to update the Mode register.
// It is possible (though unlikely) for an instruction to require a change to
// the value of disjoint parts of the Mode register when we don't know the
// value of the intervening bits. In that case we need to use more than one
// setreg instruction.
void SIModeRegister::insertSetreg(MachineBasicBlock &MBB,
                                  MachineBasicBlock::iterator I,
                                  const SIInstrInfo *TII, Status InstrMode) {
  while (InstrMode.Mask) {
    unsigned Offset = llvm::countr_zero<unsigned>(InstrMode.Mask);
    unsigned Width = llvm::countr_one<unsigned>(InstrMode.Mask >> Offset);
    unsigned Value = (InstrMode.Mode >> Offset) & ((1 << Width) - 1);
    using namespace AMDGPU::Hwreg;
    BuildMI(MBB, I, nullptr, TII->get(AMDGPU::S_SETREG_IMM32_B32))
        .addImm(Value)
        .addImm(HwregEncoding::encode(ID_MODE, Offset, Width));
    ++NumSetregInserted;
    Changed = true;
    InstrMode.Mask &= ~(((1 << Width) - 1) << Offset);
  }
}

// In Phase 1 we iterate through the instructions of the block and for each
// instruction we get its mode usage. If the instruction uses the Mode register
// we:
// - update the Change status, which tracks the changes to the Mode register
//   made by this block
// - if this instruction's requirements are compatible with the current setting
//   of the Mode register we merge the modes
// - if it isn't compatible and an InsertionPoint isn't set, then we set the
//   InsertionPoint to the current instruction, and we remember the current
//   mode
// - if it isn't compatible and InsertionPoint is set we record a setreg before
//   that instruction for Phase 3, when predecessor exit values are known, and
//   move the insertion point to this instruction
// - if this is a setreg instruction we treat it as an incompatible instruction.
//   This is sub-optimal but avoids some nasty corner cases, and is expected to
//   occur very rarely.
// - on exit we have set the Require and Change modes.
void SIModeRegister::processBlockPhase1(MachineBasicBlock &MBB,
                                        const SIInstrInfo *TII) {
  auto NewInfo = std::make_unique<BlockData>();
  MachineInstr *InsertionPoint = nullptr;
  // RequirePending is used to indicate whether we are collecting the initial
  // requirements for the block, and need to defer the first InsertionPoint to
  // Phase 3. It is set to false once we have set FirstInsertionPoint, or when
  // we discover an explicit setreg that means this block doesn't have any
  // initial requirements.
  bool RequirePending = true;
  Status IPChange;

  // The block local mode where the current group starts. Unlike IPChange, it
  // includes the changes of the group at FirstInsertionPoint.
  Status GroupStart;
  auto DeferSetreg = [&]() {
    NewInfo->PendingSetregs.push_back(
        {InsertionPoint, GroupStart, NewInfo->Change, IPChange});
  };

  for (MachineInstr &MI : MBB) {
    // getInstructionMode rewrites the pseudos, so classify MI before the call.
    AnyNonDefaultMode |= mayNeedNonDefaultMode(MI);
    AnyWritesTrackedMode |= MI.getOpcode() == AMDGPU::S_ROUND_MODE;
    Status InstrMode = getInstructionMode(MI, TII);
    if (auto Field = getModeSetregField(MI, TII)) {
      // We preserve any explicit mode register setreg instruction we encounter,
      // as we assume it has been inserted by a higher authority (this is
      // likely to be a very rare occurrence).
      auto [Offset, Mask] = *Field;
      AnyWritesTrackedMode |= (Mask & DefaultStatus.Mask) != 0;

      // If an InsertionPoint is set we will insert a setreg there.
      if (InsertionPoint) {
        DeferSetreg();
        InsertionPoint = nullptr;
      }
      // If this is an immediate then we know the value being set, but if it is
      // not an immediate then we treat the modified bits of the mode register
      // as unknown.
      if (SIInstrInfo::isSSetRegImm32(MI.getOpcode())) {
        unsigned Val = static_cast<unsigned>(
            TII->getNamedOperand(MI, AMDGPU::OpName::imm)->getImm());
        unsigned Mode = (Val << Offset) & Mask;
        Status Setreg = Status(Mask, Mode);
        // If we haven't already set the initial requirements for the block we
        // don't need to as the requirements start from this explicit setreg.
        RequirePending = false;
        NewInfo->Change = NewInfo->Change.merge(Setreg);
      } else {
        NewInfo->Change = NewInfo->Change.mergeUnknown(Mask);
      }
    } else if (MI.isCall() || isReturnToCaller(MI)) {
      // Whether a restore is needed is a whole function property, so only
      // record the site here. Change is unaffected: Phase 3 pairs any restore
      // it inserts with a re-set after the call.
      NewInfo->BoundarySites.emplace_back(&MI, NewInfo->Change);
    } else if (!NewInfo->Change.isCompatible(InstrMode)) {
      // This instruction uses the Mode register and its requirements aren't
      // compatible with the current mode.
      if (InsertionPoint) {
        // If the required mode change cannot be included in the current
        // InsertionPoint changes, we need a setreg and start a new
        // InsertionPoint.
        if (!IPChange.delta(NewInfo->Change).isCombinable(InstrMode)) {
          if (RequirePending) {
            // This is the first insertionPoint in the block so we will defer
            // the insertion of the setreg to Phase 3 where we know whether or
            // not it is actually needed.
            NewInfo->FirstInsertionPoint = InsertionPoint;
            NewInfo->Require = NewInfo->Change;
            RequirePending = false;
          } else {
            DeferSetreg();
            IPChange = NewInfo->Change;
          }
          GroupStart = NewInfo->Change;
          // Set the new InsertionPoint
          InsertionPoint = &MI;
        }
        NewInfo->Change = NewInfo->Change.merge(InstrMode);
      } else {
        // No InsertionPoint is currently set - this is either the first in
        // the block or we have previously seen an explicit setreg.
        InsertionPoint = &MI;
        IPChange = NewInfo->Change;
        GroupStart = IPChange;
        NewInfo->Change = NewInfo->Change.merge(InstrMode);
      }
    }
  }
  if (RequirePending) {
    // If we haven't yet set the initial requirements for the block we set them
    // now.
    NewInfo->FirstInsertionPoint = InsertionPoint;
    NewInfo->Require = NewInfo->Change;
  } else if (InsertionPoint) {
    // We need to insert a setreg at the InsertionPoint
    DeferSetreg();
  }
  BlockInfo[MBB.getNumber()] = std::move(NewInfo);
}

// In Phase 2 we revisit each block and calculate the common Mode register
// value provided by all predecessor blocks. If the Exit value for the block
// is changed, then we add the successor blocks to the worklist so that the
// exit value is propagated.
void SIModeRegister::processBlockPhase2(MachineBasicBlock &MBB,
                                        const SIInstrInfo *TII) {
  // Function entry supplies the default mode in addition to any back edges.
  std::optional<Status> Pred;
  if (MBB.pred_empty() || MBB.isEntryBlock())
    Pred = DefaultStatus;
  for (MachineBasicBlock *P : MBB.predecessors()) {
    const std::optional<Status> &Exit = BlockInfo[P->getNumber()]->Exit;
    if (Exit)
      Pred = Pred ? Pred->intersect(*Exit) : *Exit;
  }

  // A predecessor will enqueue this block when its exit first becomes known.
  if (!Pred)
    return;

  BlockData &Info = *BlockInfo[MBB.getNumber()];
  Info.Pred = *Pred;
  Status Exit = Info.Pred.merge(Info.Change);
  if (Info.Exit == Exit)
    return;

  Info.Exit = Exit;
  for (MachineBasicBlock *Succ : MBB.successors())
    Phase2List.push(Succ);
}

// In Phase 3 we revisit each block and if it has an insertion point defined we
// check whether the predecessor mode meets the block's entry requirements. If
// not we insert an appropriate setreg instruction to modify the Mode register.
void SIModeRegister::processBlockPhase3(MachineBasicBlock &MBB,
                                        const SIInstrInfo *TII) {
  unsigned ThisBlock = MBB.getNumber();
  if (!BlockInfo[ThisBlock]->Pred.isCompatible(BlockInfo[ThisBlock]->Require)) {
    Status Delta =
        BlockInfo[ThisBlock]->Pred.delta(BlockInfo[ThisBlock]->Require);
    if (BlockInfo[ThisBlock]->FirstInsertionPoint)
      insertSetreg(MBB, BlockInfo[ThisBlock]->FirstInsertionPoint, TII, Delta);
    else
      insertSetreg(MBB, &MBB.instr_front(), TII, Delta);
  }

  // Unknown writes can leave stale bits in Pred. As with boundary restores,
  // conservatively treat immediate writes to tracked fields the same way.
  for (const PendingSetreg &P : BlockInfo[ThisBlock]->PendingSetregs) {
    Status Start = AnyWritesTrackedMode
                       ? P.IPChange
                       : BlockInfo[ThisBlock]->Pred.merge(P.Start);
    insertSetreg(MBB, P.InsertionPoint, TII, Start.delta(P.End));
  }

  // Restore the default at the sites recorded in Phase 1.
  if (!AnyNonDefaultMode || AnyWritesTrackedMode)
    return;
  for (auto &[MI, ChangeAtSite] : BlockInfo[ThisBlock]->BoundarySites) {
    Status AtSite = BlockInfo[ThisBlock]->Pred.merge(ChangeAtSite);
    if (AtSite.isCompatible(DefaultStatus))
      continue;
    insertSetreg(MBB, MI, TII, AtSite.delta(DefaultStatus));
    // Phase 1 modelled the site as mode preserving, so put the mode back.
    if (!MI->isTerminator()) {
      insertSetreg(MBB, std::next(MI->getIterator()), TII,
                   DefaultStatus.delta(AtSite));
    }
  }
}

bool SIModeRegisterLegacy::runOnMachineFunction(MachineFunction &MF) {
  return SIModeRegister().run(MF);
}

PreservedAnalyses SIModeRegisterPass::run(MachineFunction &MF,
                                          MachineFunctionAnalysisManager &AM) {
  if (!SIModeRegister().run(MF))
    return PreservedAnalyses::all();
  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

bool SIModeRegister::run(MachineFunction &MF) {
  // Constrained FP intrinsics are used to support non-default rounding modes.
  // strictfp attribute is required to mark functions with strict FP semantics
  // having constrained FP intrinsics. This pass fixes up operations that uses
  // a non-default rounding mode for non-strictfp functions. But it should not
  // assume or modify any default rounding modes in case of strictfp functions.
  const Function &F = MF.getFunction();
  if (F.hasFnAttribute(llvm::Attribute::StrictFP))
    return Changed;
  BlockInfo.resize(MF.getNumBlockIDs());
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo *TII = ST.getInstrInfo();

  // Elsewhere the program owns the bit, e.g. sets it for the builtin
  // conversions, so leave it alone.
  TrackFP16Ovfl = ST.hasFP8ConversionOvflSat() && hasFP16OvflConv(MF);
  if (TrackFP16Ovfl) {
    DefaultStatus =
        DefaultStatus.merge(Status(AMDGPU::Hwreg::FP16_OVFL_MASK, 0));
  }

  // Processing is performed in a number of phases

  // Phase 1 - determine the initial mode required by each block, and add setreg
  // instructions for intra block requirements.
  for (MachineBasicBlock &BB : MF)
    processBlockPhase1(BB, TII);

  // Phase 2 - determine the exit mode from each block. We add all blocks to the
  // list here, but will also add any that need to be revisited during Phase 2
  // processing.
  for (MachineBasicBlock &BB : MF)
    Phase2List.push(&BB);
  while (!Phase2List.empty()) {
    processBlockPhase2(*Phase2List.front(), TII);
    Phase2List.pop();
  }

  // Phase 3 - add an initial setreg to each block where the required entry mode
  // is not satisfied by the exit mode of all its predecessors.
  for (MachineBasicBlock &BB : MF)
    processBlockPhase3(BB, TII);

  BlockInfo.clear();

  return Changed;
}
