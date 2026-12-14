//===-- DelaySlotFiller.cpp - SPARC delay slot filler ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is a simple local pass that attempts to fill delay slots with useful
// instructions. If no instructions can be moved into the delay slot, then a
// NOP is placed.
//===----------------------------------------------------------------------===//

#include "Sparc.h"
#include "SparcSubtarget.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/IR/Analysis.h"
#include "llvm/Pass.h"
#include "llvm/Target/TargetMachine.h"

using namespace llvm;

#define DEBUG_TYPE "delay-slot-filler"

STATISTIC(FilledSlots, "Number of delay slots filled");
STATISTIC(MovedFromTarget,
          "Number of delay slots filled by moving a branch target instruction");
STATISTIC(
    ClonedFromTarget,
    "Number of delay slots filled by cloning a branch target instruction");

namespace {
struct SparcDelaySlotFillerLegacy : public MachineFunctionPass {
  static char ID;
  SparcDelaySlotFillerLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "SPARC Delay Slot Filler"; }

  bool runOnMachineFunction(MachineFunction &MF) override;

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }
};
char SparcDelaySlotFillerLegacy::ID = 0;
} // end of anonymous namespace

/// createSparcDelaySlotFillerPass - Returns a pass that fills in delay
/// slots in Sparc MachineFunctions
///
FunctionPass *llvm::createSparcDelaySlotFillerLegacyPass() {
  return new SparcDelaySlotFillerLegacy;
}

static bool combineRestoreADD(MachineBasicBlock &MBB,
                              MachineBasicBlock::iterator RestoreMI,
                              MachineBasicBlock::iterator AddMI,
                              const TargetInstrInfo *TII) {
  // Before:  add  <op0>, <op1>, %i[0-7]
  //          restore %g0, %g0, %i[0-7]
  //
  // After :  restore <op0>, <op1>, %o[0-7]

  const TargetRegisterInfo *TRI = &TII->getRegisterInfo();
  Register reg = AddMI->getOperand(0).getReg();
  if (reg < SP::I0 || reg > SP::I7)
    return false;

  // Check whether it uses %o7 as its source and the corresponding branch
  // instruction is a call.
  MachineBasicBlock::iterator LastInst = MBB.getFirstTerminator();
  bool IsCall = LastInst != MBB.end() && LastInst->isCall();

  if (IsCall && AddMI->getOpcode() == SP::ADDrr &&
      AddMI->readsRegister(SP::O7, TRI))
    return false;

  if (IsCall && AddMI->getOpcode() == SP::ADDri &&
      AddMI->readsRegister(SP::O7, TRI))
    return false;

  // Erase RESTORE.
  RestoreMI->eraseFromParent();

  // Change ADD to RESTORE.
  AddMI->setDesc(TII->get((AddMI->getOpcode() == SP::ADDrr) ? SP::RESTORErr
                                                            : SP::RESTOREri));

  // Map the destination register.
  AddMI->getOperand(0).setReg(reg - SP::I0 + SP::O0);

  return true;
}

static bool combineRestoreOR(MachineBasicBlock &MBB,
                             MachineBasicBlock::iterator RestoreMI,
                             MachineBasicBlock::iterator OrMI,
                             const TargetInstrInfo *TII) {
  // Before:  or  <op0>, <op1>, %i[0-7]
  //          restore %g0, %g0, %i[0-7]
  //    and <op0> or <op1> is zero,
  //
  // After :  restore <op0>, <op1>, %o[0-7]

  const TargetRegisterInfo *TRI = &TII->getRegisterInfo();
  Register reg = OrMI->getOperand(0).getReg();
  if (reg < SP::I0 || reg > SP::I7)
    return false;

  // check whether it is a copy.
  if (OrMI->getOpcode() == SP::ORrr && OrMI->getOperand(1).getReg() != SP::G0 &&
      OrMI->getOperand(2).getReg() != SP::G0)
    return false;

  if (OrMI->getOpcode() == SP::ORri && OrMI->getOperand(1).getReg() != SP::G0 &&
      (!OrMI->getOperand(2).isImm() || OrMI->getOperand(2).getImm() != 0))
    return false;

  // Check whether it uses %o7 as its source and the corresponding branch
  // instruction is a call.
  MachineBasicBlock::iterator LastInst = MBB.getFirstTerminator();
  bool IsCall = LastInst != MBB.end() && LastInst->isCall();

  if (IsCall && OrMI->getOpcode() == SP::ORrr &&
      OrMI->readsRegister(SP::O7, TRI))
    return false;

  // Erase RESTORE.
  RestoreMI->eraseFromParent();

  // Change OR to RESTORE.
  OrMI->setDesc(TII->get((OrMI->getOpcode() == SP::ORrr) ? SP::RESTORErr
                                                         : SP::RESTOREri));

  // Map the destination register.
  OrMI->getOperand(0).setReg(reg - SP::I0 + SP::O0);

  return true;
}

static bool combineRestoreSETHIi(MachineBasicBlock::iterator RestoreMI,
                                 MachineBasicBlock::iterator SetHiMI,
                                 const TargetInstrInfo *TII) {
  // Before:  sethi imm3, %i[0-7]
  //          restore %g0, %g0, %g0
  //
  // After :  restore %g0, (imm3<<10), %o[0-7]

  Register reg = SetHiMI->getOperand(0).getReg();
  if (reg < SP::I0 || reg > SP::I7)
    return false;

  if (!SetHiMI->getOperand(1).isImm())
    return false;

  int64_t imm = SetHiMI->getOperand(1).getImm();

  // Is it a 3 bit immediate?
  if (!isInt<3>(imm))
    return false;

  // Make it a 13 bit immediate.
  imm = (imm << 10) & 0x1FFF;

  assert(RestoreMI->getOpcode() == SP::RESTORErr);

  RestoreMI->setDesc(TII->get(SP::RESTOREri));

  RestoreMI->getOperand(0).setReg(reg - SP::I0 + SP::O0);
  RestoreMI->getOperand(1).setReg(SP::G0);
  RestoreMI->getOperand(2).ChangeToImmediate(imm);

  // Erase the original SETHI.
  SetHiMI->eraseFromParent();

  return true;
}

static bool tryCombineRestoreWithPrevInst(MachineBasicBlock &MBB,
                                          MachineBasicBlock::iterator MBBI,
                                          const SparcSubtarget *Subtarget) {
  // No previous instruction.
  if (MBBI == MBB.begin())
    return false;

  // assert that MBBI is a "restore %g0, %g0, %g0".
  assert(MBBI->getOpcode() == SP::RESTORErr &&
         MBBI->getOperand(0).getReg() == SP::G0 &&
         MBBI->getOperand(1).getReg() == SP::G0 &&
         MBBI->getOperand(2).getReg() == SP::G0);

  // Debug instructions between the two must not prevent the combination, so
  // that the code does not depend on the debug info.
  MachineBasicBlock::iterator PrevInst =
      skipDebugInstructionsBackward(std::prev(MBBI), MBB.begin());
  if (PrevInst->isDebugInstr())
    return false;

  // It cannot be combined with a bundled instruction.
  if (PrevInst->isBundledWithSucc())
    return false;

  const TargetInstrInfo *TII = Subtarget->getInstrInfo();

  // The debug values between PrevInst and the restore that refer to the
  // register PrevInst defines. The combined restore defines an output register
  // of the caller's window instead, so they become invalid.
  SmallVector<MachineInstr *, 2> DbgValues;
  if (PrevInst->getNumOperands() && PrevInst->getOperand(0).isReg())
    for (MachineInstr &MI : make_range(std::next(PrevInst), MBBI))
      if (MI.isDebugValue() &&
          MI.hasDebugOperandForReg(PrevInst->getOperand(0).getReg()))
        DbgValues.push_back(&MI);

  bool Combined = false;
  switch (PrevInst->getOpcode()) {
  default:
    break;
  case SP::ADDrr:
  case SP::ADDri:
    Combined = combineRestoreADD(MBB, MBBI, PrevInst, TII);
    break;
  case SP::ORrr:
  case SP::ORri:
    Combined = combineRestoreOR(MBB, MBBI, PrevInst, TII);
    break;
  case SP::SETHIi:
    Combined = combineRestoreSETHIi(MBBI, PrevInst, TII);
    break;
  }
  if (Combined)
    for (MachineInstr *MI : DbgValues)
      MI->setDebugValueUndef();
  return Combined;
}

/// The restore before a tail call must run in its delay slot: `jmp %reg`
/// reads a register of the current window, and `call` writes %o7. For the
/// same reason a leaf `call` needs the copy of %o7 back from %g1 that
/// SparcFrameLowering emits.
static MachineBasicBlock::iterator
findRequiredDelayInstr(MachineBasicBlock &MBB,
                       MachineBasicBlock::iterator slot) {
  unsigned Opc = slot->getOpcode();
  if ((Opc != SP::TAIL_CALL && Opc != SP::TAIL_CALLri) || slot == MBB.begin())
    return MBB.end();

  MachineBasicBlock::iterator J =
      skipMetaInstructionsBackward(std::prev(slot), MBB.begin());

  if (J->getOpcode() == SP::RESTORErr || J->getOpcode() == SP::RESTOREri)
    return J;
  if (Opc == SP::TAIL_CALL && J->getOpcode() == SP::ORrr &&
      J->getOperand(0).getReg() == SP::O7)
    return J;
  return MBB.end();
}

static void insertCallDefsUses(MachineBasicBlock::iterator MI,
                               SmallSet<unsigned, 32> &RegDefs,
                               SmallSet<unsigned, 32> &RegUses) {
  // Regular calls define o7, which is visible to the instruction in delay slot.
  // On the other hand, tail calls preserve it.
  switch (MI->getOpcode()) {
  default:
    llvm_unreachable("Unknown opcode.");
  case SP::CALL:
    RegDefs.insert(SP::O7);
    break;
  case SP::TAIL_CALL:
    break;
  case SP::CALLrr:
  case SP::CALLri:
    RegDefs.insert(SP::O7);
    [[fallthrough]];
  case SP::TAIL_CALLri:
    assert(MI->getNumOperands() >= 2);
    const MachineOperand &Reg = MI->getOperand(0);
    assert(Reg.isReg() && "CALL first operand is not a register.");
    assert(Reg.isUse() && "CALL first operand is not a use.");
    RegUses.insert(Reg.getReg());

    const MachineOperand &Operand1 = MI->getOperand(1);
    if (Operand1.isImm() || Operand1.isGlobal())
      break;
    assert(Operand1.isReg() && "CALLrr second operand is not a register.");
    assert(Operand1.isUse() && "CALLrr second operand is not a use.");
    RegUses.insert(Operand1.getReg());
    break;
  }
}

// Insert Defs and Uses of MI into the sets RegDefs and RegUses.
static void insertDefsUses(MachineBasicBlock::iterator MI,
                           SmallSet<unsigned, 32> &RegDefs,
                           SmallSet<unsigned, 32> &RegUses,
                           const SparcSubtarget *Subtarget) {
  for (const MachineOperand &MO : MI->operands()) {
    if (!MO.isReg())
      continue;

    Register Reg = MO.getReg();
    if (Reg == 0 || Subtarget->getRegisterInfo()->isConstantPhysReg(Reg))
      continue;
    if (MO.isDef())
      RegDefs.insert(Reg);
    if (MO.isUse()) {
      // Implicit register uses of retl are return values and
      // retl does not use them.
      if (MO.isImplicit() && MI->getOpcode() == SP::RETL)
        continue;
      RegUses.insert(Reg);
    }
  }
}

// returns true if the Reg or its alias is in the RegSet.
static bool IsRegInSet(SmallSet<unsigned, 32> &RegSet, unsigned Reg,
                       const SparcSubtarget *Subtarget) {
  // Check Reg and all aliased Registers.
  for (MCRegAliasIterator AI(Reg, Subtarget->getRegisterInfo(), true);
       AI.isValid(); ++AI)
    if (RegSet.count(*AI))
      return true;
  return false;
}

static bool delayHasHazard(MachineBasicBlock::iterator candidate, bool &sawLoad,
                           bool &sawStore, SmallSet<unsigned, 32> &RegDefs,
                           SmallSet<unsigned, 32> &RegUses,
                           const SparcSubtarget *Subtarget) {

  if (candidate->isImplicitDef() || candidate->isKill())
    return true;

  if (candidate->mayLoad()) {
    sawLoad = true;
    if (sawStore)
      return true;
  }

  if (candidate->mayStore()) {
    if (sawStore)
      return true;
    sawStore = true;
    if (sawLoad)
      return true;
  }

  for (const MachineOperand &MO : candidate->operands()) {
    if (!MO.isReg())
      continue; // skip

    Register Reg = MO.getReg();

    if (MO.isDef()) {
      // check whether Reg is defined or used before delay slot.
      if (IsRegInSet(RegDefs, Reg, Subtarget) ||
          IsRegInSet(RegUses, Reg, Subtarget))
        return true;
    }
    if (MO.isUse()) {
      // check whether Reg is defined before delay slot.
      if (IsRegInSet(RegDefs, Reg, Subtarget))
        return true;
    }
  }

  unsigned Opcode = candidate->getOpcode();
  // LD and LDD may have NOPs inserted afterwards in the case of some LEON
  // processors, so we can't use the delay slot if this feature is switched-on.
  if (Subtarget->insertNOPLoad()
      &&
      Opcode >=  SP::LDDArr && Opcode <= SP::LDrr)
    return true;

  if (Subtarget->fixTN0009() && candidate->mayStore())
    return true;

  if (Subtarget->fixTN0013()) {
    switch (Opcode) {
    case SP::FDIVS:
    case SP::FDIVD:
    case SP::FSQRTS:
    case SP::FSQRTD:
      return true;
    default:
      break;
    }
  }

  return false;
}

static MachineBasicBlock::iterator
findDelayInstr(MachineBasicBlock &MBB, MachineBasicBlock::iterator slot,
               const SparcSubtarget *Subtarget) {
  SmallSet<unsigned, 32> RegDefs;
  SmallSet<unsigned, 32> RegUses;
  bool sawLoad = false;
  bool sawStore = false;

  if (slot == MBB.begin())
    return MBB.end();

  unsigned Opc = slot->getOpcode();

  if (Opc == SP::RET || Opc == SP::TLS_CALL)
    return MBB.end();

  if (Opc == SP::RETL || Opc == SP::TAIL_CALL || Opc == SP::TAIL_CALLri) {
    // A debug instruction may sit between the restore and the return.
    MachineBasicBlock::iterator J =
        skipDebugInstructionsBackward(std::prev(slot), MBB.begin());

    if (J->getOpcode() == SP::RESTORErr || J->getOpcode() == SP::RESTOREri) {
      // change retl to ret.
      if (Opc == SP::RETL)
        slot->setDesc(Subtarget->getInstrInfo()->get(SP::RET));
      return J;
    }
  }

  // Call's delay filler can def some of call's uses.
  if (slot->isCall())
    insertCallDefsUses(slot, RegDefs, RegUses);
  else
    insertDefsUses(slot, RegDefs, RegUses, Subtarget);

  bool done = false;

  MachineBasicBlock::iterator I = slot;

  while (!done) {
    done = (I == MBB.begin());

    if (!done)
      --I;

    // The CFI that describes an instruction cannot follow it past a branch.
    if (I->isCFIInstruction() && slot->isTerminator() && !slot->isReturn())
      break;

    // Skip meta instructions.
    if (I->isMetaInstruction())
      continue;

    if (I->hasUnmodeledSideEffects() || I->isInlineAsm() || I->isPosition() ||
        I->hasDelaySlot() || I->isBundledWithSucc())
      break;

    if (delayHasHazard(I, sawLoad, sawStore, RegDefs, RegUses, Subtarget)) {
      insertDefsUses(I, RegDefs, RegUses, Subtarget);
      continue;
    }

    return I;
  }
  return MBB.end();
}

static bool isWriteY(const MachineInstr &MI) {
  return (MI.getOpcode() == SP::WRASRrr || MI.getOpcode() == SP::WRASRri) &&
         MI.getOperand(0).getReg() == SP::Y;
}

/// On SPARC V8 a write to %y may take until the third instruction after it
/// completes to take effect, so an instruction that reads %y within that
/// window (MULScc, RDY, SDIV, SDIVcc, UDIV, UDIVcc) gets an undefined value.
/// V9 removed the delay. As in GCC, make sure there are at least three
/// instructions between a WRY and the next reader of %y. This runs after the
/// delay slots are filled so that the instructions are counted in the order
/// they execute, and a filled delay slot can no longer shrink the gap.
static bool padWriteYHazards(MachineBasicBlock &MBB,
                             const SparcSubtarget *Subtarget) {
  if (Subtarget->isV9())
    return false;

  const SparcInstrInfo *TII = Subtarget->getInstrInfo();
  const TargetRegisterInfo *TRI = Subtarget->getRegisterInfo();
  bool Changed = false;
  // Number of instructions since the last WRY, saturated at 3.
  unsigned Since = 3;
  for (auto I = MBB.instr_begin(), E = MBB.instr_end(); I != E; ++I) {
    // The unimp after a call that returns a struct is skipped by the return.
    if (I->isMetaInstruction() || I->getOpcode() == SP::UNIMP)
      continue;

    if (Since < 3 && I->readsRegister(SP::Y, TRI)) {
      // Never insert inside a bundle, that is between an instruction and its
      // delay slot. Padding before the bundle also counts the instruction
      // that owns the delay slot.
      auto Pos = I;
      while (Pos->isBundledWithPred())
        --Pos;
      for (; Since < 3; ++Since)
        BuildMI(MBB, Pos, I->getDebugLoc(), TII->get(SP::NOP));
      Changed = true;
    }

    if (isWriteY(*I))
      Since = 0;
    else if (Since < 3)
      ++Since;
  }
  return Changed;
}

// Whether MI is a floating-point instruction, for the V7 rule below. Inline
// asm may contain one.
static bool isFPInstr(const MachineInstr &MI) {
  if (MI.isInlineAsm())
    return true;
  for (const MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.getReg())
      continue;
    Register Reg = MO.getReg();
    if (Reg == SP::FSR || SP::FPRegsRegClass.contains(Reg) ||
        SP::DFPRegsRegClass.contains(Reg) ||
        SP::QFPRegsRegClass.contains(Reg) || SP::FCCRegsRegClass.contains(Reg))
      return true;
  }
  return false;
}

/// On SPARC V7 the instruction executed immediately before an FBfcc must not
/// be a floating-point instruction (V8 only requires a non-floating-point
/// instruction between an FCMP and an FBfcc, see below). This runs after the
/// delay slots are filled, so that it sees the instructions in the order they
/// run. As in GCC, a branch at the start of a block always gets a nop, since
/// the block before it may end with a floating-point instruction.
static bool padV7FPBranchHazards(MachineBasicBlock &MBB,
                                 const SparcSubtarget *Subtarget) {
  if (Subtarget->isV8())
    return false;

  const SparcInstrInfo *TII = Subtarget->getInstrInfo();
  bool Changed = false;
  const MachineInstr *Prev = nullptr;
  for (auto I = MBB.instr_begin(), E = MBB.instr_end(); I != E; ++I) {
    if (I->isMetaInstruction())
      continue;
    if ((I->getOpcode() == SP::FBCOND || I->getOpcode() == SP::FBCONDA) &&
        (!Prev || isFPInstr(*Prev))) {
      BuildMI(MBB, I, I->getDebugLoc(), TII->get(SP::NOP));
      Changed = true;
    }
    Prev = &*I;
  }
  return Changed;
}

/// Returns the opcode to use for a branch whose delay slot is filled from the
/// branch target, or 0 if there is none. Conditional branches get the annul
/// bit.
static unsigned getTargetFillOpcode(unsigned Opcode) {
  switch (Opcode) {
  case SP::BA:
    return SP::BA;
  case SP::BCOND:
    return SP::BCONDA;
  case SP::FBCOND:
    return SP::FBCONDA;
  case SP::FBCOND_V9:
    return SP::FBCONDA_V9;
  case SP::BPICC:
    return SP::BPICCA;
  case SP::BPICCNT:
    return SP::BPICCANT;
  case SP::BPXCC:
    return SP::BPXCCA;
  case SP::BPXCCNT:
    return SP::BPXCCANT;
  case SP::BPFCC:
    return SP::BPFCCA;
  case SP::BPFCCNT:
    return SP::BPFCCANT;
  case SP::BPR:
    return SP::BPRA;
  case SP::BPRNT:
    return SP::BPRANT;
  default:
    return 0;
  }
}

/// Returns true if the delay slot of Branch holds a NOP that can be replaced
/// by an instruction from the branch target.
static bool hasEmptyDelaySlot(const MachineInstr &Branch) {
  unsigned Opcode = Branch.getOpcode();
  if (!getTargetFillOpcode(Opcode) || !Branch.getOperand(0).isMBB() ||
      !Branch.isBundledWithSucc())
    return false;
  // With the annul bit, a branch always never executes its delay slot.
  if (Opcode != SP::BA) {
    int64_t CC = Branch.getOperand(1).getImm();
    if (CC == SPCC::ICC_A || CC == SPCC::FCC_A)
      return false;
  }
  return std::next(Branch.getIterator())->getOpcode() == SP::NOP;
}

/// Replace the NOP in the delay slot of Branch with the first instruction of
/// the branch target. The instruction is moved if the target has no other
/// predecessor. Otherwise it is cloned and the branch is retargeted past the
/// original.
static bool fillSlotFromBranchTarget(MachineInstr &Branch,
                                     const SparcInstrInfo *TII) {
  MachineBasicBlock &MBB = *Branch.getParent();
  MachineBasicBlock *Target = Branch.getOperand(0).getMBB();
  if (MBB.isLayoutSuccessor(Target) || Target->hasAddressTaken() ||
      Target->isEHPad() || Target->isInlineAsmBrIndirectTarget())
    return false;

  // Do not take an instruction from behind a label.
  MachineBasicBlock::iterator Candidate = Target->begin();
  while (Candidate != Target->end() && Candidate->isMetaInstruction() &&
         !Candidate->isLabel())
    ++Candidate;
  if (Candidate == Target->end())
    return false;

  // The branch must be the only edge from MBB to Target.
  unsigned TargetRefs = 0;
  for (const MachineInstr &MI : MBB.terminators()) {
    if (MI.isIndirectBranch())
      return false;
    for (const MachineOperand &MO : MI.operands())
      TargetRefs += MO.isMBB() && MO.getMBB() == Target;
  }
  if (TargetRefs != 1)
    return false;

  bool MoveCandidate = Target != &MBB && Target->pred_size() == 1 &&
                       *Target->pred_begin() == &MBB;
  if (Candidate->isTerminator() || Candidate->isCall() ||
      Candidate->isReturn() || Candidate->isInlineAsm() ||
      Candidate->isPosition() || Candidate->hasUnmodeledSideEffects() ||
      Candidate->hasDelaySlot() || Candidate->isBundled() ||
      Candidate->getOpcode() == SP::NOP ||
      Candidate->getFlag(MachineInstr::FrameSetup) ||
      Candidate->getFlag(MachineInstr::FrameDestroy) ||
      TII->getInstSizeInBytes(*Candidate) != 4 ||
      (!MoveCandidate && Candidate->isNotDuplicable()))
    return false;

  // A cloned instruction needs a block after the original to branch to.
  // Branching past the first instruction of an aligned block would defeat
  // the alignment.
  MachineBasicBlock *Tail = nullptr;
  bool SplitTarget = false;
  if (!MoveCandidate) {
    if (Target->getAlignment() > Align(4))
      return false;
    // The CFI that describes Candidate must stay on the path of the branch.
    MachineBasicBlock::iterator AfterCandidate = std::next(Candidate);
    while (AfterCandidate != Target->end() &&
           AfterCandidate->isMetaInstruction() &&
           !AfterCandidate->isCFIInstruction())
      ++AfterCandidate;
    SplitTarget = AfterCandidate != Target->end();
    if (!SplitTarget) {
      Tail = Target->getFallThrough();
      if (!Tail)
        return false;
    }
  }

  MachineBasicBlock::iterator BranchI(&Branch);
  MachineBasicBlock::iterator InsertPt = std::next(BranchI);
  std::next(Branch.getIterator())->eraseFromBundle();
  Branch.setDesc(TII->get(getTargetFillOpcode(Branch.getOpcode())));

  if (MoveCandidate) {
    MBB.splice(InsertPt, Target, Candidate);
    MIBundleBuilder(MBB, BranchI, InsertPt);
    ++MovedFromTarget;
    return true;
  }

  TII->duplicate(MBB, InsertPt, *Candidate);
  MIBundleBuilder(MBB, BranchI, InsertPt);

  // Liveness is already invalidated. For a self-loop the split moves Branch
  // to the new block.
  if (SplitTarget)
    Tail = Target->splitAt(*Candidate, /*UpdateLiveIns=*/false);
  Branch.getOperand(0).setMBB(Tail);
  Branch.getParent()->replaceSuccessor(Target, Tail);

  ++ClonedFromTarget;
  return true;
}

/// Fill the delay slots that are still empty after all blocks have been
/// processed.
static bool fillSlotsFromBranchTargets(MachineFunction &MF) {
  const SparcSubtarget *Subtarget = &MF.getSubtarget<SparcSubtarget>();
  const SparcInstrInfo *TII = Subtarget->getInstrInfo();

  // The LEON errata workarounds run after this pass and only look at
  // instruction sequences in layout order. The TN0011 workaround aligns
  // instructions when they are printed, which cannot be done in a delay slot.
  if (Subtarget->hasLeonErrataWorkaround())
    return false;

  // Collect the branches first, since a fill can split blocks.
  SmallVector<MachineInstr *, 16> Branches;
  SmallVector<const MachineInstr *, 16> DirectBranches;
  uint64_t FunctionSize = 0;
  for (MachineBasicBlock &MBB : MF) {
    FunctionSize += MBB.getAlignment().value();
    for (const MachineInstr &MI : MBB.instrs())
      FunctionSize += TII->getInstSizeInBytes(MI);
    for (MachineInstr &MI : MBB.terminators()) {
      if (MI.isBranch() && !MI.isIndirectBranch() && MI.getOperand(0).isMBB())
        DirectBranches.push_back(&MI);
      if (hasEmptyDelaySlot(MI))
        Branches.push_back(&MI);
    }
  }
  FunctionSize = alignTo(FunctionSize, 4);

  // Branch relaxation has already run and filling a slot can lengthen a
  // branch, so only fill slots when no branch can get out of range.
  for (const MachineInstr *Branch : DirectBranches)
    if (!TII->isBranchOffsetInRange(Branch->getOpcode(), FunctionSize))
      return false;

  bool Changed = false;
  for (MachineInstr *Branch : Branches)
    Changed |= fillSlotFromBranchTarget(*Branch, TII);
  return Changed;
}

/// runOnMachineBasicBlock - Fill in delay slots for the given basic block.
/// We assume there is only one delay slot per delayed instruction.
///
static bool runOnMachineBasicBlock(MachineBasicBlock &MBB) {
  bool Changed = false;
  const SparcSubtarget *Subtarget =
      &MBB.getParent()->getSubtarget<SparcSubtarget>();
  bool FillSlots =
      !Subtarget->getCLOpts().disable_sparc_delay_filler &&
      MBB.getParent()->getTarget().getOptLevel() != CodeGenOptLevel::None;
  const SparcInstrInfo *TII = Subtarget->getInstrInfo();

  for (MachineBasicBlock::iterator I = MBB.begin(); I != MBB.end();) {
    MachineBasicBlock::iterator MI = I;
    ++I;

    // If MI is restore, try combining it with previous inst.
    if (FillSlots && (MI->getOpcode() == SP::RESTORErr ||
                      MI->getOpcode() == SP::RESTOREri)) {
      Changed |= tryCombineRestoreWithPrevInst(MBB, MI, Subtarget);
      continue;
    }

    // V7 also needs this, and more; see padV7FPBranchHazards.
    if (!Subtarget->isV9() &&
        (MI->getOpcode() == SP::FCMPS || MI->getOpcode() == SP::FCMPD ||
         MI->getOpcode() == SP::FCMPQ || MI->getOpcode() == SP::FCMPES ||
         MI->getOpcode() == SP::FCMPED || MI->getOpcode() == SP::FCMPEQ)) {
      BuildMI(MBB, I, MI->getDebugLoc(), TII->get(SP::NOP));
      Changed = true;
      continue;
    }

    // If MI has no delay slot, skip.
    if (!MI->hasDelaySlot())
      continue;

    MachineBasicBlock::iterator D = findRequiredDelayInstr(MBB, MI);

    if (D == MBB.end() && FillSlots)
      D = findDelayInstr(MBB, MI, Subtarget);

    ++FilledSlots;
    Changed = true;

    if (D == MBB.end()) {
      BuildMI(MBB, I, MI->getDebugLoc(), TII->get(SP::NOP));
    } else {
      // After a return there is nothing left for the CFI of D to describe.
      if (MI->isReturn())
        for (auto J = std::next(D); J->isCFIInstruction();)
          J = MBB.erase(J);
      MBB.splice(I, &MBB, D);
    }

    unsigned structSize = 0;
    if (TII->needsUnimp(*MI, structSize)) {
      MachineBasicBlock::iterator J = MI;
      ++J; // skip the delay filler.
      assert(J != MBB.end() && "MI needs a delay instruction.");
      BuildMI(MBB, ++J, MI->getDebugLoc(), TII->get(SP::UNIMP))
          .addImm(structSize);
      // Bundle the delay filler and unimp with the instruction.
      MIBundleBuilder(MBB, MachineBasicBlock::iterator(MI), J);
    } else {
      MIBundleBuilder(MBB, MachineBasicBlock::iterator(MI), I);
    }
  }
  Changed |= padWriteYHazards(MBB, Subtarget);
  Changed |= padV7FPBranchHazards(MBB, Subtarget);
  return Changed;
}

static bool runDelaySlotFillerOnMachineFunction(MachineFunction &MF) {
  bool Changed = false;

  // This pass invalidates liveness information when it reorders
  // instructions to fill delay slot.
  MF.getRegInfo().invalidateLiveness();

  for (MachineBasicBlock &MBB : MF)
    Changed |= runOnMachineBasicBlock(MBB);

  const SparcSubtarget &Subtarget = MF.getSubtarget<SparcSubtarget>();
  if (!Subtarget.getCLOpts().disable_sparc_delay_filler &&
      MF.getTarget().getOptLevel() != CodeGenOptLevel::None)
    Changed |= fillSlotsFromBranchTargets(MF);
  return Changed;
}

bool SparcDelaySlotFillerLegacy::runOnMachineFunction(MachineFunction &MF) {
  return runDelaySlotFillerOnMachineFunction(MF);
}

PreservedAnalyses
SparcDelaySlotFillerPass::run(MachineFunction &MF,
                              MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  // Filling a delay slot from the branch target can split blocks.
  return runDelaySlotFillerOnMachineFunction(MF)
             ? getMachineFunctionPassPreservedAnalyses()
             : PreservedAnalyses::all();
}
