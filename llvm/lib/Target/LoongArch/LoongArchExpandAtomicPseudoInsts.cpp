//==- LoongArchExpandAtomicPseudoInsts.cpp - Expand atomic pseudo instrs. -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains a pass that expands atomic pseudo instructions into
// target instructions. This pass should be run at the last possible moment,
// avoiding the possibility for other passes to break the requirements for
// forward progress in the LL/SC block.
//
//===----------------------------------------------------------------------===//

#include "LoongArch.h"
#include "LoongArchInstrInfo.h"
#include "LoongArchTargetMachine.h"

#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/Analysis.h"

using namespace llvm;

#define LoongArch_EXPAND_ATOMIC_PSEUDO_NAME                                    \
  "LoongArch atomic pseudo instruction expansion pass"

namespace {

class LoongArchExpandAtomicPseudoLegacy : public MachineFunctionPass {
public:
  static char ID;

  LoongArchExpandAtomicPseudoLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override {
    return LoongArch_EXPAND_ATOMIC_PSEUDO_NAME;
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }
};

} // end namespace

char LoongArchExpandAtomicPseudoLegacy::ID = 0;

static void doAtomicBinOpExpansion(const LoongArchInstrInfo *TII,
                                   MachineInstr &MI, DebugLoc DL,
                                   MachineBasicBlock *ThisMBB,
                                   MachineBasicBlock *LoopMBB,
                                   MachineBasicBlock *DoneMBB,
                                   AtomicRMWInst::BinOp BinOp, int Width) {
  Register DestReg = MI.getOperand(0).getReg();
  Register ScratchReg = MI.getOperand(1).getReg();
  Register AddrReg = MI.getOperand(2).getReg();
  Register IncrReg = MI.getOperand(3).getReg();

  // .loop:
  //   ll.[w|d] dest, (addr)
  //   binop scratch, dest, val
  //   sc.[w|d] scratch, scratch, (addr)
  //   beqz scratch, loop
  BuildMI(LoopMBB, DL,
          TII->get(Width == 32 ? LoongArch::LL_W : LoongArch::LL_D), DestReg)
      .addReg(AddrReg)
      .addImm(0);
  switch (BinOp) {
  default:
    llvm_unreachable("Unexpected AtomicRMW BinOp");
  case AtomicRMWInst::Xchg:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::OR), ScratchReg)
        .addReg(IncrReg)
        .addReg(LoongArch::R0);
    break;
  case AtomicRMWInst::Nand:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::AND), ScratchReg)
        .addReg(DestReg)
        .addReg(IncrReg);
    BuildMI(LoopMBB, DL, TII->get(LoongArch::NOR), ScratchReg)
        .addReg(ScratchReg)
        .addReg(LoongArch::R0);
    break;
  case AtomicRMWInst::Add:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::ADD_W), ScratchReg)
        .addReg(DestReg)
        .addReg(IncrReg);
    break;
  case AtomicRMWInst::Sub:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::SUB_W), ScratchReg)
        .addReg(DestReg)
        .addReg(IncrReg);
    break;
  case AtomicRMWInst::And:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::AND), ScratchReg)
        .addReg(DestReg)
        .addReg(IncrReg);
    break;
  case AtomicRMWInst::Or:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::OR), ScratchReg)
        .addReg(DestReg)
        .addReg(IncrReg);
    break;
  case AtomicRMWInst::Xor:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::XOR), ScratchReg)
        .addReg(DestReg)
        .addReg(IncrReg);
    break;
  }
  BuildMI(LoopMBB, DL,
          TII->get(Width == 32 ? LoongArch::SC_W : LoongArch::SC_D), ScratchReg)
      .addReg(ScratchReg)
      .addReg(AddrReg)
      .addImm(0);
  BuildMI(LoopMBB, DL, TII->get(LoongArch::BEQ))
      .addReg(ScratchReg)
      .addReg(LoongArch::R0)
      .addMBB(LoopMBB);
}

static void insertMaskedMerge(const LoongArchInstrInfo *TII, DebugLoc DL,
                              MachineBasicBlock *MBB, Register DestReg,
                              Register OldValReg, Register NewValReg,
                              Register MaskReg, Register ScratchReg) {
  assert(OldValReg != ScratchReg && "OldValReg and ScratchReg must be unique");
  assert(OldValReg != MaskReg && "OldValReg and MaskReg must be unique");
  assert(ScratchReg != MaskReg && "ScratchReg and MaskReg must be unique");

  // res = oldval ^ ((oldval ^ newval) & masktargetdata);
  BuildMI(MBB, DL, TII->get(LoongArch::XOR), ScratchReg)
      .addReg(OldValReg)
      .addReg(NewValReg);
  BuildMI(MBB, DL, TII->get(LoongArch::AND), ScratchReg)
      .addReg(ScratchReg)
      .addReg(MaskReg);
  BuildMI(MBB, DL, TII->get(LoongArch::XOR), DestReg)
      .addReg(OldValReg)
      .addReg(ScratchReg);
}

static void doMaskedAtomicBinOpExpansion(
    const LoongArchInstrInfo *TII, MachineInstr &MI, DebugLoc DL,
    MachineBasicBlock *ThisMBB, MachineBasicBlock *LoopMBB,
    MachineBasicBlock *DoneMBB, AtomicRMWInst::BinOp BinOp, int Width) {
  assert(Width == 32 && "Should never need to expand masked 64-bit operations");
  Register DestReg = MI.getOperand(0).getReg();
  Register ScratchReg = MI.getOperand(1).getReg();
  Register AddrReg = MI.getOperand(2).getReg();
  Register IncrReg = MI.getOperand(3).getReg();
  Register MaskReg = MI.getOperand(4).getReg();

  // .loop:
  //   ll.w destreg, (alignedaddr)
  //   binop scratch, destreg, incr
  //   xor scratch, destreg, scratch
  //   and scratch, scratch, masktargetdata
  //   xor scratch, destreg, scratch
  //   sc.w scratch, scratch, (alignedaddr)
  //   beqz scratch, loop
  BuildMI(LoopMBB, DL, TII->get(LoongArch::LL_W), DestReg)
      .addReg(AddrReg)
      .addImm(0);
  switch (BinOp) {
  default:
    llvm_unreachable("Unexpected AtomicRMW BinOp");
  case AtomicRMWInst::Xchg:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::ADDI_W), ScratchReg)
        .addReg(IncrReg)
        .addImm(0);
    break;
  case AtomicRMWInst::Add:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::ADD_W), ScratchReg)
        .addReg(DestReg)
        .addReg(IncrReg);
    break;
  case AtomicRMWInst::Sub:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::SUB_W), ScratchReg)
        .addReg(DestReg)
        .addReg(IncrReg);
    break;
  case AtomicRMWInst::Nand:
    BuildMI(LoopMBB, DL, TII->get(LoongArch::AND), ScratchReg)
        .addReg(DestReg)
        .addReg(IncrReg);
    BuildMI(LoopMBB, DL, TII->get(LoongArch::NOR), ScratchReg)
        .addReg(ScratchReg)
        .addReg(LoongArch::R0);
    // TODO: support other AtomicRMWInst.
  }

  insertMaskedMerge(TII, DL, LoopMBB, ScratchReg, DestReg, ScratchReg, MaskReg,
                    ScratchReg);

  BuildMI(LoopMBB, DL, TII->get(LoongArch::SC_W), ScratchReg)
      .addReg(ScratchReg)
      .addReg(AddrReg)
      .addImm(0);
  BuildMI(LoopMBB, DL, TII->get(LoongArch::BEQ))
      .addReg(ScratchReg)
      .addReg(LoongArch::R0)
      .addMBB(LoopMBB);
}

static bool expandAtomicBinOp(MachineBasicBlock &MBB,
                              MachineBasicBlock::iterator MBBI,
                              AtomicRMWInst::BinOp BinOp, bool IsMasked,
                              int Width, MachineBasicBlock::iterator &NextMBBI,
                              const LoongArchInstrInfo *TII) {
  MachineInstr &MI = *MBBI;
  DebugLoc DL = MI.getDebugLoc();

  MachineFunction *MF = MBB.getParent();
  auto LoopMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto DoneMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());

  // Insert new MBBs.
  MF->insert(++MBB.getIterator(), LoopMBB);
  MF->insert(++LoopMBB->getIterator(), DoneMBB);

  // Set up successors and transfer remaining instructions to DoneMBB.
  LoopMBB->addSuccessor(LoopMBB);
  LoopMBB->addSuccessor(DoneMBB);
  DoneMBB->splice(DoneMBB->end(), &MBB, MI, MBB.end());
  DoneMBB->transferSuccessors(&MBB);
  MBB.addSuccessor(LoopMBB);

  if (IsMasked)
    doMaskedAtomicBinOpExpansion(TII, MI, DL, &MBB, LoopMBB, DoneMBB, BinOp,
                                 Width);
  else
    doAtomicBinOpExpansion(TII, MI, DL, &MBB, LoopMBB, DoneMBB, BinOp, Width);

  NextMBBI = MBB.end();
  MI.eraseFromParent();

  LivePhysRegs LiveRegs;
  computeAndAddLiveIns(LiveRegs, *LoopMBB);
  computeAndAddLiveIns(LiveRegs, *DoneMBB);

  return true;
}

static void insertSext(const LoongArchInstrInfo *TII, DebugLoc DL,
                       MachineBasicBlock *MBB, Register ValReg,
                       Register ShamtReg) {
  BuildMI(MBB, DL, TII->get(LoongArch::SLL_W), ValReg)
      .addReg(ValReg)
      .addReg(ShamtReg);
  BuildMI(MBB, DL, TII->get(LoongArch::SRA_W), ValReg)
      .addReg(ValReg)
      .addReg(ShamtReg);
}

static bool expandAtomicMinMaxOp(MachineBasicBlock &MBB,
                                 MachineBasicBlock::iterator MBBI,
                                 AtomicRMWInst::BinOp BinOp, bool IsMasked,
                                 int Width,
                                 MachineBasicBlock::iterator &NextMBBI,
                                 const LoongArchInstrInfo *TII) {
  assert(Width == 32 && "Should never need to expand masked 64-bit operations");

  MachineInstr &MI = *MBBI;
  DebugLoc DL = MI.getDebugLoc();
  MachineFunction *MF = MBB.getParent();
  auto LoopHeadMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto LoopIfBodyMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto LoopTailMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto DoneMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());

  // Insert new MBBs.
  MF->insert(++MBB.getIterator(), LoopHeadMBB);
  MF->insert(++LoopHeadMBB->getIterator(), LoopIfBodyMBB);
  MF->insert(++LoopIfBodyMBB->getIterator(), LoopTailMBB);
  MF->insert(++LoopTailMBB->getIterator(), DoneMBB);

  // Set up successors and transfer remaining instructions to DoneMBB.
  LoopHeadMBB->addSuccessor(LoopIfBodyMBB);
  LoopHeadMBB->addSuccessor(LoopTailMBB);
  LoopIfBodyMBB->addSuccessor(LoopTailMBB);
  LoopTailMBB->addSuccessor(LoopHeadMBB);
  LoopTailMBB->addSuccessor(DoneMBB);
  DoneMBB->splice(DoneMBB->end(), &MBB, MI, MBB.end());
  DoneMBB->transferSuccessors(&MBB);
  MBB.addSuccessor(LoopHeadMBB);

  Register DestReg = MI.getOperand(0).getReg();
  Register ScratchReg = MI.getOperand(1).getReg();
  Register AddrReg = MI.getOperand(IsMasked ? 3 : 2).getReg();
  Register IncrReg = MI.getOperand(IsMasked ? 4 : 3).getReg();
  Register CmprReg = DestReg;

  //
  // .loophead:
  //   ll.w destreg, (alignedaddr)
  BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::LL_W), DestReg)
      .addReg(AddrReg)
      .addImm(0);
  //   and cmpr, destreg, mask
  if (IsMasked) {
    Register MaskReg = MI.getOperand(5).getReg();
    CmprReg = MI.getOperand(2).getReg();
    BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::AND), CmprReg)
        .addReg(DestReg)
        .addReg(MaskReg);
  }
  //   move scratch, destreg
  BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::OR), ScratchReg)
      .addReg(DestReg)
      .addReg(LoongArch::R0);

  switch (BinOp) {
  default:
    llvm_unreachable("Unexpected AtomicRMW BinOp");
  // bgeu cmpr, incr, .looptail
  case AtomicRMWInst::UMax:
    BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::BGEU))
        .addReg(CmprReg)
        .addReg(IncrReg)
        .addMBB(LoopTailMBB);
    break;
  // bgeu incr, cmpr, .looptail
  case AtomicRMWInst::UMin:
    BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::BGEU))
        .addReg(IncrReg)
        .addReg(CmprReg)
        .addMBB(LoopTailMBB);
    break;
  case AtomicRMWInst::Max:
    if (IsMasked)
      insertSext(TII, DL, LoopHeadMBB, CmprReg, MI.getOperand(6).getReg());
    // bge cmpr, incr, .looptail
    BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::BGE))
        .addReg(CmprReg)
        .addReg(IncrReg)
        .addMBB(LoopTailMBB);
    break;
  case AtomicRMWInst::Min:
    if (IsMasked)
      insertSext(TII, DL, LoopHeadMBB, CmprReg, MI.getOperand(6).getReg());
    // bge incr, cmpr, .looptail
    BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::BGE))
        .addReg(IncrReg)
        .addReg(CmprReg)
        .addMBB(LoopTailMBB);
    break;
    // TODO: support other AtomicRMWInst.
  }

  // .loopifbody:
  if (IsMasked) {
    Register MaskReg = MI.getOperand(5).getReg();
    // xor scratch, destreg, incr
    // and scratch, scratch, mask
    // xor scratch, destreg, scratch
    insertMaskedMerge(TII, DL, LoopIfBodyMBB, ScratchReg, DestReg, IncrReg,
                      MaskReg, ScratchReg);
  } else {
    // move scratch, incr
    BuildMI(LoopIfBodyMBB, DL, TII->get(LoongArch::OR), ScratchReg)
        .addReg(IncrReg)
        .addReg(LoongArch::R0);
  }

  // .looptail:
  //   sc.w scratch, scratch, (addr)
  //   beqz scratch, loop
  BuildMI(LoopTailMBB, DL, TII->get(LoongArch::SC_W), ScratchReg)
      .addReg(ScratchReg)
      .addReg(AddrReg)
      .addImm(0);
  BuildMI(LoopTailMBB, DL, TII->get(LoongArch::BEQ))
      .addReg(ScratchReg)
      .addReg(LoongArch::R0)
      .addMBB(LoopHeadMBB);

  NextMBBI = MBB.end();
  MI.eraseFromParent();

  LivePhysRegs LiveRegs;
  computeAndAddLiveIns(LiveRegs, *LoopHeadMBB);
  computeAndAddLiveIns(LiveRegs, *LoopIfBodyMBB);
  computeAndAddLiveIns(LiveRegs, *LoopTailMBB);
  computeAndAddLiveIns(LiveRegs, *DoneMBB);

  return true;
}

static bool expandAtomicCmpXchg(MachineBasicBlock &MBB,
                                MachineBasicBlock::iterator MBBI, bool IsMasked,
                                int Width,
                                MachineBasicBlock::iterator &NextMBBI,
                                const LoongArchInstrInfo *TII) {
  MachineInstr &MI = *MBBI;
  DebugLoc DL = MI.getDebugLoc();
  MachineFunction *MF = MBB.getParent();
  auto LoopHeadMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto LoopTailMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto TailMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto DoneMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());

  // Insert new MBBs.
  MF->insert(++MBB.getIterator(), LoopHeadMBB);
  MF->insert(++LoopHeadMBB->getIterator(), LoopTailMBB);
  MF->insert(++LoopTailMBB->getIterator(), TailMBB);
  MF->insert(++TailMBB->getIterator(), DoneMBB);

  // Set up successors and transfer remaining instructions to DoneMBB.
  LoopHeadMBB->addSuccessor(LoopTailMBB);
  LoopHeadMBB->addSuccessor(TailMBB);
  LoopTailMBB->addSuccessor(DoneMBB);
  LoopTailMBB->addSuccessor(LoopHeadMBB);
  TailMBB->addSuccessor(DoneMBB);
  DoneMBB->splice(DoneMBB->end(), &MBB, MI, MBB.end());
  DoneMBB->transferSuccessors(&MBB);
  MBB.addSuccessor(LoopHeadMBB);

  Register DestReg = MI.getOperand(0).getReg();
  Register ScratchReg = MI.getOperand(1).getReg();
  Register AddrReg = MI.getOperand(2).getReg();
  Register CmpValReg = MI.getOperand(3).getReg();
  Register NewValReg = MI.getOperand(4).getReg();

  if (!IsMasked) {
    // .loophead:
    //   ll.[w|d] dest, (addr)
    //   bne dest, cmpval, tail
    BuildMI(LoopHeadMBB, DL,
            TII->get(Width == 32 ? LoongArch::LL_W : LoongArch::LL_D), DestReg)
        .addReg(AddrReg)
        .addImm(0);
    BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::BNE))
        .addReg(DestReg)
        .addReg(CmpValReg)
        .addMBB(TailMBB);
    // .looptail:
    //   move scratch, newval
    //   sc.[w|d] scratch, scratch, (addr)
    //   beqz scratch, loophead
    //   b done
    BuildMI(LoopTailMBB, DL, TII->get(LoongArch::OR), ScratchReg)
        .addReg(NewValReg)
        .addReg(LoongArch::R0);
    BuildMI(LoopTailMBB, DL,
            TII->get(Width == 32 ? LoongArch::SC_W : LoongArch::SC_D),
            ScratchReg)
        .addReg(ScratchReg)
        .addReg(AddrReg)
        .addImm(0);
    BuildMI(LoopTailMBB, DL, TII->get(LoongArch::BEQ))
        .addReg(ScratchReg)
        .addReg(LoongArch::R0)
        .addMBB(LoopHeadMBB);
    BuildMI(LoopTailMBB, DL, TII->get(LoongArch::B)).addMBB(DoneMBB);
  } else {
    // .loophead:
    //   ll.[w|d] dest, (addr)
    //   and scratch, dest, mask
    //   bne scratch, cmpval, tail
    Register MaskReg = MI.getOperand(5).getReg();
    BuildMI(LoopHeadMBB, DL,
            TII->get(Width == 32 ? LoongArch::LL_W : LoongArch::LL_D), DestReg)
        .addReg(AddrReg)
        .addImm(0);
    BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::AND), ScratchReg)
        .addReg(DestReg)
        .addReg(MaskReg);
    BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::BNE))
        .addReg(ScratchReg)
        .addReg(CmpValReg)
        .addMBB(TailMBB);

    // .looptail:
    //   andn scratch, dest, mask
    //   or scratch, scratch, newval
    //   sc.[w|d] scratch, scratch, (addr)
    //   beqz scratch, loophead
    //   b done
    BuildMI(LoopTailMBB, DL, TII->get(LoongArch::ANDN), ScratchReg)
        .addReg(DestReg)
        .addReg(MaskReg);
    BuildMI(LoopTailMBB, DL, TII->get(LoongArch::OR), ScratchReg)
        .addReg(ScratchReg)
        .addReg(NewValReg);
    BuildMI(LoopTailMBB, DL,
            TII->get(Width == 32 ? LoongArch::SC_W : LoongArch::SC_D),
            ScratchReg)
        .addReg(ScratchReg)
        .addReg(AddrReg)
        .addImm(0);
    BuildMI(LoopTailMBB, DL, TII->get(LoongArch::BEQ))
        .addReg(ScratchReg)
        .addReg(LoongArch::R0)
        .addMBB(LoopHeadMBB);
    BuildMI(LoopTailMBB, DL, TII->get(LoongArch::B)).addMBB(DoneMBB);
  }

  AtomicOrdering FailureOrdering =
      static_cast<AtomicOrdering>(MI.getOperand(IsMasked ? 6 : 5).getImm());
  int hint;

  switch (FailureOrdering) {
  case AtomicOrdering::Acquire:
  case AtomicOrdering::AcquireRelease:
  case AtomicOrdering::SequentiallyConsistent:
    // acquire
    hint = 0b10100;
    break;
  default:
    hint = 0x700;
  }

  // .tail:
  //   dbar 0x700 | acquire

  if (!(hint == 0x700 && MF->getSubtarget<LoongArchSubtarget>().hasLD_SEQ_SA()))
    BuildMI(TailMBB, DL, TII->get(LoongArch::DBAR)).addImm(hint);

  NextMBBI = MBB.end();
  MI.eraseFromParent();

  LivePhysRegs LiveRegs;
  computeAndAddLiveIns(LiveRegs, *LoopHeadMBB);
  computeAndAddLiveIns(LiveRegs, *LoopTailMBB);
  computeAndAddLiveIns(LiveRegs, *TailMBB);
  computeAndAddLiveIns(LiveRegs, *DoneMBB);

  return true;
}

static bool expandAtomicBinOp128(MachineBasicBlock &MBB,
                                 MachineBasicBlock::iterator MBBI,
                                 AtomicRMWInst::BinOp BinOp,
                                 MachineBasicBlock::iterator &NextMBBI,
                                 const LoongArchInstrInfo *TII) {
  MachineInstr &MI = *MBBI;
  DebugLoc DL = MI.getDebugLoc();
  MachineFunction *MF = MBB.getParent();
  auto LoopMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto DoneMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());

  // Insert new MBBs.
  MF->insert(++MBB.getIterator(), LoopMBB);
  MF->insert(++LoopMBB->getIterator(), DoneMBB);

  // Set up successors and transfer remaining instructions to DoneMBB.
  LoopMBB->addSuccessor(LoopMBB);
  LoopMBB->addSuccessor(DoneMBB);
  DoneMBB->splice(DoneMBB->end(), &MBB, MI, MBB.end());
  DoneMBB->transferSuccessors(&MBB);
  MBB.addSuccessor(LoopMBB);

  Register DestLoReg = MI.getOperand(0).getReg();
  Register DestHiReg = MI.getOperand(1).getReg();
  Register ScratchLoReg = MI.getOperand(2).getReg();
  Register ScratchHiReg = MI.getOperand(3).getReg();
  Register AddrReg = MI.getOperand(4).getReg();
  Register ValLoReg = MI.getOperand(5).getReg();
  Register ValHiReg = MI.getOperand(6).getReg();

  auto BuildOp = [&](unsigned Opc, Register Rd, Register Rj, Register Rk) {
    BuildMI(LoopMBB, DL, TII->get(Opc), Rd).addReg(Rj).addReg(Rk);
  };

  // The LD.D must not be satisfied before the LL.D. Use the same load-load
  // barrier as the i128 cmpxchg loop, which is unnecessary with LD_SEQ_SA.
  //
  // .loop:
  //   ll.d dest_lo, (addr)
  //   dbar 0x700 (if !ld-seq-sa)
  //   ld.d dest_hi, (addr), 8
  //   binop scratch_lo, scratch_hi, dest_lo, dest_hi, val_lo, val_hi
  //   sc.q scratch_lo, scratch_hi, (addr)
  //   beqz scratch_lo, loop
  BuildMI(LoopMBB, DL, TII->get(LoongArch::LL_D), DestLoReg)
      .addReg(AddrReg)
      .addImm(0);
  if (!MF->getSubtarget<LoongArchSubtarget>().hasLD_SEQ_SA())
    BuildMI(LoopMBB, DL, TII->get(LoongArch::DBAR)).addImm(0x700);
  BuildMI(LoopMBB, DL, TII->get(LoongArch::LD_D), DestHiReg)
      .addReg(AddrReg)
      .addImm(8);
  Register StoreHiReg = ScratchHiReg;
  switch (BinOp) {
  default:
    llvm_unreachable("Unexpected AtomicRMW BinOp");
  case AtomicRMWInst::Xchg:
    BuildOp(LoongArch::OR, ScratchLoReg, ValLoReg, LoongArch::R0);
    StoreHiReg = ValHiReg;
    break;
  case AtomicRMWInst::Add:
    // lo = dest_lo + val_lo; hi = dest_hi + val_hi + (lo < dest_lo)
    BuildOp(LoongArch::ADD_D, ScratchLoReg, DestLoReg, ValLoReg);
    BuildOp(LoongArch::SLTU, ScratchHiReg, ScratchLoReg, DestLoReg);
    BuildOp(LoongArch::ADD_D, ScratchHiReg, ScratchHiReg, DestHiReg);
    BuildOp(LoongArch::ADD_D, ScratchHiReg, ScratchHiReg, ValHiReg);
    break;
  case AtomicRMWInst::Sub:
    // lo = dest_lo - val_lo; hi = dest_hi - (dest_lo < val_lo) - val_hi
    BuildOp(LoongArch::SLTU, ScratchHiReg, DestLoReg, ValLoReg);
    BuildOp(LoongArch::SUB_D, ScratchLoReg, DestLoReg, ValLoReg);
    BuildOp(LoongArch::SUB_D, ScratchHiReg, DestHiReg, ScratchHiReg);
    BuildOp(LoongArch::SUB_D, ScratchHiReg, ScratchHiReg, ValHiReg);
    break;
  case AtomicRMWInst::And:
    BuildOp(LoongArch::AND, ScratchLoReg, DestLoReg, ValLoReg);
    BuildOp(LoongArch::AND, ScratchHiReg, DestHiReg, ValHiReg);
    break;
  case AtomicRMWInst::Or:
    BuildOp(LoongArch::OR, ScratchLoReg, DestLoReg, ValLoReg);
    BuildOp(LoongArch::OR, ScratchHiReg, DestHiReg, ValHiReg);
    break;
  case AtomicRMWInst::Xor:
    BuildOp(LoongArch::XOR, ScratchLoReg, DestLoReg, ValLoReg);
    BuildOp(LoongArch::XOR, ScratchHiReg, DestHiReg, ValHiReg);
    break;
  case AtomicRMWInst::Nand:
    // val is already inverted: ~(dest & v) = ~v | ~dest
    BuildOp(LoongArch::ORN, ScratchLoReg, ValLoReg, DestLoReg);
    BuildOp(LoongArch::ORN, ScratchHiReg, ValHiReg, DestHiReg);
    break;
  }
  BuildMI(LoopMBB, DL, TII->get(LoongArch::SC_Q), ScratchLoReg)
      .addReg(ScratchLoReg)
      .addReg(StoreHiReg)
      .addReg(AddrReg);
  BuildMI(LoopMBB, DL, TII->get(LoongArch::BEQ))
      .addReg(ScratchLoReg)
      .addReg(LoongArch::R0)
      .addMBB(LoopMBB);

  NextMBBI = MBB.end();
  MI.eraseFromParent();

  LivePhysRegs LiveRegs;
  computeAndAddLiveIns(LiveRegs, *LoopMBB);
  computeAndAddLiveIns(LiveRegs, *DoneMBB);

  return true;
}

static bool expandAtomicCmpXchg128(MachineBasicBlock &MBB,
                                   MachineBasicBlock::iterator MBBI,
                                   MachineBasicBlock::iterator &NextMBBI,
                                   const LoongArchInstrInfo *TII) {
  MachineInstr &MI = *MBBI;
  DebugLoc DL = MI.getDebugLoc();
  MachineFunction *MF = MBB.getParent();
  auto LoopHeadMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto LoopTailMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto TailMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  auto DoneMBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());

  // Insert new MBBs
  MF->insert(++MBB.getIterator(), LoopHeadMBB);
  MF->insert(++LoopHeadMBB->getIterator(), LoopTailMBB);
  MF->insert(++LoopTailMBB->getIterator(), TailMBB);
  MF->insert(++TailMBB->getIterator(), DoneMBB);

  // Set up successors and transfer remaining instructions to DoneMBB.
  LoopHeadMBB->addSuccessor(LoopTailMBB);
  LoopHeadMBB->addSuccessor(TailMBB);
  LoopTailMBB->addSuccessor(DoneMBB);
  LoopTailMBB->addSuccessor(LoopHeadMBB);
  TailMBB->addSuccessor(DoneMBB);
  DoneMBB->splice(DoneMBB->end(), &MBB, MI, MBB.end());
  DoneMBB->transferSuccessors(&MBB);
  MBB.addSuccessor(LoopHeadMBB);

  Register DestReg = MI.getOperand(0).getReg();
  Register FccReg = MI.getOperand(1).getReg();
  Register ScratchReg = MI.getOperand(2).getReg();
  Register VTmpReg = MI.getOperand(3).getReg();
  Register AddrReg = MI.getOperand(4).getReg();
  Register CmpValReg = MI.getOperand(5).getReg();
  Register NewValLoReg = MI.getOperand(6).getReg();
  Register NewValHiReg = MI.getOperand(7).getReg();

  // LL.D only reads the low half. Read the whole value with a single VLD,
  // which is single-copy atomic, so the value returned on a comparison failure
  // is never torn and no SC.Q is needed to validate it. The VLD must not be
  // satisfied before the LL.D: otherwise it could see a value older than the
  // one the LL.D reservation was taken on, and the SC.Q could still succeed.
  // Both read the same address, so this only needs a same-address load-load
  // barrier, which is unnecessary with LD_SEQ_SA.
  //
  // .loophead:
  //   ll.d scratch, (addr)
  //   dbar 0x700 (if !ld-seq-sa)
  //   vld dest, (addr)
  //   vxor.v vtmp, dest, cmpval
  //   vseteqz.v fcc, vtmp
  //   bceqz fcc, tail
  BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::LL_D), ScratchReg)
      .addReg(AddrReg)
      .addImm(0);
  if (!MF->getSubtarget<LoongArchSubtarget>().hasLD_SEQ_SA())
    BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::DBAR)).addImm(0x700);
  BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::VLD), DestReg)
      .addReg(AddrReg)
      .addImm(0);
  BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::VXOR_V), VTmpReg)
      .addReg(DestReg)
      .addReg(CmpValReg);
  BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::VSETEQZ_V), FccReg)
      .addReg(VTmpReg);
  BuildMI(LoopHeadMBB, DL, TII->get(LoongArch::BCEQZ))
      .addReg(FccReg)
      .addMBB(TailMBB);
  // .looptail:
  //   move scratch, newval_lo
  //   sc.q scratch, newval_hi, (addr)
  //   beqz scratch, loophead
  //   b done
  BuildMI(LoopTailMBB, DL, TII->get(LoongArch::OR), ScratchReg)
      .addReg(NewValLoReg)
      .addReg(LoongArch::R0);
  BuildMI(LoopTailMBB, DL, TII->get(LoongArch::SC_Q), ScratchReg)
      .addReg(ScratchReg)
      .addReg(NewValHiReg)
      .addReg(AddrReg);
  BuildMI(LoopTailMBB, DL, TII->get(LoongArch::BEQ))
      .addReg(ScratchReg)
      .addReg(LoongArch::R0)
      .addMBB(LoopHeadMBB);
  BuildMI(LoopTailMBB, DL, TII->get(LoongArch::B)).addMBB(DoneMBB);
  int hint;

  switch (MI.getOpcode()) {
  case LoongArch::PseudoCmpXchg128Acquire:
    // acquire acqrel seqcst
    hint = 0b10100;
    break;
  case LoongArch::PseudoCmpXchg128:
    hint = 0x700;
    break;
  default:
    llvm_unreachable("Unexpected opcode");
  }

  // .tail:
  //   dbar 0x700 | acquire
  if (!(hint == 0x700 && MF->getSubtarget<LoongArchSubtarget>().hasLD_SEQ_SA()))
    BuildMI(TailMBB, DL, TII->get(LoongArch::DBAR)).addImm(hint);

  NextMBBI = MBB.end();
  MI.eraseFromParent();

  LivePhysRegs LiveRegs;
  computeAndAddLiveIns(LiveRegs, *LoopHeadMBB);
  computeAndAddLiveIns(LiveRegs, *LoopTailMBB);
  computeAndAddLiveIns(LiveRegs, *TailMBB);
  computeAndAddLiveIns(LiveRegs, *DoneMBB);

  return true;
}

static bool expandMI(MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI,
                     MachineBasicBlock::iterator &NextMBBI,
                     const LoongArchInstrInfo *TII) {
  switch (MBBI->getOpcode()) {
  case LoongArch::PseudoMaskedAtomicSwap32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Xchg, true, 32, NextMBBI,
                             TII);
  case LoongArch::PseudoAtomicSwap32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Xchg, false, 32,
                             NextMBBI, TII);
  case LoongArch::PseudoMaskedAtomicLoadAdd32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Add, true, 32, NextMBBI,
                             TII);
  case LoongArch::PseudoMaskedAtomicLoadSub32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Sub, true, 32, NextMBBI,
                             TII);
  case LoongArch::PseudoAtomicLoadNand32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Nand, false, 32,
                             NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadNand64:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Nand, false, 64,
                             NextMBBI, TII);
  case LoongArch::PseudoMaskedAtomicLoadNand32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Nand, true, 32, NextMBBI,
                             TII);
  case LoongArch::PseudoAtomicLoadAdd32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Add, false, 32, NextMBBI,
                             TII);
  case LoongArch::PseudoAtomicLoadSub32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Sub, false, 32, NextMBBI,
                             TII);
  case LoongArch::PseudoAtomicLoadAnd32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::And, false, 32, NextMBBI,
                             TII);
  case LoongArch::PseudoAtomicLoadOr32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Or, false, 32, NextMBBI,
                             TII);
  case LoongArch::PseudoAtomicLoadXor32:
    return expandAtomicBinOp(MBB, MBBI, AtomicRMWInst::Xor, false, 32, NextMBBI,
                             TII);
  case LoongArch::PseudoAtomicLoadUMax32:
    return expandAtomicMinMaxOp(MBB, MBBI, AtomicRMWInst::UMax, false, 32,
                                NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadUMin32:
    return expandAtomicMinMaxOp(MBB, MBBI, AtomicRMWInst::UMin, false, 32,
                                NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadMax32:
    return expandAtomicMinMaxOp(MBB, MBBI, AtomicRMWInst::Max, false, 32,
                                NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadMin32:
    return expandAtomicMinMaxOp(MBB, MBBI, AtomicRMWInst::Min, false, 32,
                                NextMBBI, TII);
  case LoongArch::PseudoMaskedAtomicLoadUMax32:
    return expandAtomicMinMaxOp(MBB, MBBI, AtomicRMWInst::UMax, true, 32,
                                NextMBBI, TII);
  case LoongArch::PseudoMaskedAtomicLoadUMin32:
    return expandAtomicMinMaxOp(MBB, MBBI, AtomicRMWInst::UMin, true, 32,
                                NextMBBI, TII);
  case LoongArch::PseudoCmpXchg32:
    return expandAtomicCmpXchg(MBB, MBBI, false, 32, NextMBBI, TII);
  case LoongArch::PseudoCmpXchg64:
    return expandAtomicCmpXchg(MBB, MBBI, false, 64, NextMBBI, TII);
  case LoongArch::PseudoCmpXchg128:
  case LoongArch::PseudoCmpXchg128Acquire:
    return expandAtomicCmpXchg128(MBB, MBBI, NextMBBI, TII);
  case LoongArch::PseudoAtomicSwap128:
    return expandAtomicBinOp128(MBB, MBBI, AtomicRMWInst::Xchg, NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadAdd128:
    return expandAtomicBinOp128(MBB, MBBI, AtomicRMWInst::Add, NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadSub128:
    return expandAtomicBinOp128(MBB, MBBI, AtomicRMWInst::Sub, NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadAnd128:
    return expandAtomicBinOp128(MBB, MBBI, AtomicRMWInst::And, NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadOr128:
    return expandAtomicBinOp128(MBB, MBBI, AtomicRMWInst::Or, NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadXor128:
    return expandAtomicBinOp128(MBB, MBBI, AtomicRMWInst::Xor, NextMBBI, TII);
  case LoongArch::PseudoAtomicLoadNand128:
    return expandAtomicBinOp128(MBB, MBBI, AtomicRMWInst::Nand, NextMBBI, TII);
  case LoongArch::PseudoMaskedCmpXchg32:
    return expandAtomicCmpXchg(MBB, MBBI, true, 32, NextMBBI, TII);
  case LoongArch::PseudoMaskedAtomicLoadMax32:
    return expandAtomicMinMaxOp(MBB, MBBI, AtomicRMWInst::Max, true, 32,
                                NextMBBI, TII);
  case LoongArch::PseudoMaskedAtomicLoadMin32:
    return expandAtomicMinMaxOp(MBB, MBBI, AtomicRMWInst::Min, true, 32,
                                NextMBBI, TII);
  }
  return false;
}

static bool expandMBB(MachineBasicBlock &MBB, const LoongArchInstrInfo *TII) {
  bool Modified = false;

  MachineBasicBlock::iterator MBBI = MBB.begin(), E = MBB.end();
  while (MBBI != E) {
    MachineBasicBlock::iterator NMBBI = std::next(MBBI);
    Modified |= expandMI(MBB, MBBI, NMBBI, TII);
    MBBI = NMBBI;
  }

  return Modified;
}

static bool expandAtomicPseudo(MachineFunction &MF) {
  const LoongArchInstrInfo *TII =
      static_cast<const LoongArchInstrInfo *>(MF.getSubtarget().getInstrInfo());
  bool Modified = false;
  for (auto &MBB : MF)
    Modified |= expandMBB(MBB, TII);
  return Modified;
}

bool LoongArchExpandAtomicPseudoLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  return expandAtomicPseudo(MF);
}

PreservedAnalyses
LoongArchExpandAtomicPseudoPass::run(MachineFunction &MF,
                                     MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);

  return expandAtomicPseudo(MF) ? getMachineFunctionPassPreservedAnalyses()
                                : PreservedAnalyses::all();
}

INITIALIZE_PASS(LoongArchExpandAtomicPseudoLegacy,
                "loongarch-expand-atomic-pseudo",
                LoongArch_EXPAND_ATOMIC_PSEUDO_NAME, false, false)

namespace llvm {

FunctionPass *createLoongArchExpandAtomicPseudoLegacyPass() {
  return new LoongArchExpandAtomicPseudoLegacy();
}

} // end namespace llvm
