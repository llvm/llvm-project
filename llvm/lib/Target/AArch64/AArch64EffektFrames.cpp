//===- AArch64EffektFrames.cpp - Frames of effektcc functions on x21 ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The frames of effektcc functions live on Effekt's stack: x21 is their stack
// pointer and x20 the current stack, whose limit (the lowest address its frames
// may use) is at offset 16. The native stack pointer is left alone, for the C
// functions they call.
//
// A frame is laid out as in Effekt: a call (EFFEKT_CALL) pushes the return
// address right below the caller's frame, which holds what the caller needs
// after the call; the callee returns by popping it (EFFEKT_RET).
//
// A call with a "deopt" bundle becomes a statepoint, which records where its
// deopt operands are in the frame. Effekt passes them in pairs: a constant
// (kind | field offset << 2) and a value, or a slot (an alloca) that holds the
// value at the field offset. The AsmPrinter writes a sharer and an eraser for
// the frame the call returns to, and puts their offsets from the return address
// right before it, as Effekt does with prefix data: the runtime calls them when
// it copies or erases a stack.
//
// This pass runs after prologue and epilogue insertion. In an effektcc function
// it
//  - replaces sp by x21 in every explicit operand (a copy of sp becomes a
//    move from x21),
//  - then expands EFFEKT_CARGS_BEGIN and EFFEKT_CARGS_END, which make room on
//    the native stack for the stack arguments of a C call and free it,
//  - removes CFI, which would describe the native stack,
//  - checks the limit before each prologue, for the frame and the return
//    addresses that the calls in it push (two words, see below), and before
//    each call that no check dominates, for them. If they do not fit, it saves the
//    registers live there that C does not preserve on the native stack, calls
//    the C function effektGrowStack(stack, stack pointer, size), which moves
//    the stack, takes the new x20 and x21 from its result and restores them.
//    x16 and x17 are reserved in effektcc functions.
//
//===----------------------------------------------------------------------===//

#include "AArch64.h"
#include "AArch64InstrInfo.h"
#include "AArch64Subtarget.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/StackMaps.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/IR/CallingConv.h"

using namespace llvm;

#define DEBUG_TYPE "aarch64-effekt-frames"

namespace {

class AArch64EffektFrames : public MachineFunctionPass {
public:
  static char ID;
  AArch64EffektFrames() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return "AArch64 frames of effektcc functions on Effekt's stack";
  }

  bool runOnMachineFunction(MachineFunction &MF) override;

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }
};
char AArch64EffektFrames::ID = 0;

// The offset of the limit in a StackValue {rc, sp, limit, prompt, rest}.
constexpr unsigned LimitOffset = 16;

void materialize(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                 const TargetInstrInfo &TII, Register Reg, uint64_t Value) {
  DebugLoc DL;
  BuildMI(MBB, I, DL, TII.get(AArch64::MOVZXi), Reg)
      .addImm(Value & 0xffff)
      .addImm(0);
  for (unsigned Shift = 16; Shift < 64; Shift += 16)
    if ((Value >> Shift) & 0xffff)
      BuildMI(MBB, I, DL, TII.get(AArch64::MOVKXi), Reg)
          .addReg(Reg)
          .addImm((Value >> Shift) & 0xffff)
          .addImm(Shift);
}

// The registers live before Start that a C call does not preserve (all of the
// vector registers, as C preserves only the low halves of v8-v15).
void liveAcrossGrow(MachineInstr &Start, const TargetRegisterInfo &TRI,
                    SmallVectorImpl<MCRegister> &GPRs,
                    SmallVectorImpl<MCRegister> &FPRs) {
  MachineBasicBlock &MBB = *Start.getParent();
  const MachineRegisterInfo &MRI = MBB.getParent()->getRegInfo();
  LivePhysRegs Live(TRI);
  Live.addLiveOuts(MBB);
  for (MachineInstr &MI : llvm::reverse(MBB)) {
    Live.stepBackward(MI);
    if (&MI == &Start)
      break;
  }
  static const MCPhysReg Integer[] = {
      AArch64::X0,  AArch64::X1,  AArch64::X2,  AArch64::X3,  AArch64::X4,
      AArch64::X5,  AArch64::X6,  AArch64::X7,  AArch64::X8,  AArch64::X9,
      AArch64::X10, AArch64::X11, AArch64::X12, AArch64::X13, AArch64::X14,
      AArch64::X15, AArch64::LR};
  static const MCPhysReg Vector[] = {
      AArch64::Q0,  AArch64::Q1,  AArch64::Q2,  AArch64::Q3,  AArch64::Q4,
      AArch64::Q5,  AArch64::Q6,  AArch64::Q7,  AArch64::Q8,  AArch64::Q9,
      AArch64::Q10, AArch64::Q11, AArch64::Q12, AArch64::Q13, AArch64::Q14,
      AArch64::Q15, AArch64::Q16, AArch64::Q17, AArch64::Q18, AArch64::Q19,
      AArch64::Q20, AArch64::Q21, AArch64::Q22, AArch64::Q23, AArch64::Q24,
      AArch64::Q25, AArch64::Q26, AArch64::Q27, AArch64::Q28, AArch64::Q29,
      AArch64::Q30, AArch64::Q31};
  for (MCPhysReg Reg : Integer)
    if (!Live.available(MRI, Reg))
      GPRs.push_back(Reg);
  for (MCPhysReg Reg : Vector)
    if (!Live.available(MRI, Reg))
      FPRs.push_back(Reg);
}

// Splits MBB before Start: MBB checks that FrameSize bytes fit below x21 and
// falls through to the rest, or goes to a block at the end of the function that
// grows the stack first.
void insertLimitCheck(MachineFunction &MF, MachineBasicBlock &MBB,
                      MachineInstr &Start, uint64_t FrameSize,
                      const TargetInstrInfo &TII,
                      const TargetRegisterInfo &TRI) {
  DebugLoc DL;
  MachineBasicBlock *Rest = MF.CreateMachineBasicBlock(MBB.getBasicBlock());
  MF.insert(std::next(MBB.getIterator()), Rest);
  Rest->splice(Rest->end(), &MBB, Start.getIterator(), MBB.end());
  Rest->transferSuccessorsAndUpdatePHIs(&MBB);

  MachineBasicBlock *Grow = MF.CreateMachineBasicBlock(MBB.getBasicBlock());
  MF.push_back(Grow);

  // ldr x16, [x20, #16]; sub x17, x21, #FrameSize; cmp x17, x16; b.lo Grow
  BuildMI(&MBB, DL, TII.get(AArch64::LDRXui), AArch64::X16)
      .addReg(AArch64::X20)
      .addImm(LimitOffset / 8);
  if (FrameSize < 4096) {
    BuildMI(&MBB, DL, TII.get(AArch64::SUBXri), AArch64::X17)
        .addReg(AArch64::X21)
        .addImm(FrameSize)
        .addImm(0);
  } else {
    materialize(MBB, MBB.end(), TII, AArch64::X17, FrameSize);
    BuildMI(&MBB, DL, TII.get(AArch64::SUBXrs), AArch64::X17)
        .addReg(AArch64::X21)
        .addReg(AArch64::X17)
        .addImm(0);
  }
  BuildMI(&MBB, DL, TII.get(AArch64::SUBSXrs), AArch64::XZR)
      .addReg(AArch64::X17)
      .addReg(AArch64::X16)
      .addImm(0);
  BuildMI(&MBB, DL, TII.get(AArch64::Bcc)).addImm(AArch64CC::LO).addMBB(Grow);
  MBB.addSuccessor(Rest);
  MBB.addSuccessor(Grow);

  // Save the live registers C does not preserve on the native stack, in pairs:
  // stp xA, xB, [sp, #-16]!; stp qA, qB, [sp, #-32]! (or str for the last one)
  SmallVector<MCRegister, 16> GPRs, FPRs;
  liveAcrossGrow(Start, TRI, GPRs, FPRs);
  auto Save = [&](ArrayRef<MCRegister> Regs, bool Vector) {
    for (size_t I = 0; I < Regs.size(); I += 2) {
      if (I + 1 < Regs.size())
        BuildMI(Grow, DL, TII.get(Vector ? AArch64::STPQpre : AArch64::STPXpre),
                AArch64::SP)
            .addReg(Regs[I])
            .addReg(Regs[I + 1])
            .addReg(AArch64::SP)
            .addImm(-2);
      else
        BuildMI(Grow, DL, TII.get(Vector ? AArch64::STRQpre : AArch64::STRXpre),
                AArch64::SP)
            .addReg(Regs[I])
            .addReg(AArch64::SP)
            .addImm(-16);
    }
  };
  auto Restore = [&](ArrayRef<MCRegister> Regs, bool Vector) {
    size_t Last = Regs.size() % 2 ? Regs.size() - 1 : Regs.size();
    if (Last != Regs.size())
      BuildMI(Grow, DL, TII.get(Vector ? AArch64::LDRQpost : AArch64::LDRXpost),
              AArch64::SP)
          .addReg(Regs[Last], RegState::Define)
          .addReg(AArch64::SP)
          .addImm(16);
    for (size_t I = Last; I > 0; I -= 2)
      BuildMI(Grow, DL, TII.get(Vector ? AArch64::LDPQpost : AArch64::LDPXpost),
              AArch64::SP)
          .addReg(Regs[I - 2], RegState::Define)
          .addReg(Regs[I - 1], RegState::Define)
          .addReg(AArch64::SP)
          .addImm(2);
  };
  Save(GPRs, false);
  Save(FPRs, true);
  // mov x0, x20; mov x1, x21; mov x2, #FrameSize; bl effektGrowStack;
  // mov x20, x0; mov x21, x1
  BuildMI(Grow, DL, TII.get(AArch64::ORRXrs), AArch64::X0)
      .addReg(AArch64::XZR)
      .addReg(AArch64::X20)
      .addImm(0);
  BuildMI(Grow, DL, TII.get(AArch64::ORRXrs), AArch64::X1)
      .addReg(AArch64::XZR)
      .addReg(AArch64::X21)
      .addImm(0);
  materialize(*Grow, Grow->end(), TII, AArch64::X2, FrameSize);
  BuildMI(Grow, DL, TII.get(AArch64::BL))
      .addExternalSymbol("effektGrowStack")
      .addRegMask(TRI.getCallPreservedMask(MF, CallingConv::C))
      .addReg(AArch64::X0, RegState::Implicit)
      .addReg(AArch64::X1, RegState::Implicit)
      .addReg(AArch64::X2, RegState::Implicit)
      .addReg(AArch64::X0, RegState::ImplicitDefine)
      .addReg(AArch64::X1, RegState::ImplicitDefine);
  BuildMI(Grow, DL, TII.get(AArch64::ORRXrs), AArch64::X20)
      .addReg(AArch64::XZR)
      .addReg(AArch64::X0)
      .addImm(0);
  BuildMI(Grow, DL, TII.get(AArch64::ORRXrs), AArch64::X21)
      .addReg(AArch64::XZR)
      .addReg(AArch64::X1)
      .addImm(0);
  Restore(FPRs, true);
  Restore(GPRs, false);
  BuildMI(Grow, DL, TII.get(AArch64::B)).addMBB(Rest);
  Grow->addSuccessor(Rest);

  fullyRecomputeLiveIns({Grow, Rest});
}

} // namespace

bool llvm::isEffektStatepoint(const MachineInstr &MI) {
  return MI.getOpcode() == TargetOpcode::STATEPOINT &&
         StatepointOpers(&MI).getCallingConv() == CallingConv::Effekt;
}

SmallVector<uint32_t, 8> llvm::effektFrameDescriptor(const MachineInstr &MI) {
  StatepointOpers SOpers(&MI);
  unsigned I = SOpers.getNumDeoptArgsIdx();
  uint64_t NumDeopt = MI.getOperand(I).getImm();
  ++I;
  if (NumDeopt % 2 != 0)
    report_fatal_error("effektcc: deopt operands come in pairs");

  // the next location: a constant, or an offset in the frame, which is direct
  // (a slot) or indirect (a spilled value)
  auto Next = [&](bool &IsConstant) -> int64_t {
    const MachineOperand &Kind = MI.getOperand(I);
    if (!Kind.isImm())
      report_fatal_error("effektcc: a value of a frame is not on the stack");
    switch (Kind.getImm()) {
    case StackMaps::ConstantOp:
      IsConstant = true;
      I += 2;
      return MI.getOperand(I - 1).getImm();
    case StackMaps::DirectMemRefOp:
      IsConstant = false;
      I += 3;
      return MI.getOperand(I - 1).getImm();
    case StackMaps::IndirectMemRefOp:
      IsConstant = false;
      I += 4;
      return MI.getOperand(I - 1).getImm();
    default:
      report_fatal_error("effektcc: unexpected deopt operand");
    }
  };

  SmallVector<uint32_t, 8> Entries;
  for (uint64_t Pair = 0; Pair < NumDeopt / 2; ++Pair) {
    bool IsConstant;
    int64_t Kind = Next(IsConstant);
    if (!IsConstant)
      report_fatal_error("effektcc: the kind of a deopt operand is not a constant");
    int64_t Offset = Next(IsConstant);
    // a constant value is null: nothing to share or erase
    Entries.push_back(IsConstant ? 0
                                 : uint32_t(((Offset + (Kind >> 2)) << 2) |
                                            (Kind & 3)));
  }
  return Entries;
}

unsigned llvm::effektStatepointSize(const MachineInstr &MI) {
  StatepointOpers SOpers(&MI);
  uint64_t NumDeopt = MI.getOperand(SOpers.getNumDeoptArgsIdx()).getImm();
  (void)NumDeopt;
  return 12 + 16;
}

INITIALIZE_PASS(AArch64EffektFrames, DEBUG_TYPE,
                "AArch64 frames of effektcc functions on Effekt's stack", false,
                false)

bool AArch64EffektFrames::runOnMachineFunction(MachineFunction &MF) {
  if (MF.getFunction().getCallingConv() != CallingConv::Effekt)
    return false;

  const TargetInstrInfo &TII = *MF.getSubtarget().getInstrInfo();
  const TargetRegisterInfo &TRI = *MF.getSubtarget().getRegisterInfo();
  const MachineFrameInfo &MFI = MF.getFrameInfo();

  // the first instruction of each block with a prologue: the load/store
  // optimizer may fold the stack adjustment of a prologue into a later store
  // (str x8, [sp, #-8]!), past instructions that set the flags; nothing before
  // the prologue moves the stack pointer
  SmallVector<MachineInstr *, 2> Prologues;
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : MBB)
      if (MI.getFlag(MachineInstr::FrameSetup) && !MI.isCFIInstruction()) {
        Prologues.push_back(&MBB.front());
        break;
      }

  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
      if (MI.isCFIInstruction()) {
        MI.eraseFromParent();
        continue;
      }
      // add xN, sp, #0 is how AArch64 copies sp (the usual move cannot read
      // it); for x21 the copy is a move
      if (MI.getOpcode() == AArch64::ADDXri &&
          MI.getOperand(1).getReg() == AArch64::SP &&
          MI.getOperand(0).getReg() != AArch64::SP &&
          MI.getOperand(2).isImm() && MI.getOperand(2).getImm() == 0 &&
          MI.getOperand(3).getImm() == 0) {
        BuildMI(MBB, MI, MI.getDebugLoc(), TII.get(AArch64::ORRXrs),
                MI.getOperand(0).getReg())
            .addReg(AArch64::XZR)
            .addReg(AArch64::X21)
            .addImm(0);
        MI.eraseFromParent();
        continue;
      }
      for (MachineOperand &MO : MI.operands())
        if (MO.isReg() && !MO.isImplicit() && MO.getReg() == AArch64::SP)
          MO.setReg(AArch64::X21);
    }

  // The stack arguments of C calls, on the native stack:
  // sub sp, sp, #size; mov xN, sp   and   add sp, sp, #size
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
      unsigned Opcode = MI.getOpcode();
      if (Opcode != AArch64::EFFEKT_CARGS_BEGIN &&
          Opcode != AArch64::EFFEKT_CARGS_END)
        continue;
      bool Begin = Opcode == AArch64::EFFEKT_CARGS_BEGIN;
      uint64_t Size = MI.getOperand(Begin ? 1 : 0).getImm();
      if (Size >= 4096)
        report_fatal_error("effektcc: a C call with 4 KiB or more of stack "
                           "arguments in " + MF.getName());
      const DebugLoc &DL = MI.getDebugLoc();
      BuildMI(MBB, MI, DL, TII.get(Begin ? AArch64::SUBXri : AArch64::ADDXri),
              AArch64::SP)
          .addReg(AArch64::SP)
          .addImm(Size)
          .addImm(0);
      if (Begin)
        BuildMI(MBB, MI, DL, TII.get(AArch64::ADDXri),
                MI.getOperand(0).getReg())
            .addReg(AArch64::SP)
            .addImm(0)
            .addImm(0);
      MI.eraseFromParent();
    }

  // The checks: before each prologue, and before each call that no check
  // dominates. Outside the frame, x21 is where it was at entry, so a check
  // covers the calls it dominates.
  SmallVector<std::pair<MachineInstr *, uint64_t>, 4> Checks;
  bool HasCalls = false;
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : MBB) {
      // a call between effektcc functions records the frame it returns to
      if (MI.getOpcode() == AArch64::EFFEKT_CALL)
        report_fatal_error("effektcc: a call without a frame descriptor in " +
                           MF.getName());
      HasCalls |= isEffektStatepoint(MI);
    }
  uint64_t FrameSize = MFI.getStackSize();
  // a call pushes its return address; a call of Effekt's runtime function
  // effekt_try also pushes the return address of the frame of an abortive reset
  uint64_t ReturnAddress = HasCalls ? 16 : 0;
  if (FrameSize > 0)
    for (MachineInstr *Start : Prologues)
      Checks.push_back({Start, FrameSize + ReturnAddress});
  if (HasCalls) {
    MachineDominatorTree MDT(MF);
    for (MachineBasicBlock *MBB : ReversePostOrderTraversal<MachineFunction *>(&MF))
      for (MachineInstr &MI : *MBB)
        if ((MI.getOpcode() == AArch64::EFFEKT_CALL || isEffektStatepoint(MI)) &&
            llvm::none_of(Checks, [&](auto &Check) {
              return MDT.dominates(Check.first, &MI);
            }))
          Checks.push_back({&MI, ReturnAddress});
  }

  // A check sets the flags.
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  for (auto &[Start, Size] : Checks) {
    LivePhysRegs Live(TRI);
    Live.addLiveOuts(*Start->getParent());
    for (MachineInstr &MI : llvm::reverse(*Start->getParent())) {
      Live.stepBackward(MI);
      if (&MI == Start)
        break;
    }
    if (!Live.available(MRI, AArch64::NZCV))
      report_fatal_error("effektcc: the flags are live where Effekt's stack "
                         "limit is checked in " + MF.getName());
  }

  for (auto &[Start, Size] : Checks)
    insertLimitCheck(MF, *Start->getParent(), *Start, Size, TII, TRI);

  return true;
}

FunctionPass *llvm::createAArch64EffektFramesPass() {
  return new AArch64EffektFrames();
}
