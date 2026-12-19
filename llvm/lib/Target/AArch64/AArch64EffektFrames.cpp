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
//  - replaces sp by x21 in every explicit operand,
//  - removes CFI, which would describe the native stack,
//  - checks the limit before each prologue, for the frame and the return
//    address that the calls in it push, and before each call that no check
//    dominates, for its return address. If they do not fit, it calls
//    effekt_grow_stack with their size in x16 and the link register saved in
//    x17; effekt_grow_stack moves the stack (x20, x21) and preserves every
//    other register but the flags. x16 and x17 are reserved in effektcc
//    functions.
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

// What effekt_grow_stack preserves: everything but the link register, the flags
// and the stack registers x20 and x21.
const uint32_t *growStackMask(MachineFunction &MF,
                              const TargetRegisterInfo &TRI) {
  uint32_t *Mask = MF.allocateRegMask();
  for (unsigned Reg = 1, E = TRI.getNumRegs(); Reg < E; ++Reg)
    Mask[Reg / 32] |= 1u << (Reg % 32);
  for (MCRegister Clobbered :
       {AArch64::LR, AArch64::NZCV, AArch64::X20, AArch64::X21})
    for (MCRegAliasIterator A(Clobbered, &TRI, true); A.isValid(); ++A)
      Mask[(*A).id() / 32] &= ~(1u << ((*A).id() % 32));
  return Mask;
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

  // mov x16, #FrameSize; mov x17, lr; bl effekt_grow_stack; mov lr, x17; b Rest
  materialize(*Grow, Grow->end(), TII, AArch64::X16, FrameSize);
  BuildMI(Grow, DL, TII.get(AArch64::ORRXrs), AArch64::X17)
      .addReg(AArch64::XZR)
      .addReg(AArch64::LR)
      .addImm(0);
  BuildMI(Grow, DL, TII.get(AArch64::BL))
      .addExternalSymbol("effekt_grow_stack")
      .addRegMask(growStackMask(MF, TRI));
  BuildMI(Grow, DL, TII.get(AArch64::ORRXrs), AArch64::LR)
      .addReg(AArch64::XZR)
      .addReg(AArch64::X17)
      .addImm(0);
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
      for (MachineOperand &MO : MI.operands())
        if (MO.isReg() && !MO.isImplicit() && MO.getReg() == AArch64::SP)
          MO.setReg(AArch64::X21);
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
  uint64_t ReturnAddress = HasCalls ? 8 : 0;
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
