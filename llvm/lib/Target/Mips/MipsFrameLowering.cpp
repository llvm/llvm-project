//===-- MipsFrameLowering.cpp - Mips Frame Information --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the Mips implementation of TargetFrameLowering class.
//
//===----------------------------------------------------------------------===//

#include "MipsFrameLowering.h"
#include "MipsInstrInfo.h"
#include "MipsMachineFunction.h"
#include "MipsTargetMachine.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineModuleInfo.h"

using namespace llvm;

//===----------------------------------------------------------------------===//
//
// Stack Frame Processing methods
// +----------------------------+
//
// The stack is allocated by decrementing the stack pointer on
// the first instruction of a function prologue. Once decremented,
// all stack references are done through a positive offset
// from the stack/frame pointer, so the stack is considered
// to grow up! Otherwise terrible hacks would have to be made
// to get this stack ABI compliant :)
//
//  The stack frame required by the ABI (after call):
//  Offset
//
//  0                 ----------
//  4                 Args to pass
//  .                 saved $GP  (used in PIC)
//  .                 Alloca allocations
//  .                 Local Area
//  .                 CPU "Callee Saved" Registers
//  .                 saved FP
//  .                 saved RA
//  .                 FPU "Callee Saved" Registers
//  StackSize         -----------
//
// Offset - offset from sp after stack allocation on function prologue
//
// The stack size is subtracted from/added to the sp in the prologue/epilogue.
//
// References to the previous stack (to obtain arguments) are done
// with offsets that exceed the stack size: (stacksize+(4*(num_arg-1)))
//
// Examples:
// - reference to the actual stack frame
//   for any local area var there is something like: FI >= 0, StackOffset: 4
//     sw REGX, 4(SP)
//
// - reference to previous stack frame
//   suppose there's a load to the 5th argument: FI < 0, StackOffset: 16.
//   The emitted instruction will be something like:
//     lw REGX, 16+StackSize(SP)
//
// Since the total stack size is unknown on LowerFormalArguments, all
// stack references (ObjectOffset) created to reference the function
// arguments, are positive numbers relative to the stack pointer at the
// calling point. Later, during eliminateFrameIndex, the stack size is
// added to the offsets, making them the final locations relative to the
// stack pointer after stack allocation.
//
//===----------------------------------------------------------------------===//

const MipsFrameLowering *MipsFrameLowering::create(const MipsSubtarget &ST) {
  if (ST.inMips16Mode())
    return llvm::createMips16FrameLowering(ST);

  return llvm::createMipsSEFrameLowering(ST);
}

// hasFPImpl - Return true if the specified function should have a dedicated
// frame pointer register.  This is true if the function has variable sized
// allocas, if it needs dynamic stack realignment, if frame pointer elimination
// is disabled, if the frame address is taken, or if the call frame is not
// reserved.
bool MipsFrameLowering::hasFPImpl(const MachineFunction &MF) const {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const TargetRegisterInfo *TRI = STI.getRegisterInfo();

  // Without a reserved call frame, SP moves around every call, so address
  // frame objects from FP instead.
  return MF.disableFramePointerElim() || MFI.hasVarSizedObjects() ||
         MFI.isFrameAddressTaken() || TRI->hasStackRealignment(MF) ||
         (MFI.isMaxCallFrameSizeComputed() && !hasReservedCallFrame(MF));
}

bool MipsFrameLowering::hasBP(const MachineFunction &MF) const {
  const TargetRegisterInfo *TRI = STI.getRegisterInfo();

  return TRI->hasStackRealignment(MF) && !hasReservedCallFrame(MF);
}

// Return true if the prologue of \p MF must be emitted in the entry block.
// The prologues of interrupt service routines and of functions that call
// llvm.eh.return save registers that are live on function entry but that are
// not callee-saved registers, and ISR prologues additionally mask interrupts.
// ShrinkWrap does not know about either.
static bool requiresPrologueInEntryBlock(const MachineFunction &MF) {
  const MipsFunctionInfo *MipsFI = MF.getInfo<MipsFunctionInfo>();
  return MF.callsEHReturn() || MipsFI->isISR();
}

bool MipsFrameLowering::enableShrinkWrapping(const MachineFunction &MF) const {
  return !requiresPrologueInEntryBlock(MF);
}

bool MipsFrameLowering::canUseAsPrologue(const MachineBasicBlock &MBB) const {
  // Also restrict the save point when shrink-wrapping has been forced with
  // -enable-shrink-wrap=true, which bypasses enableShrinkWrapping().
  const MachineFunction &MF = *MBB.getParent();
  return !requiresPrologueInEntryBlock(MF) || &MBB == &MF.front();
}

// Estimate the size of the stack, including the incoming arguments. We need to
// account for register spills, local objects, reserved call frame and incoming
// arguments. This is required to determine the largest possible positive offset
// from $sp so that it can be determined if an emergency spill slot for stack
// addresses is required.
uint64_t MipsFrameLowering::estimateStackSize(const MachineFunction &MF) const {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const TargetRegisterInfo &TRI = *STI.getRegisterInfo();

  int64_t Size = 0;

  // Find the end of the incoming argument area. A byval argument split between
  // registers and the stack starts at a negative offset on N32/N64.
  for (int I = MFI.getObjectIndexBegin(); I != 0; ++I)
    Size = std::max(Size, MFI.getObjectOffset(I) + MFI.getObjectSize(I));

  // Conservatively assume all callee-saved registers will be saved.
  for (const MCPhysReg *R = TRI.getCalleeSavedRegs(&MF); *R; ++R) {
    unsigned RegSize = TRI.getSpillSize(*TRI.getMinimalPhysRegClass(*R));
    Size = alignTo(Size + RegSize, RegSize);
  }

  // Get the size of the rest of the frame objects and any possible reserved
  // call frame, accounting for alignment.
  return Size + MFI.estimateStackSize(MF);
}

// Eliminate ADJCALLSTACKDOWN, ADJCALLSTACKUP pseudo instructions
MachineBasicBlock::iterator MipsFrameLowering::
eliminateCallFramePseudoInstr(MachineFunction &MF, MachineBasicBlock &MBB,
                              MachineBasicBlock::iterator I) const {
  unsigned SP = STI.getABI().IsN64() ? Mips::SP_64 : Mips::SP;

  if (!hasReservedCallFrame(MF)) {
    int64_t Amount = I->getOperand(0).getImm();
    if (I->getOpcode() == Mips::ADJCALLSTACKDOWN)
      Amount = -Amount;

    STI.getInstrInfo()->adjustStackPtr(SP, Amount, MBB, I);
  }

  return MBB.erase(I);
}
