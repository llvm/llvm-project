//===-- SparcFrameLowering.cpp - Sparc Frame Information ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the Sparc implementation of TargetFrameLowering class.
//
//===----------------------------------------------------------------------===//

#include "SparcFrameLowering.h"
#include "SparcInstrInfo.h"
#include "SparcMachineFunctionInfo.h"
#include "SparcSubtarget.h"
#include "llvm/CodeGen/CFIInstBuilder.h"
#include "llvm/CodeGen/LiveRegUnits.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterScavenging.h"

using namespace llvm;

#define DEBUG_TYPE "sparc-frame-lowering"

SparcFrameLowering::SparcFrameLowering(const SparcSubtarget &ST)
    : TargetFrameLowering(TargetFrameLowering::StackGrowsDown,
                          ST.is64Bit() ? Align(16) : Align(8), 0,
                          ST.is64Bit() ? Align(16) : Align(8),
                          /*StackRealignable=*/false),
      STI(ST) {}

void SparcFrameLowering::emitSPAdjustment(MachineFunction &MF,
                                          MachineBasicBlock &MBB,
                                          MachineBasicBlock::iterator MBBI,
                                          const DebugLoc &dl, int NumBytes,
                                          unsigned ADDrr, unsigned ADDri,
                                          Register ScratchReg) const {

  const SparcInstrInfo &TII =
      *static_cast<const SparcInstrInfo *>(MF.getSubtarget().getInstrInfo());

  if (NumBytes >= -4096 && NumBytes < 4096) {
    BuildMI(MBB, MBBI, dl, TII.get(ADDri), SP::O6)
      .addReg(SP::O6).addImm(NumBytes);
    return;
  }

  if (!ScratchReg) {
    const SparcRegisterInfo &TRI =
        *MF.getSubtarget<SparcSubtarget>().getRegisterInfo();
    ScratchReg =
        MF.getRegInfo().createVirtualRegister(TRI.getScratchRegClass(MF));
  }

  // Emit this the hard way.
  if (NumBytes >= 0) {
    // Emit nonnegative numbers with sethi + or.
    // sethi %hi(NumBytes), %scratch
    // or %scratch, %lo(NumBytes), %scratch
    // add %sp, %scratch, %sp
    BuildMI(MBB, MBBI, dl, TII.get(SP::SETHIi), ScratchReg)
        .addImm(HI22(NumBytes));
    BuildMI(MBB, MBBI, dl, TII.get(SP::ORri), ScratchReg)
        .addReg(ScratchReg)
        .addImm(LO10(NumBytes));
    BuildMI(MBB, MBBI, dl, TII.get(ADDrr), SP::O6)
        .addReg(SP::O6)
        .addReg(ScratchReg);
    return ;
  }

  // Emit negative numbers with sethi + xor.
  // sethi %hix(NumBytes), %scratch
  // xor %scratch, %lox(NumBytes), %scratch
  // add %sp, %scratch, %sp
  BuildMI(MBB, MBBI, dl, TII.get(SP::SETHIi), ScratchReg)
      .addImm(HIX22(NumBytes));
  BuildMI(MBB, MBBI, dl, TII.get(SP::XORri), ScratchReg)
      .addReg(ScratchReg)
      .addImm(LOX10(NumBytes));
  BuildMI(MBB, MBBI, dl, TII.get(ADDrr), SP::O6)
      .addReg(SP::O6)
      .addReg(ScratchReg);
}

void SparcFrameLowering::emitPrologue(MachineFunction &MF,
                                      MachineBasicBlock &MBB) const {
  SparcMachineFunctionInfo *FuncInfo = MF.getInfo<SparcMachineFunctionInfo>();

  assert((&MF.front() == &MBB || FuncInfo->isLeafProc()) &&
         "Only leaf procedures are shrink-wrapped");
  MachineFrameInfo &MFI = MF.getFrameInfo();
  const SparcSubtarget &Subtarget = MF.getSubtarget<SparcSubtarget>();
  MachineBasicBlock::iterator MBBI = MBB.begin();

  // Get the number of bytes to allocate from the FrameInfo
  int NumBytes = (int) MFI.getStackSize();

  unsigned SAVEri = SP::SAVEri;
  unsigned SAVErr = SP::SAVErr;
  if (FuncInfo->isLeafProc()) {
    if (NumBytes == 0)
      return;
    SAVEri = SP::ADDri;
    SAVErr = SP::ADDrr;
  }

  // The SPARC ABI is a bit odd in that it requires a reserved 92-byte
  // (128 in v9) area in the user's stack, starting at %sp. Thus, the
  // first part of the stack that can actually be used is located at
  // %sp + 92.
  //
  // We therefore need to add that offset to the total stack size
  // after all the stack objects are placed by
  // PrologEpilogInserter calculateFrameObjectOffsets. However, since the stack needs to be
  // aligned *after* the extra size is added, we need to disable
  // calculateFrameObjectOffsets's built-in stack alignment, by having
  // targetHandlesStackFrameRounding return true.


  // Add the extra call frame stack size, if needed. (This is the same
  // code as in PrologEpilogInserter, but also gets disabled by
  // targetHandlesStackFrameRounding)
  if (MFI.adjustsStack() && hasReservedCallFrame(MF))
    NumBytes += MFI.getMaxCallFrameSize();

  // Adds the SPARC subtarget-specific spill area to the stack
  // size. Also ensures target-required alignment.
  NumBytes = Subtarget.getAdjustedFrameSize(NumBytes);

  // Finally, ensure that the size is sufficiently aligned for the
  // data on the stack.
  NumBytes = alignTo(NumBytes, MFI.getMaxAlign());

  // Update stack size with corrected value.
  MFI.setStackSize(NumBytes);

  // The incoming arguments are still in the %o registers, so use %g1.
  emitSPAdjustment(MF, MBB, MBBI, DebugLoc(), -NumBytes, SAVErr, SAVEri,
                   SP::G1);

  if (MF.needsFrameMoves()) {
    CFIInstBuilder CFIBuilder(MBB, MBBI, MachineInstr::NoFlags);
    if (FuncInfo->isLeafProc()) {
      CFIBuilder.buildDefCFAOffset(NumBytes + Subtarget.getStackPointerBias());
    } else {
      CFIBuilder.buildDefCFARegister(SP::I6);
      CFIBuilder.buildWindowSave();
      CFIBuilder.buildRegister(SP::O7, SP::I7);
    }
  }
}

MachineBasicBlock::iterator SparcFrameLowering::
eliminateCallFramePseudoInstr(MachineFunction &MF, MachineBasicBlock &MBB,
                              MachineBasicBlock::iterator I) const {
  if (!hasReservedCallFrame(MF)) {
    MachineInstr &MI = *I;
    int Size = MI.getOperand(0).getImm();
    if (MI.getOpcode() == SP::ADJCALLSTACKDOWN)
      Size = -Size;

    if (Size)
      emitSPAdjustment(MF, MBB, I, DebugLoc(), Size, SP::ADDrr, SP::ADDri);
  }
  return MBB.erase(I);
}


void SparcFrameLowering::emitEpilogue(MachineFunction &MF,
                                  MachineBasicBlock &MBB) const {
  SparcMachineFunctionInfo *FuncInfo = MF.getInfo<SparcMachineFunctionInfo>();
  MachineBasicBlock::iterator MBBI = MBB.getFirstTerminator();
  const SparcInstrInfo &TII =
      *static_cast<const SparcInstrInfo *>(MF.getSubtarget().getInstrInfo());
  DebugLoc dl = MBB.findDebugLoc(MBBI);
  assert((!MBB.isReturnBlock() || MBBI->getOpcode() == SP::RETL ||
          MBBI->getOpcode() == SP::TAIL_CALL ||
          MBBI->getOpcode() == SP::TAIL_CALLri) &&
         "Can only put epilog before 'retl' or 'tail_call' instruction!");
  if (!FuncInfo->isLeafProc()) {
    assert(MBB.isReturnBlock() && "Only leaf procedures are shrink-wrapped");
    BuildMI(MBB, MBBI, dl, TII.get(SP::RESTORErr), SP::G0)
        .addReg(SP::G0)
        .addReg(SP::G0)
        .setMIFlag(MachineInstr::FrameDestroy);
    return;
  }
  MachineFrameInfo &MFI = MF.getFrameInfo();

  int NumBytes = (int) MFI.getStackSize();
  // The emergency spill slot cannot be used once %sp has moved.
  if (NumBytes != 0)
    emitSPAdjustment(MF, MBB, MBBI, dl, NumBytes, SP::ADDrr, SP::ADDri, SP::G1);

  if (!MBB.isReturnBlock()) {
    if (NumBytes != 0 && MF.needsFrameMoves())
      CFIInstBuilder(MBB, MBBI, MachineInstr::FrameDestroy)
          .buildDefCFAOffset(STI.getStackPointerBias());
    return;
  }

  // Preserve return address in %o7
  if (MBBI->getOpcode() == SP::TAIL_CALL) {
    MBB.addLiveIn(SP::O7);
    BuildMI(MBB, MBBI, dl, TII.get(SP::ORrr), SP::G1)
        .addReg(SP::G0)
        .addReg(SP::O7);
    BuildMI(MBB, MBBI, dl, TII.get(SP::ORrr), SP::O7)
        .addReg(SP::G0)
        .addReg(SP::G1)
        .setMIFlag(MachineInstr::FrameDestroy);
  }
}

bool SparcFrameLowering::hasReservedCallFrame(const MachineFunction &MF) const {
  // Reserve call frame if there are no variable sized objects on the stack.
  return !MF.getFrameInfo().hasVarSizedObjects();
}

bool SparcFrameLowering::allocateScavengingFrameIndexesNearIncomingSP(
    const MachineFunction &MF) const {
  // Keep the emergency spill slots in immediate range of %fp, or of %sp in
  // leaf procedures and with stack realignment.
  return !MF.getInfo<SparcMachineFunctionInfo>()->isLeafProc() &&
         !MF.getSubtarget().getRegisterInfo()->hasStackRealignment(MF);
}

// hasFPImpl - Return true if the specified function should have a dedicated
// frame pointer register.  This is true if the function has variable sized
// allocas or if frame pointer elimination is disabled.
bool SparcFrameLowering::hasFPImpl(const MachineFunction &MF) const {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  return MF.disableFramePointerElim() || MFI.hasVarSizedObjects() ||
         MFI.isFrameAddressTaken();
}

StackOffset
SparcFrameLowering::getFrameIndexReference(const MachineFunction &MF, int FI,
                                           Register &FrameReg) const {
  const SparcSubtarget &Subtarget = MF.getSubtarget<SparcSubtarget>();
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const SparcRegisterInfo *RegInfo = Subtarget.getRegisterInfo();
  const SparcMachineFunctionInfo *FuncInfo = MF.getInfo<SparcMachineFunctionInfo>();
  bool isFixed = MFI.isFixedObjectIndex(FI);

  // Addressable stack objects are accessed using neg. offsets from
  // %fp, or positive offsets from %sp.
  bool UseFP;

  // Sparc uses FP-based references in general, even when "hasFP" is
  // false. That function is rather a misnomer, because %fp is
  // actually always available, unless isLeafProc.
  if (FuncInfo->isLeafProc()) {
    // If there's a leaf proc, all offsets need to be %sp-based,
    // because we haven't caused %fp to actually point to our frame.
    UseFP = false;
  } else if (isFixed) {
    // Otherwise, argument access should always use %fp.
    UseFP = true;
  } else {
    // Finally, default to using %fp.
    UseFP = true;
  }

  int64_t FrameOffset = MF.getFrameInfo().getObjectOffset(FI) +
      Subtarget.getStackPointerBias();

  if (UseFP) {
    FrameReg = RegInfo->getFrameRegister(MF);
    return StackOffset::getFixed(FrameOffset);
  } else {
    FrameReg = SP::O6; // %sp
    return StackOffset::getFixed(FrameOffset + MF.getFrameInfo().getStackSize());
  }
}

[[maybe_unused]] static bool verifyLeafProcRegUse(MachineRegisterInfo *MRI) {

  for (unsigned reg = SP::I0; reg <= SP::I7; ++reg)
    if (MRI->isPhysRegUsed(reg))
      return false;

  for (unsigned reg = SP::L0; reg <= SP::L7; ++reg)
    if (MRI->isPhysRegUsed(reg))
      return false;

  return true;
}

bool SparcFrameLowering::isLeafProc(const MachineFunction &MF) const {

  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const SparcMachineFunctionInfo *SMFI = MF.getInfo<SparcMachineFunctionInfo>();

  if (MFI.hasCalls()               // has calls
      || MRI.isPhysRegUsed(SP::O6) // %sp is used
      || hasFP(MF)                 // need %fp
      || MF.hasInlineAsm()         // has inline assembly
      || SMFI->isLargeProc())      // is a large procedure
    return false;

  // A leaf procedure runs in its caller's register window, so it cannot use
  // any of the %l registers. Check all of them, not just %l0: when %l0 is
  // reserved (-ffixed-l0), %l1-%l7 are still allocated.
  for (unsigned N = 0; N != 8; ++N)
    if (MRI.isPhysRegUsed(SP::L0 + N))
      return false;

  // %o registers are normally only allocated once all the %i, %g and %l
  // registers are used, but they can be used earlier when all of the %l
  // registers are reserved, or by IntRegsV8Plus, which is restricted to %g/%o
  // registers. Remapping %i to %o would then merge two different registers.
  // A tail call's register mask clobbers the %o registers, but that is not a
  // value that could clash with an %i register.
  bool AllLReserved = true;
  for (unsigned N = 0; N != 8; ++N)
    AllLReserved &= MRI.isReserved(SP::L0 + N);
  if (AllLReserved || SMFI->usesV8PlusRegs())
    for (unsigned N = 0; N != 8; ++N)
      if (MRI.isPhysRegUsed(SP::I0 + N) &&
          MRI.isPhysRegUsed(SP::O0 + N, /*SkipRegMaskTest=*/true))
        return false;

  return true;
}

void SparcFrameLowering::remapRegsForLeafProc(MachineFunction &MF) const {
  MachineRegisterInfo &MRI = MF.getRegInfo();
  SmallVector<MCRegister, 2> UntrackedLiveIns;

  // Remap %i[0-7] to %o[0-7].
  for (unsigned reg = SP::I0; reg <= SP::I7; ++reg) {
    if (!MRI.isPhysRegUsed(reg))
      continue;

    unsigned mapped_reg = reg - SP::I0 + SP::O0;

    // Reserved registers are not tracked by liveness
    if (MRI.isReserved(reg) && !MRI.isReserved(mapped_reg))
      UntrackedLiveIns.push_back(mapped_reg);

    // Replace I register with O register.
    MRI.replaceRegWith(reg, mapped_reg);

    // Also replace register pair super-registers.
    if ((reg - SP::I0) % 2 == 0) {
      unsigned preg = (reg - SP::I0) / 2 + SP::I0_I1;
      unsigned mapped_preg = preg - SP::I0_I1 + SP::O0_O1;
      MRI.replaceRegWith(preg, mapped_preg);
    }
  }

  // Rewrite MBB's Live-ins.
  for (MachineBasicBlock &MBB : MF) {
    for (unsigned reg = SP::I0_I1; reg <= SP::I6_I7; ++reg) {
      if (!MBB.isLiveIn(reg))
        continue;
      MBB.removeLiveIn(reg);
      MBB.addLiveIn(reg - SP::I0_I1 + SP::O0_O1);
    }
    for (unsigned reg = SP::I0; reg <= SP::I7; ++reg) {
      if (!MBB.isLiveIn(reg))
        continue;
      MBB.removeLiveIn(reg);
      MBB.addLiveIn(reg - SP::I0 + SP::O0);
    }
    for (MCRegister Reg : UntrackedLiveIns)
      if (!MBB.isLiveIn(Reg))
        MBB.addLiveIn(Reg);
  }
  for (MCRegister Reg : UntrackedLiveIns)
    MRI.clearKillFlags(Reg);

  assert(verifyLeafProcRegUse(&MRI));
#ifdef EXPENSIVE_CHECKS
  MF.verify(0, "After LeafProc Remapping");
#endif
}

static uint64_t estimateFunctionSizeInBytes(const SparcInstrInfo *TII,
                                            const MachineFunction &MF) {
  uint64_t FuncSize = 0;
  for (auto &MBB : MF)
    for (auto &MI : MBB) {
      // Be conservative here and count the DS too.
      uint64_t Multiplier = MI.hasDelaySlot() ? 2 : 1;
      FuncSize += (TII->getInstSizeInBytes(MI) * Multiplier);
    }
  return FuncSize;
}

void SparcFrameLowering::determineCalleeSaves(MachineFunction &MF,
                                              BitVector &SavedRegs,
                                              RegScavenger *RS) const {
  TargetFrameLowering::determineCalleeSaves(MF, SavedRegs, RS);
  SparcMachineFunctionInfo *MFI = MF.getInfo<SparcMachineFunctionInfo>();
  const SparcInstrInfo *TII = STI.getInstrInfo();
  const SparcSubtarget &Subtarget = MF.getSubtarget<SparcSubtarget>();

  bool IsLargeFunction = !isInt<23>(estimateFunctionSizeInBytes(TII, MF));
  MFI->setLargeProc(IsLargeFunction);

  if (!Subtarget.getCLOpts().disable_sparc_leaf_proc && isLeafProc(MF)) {
    MFI->setLeafProc(true);

    remapRegsForLeafProc(MF);
  }
}

bool SparcFrameLowering::enableShrinkWrapping(const MachineFunction &MF) const {
  // Code ahead of a sunk save would read the registers under the names that
  // save gives them. A tail call needs emitEpilogue to preserve %o7, which a
  // return block outside the shrink-wrapped region does not get.
  if (!isLeafProc(MF) || MF.getFrameInfo().hasTailCall())
    return false;

  // The rest of the leaf decision that determineCalleeSaves makes.
  return !STI.getCLOpts().disable_sparc_leaf_proc &&
         isInt<23>(estimateFunctionSizeInBytes(STI.getInstrInfo(), MF));
}

// A large frame is allocated and freed through %g1.
bool SparcFrameLowering::canUseAsPrologue(const MachineBasicBlock &MBB) const {
  return !MBB.isLiveIn(SP::G1);
}

bool SparcFrameLowering::canUseAsEpilogue(const MachineBasicBlock &MBB) const {
  LiveRegUnits LiveRegs(*STI.getRegisterInfo());
  LiveRegs.addLiveOuts(MBB);
  for (const MachineInstr &MI : reverse(MBB.terminators()))
    LiveRegs.stepBackward(MI);
  return LiveRegs.available(SP::G1);
}

int SparcFrameLowering::getInitialCFAOffset(const MachineFunction &MF) const {
  return STI.getStackPointerBias();
}

Register
SparcFrameLowering::getInitialCFARegister(const MachineFunction &MF) const {
  return SP::O6;
}

// Returns true if MF may have frame offsets that do not fit an immediate.
static bool mayHaveLargeFrameOffsets(const MachineFunction &MF,
                                     const SparcSubtarget &STI) {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const TargetFrameLowering &TFI = *STI.getFrameLowering();

  int64_t EstimatedSize = STI.getAdjustedFrameSize(MFI.estimateStackSize(MF));
  EstimatedSize = alignTo(EstimatedSize, MFI.getMaxAlign());
  if (!isInt<12>(EstimatedSize))
    return true;

  // Without a reserved call frame, %sp is adjusted around each call.
  if (!TFI.hasReservedCallFrame(MF) && !isInt<13>(MFI.getMaxCallFrameSize()))
    return true;

  // Incoming arguments are above %fp and not part of the estimate. Leaf
  // procedures address them from %sp.
  int64_t FixedBase = STI.getStackPointerBias();
  if (MF.getInfo<SparcMachineFunctionInfo>()->isLeafProc())
    FixedBase += EstimatedSize;
  for (int FI = MFI.getObjectIndexBegin(); FI != 0; ++FI)
    if (!isInt<13>(MFI.getObjectOffset(FI) + MFI.getObjectSize(FI) + FixedBase))
      return true;

  return false;
}

// Inline assembly may need a scratch register for each frame index operand.
static unsigned getMaxFrameIndexOperands(const MachineFunction &MF) {
  unsigned Max = 1;
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB)
      if (!MI.isDebugInstr())
        Max = std::max<unsigned>(
            Max, count_if(MI.operands(),
                          [](const MachineOperand &MO) { return MO.isFI(); }));
  return Max;
}

void SparcFrameLowering::processFunctionBeforeFrameFinalized(
    MachineFunction &MF, RegScavenger *RS) const {
  const SparcRegisterInfo *RI = STI.getRegisterInfo();
  const TargetRegisterClass &RC =
      STI.is64Bit() ? SP::I64RegsRegClass : SP::IntRegsRegClass;
  MachineFrameInfo &MFI = MF.getFrameInfo();
  SparcMachineFunctionInfo *SMFI = MF.getInfo<SparcMachineFunctionInfo>();

  // Far branches beyond 23-bit offset require a spill slot for scratch
  // register. So do large frame offsets, which can share the slot.
  if (SMFI->isLargeProc() || mayHaveLargeFrameOffsets(MF, STI)) {
    assert(RS && "SPARC requires a register scavenger");
    unsigned NumSlots = getMaxFrameIndexOperands(MF);
    for (unsigned I = 0; I != NumSlots; ++I) {
      int FI = MFI.CreateSpillStackObject(RI->getSpillSize(RC),
                                          RI->getSpillAlign(RC));
      RS->addScavengingFrameIndex(FI);
      if (SMFI->isLargeProc() &&
          SMFI->getBranchRelaxationSpillFrameIndex() == -1)
        SMFI->setBranchRelaxationSpillFrameIndex(FI);
      LLVM_DEBUG(dbgs() << "Allocated FI(" << FI
                        << ") as an emergency spill slot.\n");
    }
  }
}

void SparcFrameLowering::processFunctionBeforeFrameIndicesReplaced(
    MachineFunction &MF, RegScavenger *RS) const {
  if (!MF.getInfo<SparcMachineFunctionInfo>()->isLeafProc())
    return;

  // PEI takes the entry block's parameter DBG_VALUEs out of the function
  // while determineCalleeSaves runs, so remapRegsForLeafProc missed them.
  MachineRegisterInfo &MRI = MF.getRegInfo();
  auto Remap = [&MRI](unsigned Reg, unsigned MappedReg) {
    for (MachineOperand &MO : make_early_inc_range(MRI.reg_operands(Reg)))
      if (MO.isDebug())
        MO.setReg(MappedReg);
  };
  for (unsigned Reg = SP::I0; Reg <= SP::I7; ++Reg)
    Remap(Reg, Reg - SP::I0 + SP::O0);
  for (unsigned Reg = SP::I0_I1; Reg <= SP::I6_I7; ++Reg)
    Remap(Reg, Reg - SP::I0_I1 + SP::O0_O1);
}
