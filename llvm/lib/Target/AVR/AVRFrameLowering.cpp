//===-- AVRFrameLowering.cpp - AVR Frame Information ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the AVR implementation of TargetFrameLowering class.
//
//===----------------------------------------------------------------------===//

#include "AVRFrameLowering.h"

#include "AVR.h"
#include "AVRInstrInfo.h"
#include "AVRMachineFunctionInfo.h"
#include "AVRTargetMachine.h"
#include "MCTargetDesc/AVRMCTargetDesc.h"

#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/IR/Analysis.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/Pass.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

namespace llvm {

AVRFrameLowering::AVRFrameLowering(const AVRSubtarget &STI)
    : TargetFrameLowering(TargetFrameLowering::StackGrowsDown, Align(1),
                          STI.hasEIJMPCALL() ? -3 : -2) {}

bool AVRFrameLowering::canSimplifyCallFramePseudos(
    const MachineFunction &MF) const {
  // Always simplify call frame pseudo instructions, even when
  // hasReservedCallFrame is false.
  return true;
}

bool AVRFrameLowering::hasReservedCallFrame(const MachineFunction &MF) const {
  // Reserve call frame memory in function prologue under the following
  // conditions:
  // - Y pointer is reserved to be the frame pointer.
  // - The function does not contain variable sized objects.

  const MachineFrameInfo &MFI = MF.getFrameInfo();
  return hasFP(MF) && !MFI.hasVarSizedObjects();
}

void AVRFrameLowering::emitPrologue(MachineFunction &MF,
                                    MachineBasicBlock &MBB) const {
  MachineBasicBlock::iterator MBBI = MBB.begin();
  DebugLoc DL = (MBBI != MBB.end()) ? MBBI->getDebugLoc() : DebugLoc();
  const AVRSubtarget &STI = MF.getSubtarget<AVRSubtarget>();
  const AVRInstrInfo &TII = *STI.getInstrInfo();
  const AVRMachineFunctionInfo *AFI = MF.getInfo<AVRMachineFunctionInfo>();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  bool HasFP = hasFP(MF);

  // Interrupt handlers re-enable interrupts in function entry.
  if (AFI->isInterruptHandler()) {
    BuildMI(MBB, MBBI, DL, TII.get(AVR::BSETs))
        .addImm(0x07)
        .setMIFlag(MachineInstr::FrameSetup);
  }

  // Emit special prologue code to save R1, R0 and SREG in interrupt/signal
  // handlers before saving any other registers.
  if (AFI->isInterruptOrSignalHandler()) {
    BuildMI(MBB, MBBI, DL, TII.get(AVR::PUSHRr))
        .addReg(STI.getTmpRegister(), RegState::Kill)
        .setMIFlag(MachineInstr::FrameSetup);

    BuildMI(MBB, MBBI, DL, TII.get(AVR::INRdA), STI.getTmpRegister())
        .addImm(STI.getIORegSREG())
        .setMIFlag(MachineInstr::FrameSetup);
    BuildMI(MBB, MBBI, DL, TII.get(AVR::PUSHRr))
        .addReg(STI.getTmpRegister(), RegState::Kill)
        .setMIFlag(MachineInstr::FrameSetup);
    if (!MRI.reg_empty(STI.getZeroRegister())) {
      BuildMI(MBB, MBBI, DL, TII.get(AVR::PUSHRr))
          .addReg(STI.getZeroRegister(), RegState::Kill)
          .setMIFlag(MachineInstr::FrameSetup);
      BuildMI(MBB, MBBI, DL, TII.get(AVR::EORRdRr))
          .addReg(STI.getZeroRegister(), RegState::Define)
          .addReg(STI.getZeroRegister(), RegState::Kill)
          .addReg(STI.getZeroRegister(), RegState::Kill)
          .setMIFlag(MachineInstr::FrameSetup);
    }
  }

  // Early exit if the frame pointer is not needed in this function.
  if (!HasFP) {
    return;
  }

  const MachineFrameInfo &MFI = MF.getFrameInfo();
  unsigned FrameSize = MFI.getStackSize() - AFI->getCalleeSavedFrameSize();

  // Skip the callee-saved push instructions.
  while (
      (MBBI != MBB.end()) && MBBI->getFlag(MachineInstr::FrameSetup) &&
      (MBBI->getOpcode() == AVR::PUSHRr || MBBI->getOpcode() == AVR::PUSHWRr)) {
    ++MBBI;
  }

  // Update Y with the new base value.
  BuildMI(MBB, MBBI, DL, TII.get(AVR::SPREAD), AVR::R29R28)
      .addReg(AVR::SP)
      .setMIFlag(MachineInstr::FrameSetup);

  // Mark the FramePtr as live-in in every block except the entry.
  for (MachineBasicBlock &MBBJ : llvm::drop_begin(MF)) {
    MBBJ.addLiveIn(AVR::R29R28);
  }

  if (!FrameSize) {
    return;
  }

  // Reserve the necessary frame memory by doing FP -= <size>.
  unsigned Opcode = (isUInt<6>(FrameSize) && STI.hasADDSUBIW()) ? AVR::SBIWRdK
                                                                : AVR::SUBIWRdK;

  MachineInstr *MI = BuildMI(MBB, MBBI, DL, TII.get(Opcode), AVR::R29R28)
                         .addReg(AVR::R29R28, RegState::Kill)
                         .addImm(FrameSize)
                         .setMIFlag(MachineInstr::FrameSetup);
  // The SREG implicit def is dead.
  MI->getOperand(3).setIsDead();

  // Write back R29R28 to SP and temporarily disable interrupts.
  BuildMI(MBB, MBBI, DL, TII.get(AVR::SPWRITE), AVR::SP)
      .addReg(AVR::R29R28)
      .setMIFlag(MachineInstr::FrameSetup);
}

static void restoreStatusRegister(MachineFunction &MF, MachineBasicBlock &MBB) {
  const AVRMachineFunctionInfo *AFI = MF.getInfo<AVRMachineFunctionInfo>();
  const MachineRegisterInfo &MRI = MF.getRegInfo();

  MachineBasicBlock::iterator MBBI = MBB.getLastNonDebugInstr();

  DebugLoc DL = MBBI->getDebugLoc();
  const AVRSubtarget &STI = MF.getSubtarget<AVRSubtarget>();
  const AVRInstrInfo &TII = *STI.getInstrInfo();

  // Emit special epilogue code to restore R1, R0 and SREG in interrupt/signal
  // handlers at the very end of the function, just before reti.
  if (AFI->isInterruptOrSignalHandler()) {
    if (!MRI.reg_empty(STI.getZeroRegister())) {
      BuildMI(MBB, MBBI, DL, TII.get(AVR::POPRd), STI.getZeroRegister());
    }
    BuildMI(MBB, MBBI, DL, TII.get(AVR::POPRd), STI.getTmpRegister());
    BuildMI(MBB, MBBI, DL, TII.get(AVR::OUTARr))
        .addImm(STI.getIORegSREG())
        .addReg(STI.getTmpRegister(), RegState::Kill);
    BuildMI(MBB, MBBI, DL, TII.get(AVR::POPRd), STI.getTmpRegister());
  }
}

void AVRFrameLowering::emitEpilogue(MachineFunction &MF,
                                    MachineBasicBlock &MBB) const {
  const AVRMachineFunctionInfo *AFI = MF.getInfo<AVRMachineFunctionInfo>();

  // Early exit if the frame pointer is not needed in this function except for
  // signal/interrupt handlers where special code generation is required.
  if (!hasFP(MF) && !AFI->isInterruptOrSignalHandler()) {
    return;
  }

  MachineBasicBlock::iterator MBBI = MBB.getLastNonDebugInstr();
  assert(MBBI->getDesc().isReturn() &&
         "Can only insert epilog into returning blocks");

  DebugLoc DL = MBBI->getDebugLoc();
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  unsigned FrameSize = MFI.getStackSize() - AFI->getCalleeSavedFrameSize();
  const AVRSubtarget &STI = MF.getSubtarget<AVRSubtarget>();
  const AVRInstrInfo &TII = *STI.getInstrInfo();

  // Early exit if there is no need to restore the frame pointer.
  if (!FrameSize && !MF.getFrameInfo().hasVarSizedObjects()) {
    restoreStatusRegister(MF, MBB);
    return;
  }

  // Skip the callee-saved pop instructions.
  while (MBBI != MBB.begin()) {
    MachineBasicBlock::iterator PI = std::prev(MBBI);
    int Opc = PI->getOpcode();

    if (Opc != AVR::POPRd && Opc != AVR::POPWRd && !PI->isTerminator()) {
      break;
    }

    --MBBI;
  }

  if (FrameSize) {
    // Restore the frame pointer by doing FP += <size>.
    BuildMI(MBB, MBBI, DL, TII.get(AVR::ADIWRdKP), AVR::R29R28)
        .addReg(AVR::R29R28, RegState::Kill)
        .addImm(FrameSize)
        .setOperandDead(3); // implicit-def $sreg
  }

  // Write back R29R28 to SP and temporarily disable interrupts.
  BuildMI(MBB, MBBI, DL, TII.get(AVR::SPWRITE), AVR::SP)
      .addReg(AVR::R29R28, RegState::Kill);

  restoreStatusRegister(MF, MBB);
}

StackOffset AVRFrameLowering::getFrameIndexReference(const MachineFunction &MF,
                                                     int FI,
                                                     Register &FrameReg) const {
  int64_t Offset;
  const MachineFrameInfo &MFI = MF.getFrameInfo();

  switch (MFI.getStackID(FI)) {
  case TargetStackID::Default:
    Offset = MFI.getObjectOffset(FI) + MFI.getOffsetAdjustment() +
             MFI.getStackSize() - getOffsetOfLocalArea() + 1;

    assert(Offset > 0);
    break;

  case TargetStackID::AvrAlign:
    Offset = MFI.getObjectOffset(FI);
    assert(Offset >= 0);
    break;

  default:
    llvm_unreachable("Unsupported stack!");
  }

  // Frame indices are addressed relative to the frame register (see
  // AVRRegisterInfo::eliminateFrameIndex); callers such as the DWARF
  // debug info emitter rely on it being reported back here.
  FrameReg = MF.getSubtarget().getRegisterInfo()->getFrameRegister(MF);

  return StackOffset::getFixed(Offset);
}

/// Rewrites debug info referring to aligned stack objects, so that debuggers
/// compute their address the same way AVRExpandPseudoImpl::expand<AVR::FRMSP>
/// does.
///
/// Most targets get away without this, because they differentiate between frame
/// pointer and stack pointer, and they realign the stack pointer itself:
///
///     alignedSp = sp & -Alignment
///
/// ... which is convenient for DWARF, because it means that all stack objects
/// can be referred to as `$framePointer + offset` or `$stackPointer + offset`.
///
/// Unfortunately we can't afford to dedicate an entire register pair (16 bits)
/// to hold the aligned sp for the entire duration of a function. Instead, we
/// materialize the aligned stack pointer into a virtual register that LLVM is
/// free to spill or move around, which means that there's no single *physical*
/// register we could point DWARF at.
///
/// So this function goes through all aligned stack objects and adjusts their
/// DWARF expressions to match what FRMSP is doing at runtime:
///
///     Base = (Y + Offset(AlignedStackObjectIdx) + Alignment - 1) & -Alignment
///     Addr = Base + Offset(FI)
void AVRFrameLowering::processFunctionBeforeFrameFinalized(
    MachineFunction &MF, RegScavenger *RS) const {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const AVRMachineFunctionInfo *AFI = MF.getInfo<AVRMachineFunctionInfo>();
  uint64_t Alignment = AFI->AlignedStackAlignment;

  // If the function doesn't use any aligned variables or doesn't need DWARF
  // data (that's the `getSubprogram()` check), bail out early.
  if (Alignment == 1 || !MF.getFunction().getSubprogram()) {
    return;
  }

  int ASOIdx = AFI->AlignedStackObjectIdx;

  // Returns whether `Op` is an aligned frame object.
  auto IsAligned = [&](const MachineOperand &Op) {
    return Op.isFI() &&
           MFI.getStackID(Op.getIndex()) == TargetStackID::AvrAlign;
  };

  // Returns DWARF expression that produces runtime address of given frame
  // object.
  auto GetOps = [&](int FI) {
    SmallVector<uint64_t, 8> Ops = {
        dwarf::DW_OP_plus_uconst, Alignment - 1,
        dwarf::DW_OP_constu,      Alignment,
        dwarf::DW_OP_neg,         dwarf::DW_OP_and,
    };

    DIExpression::appendOffset(Ops, MFI.getObjectOffset(FI));
    return Ops;
  };

  for (auto &VI : MF.getInStackSlotVariableDbgInfo()) {
    int FI = VI.getStackSlot();

    if (MFI.getStackID(FI) == TargetStackID::AvrAlign) {
      SmallVector<uint64_t, 8> Ops = GetOps(FI);
      VI.Expr = DIExpression::prependOpcodes(VI.Expr, Ops);
      VI.updateStackSlot(ASOIdx);
    }
  }

  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (!MI.isDebugValue()) {
        continue;
      }

      const DIExpression *Expr = MI.getDebugExpression();

      for (MachineOperand &Op : MI.debug_operands()) {
        if (!IsAligned(Op)) {
          continue;
        }

        int FI = Op.getIndex();
        SmallVector<uint64_t, 8> Ops = GetOps(FI);

        // Matches PEIImpl::replaceFrameIndexDebugInstr(), which can't decide
        // this anymore, since our ops make the expression look complex.
        bool StackValue = MI.isNonListDebugValue() && !MI.isDebugOffsetImm() &&
                          !Expr->isComplex();

        Expr = DIExpression::appendOpsToArg(
            Expr, Ops, MI.getDebugOperandIndex(&Op), StackValue);

        Op.setIndex(ASOIdx);
      }

      MI.getDebugExpressionOp().setMetadata(Expr);
    }
  }
}

// Return true if the specified function should have a dedicated frame
// pointer register. This is true if the function meets any of the following
// conditions:
//  - a register has been spilled
//  - has allocas
//  - input arguments are passed using the stack
//  - has variable sized objects
//  - the frame address is taken (llvm.frameaddress)
//  - the return address is taken (llvm.returnaddress)
//
// Notice that strictly this is not a frame pointer because it contains SP after
// frame allocation instead of having the original SP in function entry.
bool AVRFrameLowering::hasFPImpl(const MachineFunction &MF) const {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const AVRMachineFunctionInfo *FuncInfo = MF.getInfo<AVRMachineFunctionInfo>();

  // Note that reading the return address requires a frame index, and that frame
  // indexes are always referenced through Y (see
  // AVRRegisterInfo::eliminateFrameIndex).
  return (FuncInfo->getHasSpills() || FuncInfo->getHasAllocas() ||
          FuncInfo->getHasStackArgs() || MFI.hasVarSizedObjects() ||
          MFI.isFrameAddressTaken() || MFI.isReturnAddressTaken());
}

bool AVRFrameLowering::spillCalleeSavedRegisters(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MI,
    ArrayRef<CalleeSavedInfo> CSI, const TargetRegisterInfo *TRI) const {
  if (CSI.empty()) {
    return false;
  }

  unsigned CalleeFrameSize = 0;
  DebugLoc DL = MBB.findDebugLoc(MI);
  MachineFunction &MF = *MBB.getParent();
  const AVRSubtarget &STI = MF.getSubtarget<AVRSubtarget>();
  const TargetInstrInfo &TII = *STI.getInstrInfo();
  AVRMachineFunctionInfo *AVRFI = MF.getInfo<AVRMachineFunctionInfo>();

  for (const CalleeSavedInfo &I : llvm::reverse(CSI)) {
    MCRegister Reg = I.getReg();
    bool IsNotLiveIn = !MBB.isLiveIn(Reg);

    // Check if Reg is a sub register of a 16-bit livein register, and then
    // add it to the livein list.
    if (IsNotLiveIn)
      for (const auto &LiveIn : MBB.liveins())
        if (STI.getRegisterInfo()->isSubRegister(LiveIn.PhysReg, Reg)) {
          IsNotLiveIn = false;
          MBB.addLiveIn(Reg);
          break;
        }

    assert(TRI->getRegSizeInBits(*TRI->getMinimalPhysRegClass(Reg)) == 8 &&
           "Invalid register size");

    // Add the callee-saved register as live-in only if it is not already a
    // live-in register, this usually happens with arguments that are passed
    // through callee-saved registers.
    if (IsNotLiveIn) {
      MBB.addLiveIn(Reg);
    }

    // Do not kill the register when it is an input argument.
    BuildMI(MBB, MI, DL, TII.get(AVR::PUSHRr))
        .addReg(Reg, getKillRegState(IsNotLiveIn))
        .setMIFlag(MachineInstr::FrameSetup);
    ++CalleeFrameSize;
  }

  AVRFI->setCalleeSavedFrameSize(CalleeFrameSize);

  return true;
}

bool AVRFrameLowering::restoreCalleeSavedRegisters(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MI,
    MutableArrayRef<CalleeSavedInfo> CSI, const TargetRegisterInfo *TRI) const {
  if (CSI.empty()) {
    return false;
  }

  DebugLoc DL = MBB.findDebugLoc(MI);
  const MachineFunction &MF = *MBB.getParent();
  const AVRSubtarget &STI = MF.getSubtarget<AVRSubtarget>();
  const TargetInstrInfo &TII = *STI.getInstrInfo();

  for (const CalleeSavedInfo &CCSI : CSI) {
    MCRegister Reg = CCSI.getReg();

    assert(TRI->getRegSizeInBits(*TRI->getMinimalPhysRegClass(Reg)) == 8 &&
           "Invalid register size");

    BuildMI(MBB, MI, DL, TII.get(AVR::POPRd), Reg);
  }

  return true;
}

/// rewriteStackArgStores() places an SPREAD right after the call frame setup
/// instruction \p MI, to load SP into the base register of the stack argument
/// stores. Once \p MI is expanded, \p SrcReg already holds the same value as
/// SP, so replace that SPREAD with a cheaper copy from \p SrcReg (or remove it
/// if the base register is \p SrcReg itself).
static void foldSPReadAfter(MachineBasicBlock &MBB,
                            MachineBasicBlock::iterator MI,
                            const TargetInstrInfo &TII, MCRegister SrcReg) {
  MachineBasicBlock::iterator Next = next_nodbg(MI, MBB.end());
  if (Next == MBB.end() || Next->getOpcode() != AVR::SPREAD)
    return;

  Register DstReg = Next->getOperand(0).getReg();
  if (DstReg != SrcReg)
    TII.copyPhysReg(MBB, Next, Next->getDebugLoc(), DstReg, SrcReg,
                    /*KillSrc=*/false);
  Next->eraseFromParent();
}

MachineBasicBlock::iterator AVRFrameLowering::eliminateCallFramePseudoInstr(
    MachineFunction &MF, MachineBasicBlock &MBB,
    MachineBasicBlock::iterator MI) const {
  const AVRSubtarget &STI = MF.getSubtarget<AVRSubtarget>();
  const AVRInstrInfo &TII = *STI.getInstrInfo();

  if (hasReservedCallFrame(MF)) {
    // SP equals Y within the reserved call frame.
    if (TII.isFrameSetup(*MI))
      foldSPReadAfter(MBB, MI, TII, AVR::R29R28);

    return MBB.erase(MI);
  }

  DebugLoc DL = MI->getDebugLoc();
  unsigned int Opcode = MI->getOpcode();
  int Amount = TII.getFrameSize(*MI);

  if (Amount == 0) {
    return MBB.erase(MI);
  }

  assert(getStackAlign() == Align(1) && "Unsupported stack alignment");

  if (Opcode == TII.getCallFrameSetupOpcode()) {
    // Update the stack pointer.
    // In many cases this can be done far more efficiently by pushing the
    // relevant values directly to the stack. However, doing that correctly
    // (in the right order, possibly skipping some empty space for undef
    // values, etc) is tricky and thus left to be optimized in the future.
    BuildMI(MBB, MI, DL, TII.get(AVR::SPREAD), AVR::R31R30).addReg(AVR::SP);

    MachineInstr *New =
        BuildMI(MBB, MI, DL, TII.get(AVR::SUBIWRdK), AVR::R31R30)
            .addReg(AVR::R31R30, RegState::Kill)
            .addImm(Amount);
    New->getOperand(3).setIsDead();

    BuildMI(MBB, MI, DL, TII.get(AVR::SPWRITE), AVR::SP).addReg(AVR::R31R30);

    // Z now holds the new SP.
    foldSPReadAfter(MBB, MI, TII, AVR::R31R30);
  } else {
    assert(Opcode == TII.getCallFrameDestroyOpcode());

    // Note that small stack changes could be implemented more efficiently
    // with a few pop instructions instead of the 8-9 instructions now
    // required.

    BuildMI(MBB, MI, DL, TII.get(AVR::SPREAD), AVR::R31R30).addReg(AVR::SP);

    BuildMI(MBB, MI, DL, TII.get(AVR::ADIWRdKP), AVR::R31R30)
        .addReg(AVR::R31R30, RegState::Kill)
        .addImm(Amount)
        .setOperandDead(3); // implicit-def $sreg

    BuildMI(MBB, MI, DL, TII.get(AVR::SPWRITE), AVR::SP)
        .addReg(AVR::R31R30, RegState::Kill);
  }

  return MBB.erase(MI);
}

void AVRFrameLowering::determineCalleeSaves(MachineFunction &MF,
                                            BitVector &SavedRegs,
                                            RegScavenger *RS) const {
  TargetFrameLowering::determineCalleeSaves(MF, SavedRegs, RS);

  // If we have a frame pointer, the Y register needs to be saved as well.
  if (hasFP(MF)) {
    SavedRegs.set(AVR::R29);
    SavedRegs.set(AVR::R28);
  }
}

} // end of namespace llvm

namespace {
/// The frame analyzer pass.
///
/// Scans the function for allocas and used arguments that are passed through
/// the stack, then rewrites stores of outgoing stack arguments if the call
/// frame might not be reserved (see rewriteStackArgStores()).
struct AVRFrameAnalyzerLegacy : public MachineFunctionPass {
  static char ID;
  AVRFrameAnalyzerLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override { return "AVR Frame Analyzer"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // namespace

char AVRFrameAnalyzerLegacy::ID = 0;

/// Creates instance of the frame analyzer pass.
FunctionPass *llvm::createAVRFrameAnalyzerLegacyPass() {
  return new AVRFrameAnalyzerLegacy();
}

static bool runFrameAnalyzer(MachineFunction &MF) {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  AVRMachineFunctionInfo *AFI = MF.getInfo<AVRMachineFunctionInfo>();

  // If there are no fixed frame indexes during this stage it means there
  // are allocas present in the function.
  if (MFI.getNumObjects() != MFI.getNumFixedObjects()) {
    // Check for the type of allocas present in the function. We only care
    // about fixed size allocas so do not give false positives if only
    // variable sized allocas are present.
    for (unsigned i = 0, e = MFI.getObjectIndexEnd(); i != e; ++i) {
      if (!MFI.isVariableSizedObjectIndex(i) && !MFI.isDeadObjectIndex(i)) {
        AFI->setHasAllocas(true);
        break;
      }
    }
  }

  // If there are fixed frame indexes present, scan the function to see if
  // they are really being used.
  if (MFI.getNumFixedObjects() == 0) {
    return false;
  }

  // Ok fixed frame indexes present, now scan the function to see if they
  // are really being used, otherwise we can ignore them.
  for (const MachineBasicBlock &BB : MF) {
    for (const MachineInstr &MI : BB) {
      int Opcode = MI.getOpcode();

      if ((Opcode != AVR::LDDRdPtrQ) && (Opcode != AVR::LDDWRdPtrQ) &&
          (Opcode != AVR::STDPtrQRr) && (Opcode != AVR::STDWPtrQRr) &&
          (Opcode != AVR::FRMIDX)) {
        continue;
      }

      for (const MachineOperand &MO : MI.operands()) {
        if (!MO.isFI()) {
          continue;
        }

        if (MFI.isFixedObjectIndex(MO.getIndex())) {
          AFI->setHasStackArgs(true);
          return false;
        }
      }
    }
  }

  return false;
}

/// Rewrite stores of outgoing stack arguments, if needed.
///
/// Instruction selection emits these stores as STDSPQRr / STDWSPQRr with SP as
/// the base. If the call frame is reserved, Y equals SP during the call
/// sequence and they're simply expanded into Y-based stores.
///
/// Otherwise SP gets adjusted through Z, but we can't rely on Z keeping that
/// value until the call, since the register allocator may reuse it in between.
/// So instead we read SP into a virtual register right after ADJCALLSTACKDOWN
/// and use *that* as the base - this way the value stays correct even if the
/// call frame ends up being reserved after all.
static bool rewriteStackArgStores(MachineFunction &MF) {
  const AVRSubtarget &STI = MF.getSubtarget<AVRSubtarget>();

  // hasReservedCallFrame() depends on hasFP(), which in turn depends on
  // AVRMachineFunctionInfo::HasSpills - and that's only set during register
  // allocation. So at this point it may return false for a function that
  // ends up with a reserved call frame after all, but never the other way
  // around, i.e. true here means the call frame is definitely reserved.
  if (!MF.getFrameInfo().hasCalls() ||
      STI.getFrameLowering()->hasReservedCallFrame(MF))
    return false;

  const TargetInstrInfo &TII = *STI.getInstrInfo();
  MachineRegisterInfo &MRI = MF.getRegInfo();
  bool Changed = false;

  for (MachineBasicBlock &MBB : MF) {
    MachineInstr *Setup = nullptr;
    Register Base;

    for (MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
      if (TII.isFrameInstr(MI)) {
        Setup = TII.isFrameSetup(MI) ? &MI : nullptr;
        Base = Register();
        continue;
      }

      unsigned Opcode = MI.getOpcode();

      if (Opcode != AVR::STDSPQRr && Opcode != AVR::STDWSPQRr)
        continue;

      assert(Setup && "Stack argument store outside of a call sequence");

      assert(MI.getOperand(0).getReg() == AVR::SP &&
             "SP is expected as base pointer");

      if (!Base) {
        Base = MRI.createVirtualRegister(&AVR::PTRDISPREGSRegClass);

        BuildMI(MBB, std::next(Setup->getIterator()), Setup->getDebugLoc(),
                TII.get(AVR::SPREAD), Base)
            .addReg(AVR::SP);
      }

      unsigned NewOpc =
          (Opcode == AVR::STDWSPQRr) ? AVR::STDWPtrQRr : AVR::STDPtrQRr;

      BuildMI(MBB, MI, MI.getDebugLoc(), TII.get(NewOpc))
          .addReg(Base)
          .add(MI.getOperand(1))
          .add(MI.getOperand(2))
          .setMemRefs(MI.memoperands());

      MI.eraseFromParent();
      Changed = true;
    }
  }

  return Changed;
}

bool AVRFrameAnalyzerLegacy::runOnMachineFunction(MachineFunction &MF) {
  bool Changed = runFrameAnalyzer(MF);
  Changed |= rewriteStackArgStores(MF);
  return Changed;
}

PreservedAnalyses
AVRFrameAnalyzerPass::run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM) {
  bool Changed = runFrameAnalyzer(MF);
  Changed |= rewriteStackArgStores(MF);
  if (!Changed)
    return PreservedAnalyses::all();

  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
