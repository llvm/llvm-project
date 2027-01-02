//===-- RISCVFrameLowering.cpp - RISC-V Frame Information -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the RISC-V implementation of TargetFrameLowering class.
//
//===----------------------------------------------------------------------===//

#include "RISCVFrameLowering.h"
#include "MCTargetDesc/RISCVBaseInfo.h"
#include "MCTargetDesc/RISCVMCTargetDesc.h"
#include "RISCVMachineFunctionInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/CodeGen/CFIInstBuilder.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterScavenging.h"
#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/MC/MCDwarf.h"
#include "llvm/Support/LEB128.h"

#include <algorithm>
#include <cstdint>

#define DEBUG_TYPE "riscv-frame"

using namespace llvm;

RISCVFrameLowering::RISCVFrameLowering(const RISCVSubtarget &STI)
    : TargetFrameLowering(StackGrowsDown,
                          RISCVABI::getStackAlignment(STI.getTargetABI()),
                          /*LocalAreaOffset=*/0,
                          /*TransientStackAlignment=*/
                          RISCVABI::getStackAlignment(STI.getTargetABI())),
      STI(STI) {}

// The register used to hold the frame pointer.
static constexpr MCPhysReg FPReg = RISCV::X8;

// The register used to hold the stack pointer.
static constexpr MCPhysReg SPReg = RISCV::X2;

// The register used to hold the return address.
static constexpr MCPhysReg RAReg = RISCV::X1;

// With inline stack probing, the maximum number of bytes above SP that may be
// left unprobed at an ABI boundary (function entry or a call). It matches the
// caller guard that GCC assumes for RISC-V (STACK_CLASH_CALLER_GUARD) and that
// LLVM uses for AArch64 (StackProbeMaxUnprobedStack).
static constexpr unsigned StackProbeMaxUnprobedStack = 1024;

// LIst of CSRs that are given a fixed location by save/restore libcalls or
// Zcmp/Xqccmp Push/Pop. The order in this table indicates the order the
// registers are saved on the stack. Zcmp uses the reverse order of save/restore
// and Xqccmp on the stack, but this is handled when offsets are calculated.
static const MCPhysReg FixedCSRFIMap[] = {
    /*ra*/ RAReg,      /*s0*/ FPReg,      /*s1*/ RISCV::X9,
    /*s2*/ RISCV::X18, /*s3*/ RISCV::X19, /*s4*/ RISCV::X20,
    /*s5*/ RISCV::X21, /*s6*/ RISCV::X22, /*s7*/ RISCV::X23,
    /*s8*/ RISCV::X24, /*s9*/ RISCV::X25, /*s10*/ RISCV::X26,
    /*s11*/ RISCV::X27};

// The number of stack bytes allocated by `QC.C.MIENTER(.NEST)` and popped by
// `QC.C.MILEAVERET`.
static constexpr uint64_t QCIInterruptPushAmount = 96;

// Smip/Ssip push six registers. ACLIC specifies a 24-byte frame for RV32E,
// a 32-byte frame for RV32I, and a 48-byte frame for RV64I/E.
static uint64_t getACLICInterruptPushAmount(const MachineFunction &MF) {
  const auto &STI = MF.getSubtarget<RISCVSubtarget>();
  if (STI.is64Bit())
    return 48;
  return STI.hasStdExtE() ? 24 : 32;
}

// FIXME: These offsets are placeholders. ACLIC does not yet define where
// Smip/Ssip store a0-a5 within the hardware-pushed frame. Update them
// to agree with the architecture once the frame layout is specified.
static const std::pair<MCPhysReg, int8_t> FixedCSRFIACLICInterruptMap[] = {
    {/*a0*/ RISCV::X10, -1}, {/*a1*/ RISCV::X11, -2}, {/*a2*/ RISCV::X12, -3},
    {/*a3*/ RISCV::X13, -4}, {/*a4*/ RISCV::X14, -5}, {/*a5*/ RISCV::X15, -6},
};

static const std::pair<MCPhysReg, int8_t> FixedCSRFIQCIInterruptMap[] = {
    /* -1 is a gap for mepc/mnepc */
    {/*fp*/ FPReg, -2},
    /* -3 is a gap for qc.mcause */
    {/*ra*/ RAReg, -4},
    /* -5 is reserved */
    {/*t0*/ RISCV::X5, -6},
    {/*t1*/ RISCV::X6, -7},
    {/*t2*/ RISCV::X7, -8},
    {/*a0*/ RISCV::X10, -9},
    {/*a1*/ RISCV::X11, -10},
    {/*a2*/ RISCV::X12, -11},
    {/*a3*/ RISCV::X13, -12},
    {/*a4*/ RISCV::X14, -13},
    {/*a5*/ RISCV::X15, -14},
    {/*a6*/ RISCV::X16, -15},
    {/*a7*/ RISCV::X17, -16},
    {/*t3*/ RISCV::X28, -17},
    {/*t4*/ RISCV::X29, -18},
    {/*t5*/ RISCV::X30, -19},
    {/*t6*/ RISCV::X31, -20},
    /* -21, -22, -23, -24 are reserved */
};

/// Returns true if DWARF CFI instructions ("frame moves") should be emitted.
static bool needsDwarfCFI(const MachineFunction &MF) {
  return MF.needsFrameMoves();
}

// For now we use x3, a.k.a gp, as pointer to shadow call stack.
// User should not use x3 in their asm.
static void emitSCSPrologue(MachineFunction &MF, MachineBasicBlock &MBB,
                            MachineBasicBlock::iterator MI,
                            const DebugLoc &DL) {
  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  RISCVMachineFunctionInfo::ShadowStackKind SSK = RVFI->getShadowStackKind(MF);
  if (SSK == RISCVMachineFunctionInfo::ShadowStackKind::None)
    return;

  const auto &STI = MF.getSubtarget<RISCVSubtarget>();
  const llvm::RISCVRegisterInfo *TRI = STI.getRegisterInfo();

  // Do not save RA to the SCS if it's not saved to the regular stack,
  // i.e. RA is not at risk of being overwritten.
  std::vector<CalleeSavedInfo> &CSI = MF.getFrameInfo().getCalleeSavedInfo();
  if (llvm::none_of(
          CSI, [&](CalleeSavedInfo &CSR) { return CSR.getReg() == RAReg; }))
    return;

  const RISCVInstrInfo *TII = STI.getInstrInfo();
  if (SSK == RISCVMachineFunctionInfo::ShadowStackKind::Hardware) {
    BuildMI(MBB, MI, DL, TII->get(RISCV::SSPUSH))
        .addReg(RAReg)
        .setMIFlag(MachineInstr::FrameSetup);
    return;
  }

  assert(SSK == RISCVMachineFunctionInfo::ShadowStackKind::Software &&
         "Unexpected Shadow Stack Kind");

  Register SCSPReg = RISCVABI::getSCSPReg();

  bool IsRV64 = STI.is64Bit();
  int64_t SlotSize = STI.getXLen() / 8;
  // Store return address to shadow call stack
  // addi    gp, gp, [4|8]
  // s[w|d]  ra, -[4|8](gp)
  BuildMI(MBB, MI, DL, TII->get(RISCV::ADDI), SCSPReg)
      .addReg(SCSPReg)
      .addImm(SlotSize)
      .setMIFlag(MachineInstr::FrameSetup);
  BuildMI(MBB, MI, DL, TII->get(IsRV64 ? RISCV::SD : RISCV::SW))
      .addReg(RAReg)
      .addReg(SCSPReg)
      .addImm(-SlotSize)
      .setMIFlag(MachineInstr::FrameSetup);

  if (!needsDwarfCFI(MF))
    return;

  // Emit a CFI instruction that causes SlotSize to be subtracted from the value
  // of the shadow stack pointer when unwinding past this frame.
  char DwarfSCSReg = TRI->getDwarfRegNum(SCSPReg, /*IsEH*/ true);
  assert(DwarfSCSReg < 32 && "SCS Register should be < 32 (X3).");

  char Offset = static_cast<char>(-SlotSize) & 0x7f;
  const char CFIInst[] = {
      dwarf::DW_CFA_val_expression,
      DwarfSCSReg, // register
      2,           // length
      static_cast<char>(unsigned(dwarf::DW_OP_breg0 + DwarfSCSReg)),
      Offset, // addend (sleb128)
  };

  CFIInstBuilder(MBB, MI, MachineInstr::FrameSetup)
      .buildEscape(StringRef(CFIInst, sizeof(CFIInst)));
}

static void emitSCSEpilogue(MachineFunction &MF, MachineBasicBlock &MBB,
                            MachineBasicBlock::iterator MI,
                            const DebugLoc &DL) {
  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  RISCVMachineFunctionInfo::ShadowStackKind SSK = RVFI->getShadowStackKind(MF);
  if (SSK == RISCVMachineFunctionInfo::ShadowStackKind::None)
    return;

  const auto &STI = MF.getSubtarget<RISCVSubtarget>();

  // See emitSCSPrologue() above.
  std::vector<CalleeSavedInfo> &CSI = MF.getFrameInfo().getCalleeSavedInfo();
  if (llvm::none_of(
          CSI, [&](CalleeSavedInfo &CSR) { return CSR.getReg() == RAReg; }))
    return;

  // The shadow call stack popchk needs to happen after cm.pop that loads ra.
  if (MI != MBB.end() &&
      (MI->getOpcode() == RISCV::CM_POP || MI->getOpcode() == RISCV::QC_CM_POP))
    ++MI;
  const RISCVInstrInfo *TII = STI.getInstrInfo();
  if (SSK == RISCVMachineFunctionInfo::ShadowStackKind::Hardware) {
    // `sspopchk x5` is the only compressible form, but this would require using
    // `x5` as the return address everywhere, which would also mean reserving
    // it. We prefer to just use `x1` to avoid that complexity.
    BuildMI(MBB, MI, DL, TII->get(RISCV::SSPOPCHK))
        .addReg(RAReg)
        .setMIFlag(MachineInstr::FrameDestroy);
    return;
  }

  assert(SSK == RISCVMachineFunctionInfo::ShadowStackKind::Software &&
         "Unexpected Shadow Stack Kind");

  Register SCSPReg = RISCVABI::getSCSPReg();

  bool IsRV64 = STI.is64Bit();
  int64_t SlotSize = STI.getXLen() / 8;
  // Load return address from shadow call stack
  // l[w|d]  ra, -[4|8](gp)
  // addi    gp, gp, -[4|8]
  BuildMI(MBB, MI, DL, TII->get(IsRV64 ? RISCV::LD : RISCV::LW), RAReg)
      .addReg(SCSPReg)
      .addImm(-SlotSize)
      .setMIFlag(MachineInstr::FrameDestroy);
  BuildMI(MBB, MI, DL, TII->get(RISCV::ADDI), SCSPReg)
      .addReg(SCSPReg)
      .addImm(-SlotSize)
      .setMIFlag(MachineInstr::FrameDestroy);
  if (needsDwarfCFI(MF)) {
    // Restore the SCS pointer
    CFIInstBuilder(MBB, MI, MachineInstr::FrameDestroy).buildRestore(SCSPReg);
  }
}

// Insert instruction to swap mscratchsw with sp
static void emitSiFiveCLICStackSwap(MachineFunction &MF, MachineBasicBlock &MBB,
                                    MachineBasicBlock::iterator MBBI,
                                    const DebugLoc &DL,
                                    MachineInstr::MIFlag FrameFlag) {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  if (!RVFI->isSiFiveStackSwapInterrupt(MF))
    return;

  const auto &STI = MF.getSubtarget<RISCVSubtarget>();
  const RISCVInstrInfo *TII = STI.getInstrInfo();

  assert(STI.hasVendorXSfmclic() && "Stack Swapping Requires XSfmclic");

  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRW), SPReg)
      .addImm(RISCVSysReg::sf_mscratchcsw)
      .addReg(SPReg, RegState::Kill)
      .setMIFlag(FrameFlag);

  // FIXME: CFI Information for this swap.
}

static void
createPreemptibleInterruptFrameEntries(MachineFunction &MF,
                                       RISCVMachineFunctionInfo &RVFI) {
  if (!RVFI.isSiFivePreemptibleInterrupt(MF) &&
      !RVFI.isACLICPreemptibleInterrupt(MF))
    return;

  const TargetRegisterClass &RC = RISCV::GPRRegClass;
  const TargetRegisterInfo &TRI =
      *MF.getSubtarget<RISCVSubtarget>().getRegisterInfo();
  MachineFrameInfo &MFI = MF.getFrameInfo();

  // Each preemptible interrupt kind saves two CSRs. When X5 is unused by the
  // handler body, the second CSR stays in X5 and only one CSR slot is needed.
  unsigned NumCSRSlots = RVFI.shouldSpillSecondInterruptCSR() ? 2 : 1;
  for (unsigned I = 0; I < NumCSRSlots; ++I) {
    int FI = MFI.CreateStackObject(TRI.getSpillSize(RC), TRI.getSpillAlign(RC),
                                   true);
    RVFI.pushInterruptCSRFrameIndex(FI);
  }
}

// X5 retains an ordinary CSI slot, but preemptible interrupt handlers save
// and restore it explicitly around their CSR sequences.
static int getPreemptibleInterruptScratchFrameIndex(const MachineFunction &MF) {
  const auto &CSI = MF.getFrameInfo().getCalleeSavedInfo();
  auto ScratchCS = llvm::find_if(
      CSI, [](const CalleeSavedInfo &CS) { return CS.getReg() == RISCV::X5; });
  assert(ScratchCS != CSI.end() && "Missing interrupt scratch spill slot");
  return ScratchCS->getFrameIdx();
}

// When the second saved CSR is kept in X5 across the handler body, mark X5
// live-in to every non-entry block.
static void markPreemptibleInterruptScratchLiveIn(MachineFunction &MF,
                                                  MachineBasicBlock &EntryMBB) {
  assert(&EntryMBB == &MF.front() &&
         "Shrink-wrapping should be disabled for preemptible interrupts");
  for (MachineBasicBlock &MBB : MF) {
    if (&MBB != &EntryMBB && !MBB.isLiveIn(RISCV::X5))
      MBB.addLiveIn(RISCV::X5);
  }
}

static void emitSiFiveCLICPreemptibleSaves(MachineFunction &MF,
                                           MachineBasicBlock &MBB,
                                           MachineBasicBlock::iterator MBBI,
                                           const DebugLoc &DL) {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  if (!RVFI->isSiFivePreemptibleInterrupt(MF))
    return;

  const auto &STI = MF.getSubtarget<RISCVSubtarget>();
  const RISCVInstrInfo *TII = STI.getInstrInfo();

  // FIXME: CFI information for `mcause` and `mepc` is missing.

  // Preserve X5 before using it to save the interrupt CSRs. Other GPRs
  // are saved by the ordinary spill sequence after preemption is enabled.
  int ScratchFI = getPreemptibleInterruptScratchFrameIndex(MF);
  TII->storeRegToStackSlot(MBB, MBBI, RISCV::X5, /*IsKill=*/true, ScratchFI,
                           &RISCV::GPRRegClass, Register(),
                           MachineInstr::FrameSetup);
  if (needsDwarfCFI(MF))
    CFIInstBuilder(MBB, MBBI, MachineInstr::FrameSetup)
        .buildOffset(RISCV::X5, MF.getFrameInfo().getObjectOffset(ScratchFI));

  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRS), RISCV::X5)
      .addImm(RISCVSysReg::mcause)
      .addReg(RISCV::X0)
      .setMIFlag(MachineInstr::FrameSetup);
  TII->storeRegToStackSlot(MBB, MBBI, RISCV::X5, /* IsKill=*/true,
                           RVFI->getInterruptCSRFrameIndex(0),
                           &RISCV::GPRRegClass, Register(),
                           MachineInstr::FrameSetup);

  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRS), RISCV::X5)
      .addImm(RISCVSysReg::mepc)
      .addReg(RISCV::X0)
      .setMIFlag(MachineInstr::FrameSetup);

  // Enable interrupts.
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRSI), RISCV::X0)
      .addImm(RISCVSysReg::mstatus)
      .addImm(8)
      .setMIFlag(MachineInstr::FrameSetup);
  if (RVFI->shouldSpillSecondInterruptCSR()) {
    TII->storeRegToStackSlot(MBB, MBBI, RISCV::X5, /* IsKill=*/true,
                             RVFI->getInterruptCSRFrameIndex(1),
                             &RISCV::GPRRegClass, Register(),
                             MachineInstr::FrameSetup);
  } else {
    markPreemptibleInterruptScratchLiveIn(MF, MBB);
  }
}

static void emitSiFiveCLICPreemptibleRestores(MachineFunction &MF,
                                              MachineBasicBlock &MBB,
                                              MachineBasicBlock::iterator MBBI,
                                              CFIInstBuilder &CFIBuilder,
                                              const DebugLoc &DL) {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  if (!RVFI->isSiFivePreemptibleInterrupt(MF))
    return;

  const auto &STI = MF.getSubtarget<RISCVSubtarget>();
  const RISCVInstrInfo *TII = STI.getInstrInfo();

  // FIXME: CFI information for `mcause` and `mepc` is missing.

  if (RVFI->shouldSpillSecondInterruptCSR()) {
    // Load mepc while preemption is still enabled. A nested handler preserves
    // X5. Interrupts only need to be disabled before writing the CSRs back.
    TII->loadRegFromStackSlot(MBB, MBBI, RISCV::X5,
                              RVFI->getInterruptCSRFrameIndex(1),
                              &RISCV::GPRRegClass, Register(),
                              RISCV::NoSubRegister, MachineInstr::FrameDestroy);
  }

  // Disable interrupts.
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRCI), RISCV::X0)
      .addImm(RISCVSysReg::mstatus)
      .addImm(8)
      .setMIFlag(MachineInstr::FrameDestroy);

  // Restore `mepc` and `mcause` through X5, then restore the value X5 held
  // on entry to the handler.
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRW), RISCV::X0)
      .addImm(RISCVSysReg::mepc)
      .addReg(RISCV::X5, RegState::Kill)
      .setMIFlag(MachineInstr::FrameDestroy);

  TII->loadRegFromStackSlot(MBB, MBBI, RISCV::X5,
                            RVFI->getInterruptCSRFrameIndex(0),
                            &RISCV::GPRRegClass, Register(),
                            RISCV::NoSubRegister, MachineInstr::FrameDestroy);
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRW), RISCV::X0)
      .addImm(RISCVSysReg::mcause)
      .addReg(RISCV::X5, RegState::Kill)
      .setMIFlag(MachineInstr::FrameDestroy);

  // The ordinary reloads have finished. Recover the interrupted value of X5
  // only after it has restored both CSRs.
  TII->loadRegFromStackSlot(MBB, MBBI, RISCV::X5,
                            getPreemptibleInterruptScratchFrameIndex(MF),
                            &RISCV::GPRRegClass, Register(),
                            RISCV::NoSubRegister, MachineInstr::FrameDestroy);
  if (needsDwarfCFI(MF))
    CFIBuilder.buildRestore(RISCV::X5);
}

static void emitACLICPreemptibleSaves(MachineFunction &MF,
                                      MachineBasicBlock &MBB,
                                      MachineBasicBlock::iterator MBBI,
                                      const DebugLoc &DL) {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  const auto &STI = MF.getSubtarget<RISCVSubtarget>();
  if (!RVFI->isACLICPreemptibleInterrupt(MF))
    return;

  const RISCVInstrInfo *TII = STI.getInstrInfo();
  const bool IsSupervisor = RVFI->isACLICSupervisorInterrupt(MF);
  const unsigned StatusCSR =
      IsSupervisor ? RISCVSysReg::sistatus : RISCVSysReg::mistatus;
  const unsigned EpcCSR = IsSupervisor ? RISCVSysReg::sepc : RISCVSysReg::mepc;

  // Preserve X5 before using it to save the interrupt CSRs. The ordinary
  // GPR spills follow after preemption is enabled.
  int ScratchFI = getPreemptibleInterruptScratchFrameIndex(MF);
  TII->storeRegToStackSlot(MBB, MBBI, RISCV::X5, /*IsKill=*/true, ScratchFI,
                           &RISCV::GPRRegClass, Register(),
                           MachineInstr::FrameSetup);
  if (needsDwarfCFI(MF))
    CFIInstBuilder(MBB, MBBI, MachineInstr::FrameSetup)
        .buildOffset(RISCV::X5, MF.getFrameInfo().getObjectOffset(ScratchFI));

  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRS), RISCV::X5)
      .addImm(EpcCSR)
      .addReg(RISCV::X0)
      .setMIFlag(MachineInstr::FrameSetup);
  TII->storeRegToStackSlot(
      MBB, MBBI, RISCV::X5, /*IsKill=*/true, RVFI->getInterruptCSRFrameIndex(0),
      &RISCV::GPRRegClass, Register(), MachineInstr::FrameSetup);

  // xistatus.xie is bit zero. CSRRSI returns the old status in X5 and enables
  // interrupts after that value has been captured.
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRSI), RISCV::X5)
      .addImm(StatusCSR)
      .addImm(1)
      .setMIFlag(MachineInstr::FrameSetup);
  if (RVFI->shouldSpillSecondInterruptCSR()) {
    TII->storeRegToStackSlot(MBB, MBBI, RISCV::X5, /*IsKill=*/true,
                             RVFI->getInterruptCSRFrameIndex(1),
                             &RISCV::GPRRegClass, Register(),
                             MachineInstr::FrameSetup);
  } else {
    markPreemptibleInterruptScratchLiveIn(MF, MBB);
  }
}

static void emitACLICPreemptibleRestores(MachineFunction &MF,
                                         MachineBasicBlock &MBB,
                                         MachineBasicBlock::iterator MBBI,
                                         CFIInstBuilder &CFIBuilder,
                                         const DebugLoc &DL) {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  const auto &STI = MF.getSubtarget<RISCVSubtarget>();
  if (!RVFI->isACLICPreemptibleInterrupt(MF))
    return;

  const RISCVInstrInfo *TII = STI.getInstrInfo();
  const bool IsSupervisor = RVFI->isACLICSupervisorInterrupt(MF);
  const unsigned StatusCSR =
      IsSupervisor ? RISCVSysReg::sistatus : RISCVSysReg::mistatus;
  const unsigned EpcCSR = IsSupervisor ? RISCVSysReg::sepc : RISCVSysReg::mepc;

  if (RVFI->shouldSpillSecondInterruptCSR()) {
    // Loading xistatus while preemption is enabled is safe because nested
    // handlers preserve X5. Restoring the entry value disables preemption.
    TII->loadRegFromStackSlot(MBB, MBBI, RISCV::X5,
                              RVFI->getInterruptCSRFrameIndex(1),
                              &RISCV::GPRRegClass, Register(),
                              RISCV::NoSubRegister, MachineInstr::FrameDestroy);
  }
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRW), RISCV::X0)
      .addImm(StatusCSR)
      .addReg(RISCV::X5, RegState::Kill)
      .setMIFlag(MachineInstr::FrameDestroy);

  TII->loadRegFromStackSlot(MBB, MBBI, RISCV::X5,
                            RVFI->getInterruptCSRFrameIndex(0),
                            &RISCV::GPRRegClass, Register(),
                            RISCV::NoSubRegister, MachineInstr::FrameDestroy);
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRW), RISCV::X0)
      .addImm(EpcCSR)
      .addReg(RISCV::X5, RegState::Kill)
      .setMIFlag(MachineInstr::FrameDestroy);

  TII->loadRegFromStackSlot(MBB, MBBI, RISCV::X5,
                            getPreemptibleInterruptScratchFrameIndex(MF),
                            &RISCV::GPRRegClass, Register(),
                            RISCV::NoSubRegister, MachineInstr::FrameDestroy);
  if (needsDwarfCFI(MF))
    CFIBuilder.buildRestore(RISCV::X5);
}

// Get the ID of the libcall used for spilling and restoring callee saved
// registers. The ID is representative of the number of registers saved or
// restored by the libcall, except it is zero-indexed - ID 0 corresponds to a
// single register.
static int getLibCallID(const MachineFunction &MF,
                        const std::vector<CalleeSavedInfo> &CSI) {
  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  if (CSI.empty() || !RVFI->useSaveRestoreLibCalls(MF))
    return -1;

  MCRegister MaxReg;
  for (auto &CS : CSI)
    // assignCalleeSavedSpillSlots assigns negative frame indexes to
    // registers which can be saved by libcall.
    if (CS.getFrameIdx() < 0)
      MaxReg = std::max(MaxReg.id(), CS.getReg().id());

  if (!MaxReg)
    return -1;

  switch (MaxReg.id()) {
  default:
    llvm_unreachable("Something has gone wrong!");
    // clang-format off
  case /*s11*/ RISCV::X27: return 12;
  case /*s10*/ RISCV::X26: return 11;
  case /*s9*/  RISCV::X25: return 10;
  case /*s8*/  RISCV::X24: return 9;
  case /*s7*/  RISCV::X23: return 8;
  case /*s6*/  RISCV::X22: return 7;
  case /*s5*/  RISCV::X21: return 6;
  case /*s4*/  RISCV::X20: return 5;
  case /*s3*/  RISCV::X19: return 4;
  case /*s2*/  RISCV::X18: return 3;
  case /*s1*/  RISCV::X9:  return 2;
  case /*s0*/  FPReg:  return 1;
  case /*ra*/  RAReg:  return 0;
    // clang-format on
  }
}

// Get the name of the libcall used for spilling callee saved registers.
// If this function will not use save/restore libcalls, then return a nullptr.
static const char *
getSpillLibCallName(const MachineFunction &MF,
                    const std::vector<CalleeSavedInfo> &CSI) {
  static const char *const SpillLibCalls[] = {
    "__riscv_save_0",
    "__riscv_save_1",
    "__riscv_save_2",
    "__riscv_save_3",
    "__riscv_save_4",
    "__riscv_save_5",
    "__riscv_save_6",
    "__riscv_save_7",
    "__riscv_save_8",
    "__riscv_save_9",
    "__riscv_save_10",
    "__riscv_save_11",
    "__riscv_save_12"
  };

  int LibCallID = getLibCallID(MF, CSI);
  if (LibCallID == -1)
    return nullptr;
  return SpillLibCalls[LibCallID];
}

// Get the name of the libcall used for restoring callee saved registers.
// If this function will not use save/restore libcalls, then return a nullptr.
static const char *
getRestoreLibCallName(const MachineFunction &MF,
                      const std::vector<CalleeSavedInfo> &CSI) {
  static const char *const RestoreLibCalls[] = {
    "__riscv_restore_0",
    "__riscv_restore_1",
    "__riscv_restore_2",
    "__riscv_restore_3",
    "__riscv_restore_4",
    "__riscv_restore_5",
    "__riscv_restore_6",
    "__riscv_restore_7",
    "__riscv_restore_8",
    "__riscv_restore_9",
    "__riscv_restore_10",
    "__riscv_restore_11",
    "__riscv_restore_12"
  };

  int LibCallID = getLibCallID(MF, CSI);
  if (LibCallID == -1)
    return nullptr;
  return RestoreLibCalls[LibCallID];
}

// Get the max reg of Push/Pop for restoring callee saved registers.
static unsigned getNumPushPopRegs(const std::vector<CalleeSavedInfo> &CSI) {
  unsigned NumPushPopRegs = 0;
  for (auto &CS : CSI) {
    auto *FII = llvm::find_if(FixedCSRFIMap,
                              [&](MCPhysReg P) { return P == CS.getReg(); });
    if (FII != std::end(FixedCSRFIMap)) {
      unsigned RegNum = std::distance(std::begin(FixedCSRFIMap), FII);
      NumPushPopRegs = std::max(NumPushPopRegs, RegNum + 1);
    }
  }
  assert(NumPushPopRegs != 12 && "x26 requires x27 to also be pushed");
  return NumPushPopRegs;
}

void RISCVFrameLowering::resetCFIToInitialState(MachineBasicBlock &MBB) const {
  const MachineFunction &MF = *MBB.getParent();
  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  const auto *TRI = STI.getRegisterInfo();

  CFIInstBuilder CFIBuilder(MBB, MBB.begin(), MachineInstr::NoFlags);
  CFIBuilder.buildDefCFA(SPReg, 0);

  if (RVFI->getShadowStackKind(MF) ==
          RISCVMachineFunctionInfo::ShadowStackKind::Software &&
      llvm::any_of(
          MF.getFrameInfo().getCalleeSavedInfo(),
          [&](const CalleeSavedInfo &CSR) { return CSR.getReg() == RAReg; })) {
    CFIBuilder.buildSameValue(RISCVABI::getSCSPReg());
  }

  for (const CalleeSavedInfo &Info : MF.getFrameInfo().getCalleeSavedInfo()) {
    MCRegister Reg = Info.getReg();
    if (RISCV::GPRPairRegClass.contains(Reg)) {
      MCRegister EvenReg = TRI->getSubReg(Reg, RISCV::sub_gpr_even);
      MCRegister OddReg = TRI->getSubReg(Reg, RISCV::sub_gpr_odd);
      CFIBuilder.buildSameValue(EvenReg);
      CFIBuilder.buildSameValue(OddReg);
    } else {
      CFIBuilder.buildSameValue(Reg);
    }
  }
}

// Return true if the specified function should have a dedicated frame
// pointer register.  This is true if frame pointer elimination is
// disabled, if it needs dynamic stack realignment, if the function has
// variable sized allocas, or if the frame address is taken.
bool RISCVFrameLowering::hasFPImpl(const MachineFunction &MF) const {
  const TargetRegisterInfo *RegInfo = MF.getSubtarget().getRegisterInfo();

  const MachineFrameInfo &MFI = MF.getFrameInfo();
  if (MF.disableFramePointerElim() || RegInfo->hasStackRealignment(MF) ||
      MFI.hasVarSizedObjects() || MFI.isFrameAddressTaken())
    return true;

  // With large callframes around we may need to use FP to access the scavenging
  // emergency spillslot.
  //
  // We calculate the MaxCallFrameSize at the end of isel so this value should
  // be stable for the whole post-isel MIR pipeline.
  //
  // NOTE: The idea of forcing a frame pointer is copied from AArch64, but they
  // conservatively return true when the call frame size hasd not been
  // computed yet. On RISC-V that caused MachineOutliner tests to fail the
  // MachineVerifier due to outlined functions not computing max call frame
  // size thus the frame pointer would always be reserved.
  if (MFI.isMaxCallFrameSizeComputed() && MFI.getMaxCallFrameSize() > 2047)
    return true;

  return false;
}

bool RISCVFrameLowering::hasBP(const MachineFunction &MF) const {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const TargetRegisterInfo *TRI = STI.getRegisterInfo();

  // If we do not reserve stack space for outgoing arguments in prologue,
  // we will adjust the stack pointer before call instruction. After the
  // adjustment, we can not use SP to access the stack objects for the
  // arguments. Instead, use BP to access these stack objects.
  return (MFI.hasVarSizedObjects() ||
          (!hasReservedCallFrame(MF) && (!MFI.isMaxCallFrameSizeComputed() ||
                                         MFI.getMaxCallFrameSize() != 0))) &&
         TRI->hasStackRealignment(MF);
}

// Determines the size of the frame and maximum call frame size.
void RISCVFrameLowering::determineFrameLayout(MachineFunction &MF) const {
  MachineFrameInfo &MFI = MF.getFrameInfo();
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  // Get the number of bytes to allocate from the FrameInfo.
  uint64_t FrameSize = MFI.getStackSize();

  // QCI Interrupts use at least 96 bytes of stack space
  if (RVFI->useQCIInterrupt(MF))
    FrameSize = std::max(FrameSize, QCIInterruptPushAmount);

  // Get the alignment.
  Align StackAlign = getStackAlign();

  // Make sure the frame is aligned.
  FrameSize = alignTo(FrameSize, StackAlign);

  // Update frame info.
  MFI.setStackSize(FrameSize);

  // When using SP or BP to access stack objects, we may require extra padding
  // to ensure the bottom of the RVV stack is correctly aligned within the main
  // stack. We calculate this as the amount required to align the scalar local
  // variable section up to the RVV alignment.
  const TargetRegisterInfo *TRI = STI.getRegisterInfo();
  if (RVFI->getRVVStackSize() && (!hasFP(MF) || TRI->hasStackRealignment(MF))) {
    int ScalarLocalVarSize = FrameSize - RVFI->getCalleeSavedStackSize() -
                             RVFI->getVarArgsSaveSize();
    if (auto RVVPadding =
            offsetToAlignment(ScalarLocalVarSize, RVFI->getRVVStackAlign()))
      RVFI->setRVVPadding(RVVPadding);
  }
}

// Returns the stack size including RVV padding (when required), rounded back
// up to the required stack alignment.
uint64_t RISCVFrameLowering::getStackSizeWithRVVPadding(
    const MachineFunction &MF) const {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  return alignTo(MFI.getStackSize() + RVFI->getRVVPadding(), getStackAlign());
}

static SmallVector<CalleeSavedInfo, 8>
getUnmanagedCSI(const MachineFunction &MF,
                const std::vector<CalleeSavedInfo> &CSI,
                bool ReverseOrder = false) {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  SmallVector<CalleeSavedInfo, 8> NonLibcallCSI;

  for (auto &CS : CSI) {
    int FI = CS.getFrameIdx();
    // Callee saves with negative frame indices have fixed positions on the
    // stack, usually relating to libcalls or push/pop.
    bool IsManagedFI = (FI < 0);
    if (!IsManagedFI && MFI.getStackID(FI) == TargetStackID::Default)
      NonLibcallCSI.push_back(CS);
  }

  // Reverse the order so that load/store operations use ascending addresses,
  // enabling better load/store clustering and fusion.
  if (ReverseOrder)
    std::reverse(NonLibcallCSI.begin(), NonLibcallCSI.end());

  return NonLibcallCSI;
}

// Exclude X5 from ordinary spills and restores for preemptible interrupt
// handlers, which save and restore it explicitly before the other GPRs.
static SmallVector<CalleeSavedInfo, 8>
getUnmanagedInterruptCSI(const MachineFunction &MF,
                         const std::vector<CalleeSavedInfo> &CSI,
                         bool ReverseOrder = false) {
  auto InterruptCSI = getUnmanagedCSI(MF, CSI, ReverseOrder);
  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  if (RVFI->isSiFivePreemptibleInterrupt(MF) ||
      RVFI->isACLICPreemptibleInterrupt(MF))
    llvm::erase_if(InterruptCSI, [](const CalleeSavedInfo &CS) {
      return CS.getReg() == RISCV::X5;
    });
  return InterruptCSI;
}

static SmallVector<CalleeSavedInfo, 8>
getRVVCalleeSavedInfo(const MachineFunction &MF,
                      const std::vector<CalleeSavedInfo> &CSI) {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  SmallVector<CalleeSavedInfo, 8> RVVCSI;

  for (auto &CS : CSI) {
    int FI = CS.getFrameIdx();
    if (FI >= 0 && MFI.getStackID(FI) == TargetStackID::ScalableVector)
      RVVCSI.push_back(CS);
  }

  return RVVCSI;
}

static SmallVector<CalleeSavedInfo, 8>
getPushOrLibCallsSavedInfo(const MachineFunction &MF,
                           const std::vector<CalleeSavedInfo> &CSI) {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  SmallVector<CalleeSavedInfo, 8> PushOrLibCallsCSI;
  if (!RVFI->useSaveRestoreLibCalls(MF) && !RVFI->isPushable(MF))
    return PushOrLibCallsCSI;

  for (const auto &CS : CSI) {
    if (RVFI->useQCIInterrupt(MF)) {
      // Some registers are saved by both `QC.C.MIENTER(.NEST)` and
      // `QC.CM.PUSH(FP)`. In these cases, prioritise the CFI info that points
      // to the versions saved by `QC.C.MIENTER(.NEST)` which is what FP
      // unwinding would use.
      if (llvm::is_contained(llvm::make_first_range(FixedCSRFIQCIInterruptMap),
                             CS.getReg()))
        continue;
    }

    if (llvm::is_contained(FixedCSRFIMap, CS.getReg()))
      PushOrLibCallsCSI.push_back(CS);
  }

  return PushOrLibCallsCSI;
}

static SmallVector<CalleeSavedInfo, 8>
getQCISavedInfo(const MachineFunction &MF,
                const std::vector<CalleeSavedInfo> &CSI) {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  SmallVector<CalleeSavedInfo, 8> QCIInterruptCSI;
  if (!RVFI->useQCIInterrupt(MF))
    return QCIInterruptCSI;

  for (const auto &CS : CSI) {
    if (llvm::is_contained(llvm::make_first_range(FixedCSRFIQCIInterruptMap),
                           CS.getReg()))
      QCIInterruptCSI.push_back(CS);
  }

  return QCIInterruptCSI;
}

static SmallVector<CalleeSavedInfo, 8>
getACLICSavedInfo(const MachineFunction &MF,
                  const std::vector<CalleeSavedInfo> &CSI) {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  SmallVector<CalleeSavedInfo, 8> ACLICInterruptCSI;
  if (!RVFI->isACLICPushPopInterrupt(MF))
    return ACLICInterruptCSI;

  for (const auto &CS : CSI) {
    if (llvm::is_contained(llvm::make_first_range(FixedCSRFIACLICInterruptMap),
                           CS.getReg()))
      ACLICInterruptCSI.push_back(CS);
  }

  return ACLICInterruptCSI;
}

static void getLiveRegsForEntryMBB(LivePhysRegs &LiveRegs,
                                   const MachineBasicBlock &MBB) {
  const MachineFunction *MF = MBB.getParent();
  LiveRegs.addLiveIns(MBB);
  const MCPhysReg *CSRegs = MF->getRegInfo().getCalleeSavedRegs();
  for (unsigned i = 0; CSRegs[i]; ++i)
    LiveRegs.addReg(CSRegs[i]);
}

Register RISCVFrameLowering::findScratchNonCalleeSaveRegister(
    MachineBasicBlock *MBB, Register PreferredReg, Register DontUseReg) const {
  MachineFunction *MF = MBB->getParent();

  // Stack protection code is being inserted at beginning of function, use
  // register which has been historically used
  if (&MF->front() == MBB)
    return PreferredReg;

  const RISCVSubtarget &Subtarget = MF->getSubtarget<RISCVSubtarget>();
  const TargetRegisterInfo &TRI = *Subtarget.getRegisterInfo();
  LivePhysRegs LiveRegs(TRI);
  getLiveRegsForEntryMBB(LiveRegs, *MBB);

  const MachineRegisterInfo &MRI = MF->getRegInfo();
  // Prefer the register which has been historically used for stack protector
  if (LiveRegs.available(MRI, PreferredReg))
    return PreferredReg;

  static const MCPhysReg CandidateRegs[] = {
      RISCV::X5,  RISCV::X6,  RISCV::X7,  RISCV::X28,
      RISCV::X29, RISCV::X30, RISCV::X31,
  };

  for (unsigned Reg : CandidateRegs) {
    if (Reg != DontUseReg && LiveRegs.available(MRI, Reg))
      return Reg;
  }

  return Register();
}

void RISCVFrameLowering::allocateAndProbeStackForRVV(
    MachineFunction &MF, MachineBasicBlock &MBB,
    MachineBasicBlock::iterator MBBI, const DebugLoc &DL, int64_t Amount,
    MachineInstr::MIFlag Flag, bool EmitCFI) const {
  assert(Amount != 0 && "Did not need to adjust stack pointer for RVV.");

  // Emit a variable-length allocation probing loop.

  // Get VLEN in TargetReg
  Register TargetReg = findScratchNonCalleeSaveRegister(&MBB, RISCV::X6);
  assert(TargetReg.isValid() &&
         "No available scratch register for stack probing");
  const RISCVInstrInfo *TII = STI.getInstrInfo();
  uint32_t NumOfVReg = Amount / RISCV::RVVBytesPerBlock;
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::PseudoReadVLENB), TargetReg)
      .setMIFlag(Flag);
  TII->mulImm(MF, MBB, MBBI, DL, TargetReg, NumOfVReg, Flag);

  CFIInstBuilder CFIBuilder(MBB, MBBI, MachineInstr::FrameSetup);
  if (EmitCFI) {
    // Set the CFA register to TargetReg.
    CFIBuilder.buildDefCFA(TargetReg, -Amount);
  }

  // It will be expanded to a probe loop in `inlineStackProbe`.
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::PROBED_STACKALLOC_RVV))
      .addReg(TargetReg);

  if (EmitCFI) {
    // Set the CFA register back to SP.
    CFIBuilder.buildDefCFARegister(SPReg);
  }

  // SUB SP, SP, T1
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::SUB), SPReg)
      .addReg(SPReg)
      .addReg(TargetReg)
      .setMIFlag(Flag);
}

static void appendScalableVectorExpression(const TargetRegisterInfo &TRI,
                                           SmallVectorImpl<char> &Expr,
                                           StackOffset Offset,
                                           llvm::raw_string_ostream &Comment) {
  int64_t FixedOffset = Offset.getFixed();
  int64_t ScalableOffset = Offset.getScalable();
  unsigned DwarfVLenB = TRI.getDwarfRegNum(RISCV::VLENB, true);
  if (FixedOffset) {
    Expr.push_back(dwarf::DW_OP_consts);
    appendLEB128<LEB128Sign::Signed>(Expr, FixedOffset);
    Expr.push_back((uint8_t)dwarf::DW_OP_plus);
    Comment << (FixedOffset < 0 ? " - " : " + ") << std::abs(FixedOffset);
  }

  Expr.push_back((uint8_t)dwarf::DW_OP_consts);
  appendLEB128<LEB128Sign::Signed>(Expr, ScalableOffset);

  Expr.push_back((uint8_t)dwarf::DW_OP_bregx);
  appendLEB128<LEB128Sign::Unsigned>(Expr, DwarfVLenB);
  Expr.push_back(0);

  Expr.push_back((uint8_t)dwarf::DW_OP_mul);
  Expr.push_back((uint8_t)dwarf::DW_OP_plus);

  Comment << (ScalableOffset < 0 ? " - " : " + ") << std::abs(ScalableOffset)
          << " * vlenb";
}

static MCCFIInstruction createDefCFAExpression(const TargetRegisterInfo &TRI,
                                               Register Reg,
                                               StackOffset Offset) {
  assert(Offset.getScalable() != 0 && "Did not need to adjust CFA for RVV");
  SmallString<64> Expr;
  std::string CommentBuffer;
  llvm::raw_string_ostream Comment(CommentBuffer);
  // Build up the expression (Reg + FixedOffset + ScalableOffset * VLENB).
  unsigned DwarfReg = TRI.getDwarfRegNum(Reg, true);
  Expr.push_back((uint8_t)(dwarf::DW_OP_breg0 + DwarfReg));
  Expr.push_back(0);
  if (Reg == SPReg)
    Comment << "sp";
  else
    Comment << printReg(Reg, &TRI);

  appendScalableVectorExpression(TRI, Expr, Offset, Comment);

  SmallString<64> DefCfaExpr;
  DefCfaExpr.push_back(dwarf::DW_CFA_def_cfa_expression);
  appendLEB128<LEB128Sign::Unsigned>(DefCfaExpr, Expr.size());
  DefCfaExpr.append(Expr.str());

  return MCCFIInstruction::createEscape(nullptr, DefCfaExpr.str(), SMLoc(),
                                        Comment.str());
}

static MCCFIInstruction createDefCFAOffset(const TargetRegisterInfo &TRI,
                                           Register Reg, StackOffset Offset) {
  assert(Offset.getScalable() != 0 && "Did not need to adjust CFA for RVV");
  SmallString<64> Expr;
  std::string CommentBuffer;
  llvm::raw_string_ostream Comment(CommentBuffer);
  Comment << printReg(Reg, &TRI) << "  @ cfa";

  // Build up the expression (FixedOffset + ScalableOffset * VLENB).
  appendScalableVectorExpression(TRI, Expr, Offset, Comment);

  SmallString<64> DefCfaExpr;
  unsigned DwarfReg = TRI.getDwarfRegNum(Reg, true);
  DefCfaExpr.push_back(dwarf::DW_CFA_expression);
  appendLEB128<LEB128Sign::Unsigned>(DefCfaExpr, DwarfReg);
  appendLEB128<LEB128Sign::Unsigned>(DefCfaExpr, Expr.size());
  DefCfaExpr.append(Expr.str());

  return MCCFIInstruction::createEscape(nullptr, DefCfaExpr.str(), SMLoc(),
                                        Comment.str());
}

// Allocate stack space and probe it if necessary. When probing, the new SP is
// probed if the bytes this allocation leaves unprobed, plus FollowupSize (what
// later code may allocate before it probes), are more than
// StackProbeMaxUnprobedStack. With SpillsToSP, a register spilled to 0(sp)
// right after this allocation probes the new SP instead.
void RISCVFrameLowering::allocateStack(MachineBasicBlock &MBB,
                                       MachineBasicBlock::iterator MBBI,
                                       MachineFunction &MF, uint64_t Offset,
                                       uint64_t RealStackSize, bool EmitCFI,
                                       bool NeedProbe, uint64_t ProbeSize,
                                       uint64_t FollowupSize, bool SpillsToSP,
                                       MachineInstr::MIFlag Flag) const {
  DebugLoc DL;
  const RISCVRegisterInfo *RI = STI.getRegisterInfo();
  const RISCVInstrInfo *TII = STI.getInstrInfo();
  bool IsRV64 = STI.is64Bit();
  CFIInstBuilder CFIBuilder(MBB, MBBI, MachineInstr::FrameSetup);
  auto NeedsSPProbe = [&](uint64_t Unprobed) {
    return NeedProbe && !SpillsToSP && Unprobed != 0 &&
           Unprobed + FollowupSize > StackProbeMaxUnprobedStack;
  };

  // Simply allocate the stack if it's not big enough to require a probe loop.
  if (!NeedProbe || Offset <= ProbeSize) {
    RI->adjustReg(MBB, MBBI, DL, SPReg, SPReg, StackOffset::getFixed(-Offset),
                  Flag, getStackAlign());

    if (EmitCFI)
      CFIBuilder.buildDefCFAOffset(RealStackSize);

    if (NeedsSPProbe(Offset)) {
      // s[d|w] zero, 0(sp)
      BuildMI(MBB, MBBI, DL, TII->get(IsRV64 ? RISCV::SD : RISCV::SW))
          .addReg(RISCV::X0)
          .addReg(SPReg)
          .addImm(0)
          .setMIFlags(Flag);
    }

    return;
  }

  // The amount of stack that was already allocated before this allocation.
  uint64_t CFAAdjust = RealStackSize - Offset;

  // Unroll the probe loop depending on the number of iterations.
  if (Offset < ProbeSize * 5) {
    uint64_t CurrentOffset = 0;
    while (CurrentOffset + ProbeSize <= Offset) {
      RI->adjustReg(MBB, MBBI, DL, SPReg, SPReg,
                    StackOffset::getFixed(-ProbeSize), Flag, getStackAlign());
      // s[d|w] zero, 0(sp)
      BuildMI(MBB, MBBI, DL, TII->get(IsRV64 ? RISCV::SD : RISCV::SW))
          .addReg(RISCV::X0)
          .addReg(SPReg)
          .addImm(0)
          .setMIFlags(Flag);

      CurrentOffset += ProbeSize;
      if (EmitCFI)
        CFIBuilder.buildDefCFAOffset(CurrentOffset + CFAAdjust);
    }

    uint64_t Residual = Offset - CurrentOffset;
    if (Residual) {
      RI->adjustReg(MBB, MBBI, DL, SPReg, SPReg,
                    StackOffset::getFixed(-Residual), Flag, getStackAlign());
      if (EmitCFI)
        CFIBuilder.buildDefCFAOffset(RealStackSize);

      if (NeedsSPProbe(Residual)) {
        // s[d|w] zero, 0(sp)
        BuildMI(MBB, MBBI, DL, TII->get(IsRV64 ? RISCV::SD : RISCV::SW))
            .addReg(RISCV::X0)
            .addReg(SPReg)
            .addImm(0)
            .setMIFlags(Flag);
      }
    }

    return;
  }

  // Emit a variable-length allocation probing loop.
  uint64_t RoundedSize = alignDown(Offset, ProbeSize);
  uint64_t Residual = Offset - RoundedSize;

  Register TargetReg = findScratchNonCalleeSaveRegister(&MBB, RISCV::X6);
  assert(TargetReg.isValid() &&
         "No available scratch register for stack probing");
  // SUB TargetReg, SP, RoundedSize
  RI->adjustReg(MBB, MBBI, DL, TargetReg, SPReg,
                StackOffset::getFixed(-RoundedSize), Flag, getStackAlign());

  if (EmitCFI) {
    // Set the CFA register to TargetReg.
    CFIBuilder.buildDefCFA(TargetReg, RoundedSize + CFAAdjust);
  }

  // It will be expanded to a probe loop in `inlineStackProbe`.
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::PROBED_STACKALLOC)).addReg(TargetReg);

  if (EmitCFI) {
    // Set the CFA register back to SP.
    CFIBuilder.buildDefCFARegister(SPReg);
  }

  if (Residual)
    RI->adjustReg(MBB, MBBI, DL, SPReg, SPReg, StackOffset::getFixed(-Residual),
                  Flag, getStackAlign());

  if (EmitCFI)
    CFIBuilder.buildDefCFAOffset(RealStackSize);

  if (NeedsSPProbe(Residual)) {
    // s[d|w] zero, 0(sp)
    BuildMI(MBB, MBBI, DL, TII->get(IsRV64 ? RISCV::SD : RISCV::SW))
        .addReg(RISCV::X0)
        .addReg(SPReg)
        .addImm(0)
        .setMIFlags(Flag);
  }
}

static bool isPush(unsigned Opcode) {
  switch (Opcode) {
  case RISCV::CM_PUSH:
  case RISCV::QC_CM_PUSH:
  case RISCV::QC_CM_PUSHFP:
    return true;
  default:
    return false;
  }
}

static bool isPop(unsigned Opcode) {
  // There are other pops but these are the only ones introduced during this
  // pass.
  switch (Opcode) {
  case RISCV::CM_POP:
  case RISCV::QC_CM_POP:
    return true;
  default:
    return false;
  }
}

static unsigned getPushOpcode(RISCVMachineFunctionInfo::PushPopKind Kind,
                              bool UpdateFP) {
  switch (Kind) {
  case RISCVMachineFunctionInfo::PushPopKind::StdExtZcmp:
    return RISCV::CM_PUSH;
  case RISCVMachineFunctionInfo::PushPopKind::VendorXqccmp:
    return UpdateFP ? RISCV::QC_CM_PUSHFP : RISCV::QC_CM_PUSH;
  default:
    llvm_unreachable("Unhandled PushPopKind");
  }
}

static unsigned getPopOpcode(RISCVMachineFunctionInfo::PushPopKind Kind) {
  // There are other pops but they are introduced later by the Push/Pop
  // Optimizer.
  switch (Kind) {
  case RISCVMachineFunctionInfo::PushPopKind::StdExtZcmp:
    return RISCV::CM_POP;
  case RISCVMachineFunctionInfo::PushPopKind::VendorXqccmp:
    return RISCV::QC_CM_POP;
  default:
    llvm_unreachable("Unhandled PushPopKind");
  }
}

void RISCVFrameLowering::emitPrologue(MachineFunction &MF,
                                      MachineBasicBlock &MBB) const {
  MachineFrameInfo &MFI = MF.getFrameInfo();
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  const RISCVRegisterInfo *RI = STI.getRegisterInfo();
  MachineBasicBlock::iterator MBBI = MBB.begin();
  bool PreferAscendingLS = STI.preferAscendingLoadStore();

  Register BPReg = RISCVABI::getBPReg();

  // Debug location must be unknown since the first debug location is used
  // to determine the end of the prologue.
  DebugLoc DL;

  // All calls are tail calls in GHC calling conv, and functions have no
  // prologue/epilogue.
  if (MF.getFunction().getCallingConv() == CallingConv::GHC)
    return;

  // The CFA is the SP before the Smip/Ssip hardware push, so describe it
  // before any other prologue code.
  if (needsDwarfCFI(MF) && RVFI->isACLICPushPopInterrupt(MF)) {
    CFIInstBuilder CFIBuilder(MBB, MBBI, MachineInstr::FrameSetup);
    CFIBuilder.buildDefCFAOffset(RVFI->getACLICInterruptStackSize());
    for (const CalleeSavedInfo &CS :
         getACLICSavedInfo(MF, MFI.getCalleeSavedInfo()))
      CFIBuilder.buildOffset(CS.getReg(),
                             MFI.getObjectOffset(CS.getFrameIdx()));
  }

  // SiFive CLIC needs to swap `sp` into `sf.mscratchcsw`
  emitSiFiveCLICStackSwap(MF, MBB, MBBI, DL, MachineInstr::FrameSetup);

  // Emit prologue for shadow call stack.
  emitSCSPrologue(MF, MBB, MBBI, DL);

  // We keep track of the first instruction because it might be a
  // `(QC.)CM.PUSH(FP)`, and we may need to adjust the immediate rather than
  // inserting an `addi sp, sp, -N*16`
  auto PossiblePush = MBBI;

  // Skip past all callee-saved register spill instructions.
  while (MBBI != MBB.end() && MBBI->getFlag(MachineInstr::FrameSetup))
    ++MBBI;

  // Determine the correct frame layout
  determineFrameLayout(MF);

  const auto &CSI = MFI.getCalleeSavedInfo();

  // Skip to before the spills of scalar callee-saved registers
  // FIXME: assumes exactly one instruction is used to restore each
  // callee-saved register.
  MBBI = std::prev(
      MBBI, getRVVCalleeSavedInfo(MF, CSI).size() +
                getUnmanagedInterruptCSI(MF, CSI, PreferAscendingLS).size());
  CFIInstBuilder CFIBuilder(MBB, MBBI, MachineInstr::FrameSetup);
  bool NeedsDwarfCFI = needsDwarfCFI(MF);

  if (unsigned LibCallFrameSize = RVFI->getLibCallStackSize()) {
    if (NeedsDwarfCFI) {
      CFIBuilder.buildDefCFAOffset(LibCallFrameSize);
      for (const CalleeSavedInfo &CS : getPushOrLibCallsSavedInfo(MF, CSI))
        CFIBuilder.buildOffset(CS.getReg(),
                               MFI.getObjectOffset(CS.getFrameIdx()));
    }
  }

  // FIXME (note copied from Lanai): This appears to be overallocating.  Needs
  // investigation. Get the number of bytes to allocate from the FrameInfo.
  uint64_t RealStackSize = getStackSizeWithRVVPadding(MF);
  uint64_t StackSize = RealStackSize - RVFI->getReservedSpillsSize();
  uint64_t RVVStackSize = RVFI->getRVVStackSize();

  // Early exit if there is no need to allocate on the stack
  if (RealStackSize == 0 && !MFI.adjustsStack() && RVVStackSize == 0)
    return;

  // If the stack pointer has been marked as reserved, then produce an error if
  // the frame requires stack allocation
  if (STI.isRegisterReservedByUser(SPReg))
    MF.getFunction().getContext().diagnose(DiagnosticInfoUnsupported{
        MF.getFunction(), "Stack pointer required, but has been reserved."});

  uint64_t FirstSPAdjustAmount = getFirstSPAdjustAmount(MF);
  // Split the SP adjustment to reduce the offsets of callee saved spill.
  if (FirstSPAdjustAmount) {
    StackSize = FirstSPAdjustAmount - RVFI->getACLICInterruptStackSize();
    RealStackSize = FirstSPAdjustAmount;
  }

  if (RVFI->useQCIInterrupt(MF)) {
    // The function starts with `QC.C.MIENTER(.NEST)`, so the `(QC.)CM.PUSH(FP)`
    // could only be the next instruction.
    ++PossiblePush;

    if (NeedsDwarfCFI) {
      // Insert the CFI metadata before where we think the `(QC.)CM.PUSH(FP)`
      // could be. The PUSH will also get its own CFI metadata for its own
      // modifications, which should come after the PUSH.
      CFIInstBuilder PushCFIBuilder(MBB, PossiblePush,
                                    MachineInstr::FrameSetup);
      PushCFIBuilder.buildDefCFAOffset(QCIInterruptPushAmount);
      for (const CalleeSavedInfo &CS : getQCISavedInfo(MF, CSI))
        PushCFIBuilder.buildOffset(CS.getReg(),
                                   MFI.getObjectOffset(CS.getFrameIdx()));
    }
  }

  if (RVFI->isPushable(MF) && PossiblePush != MBB.end() &&
      isPush(PossiblePush->getOpcode())) {
    // Use available stack adjustment in push instruction to allocate additional
    // stack space. Align the stack size down to a multiple of 16. This is
    // needed for RVE.
    // FIXME: Can we increase the stack size to a multiple of 16 instead?
    uint64_t StackAdj =
        std::min(alignDown(StackSize, 16), static_cast<uint64_t>(48));
    PossiblePush->getOperand(1).setImm(StackAdj);
    StackSize -= StackAdj;

    if (NeedsDwarfCFI) {
      CFIBuilder.buildDefCFAOffset(RealStackSize - StackSize);
      for (const CalleeSavedInfo &CS : getPushOrLibCallsSavedInfo(MF, CSI))
        CFIBuilder.buildOffset(CS.getReg(),
                               MFI.getObjectOffset(CS.getFrameIdx()));
    }
  }

  // Allocate space on the stack if necessary.
  bool NeedProbe = RVFI->hasStackProbing();
  uint64_t ProbeSize = RVFI->getStackProbeSize();
  // With inline stack probing, at most StackProbeMaxUnprobedStack bytes above
  // SP may be left unprobed at a call, and a probing loop starts from a probed
  // SP. Each allocation is given what may follow it before the next probe;
  // FromProbedSP, over the limit, makes it probe the new SP.
  constexpr uint64_t FromProbedSP = StackProbeMaxUnprobedStack + 1;
  // Call frames that are not reserved are probed when larger than
  // StackProbeMaxUnprobedStack, and dynamic allocations always are.
  uint64_t BodyAllocSize = 0;
  if (RVFI->hasDynamicAllocation())
    BodyAllocSize = FromProbedSP;
  else if (!hasReservedCallFrame(MF))
    BodyAllocSize = MFI.isMaxCallFrameSizeComputed()
                        ? alignTo(MFI.getMaxCallFrameSize(), getStackAlign())
                        : FromProbedSP;
  // Realigning SP moves it down by up to RealignPadding bytes, with a probing
  // loop if that may be the probe size or more. The realigned SP is probed
  // after a loop, or if RealignPadding + BodyAllocSize is over the limit.
  bool RealignStack = RI->hasStackRealignment(MF);
  uint64_t RealignPadding =
      RealignStack && MFI.getMaxAlign() > getStackAlign()
          ? MFI.getMaxAlign().value() - getStackAlign().value()
          : 0;
  bool ProbeRealignLoop = NeedProbe && RealignPadding >= ProbeSize;
  bool ProbeRealignedSP = NeedProbe && RealignStack &&
                          (ProbeRealignLoop || RealignPadding + BodyAllocSize >
                                                   StackProbeMaxUnprobedStack);
  // What follows the fixed-size allocations: the RVV area and a realignment
  // loop start from a probed SP; otherwise the realignment, if any, and the
  // function body, unless the realigned SP is probed.
  uint64_t FollowupSize =
      RealignPadding + (ProbeRealignedSP ? 0 : BodyAllocSize);
  if (RVVStackSize || ProbeRealignLoop)
    FollowupSize = FromProbedSP;
  if (StackSize != 0) {
    // A callee-saved register spilled to 0(sp) probes the new SP, before any
    // later allocation or call.
    bool SpillsToSP =
        NeedProbe &&
        llvm::any_of(
            getUnmanagedInterruptCSI(MF, CSI), [&](const CalleeSavedInfo &CS) {
              Register FrameReg;
              StackOffset Offset =
                  getFrameIndexReference(MF, CS.getFrameIdx(), FrameReg);
              return FrameReg == SPReg && !Offset.getScalable() &&
                     Offset.getFixed() == 0;
            });
    // A second SP adjustment starts from a probed SP.
    allocateStack(MBB, MBBI, MF, StackSize, RealStackSize, NeedsDwarfCFI,
                  NeedProbe, ProbeSize,
                  FirstSPAdjustAmount ? FromProbedSP : FollowupSize, SpillsToSP,
                  MachineInstr::FrameSetup);
  }

  emitACLICPreemptibleSaves(MF, MBB, MBBI, DL);

  // Save SiFive CLIC CSRs into Stack
  emitSiFiveCLICPreemptibleSaves(MF, MBB, MBBI, DL);

  // The frame pointer is callee-saved, and code has been generated for us to
  // save it to the stack. We need to skip over the storing of callee-saved
  // registers as the frame pointer must be modified after it has been saved
  // to the stack, not before.
  // FIXME: assumes exactly one instruction is used to save each callee-saved
  // register.
  std::advance(MBBI,
               getUnmanagedInterruptCSI(MF, CSI, PreferAscendingLS).size());
  CFIBuilder.setInsertPoint(MBBI);

  // Iterate over list of callee-saved registers and emit .cfi_offset
  // directives.
  if (NeedsDwarfCFI) {
    for (const CalleeSavedInfo &CS :
         getUnmanagedInterruptCSI(MF, CSI, PreferAscendingLS)) {
      MCRegister Reg = CS.getReg();
      int64_t Offset = MFI.getObjectOffset(CS.getFrameIdx());
      // Emit CFI for both sub-registers. The even register is at the base
      // offset and odd at base+4.
      if (RISCV::GPRPairRegClass.contains(Reg)) {
        MCRegister EvenReg = RI->getSubReg(Reg, RISCV::sub_gpr_even);
        MCRegister OddReg = RI->getSubReg(Reg, RISCV::sub_gpr_odd);
        CFIBuilder.buildOffset(EvenReg, Offset);
        CFIBuilder.buildOffset(OddReg, Offset + 4);
      } else {
        CFIBuilder.buildOffset(Reg, Offset);
      }
    }
  }

  // Generate new FP.
  if (hasFP(MF)) {
    if (STI.isRegisterReservedByUser(FPReg))
      MF.getFunction().getContext().diagnose(DiagnosticInfoUnsupported{
          MF.getFunction(), "Frame pointer required, but has been reserved."});
    // The frame pointer does need to be reserved from register allocation.
    assert(MF.getRegInfo().isReserved(FPReg) && "FP not reserved");

    // Some stack management variants automatically keep FP updated, so we don't
    // need an instruction to do so.
    if (!RVFI->hasImplicitFPUpdates(MF)) {
      RI->adjustReg(
          MBB, MBBI, DL, FPReg, SPReg,
          StackOffset::getFixed(RealStackSize - RVFI->getVarArgsSaveSize()),
          MachineInstr::FrameSetup, getStackAlign());
    }

    if (NeedsDwarfCFI)
      CFIBuilder.buildDefCFA(FPReg, RVFI->getVarArgsSaveSize());
  }

  uint64_t SecondSPAdjustAmount = 0;
  // Emit the second SP adjustment after saving callee saved registers.
  if (FirstSPAdjustAmount) {
    SecondSPAdjustAmount = getStackSizeWithRVVPadding(MF) - FirstSPAdjustAmount;
    assert(SecondSPAdjustAmount > 0 &&
           "SecondSPAdjustAmount should be greater than zero");

    // The first SP adjustment left SP probed.
    allocateStack(MBB, MBBI, MF, SecondSPAdjustAmount,
                  getStackSizeWithRVVPadding(MF), NeedsDwarfCFI && !hasFP(MF),
                  NeedProbe, ProbeSize, FollowupSize, /*SpillsToSP=*/false,
                  MachineInstr::FrameSetup);
  }

  if (RVVStackSize) {
    if (NeedProbe) {
      allocateAndProbeStackForRVV(MF, MBB, MBBI, DL, RVVStackSize,
                                  MachineInstr::FrameSetup,
                                  NeedsDwarfCFI && !hasFP(MF));
    } else {
      // We must keep the stack pointer aligned through any intermediate
      // updates.
      RI->adjustReg(MBB, MBBI, DL, SPReg, SPReg,
                    StackOffset::getScalable(-RVVStackSize),
                    MachineInstr::FrameSetup, getStackAlign());
    }

    if (NeedsDwarfCFI && !hasFP(MF)) {
      // Emit .cfi_def_cfa_expression "sp + StackSize + RVVStackSize * vlenb".
      CFIBuilder.insertCFIInst(createDefCFAExpression(
          *RI, SPReg,
          StackOffset::get(getStackSizeWithRVVPadding(MF), RVVStackSize / 8)));
    }

    if (NeedProbe) {
      // The probing loop leaves a residual of up to ProbeSize - 1 bytes, whose
      // size is not known at compile time: probe it.
      const RISCVInstrInfo *TII = STI.getInstrInfo();
      BuildMI(MBB, MBBI, DL, TII->get(STI.is64Bit() ? RISCV::SD : RISCV::SW))
          .addReg(RISCV::X0)
          .addReg(SPReg)
          .addImm(0)
          .setMIFlags(MachineInstr::FrameSetup);
    }

    std::advance(MBBI, getRVVCalleeSavedInfo(MF, CSI).size());
    if (NeedsDwarfCFI)
      emitCalleeSavedRVVPrologCFI(MBB, MBBI);
  }

  if (hasFP(MF)) {
    // Realign Stack
    const RISCVRegisterInfo *RI = STI.getRegisterInfo();
    if (RI->hasStackRealignment(MF)) {
      Align MaxAlignment = MFI.getMaxAlign();

      const RISCVInstrInfo *TII = STI.getInstrInfo();
      if (ProbeRealignLoop) {
        // Realigning may move SP down by more than the probe size. Compute
        // that amount (SP modulo MaxAlignment) and allocate it with the
        // probing loop used for the RVV area.
        Register AmountReg = findScratchNonCalleeSaveRegister(&MBB, RISCV::X6);
        assert(AmountReg.isValid() &&
               "No available scratch register for stack probing");
        unsigned ShiftAmount = STI.getXLen() - Log2(MaxAlignment);
        BuildMI(MBB, MBBI, DL, TII->get(RISCV::SLLI), AmountReg)
            .addReg(SPReg)
            .addImm(ShiftAmount)
            .setMIFlag(MachineInstr::FrameSetup);
        BuildMI(MBB, MBBI, DL, TII->get(RISCV::SRLI), AmountReg)
            .addReg(AmountReg)
            .addImm(ShiftAmount)
            .setMIFlag(MachineInstr::FrameSetup);
        // It will be expanded to a probe loop in `inlineStackProbe`.
        BuildMI(MBB, MBBI, DL, TII->get(RISCV::PROBED_STACKALLOC_RVV))
            .addReg(AmountReg);
        // SUB SP, SP, AmountReg
        BuildMI(MBB, MBBI, DL, TII->get(RISCV::SUB), SPReg)
            .addReg(SPReg)
            .addReg(AmountReg)
            .setMIFlag(MachineInstr::FrameSetup);
      } else if (isInt<12>(-(int64_t)MaxAlignment.value())) {
        BuildMI(MBB, MBBI, DL, TII->get(RISCV::ANDI), SPReg)
            .addReg(SPReg)
            .addImm(-(int64_t)MaxAlignment.value())
            .setMIFlag(MachineInstr::FrameSetup);
      } else {
        unsigned ShiftAmount = Log2(MaxAlignment);
        Register VR =
            MF.getRegInfo().createVirtualRegister(&RISCV::GPRRegClass);
        BuildMI(MBB, MBBI, DL, TII->get(RISCV::SRLI), VR)
            .addReg(SPReg)
            .addImm(ShiftAmount)
            .setMIFlag(MachineInstr::FrameSetup);
        BuildMI(MBB, MBBI, DL, TII->get(RISCV::SLLI), SPReg)
            .addReg(VR)
            .addImm(ShiftAmount)
            .setMIFlag(MachineInstr::FrameSetup);
      }
      if (ProbeRealignedSP) {
        bool IsRV64 = STI.is64Bit();
        BuildMI(MBB, MBBI, DL, TII->get(IsRV64 ? RISCV::SD : RISCV::SW))
            .addReg(RISCV::X0)
            .addReg(SPReg)
            .addImm(0)
            .setMIFlags(MachineInstr::FrameSetup);
      }
      // FP will be used to restore the frame in the epilogue, so we need
      // another base register BP to record SP after re-alignment. SP will
      // track the current stack after allocating variable sized objects.
      if (hasBP(MF)) {
        if (STI.isRegisterReservedByUser(BPReg))
          MF.getFunction().getContext().diagnose(DiagnosticInfoUnsupported{
              MF.getFunction(),
              "Base pointer required, but has been reserved."});
        // move BP, SP
        BuildMI(MBB, MBBI, DL, TII->get(RISCV::ADDI), BPReg)
            .addReg(SPReg)
            .addImm(0)
            .setMIFlag(MachineInstr::FrameSetup);
      }
    }
  }
}

void RISCVFrameLowering::deallocateStack(MachineFunction &MF,
                                         MachineBasicBlock &MBB,
                                         MachineBasicBlock::iterator MBBI,
                                         const DebugLoc &DL,
                                         uint64_t &StackSize,
                                         int64_t CFAOffset) const {
  const RISCVRegisterInfo *RI = STI.getRegisterInfo();

  RI->adjustReg(MBB, MBBI, DL, SPReg, SPReg, StackOffset::getFixed(StackSize),
                MachineInstr::FrameDestroy, getStackAlign());
  StackSize = 0;

  if (needsDwarfCFI(MF))
    CFIInstBuilder(MBB, MBBI, MachineInstr::FrameDestroy)
        .buildDefCFAOffset(CFAOffset);
}

void RISCVFrameLowering::emitEpilogue(MachineFunction &MF,
                                      MachineBasicBlock &MBB) const {
  const RISCVRegisterInfo *RI = STI.getRegisterInfo();
  MachineFrameInfo &MFI = MF.getFrameInfo();
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  bool PreferAscendingLS = STI.preferAscendingLoadStore();

  // All calls are tail calls in GHC calling conv, and functions have no
  // prologue/epilogue.
  if (MF.getFunction().getCallingConv() == CallingConv::GHC)
    return;

  // Get the insert location for the epilogue. If there were no terminators in
  // the block, get the last instruction.
  MachineBasicBlock::iterator MBBI = MBB.end();
  DebugLoc DL;
  if (!MBB.empty()) {
    MBBI = MBB.getLastNonDebugInstr();
    if (MBBI != MBB.end())
      DL = MBBI->getDebugLoc();

    MBBI = MBB.getFirstTerminator();

    // Skip to before the restores of all callee-saved registers.
    while (MBBI != MBB.begin() &&
           std::prev(MBBI)->getFlag(MachineInstr::FrameDestroy))
      --MBBI;
  }

  const auto &CSI = MFI.getCalleeSavedInfo();

  // Skip to before the restores of scalar callee-saved registers
  // FIXME: assumes exactly one instruction is used to restore each
  // callee-saved register.
  auto FirstScalarCSRRestoreInsn =
      std::next(MBBI, getRVVCalleeSavedInfo(MF, CSI).size());
  CFIInstBuilder CFIBuilder(MBB, FirstScalarCSRRestoreInsn,
                            MachineInstr::FrameDestroy);
  bool NeedsDwarfCFI = needsDwarfCFI(MF);

  uint64_t FirstSPAdjustAmount = getFirstSPAdjustAmount(MF);
  uint64_t RealStackSize = FirstSPAdjustAmount ? FirstSPAdjustAmount
                                               : getStackSizeWithRVVPadding(MF);
  uint64_t StackSize =
      FirstSPAdjustAmount
          ? FirstSPAdjustAmount - RVFI->getACLICInterruptStackSize()
          : getStackSizeWithRVVPadding(MF) - RVFI->getReservedSpillsSize();
  uint64_t FPOffset = RealStackSize - RVFI->getVarArgsSaveSize();
  uint64_t RVVStackSize = RVFI->getRVVStackSize();

  // An unreserved call frame moves SP only around calls that pass arguments
  // on the stack. Otherwise SP is where the prologue left it, and the FP
  // restore is worth keeping only where it replaces the multi-instruction
  // undo of an RVV area or a split SP adjustment.
  bool CallFrameMovesSP =
      !hasReservedCallFrame(MF) &&
      (!MFI.isMaxCallFrameSizeComputed() || MFI.getMaxCallFrameSize() != 0);
  bool RestoreSPFromFP =
      RI->hasStackRealignment(MF) || MFI.hasVarSizedObjects() ||
      CallFrameMovesSP ||
      (!hasReservedCallFrame(MF) && (RVVStackSize || FirstSPAdjustAmount));
  if (RVVStackSize) {
    // If RestoreSPFromFP the stack pointer will be restored using the frame
    // pointer value.
    if (!RestoreSPFromFP)
      RI->adjustReg(MBB, FirstScalarCSRRestoreInsn, DL, SPReg, SPReg,
                    StackOffset::getScalable(RVVStackSize),
                    MachineInstr::FrameDestroy, getStackAlign());

    if (NeedsDwarfCFI) {
      if (!hasFP(MF))
        CFIBuilder.buildDefCFA(SPReg, RealStackSize);
      emitCalleeSavedRVVEpilogCFI(MBB, FirstScalarCSRRestoreInsn);
    }
  }

  if (FirstSPAdjustAmount) {
    uint64_t SecondSPAdjustAmount =
        getStackSizeWithRVVPadding(MF) - FirstSPAdjustAmount;
    assert(SecondSPAdjustAmount > 0 &&
           "SecondSPAdjustAmount should be greater than zero");

    // If RestoreSPFromFP the stack pointer will be restored using the frame
    // pointer value.
    if (!RestoreSPFromFP)
      RI->adjustReg(MBB, FirstScalarCSRRestoreInsn, DL, SPReg, SPReg,
                    StackOffset::getFixed(SecondSPAdjustAmount),
                    MachineInstr::FrameDestroy, getStackAlign());

    if (NeedsDwarfCFI && !hasFP(MF))
      CFIBuilder.buildDefCFAOffset(FirstSPAdjustAmount);
  }

  // Restore the stack pointer using the value of the frame pointer. Only
  // necessary if the stack pointer was modified, meaning the stack size is
  // unknown.
  //
  // In order to make sure the stack point is right through the EH region,
  // we also need to restore stack pointer from the frame pointer if we
  // don't preserve stack space within prologue/epilogue for outgoing variables,
  // normally it's just checking the variable sized object is present or not
  // is enough, but we also don't preserve that at prologue/epilogue when
  // have vector objects in stack.
  if (RestoreSPFromFP) {
    assert(hasFP(MF) && "frame pointer should not have been eliminated");
    RI->adjustReg(MBB, FirstScalarCSRRestoreInsn, DL, SPReg, FPReg,
                  StackOffset::getFixed(-FPOffset), MachineInstr::FrameDestroy,
                  getStackAlign());
  }

  if (NeedsDwarfCFI && hasFP(MF))
    CFIBuilder.buildDefCFA(SPReg, RealStackSize);

  // Skip to after the restores of scalar callee-saved registers
  // FIXME: assumes exactly one instruction is used to restore each
  // callee-saved register.
  MBBI = std::next(FirstScalarCSRRestoreInsn,
                   getUnmanagedInterruptCSI(MF, CSI, PreferAscendingLS).size());
  CFIBuilder.setInsertPoint(MBBI);
  emitSiFiveCLICPreemptibleRestores(MF, MBB, MBBI, CFIBuilder, DL);
  emitACLICPreemptibleRestores(MF, MBB, MBBI, CFIBuilder, DL);

  auto emitRestoreCFI = [&](auto CSInfo) {
    for (auto &CS : CSInfo) {
      MCRegister Reg = CS.getReg();
      // Emit CFI for both sub-registers.
      if (RISCV::GPRPairRegClass.contains(Reg)) {
        MCRegister EvenReg = RI->getSubReg(Reg, RISCV::sub_gpr_even);
        MCRegister OddReg = RI->getSubReg(Reg, RISCV::sub_gpr_odd);
        CFIBuilder.buildRestore(EvenReg);
        CFIBuilder.buildRestore(OddReg);
      } else {
        CFIBuilder.buildRestore(Reg);
      }
    }
  };

  if (RVFI->useSaveRestoreLibCalls(MF)) {
    if (RVFI->hasShadowStack(MF)) {
      // We don't use `__riscv_restore_<N>` to restore in this case, so we need
      // to make sure we're correctly accounting for the stack deallocation we
      // need to do, which now must include the allocation made by
      // `__riscv_save_<N>`.
      StackSize += RVFI->getLibCallStackSize();

      SmallVector<CalleeSavedInfo, 8> LibcallCSI =
          getPushOrLibCallsSavedInfo(MF, CSI);
      MBBI = std::next(MBBI, LibcallCSI.size());
      CFIBuilder.setInsertPoint(MBBI);

      if (NeedsDwarfCFI)
        emitRestoreCFI(LibcallCSI);
    } else {
      // tail __riscv_restore_[0-12] instruction is considered as a terminator,
      // therefore it is unnecessary to place any CFI instructions after it.
      // Just deallocate stack if needed and return.
      if (StackSize != 0)
        deallocateStack(MF, MBB, MBBI, DL, StackSize,
                        RVFI->getLibCallStackSize());

      // Emit epilogue for shadow call stack.
      emitSCSEpilogue(MF, MBB, MBBI, DL);
      return;
    }
  }

  // Recover callee-saved registers.
  if (NeedsDwarfCFI)
    emitRestoreCFI(getUnmanagedInterruptCSI(MF, CSI, PreferAscendingLS));

  if (RVFI->isPushable(MF) && MBBI != MBB.end() && isPop(MBBI->getOpcode())) {
    // Use available stack adjustment in pop instruction to deallocate stack
    // space. Align the stack size down to a multiple of 16. This is needed for
    // RVE.
    // FIXME: Can we increase the stack size to a multiple of 16 instead?
    uint64_t StackAdj =
        std::min(alignDown(StackSize, 16), static_cast<uint64_t>(48));
    MBBI->getOperand(1).setImm(StackAdj);
    StackSize -= StackAdj;

    if (StackSize != 0)
      deallocateStack(MF, MBB, MBBI, DL, StackSize,
                      /*stack_adj of cm.pop instr*/ RealStackSize - StackSize);

    if (NeedsDwarfCFI) {
      CFIBuilder.setInsertPoint(++MBBI);
      emitRestoreCFI(getPushOrLibCallsSavedInfo(MF, CSI));
      // Update CFA Offset. If this is a QCI interrupt function, there will
      // be a leftover offset which is deallocated by `QC.C.MILEAVERET`,
      // otherwise getQCIInterruptStackSize() will be 0.
      CFIBuilder.buildDefCFAOffset(RVFI->getQCIInterruptStackSize());
    }
  }

  // Deallocate the software-managed stack. Hardware interrupt return
  // instructions deallocate any remaining interrupt entry frame.
  if (StackSize != 0)
    deallocateStack(MF, MBB, MBBI, DL, StackSize,
                    RVFI->getQCIInterruptStackSize() +
                        RVFI->getACLICInterruptStackSize());

  // Emit epilogue for shadow call stack.
  emitSCSEpilogue(MF, MBB, MBBI, DL);

  // SiFive CLIC needs to swap `sf.mscratchcsw` into `sp`
  emitSiFiveCLICStackSwap(MF, MBB, MBBI, DL, MachineInstr::FrameDestroy);
}

static MCRegister getPhysicalGPR(const TargetRegisterInfo &TRI,
                                 MCRegister Reg) {
  if (RISCV::GPRRegClass.contains(Reg))
    return Reg;

  std::array<TargetRegisterClass const *, 2> RegisterClasses = {
      &RISCV::GPRF16RegClass, &RISCV::GPRF32RegClass};
  std::array<unsigned, 2> SubIdx = {RISCV::sub_16, RISCV::sub_32};

  for (auto [RegClass, SubReg] : zip(RegisterClasses, SubIdx)) {
    if (RegClass->contains(Reg)) {
      if (MCRegister Super =
              TRI.getMatchingSuperReg(Reg, SubReg, &RISCV::GPRRegClass))
        return Super;
    }
  }

  llvm::reportFatalInternalError(
      "getPhysicalGPR called with unsupported register");
}

static MCRegister getLargestFPRegisterOrZero(const RISCVSubtarget &STI,
                                             const TargetRegisterInfo &TRI,
                                             MCRegister Reg) {
  if (!STI.hasStdExtF())
    return MCRegister();

  TargetRegisterClass const *LargestFPRegClass = STI.getLargestFPRegClass();
  assert(LargestFPRegClass);

  if (LargestFPRegClass->contains(Reg))
    return Reg;

  std::array<TargetRegisterClass const *, 3> RegisterClasses = {
      &RISCV::FPR16RegClass, &RISCV::FPR32RegClass, &RISCV::FPR64RegClass};
  std::array<unsigned, 3> SubIdx = {RISCV::sub_16, RISCV::sub_32,
                                    RISCV::sub_64};

  for (auto [RegClass, SubReg] : zip(RegisterClasses, SubIdx)) {
    if (RegClass->contains(Reg)) {
      if (MCRegister Super =
              TRI.getMatchingSuperReg(Reg, SubReg, LargestFPRegClass))
        return Super;
    }
  }

  // Reg is bigger than what's currently available for the target, we can ignore
  // it.
  return MCRegister();
}

void RISCVFrameLowering::emitZeroCallUsedRegs(BitVector RegsToZero,
                                              MachineBasicBlock &MBB,
                                              RegScavenger *RS) const {
  // Insertion point.
  MachineBasicBlock::iterator MBBI = MBB.getFirstTerminator();

  // Fake a debug loc.
  DebugLoc DL;
  if (MBBI != MBB.end())
    DL = MBBI->getDebugLoc();

  const MachineFunction &MF = *MBB.getParent();
  const RISCVRegisterInfo &TRI = *STI.getRegisterInfo();
  const RISCVInstrInfo &TII = *STI.getInstrInfo();

  BitVector FinalRegsToZero(TRI.getNumRegs());

  bool HasVRegister = false;

  for (MCRegister Reg : RegsToZero.set_bits()) {
    if (TRI.isGeneralPurposeRegister(MF, Reg)) {
      FinalRegsToZero.set(getPhysicalGPR(TRI, Reg).id());
    } else if (RISCV::GPRPairRegClass.contains(Reg)) {
      FinalRegsToZero.set(
          getPhysicalGPR(TRI, TRI.getSubReg(Reg, RISCV::sub_gpr_even)).id());
      FinalRegsToZero.set(
          getPhysicalGPR(TRI, TRI.getSubReg(Reg, RISCV::sub_gpr_odd)).id());
    } else if (TRI.isFPRegister(Reg)) {
      if (MCRegister MaybeReg = getLargestFPRegisterOrZero(STI, TRI, Reg))
        FinalRegsToZero.set(MaybeReg.id());
    } else if (RISCVRegisterInfo::isRVVRegClass(
                   TRI.getMinimalPhysRegClass(Reg))) {
      if (!STI.hasVInstructions())
        continue;
      HasVRegister = true;

      for (MCRegister SubReg : TRI.subregs_inclusive(Reg)) {
        if (TRI.subregs(SubReg).empty())
          FinalRegsToZero.set(SubReg.id());
      }
    }
  }

  if (HasVRegister) {
    RISCVVType::VLMUL VLMUL = RISCVVType::encodeLMUL(1, /*Fractional=*/false);
    unsigned VTypeImm = RISCVVType::encodeVTYPE(
        VLMUL, /*SEW=*/32, /*TailAgnostic=*/true, /*MaskAgnostic=*/true);

    MCRegister TemporaryReg = RISCV::NoRegister;
    for (MCRegister Reg : FinalRegsToZero.set_bits()) {
      if (TRI.isGeneralPurposeRegister(MF, Reg)) {
        TemporaryReg = Reg;
        break;
      }
    }

    bool SaveTemporaryReg = false;
    if (!TemporaryReg) {
      // Step RS to MBBI to skip terminators like PseudoTAIL, whose RegMask
      // marks caller-saved GPRs clobbered.
      assert(RS && "RegScavenger is required to zero vector registers");
      RS->enterBasicBlockEnd(MBB);
      RS->backward(MBBI);
      TemporaryReg = RS->FindUnusedReg(&RISCV::GPRRegClass);

      if (!TemporaryReg) {
        // No free GPR at MBBI; save and restore one on the stack around
        // VSETVLI.
        const MachineRegisterInfo &MRI = MF.getRegInfo();
        for (MCPhysReg Reg : RISCV::GPRRegClass) {
          if (Reg != RISCV::X0 && Reg != SPReg && !MRI.isReserved(Reg)) {
            TemporaryReg = Reg;
            SaveTemporaryReg = true;
            break;
          }
        }
        if (!TemporaryReg)
          report_fatal_error(
              "No non-reserved GPR available to zero vector registers");
      }
    }

    auto EmitVSetVLI = [&]() {
      BuildMI(MBB, MBBI, DL, TII.get(RISCV::VSETVLI), TemporaryReg)
          .addReg(RISCV::X0)
          .addImm(VTypeImm)
          .addReg(RISCV::VL, RegState::ImplicitDefine)
          .addReg(RISCV::VTYPE, RegState::ImplicitDefine);
    };

    if (SaveTemporaryReg) {
      int64_t SlotSize = alignTo(TRI.getSpillSize(RISCV::GPRRegClass),
                                 getStackAlign().value());
      int64_t BaseCFAOffset =
          MF.getInfo<RISCVMachineFunctionInfo>()->getQCIInterruptStackSize();
      unsigned StoreOpc = STI.is64Bit() ? RISCV::SD : RISCV::SW;
      unsigned LoadOpc = STI.is64Bit() ? RISCV::LD : RISCV::LW;

      TRI.adjustReg(MBB, MBBI, DL, SPReg, SPReg,
                    StackOffset::getFixed(-SlotSize), MachineInstr::NoFlags,
                    getStackAlign());
      if (needsDwarfCFI(MF))
        CFIInstBuilder(MBB, MBBI, MachineInstr::NoFlags)
            .buildDefCFAOffset(SlotSize + BaseCFAOffset);
      BuildMI(MBB, MBBI, DL, TII.get(StoreOpc))
          .addReg(TemporaryReg)
          .addReg(SPReg)
          .addImm(0);
      EmitVSetVLI();
      BuildMI(MBB, MBBI, DL, TII.get(LoadOpc), TemporaryReg)
          .addReg(SPReg)
          .addImm(0);
      TRI.adjustReg(MBB, MBBI, DL, SPReg, SPReg,
                    StackOffset::getFixed(SlotSize), MachineInstr::NoFlags,
                    getStackAlign());
      if (needsDwarfCFI(MF))
        CFIInstBuilder(MBB, MBBI, MachineInstr::NoFlags)
            .buildDefCFAOffset(BaseCFAOffset);
    } else {
      StringRef ZeroCallUsedRegsKind =
          MF.getFunction()
              .getFnAttribute("zero-call-used-regs")
              .getValueAsString();
      if (ZeroCallUsedRegsKind == "used" || ZeroCallUsedRegsKind == "all")
        FinalRegsToZero.set(TemporaryReg.id());

      EmitVSetVLI();
    }
  }

  for (MCRegister Reg : FinalRegsToZero.set_bits())
    TII.buildClearRegister(Reg, MBB, MBBI, DL);
}

StackOffset
RISCVFrameLowering::getFrameIndexReference(const MachineFunction &MF, int FI,
                                           Register &FrameReg) const {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const TargetRegisterInfo *RI = MF.getSubtarget().getRegisterInfo();
  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  // Callee-saved registers should be referenced relative to the stack
  // pointer (positive offset), otherwise use the frame pointer (negative
  // offset).
  const auto &CSI = getUnmanagedCSI(MF, MFI.getCalleeSavedInfo(),
                                    STI.preferAscendingLoadStore());
  int MinCSFI = 0;
  int MaxCSFI = -1;
  StackOffset Offset;
  auto StackID = MFI.getStackID(FI);

  assert((StackID == TargetStackID::Default ||
          StackID == TargetStackID::ScalableVector) &&
         "Unexpected stack ID for the frame object.");
  if (StackID == TargetStackID::Default) {
    assert(getOffsetOfLocalArea() == 0 && "LocalAreaOffset is not 0!");
    Offset = StackOffset::getFixed(MFI.getObjectOffset(FI) +
                                   MFI.getOffsetAdjustment());
  } else if (StackID == TargetStackID::ScalableVector) {
    Offset = StackOffset::getScalable(MFI.getObjectOffset(FI));
  }

  uint64_t FirstSPAdjustAmount = getFirstSPAdjustAmount(MF);

  if (CSI.size()) {
    MinCSFI = std::min(CSI.front().getFrameIdx(), CSI.back().getFrameIdx());
    MaxCSFI = std::max(CSI.front().getFrameIdx(), CSI.back().getFrameIdx());
  }

  auto FIIsCalleeSave = [&](const CalleeSavedInfo &CS) -> bool {
    return FI == CS.getFrameIdx();
  };

  bool IsInterruptCSR = RVFI->isInterruptCSRFrameIndex(FI);
  bool IsInlineRestoredLibcallCSR = llvm::any_of(
      getPushOrLibCallsSavedInfo(MF, MFI.getCalleeSavedInfo()), FIIsCalleeSave);
  if ((FI >= MinCSFI && FI <= MaxCSFI) || IsInterruptCSR ||
      IsInlineRestoredLibcallCSR) {
    FrameReg = SPReg;

    if (FirstSPAdjustAmount)
      Offset += StackOffset::getFixed(FirstSPAdjustAmount);
    else
      Offset += StackOffset::getFixed(getStackSizeWithRVVPadding(MF));
    return Offset;
  }

  // Unlike the scalar callee-saved registers, the vector ones are saved after
  // FP is set up, but before SP is realigned and BP is set up, so they sit
  // above the realignment in the frame layout below.
  if (RI->hasStackRealignment(MF) && StackID == TargetStackID::ScalableVector &&
      MFI.isCalleeSavedObjectIndex(FI)) {
    FrameReg = FPReg;
    int64_t StackAlignmentPadding = getStackSizeWithRVVPadding(MF) -
                                    MFI.getStackSize() - RVFI->getRVVPadding();
    return Offset + StackOffset::getFixed(-StackAlignmentPadding -
                                          RVFI->getCalleeSavedStackSize());
  }

  if (RI->hasStackRealignment(MF) && !MFI.isFixedObjectIndex(FI)) {
    // If the stack was realigned, the frame pointer is set in order to allow
    // SP to be restored, so we need another base register to record the stack
    // after realignment.
    // |--------------------------| --
    // | callee-allocated save    | | <----|
    // | area for register varargs| |      |
    // |--------------------------| <-- FP |
    // | callee-saved registers   | |      |
    // |--------------------------| --     |
    // | RVV callee-saved         | |      |
    // | registers (not counted   | |      |
    // | in MFI.getStackSize())   | |      |
    // |--------------------------| --     |
    // | realignment (the size of | |      |
    // | this area is not counted | |      |
    // | in MFI.getStackSize())   | |      |
    // |--------------------------| --     |-- MFI.getStackSize()
    // | RVV alignment padding    | |      |
    // | (not counted in          | |      |
    // | MFI.getStackSize() but   | |      |
    // | counted in               | |      |
    // | RVFI.getRVVStackSize())  | |      |
    // |--------------------------| --     |
    // | other RVV objects        | |      |
    // | (not counted in          | |      |
    // | MFI.getStackSize())      | |      |
    // |--------------------------| --     |
    // | padding before RVV       | |      |
    // | (not counted in          | |      |
    // | MFI.getStackSize() or in | |      |
    // | RVFI.getRVVStackSize())  | |      |
    // |--------------------------| --     |
    // | scalar local variables   | | <----'
    // |--------------------------| -- <-- BP (if var sized objects present)
    // | VarSize objects          | |
    // |--------------------------| -- <-- SP
    if (hasBP(MF)) {
      FrameReg = RISCVABI::getBPReg();
    } else {
      // VarSize objects must be empty in this case!
      assert(!MFI.hasVarSizedObjects());
      FrameReg = SPReg;
    }
  } else if (!RI->hasStackRealignment(MF)) {
    // Note: Keeping the following as multiple 'if' statements rather than
    // merging to a single expression for readability.
    if (!hasFP(MF)) {
      // No FP available, must use SP.
      FrameReg = SPReg;
    } else {
      FrameReg = FPReg;
      // SP-relative addressing is only valid when SP is stable throughout
      // the function body: no dynamic SP adjustments for outgoing call args,
      // no variable-sized objects, and no RVV scalable stack regions.
      // hasReservedCallFrame() conservatively encompasses all these checks.
      if (hasReservedCallFrame(MF)) {
        // Both FP and SP are candidates.
        // Prefer SP when the SP-relative offset fits in the compressed
        // instruction immediate range.
        int64_t SPOff = Offset.getFixed() + MFI.getStackSize();
        int64_t CLWSPMaxOffset = 252;
        int64_t CLDSPMaxOffset = 504;
        int64_t SPThreshold = STI.is64Bit() ? CLDSPMaxOffset : CLWSPMaxOffset;
        if (SPOff >= 0 && SPOff <= SPThreshold)
          FrameReg = SPReg;
      }
    }
  } else {
    assert(RI->hasStackRealignment(MF) && MFI.isFixedObjectIndex(FI) &&
           "Expected fixed object with stack realignment");
    assert(hasFP(MF) && "Re-aligned stack must have frame pointer");
    FrameReg = FPReg;
  }

  if (FrameReg == FPReg) {
    Offset += StackOffset::getFixed(RVFI->getVarArgsSaveSize());
    // When using FP to access scalable vector objects, we need to minus
    // the frame size.
    //
    // |--------------------------| --
    // | callee-allocated save    | |
    // | area for register varargs| |
    // |--------------------------| | -- <-- FP
    // | callee-saved registers   | |
    // |--------------------------| | MFI.getStackSize()
    // | scalar local variables   | |
    // |--------------------------| -- (Offset of RVV objects is from here.)
    // | RVV objects              |
    // |--------------------------|
    // | VarSize objects          |
    // |--------------------------| <-- SP
    if (StackID == TargetStackID::ScalableVector) {
      assert(!RI->hasStackRealignment(MF) &&
             "Can't index across variable sized realign");
      // We don't expect any extra RVV alignment padding, as the stack size
      // and RVV object sections should be correct aligned in their own
      // right.
      assert(MFI.getStackSize() == getStackSizeWithRVVPadding(MF) &&
             "Inconsistent stack layout");
      Offset -= StackOffset::getFixed(MFI.getStackSize());
    }
    return Offset;
  }

  // This case handles indexing off both SP and BP.
  // If indexing off SP, there must not be any var sized objects
  assert(FrameReg == RISCVABI::getBPReg() || !MFI.hasVarSizedObjects());

  // When using SP to access frame objects, we need to add RVV stack size.
  //
  // |--------------------------| --
  // | callee-allocated save    | | <----|
  // | area for register varargs| |      |
  // |--------------------------| |      | <-- FP
  // | callee-saved registers   | |      |
  // |--------------------------| --     |
  // | RVV alignment padding    | |      |
  // | (not counted in          | |      |
  // | MFI.getStackSize() but   | |      |
  // | counted in               | |      |
  // | RVFI.getRVVStackSize())  | |      |
  // |--------------------------| --     |
  // | RVV objects              | |      |-- MFI.getStackSize()
  // | (not counted in          | |      |
  // | MFI.getStackSize())      | |      |
  // |--------------------------| --     |
  // | padding before RVV       | |      |
  // | (not counted in          | |      |
  // | MFI.getStackSize())      | |      |
  // |--------------------------| --     |
  // | scalar local variables   | | <----'
  // |--------------------------| -- <-- BP (if var sized objects present)
  // | VarSize objects          | |
  // |--------------------------| -- <-- SP
  //
  // The total amount of padding surrounding RVV objects is described by
  // RVV->getRVVPadding() and it can be zero. It allows us to align the RVV
  // objects to the required alignment.
  if (MFI.getStackID(FI) == TargetStackID::Default) {
    if (MFI.isFixedObjectIndex(FI)) {
      assert(!RI->hasStackRealignment(MF) &&
             "Can't index across variable sized realign");
      Offset += StackOffset::get(getStackSizeWithRVVPadding(MF),
                                 RVFI->getRVVStackSize());
    } else {
      Offset += StackOffset::getFixed(MFI.getStackSize());
    }
  } else if (MFI.getStackID(FI) == TargetStackID::ScalableVector) {
    // Ensure the base of the RVV stack is correctly aligned: add on the
    // alignment padding.
    int64_t ScalarLocalVarSize =
        MFI.getStackSize() - RVFI->getCalleeSavedStackSize() -
        RVFI->getVarArgsSaveSize() + RVFI->getRVVPadding();
    Offset += StackOffset::get(ScalarLocalVarSize, RVFI->getRVVStackSize());
  }
  return Offset;
}

static MCRegister getRVVBaseRegister(const RISCVRegisterInfo &TRI,
                                     const Register &Reg) {
  MCRegister BaseReg = TRI.getSubReg(Reg, RISCV::sub_vrm1_0);
  // If it's not a grouped vector register, it doesn't have subregister, so
  // the base register is just itself.
  if (!BaseReg.isValid())
    BaseReg = Reg;
  return BaseReg;
}

// Express the frame base as "CFA + constant" rather than as the frame register
// itself, so DW_OP_fbreg locals stay readable in the epilogue after s0/sp has
// been restored.
TargetFrameLowering::DwarfFrameBase
RISCVFrameLowering::getDwarfFrameBase(const MachineFunction &MF) const {
  const RISCVRegisterInfo *RI = STI.getRegisterInfo();
  Register FrameReg = RI->getFrameRegister(MF);
  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  // Naked functions have no prologue and no CFI to recover the CFA from.
  if (MF.getFunction().hasFnAttribute(Attribute::Naked))
    return DwarfFrameBase{DwarfFrameBase::Register, {FrameReg}};

  DwarfFrameBase FrameBase;
  FrameBase.Kind = DwarfFrameBase::CFA;

  if (hasFP(MF)) {
    // emitPrologue emits ".cfi_def_cfa fp, VarArgsSaveSize", i.e.
    // CFA = fp + VarArgsSaveSize, so fp = CFA - VarArgsSaveSize.
    FrameBase.Location.Offset = -(int64_t)RVFI->getVarArgsSaveSize();
    return FrameBase;
  }

  // Without a frame pointer the frame register is sp. If there is a scalable
  // vector stack area the CFA is "sp + StackSize + vlenb * N", which cannot
  // be expressed as a constant offset from the CFA, so keep the register.
  if (RVFI->getRVVStackSize() != 0)
    return DwarfFrameBase{DwarfFrameBase::Register, {FrameReg}};

  // After the prologue the CFI says CFA = sp + StackSizeWithRVVPadding, so
  // sp = CFA - StackSizeWithRVVPadding.
  FrameBase.Location.Offset = -(int64_t)getStackSizeWithRVVPadding(MF);
  return FrameBase;
}

// Return true if an interrupt handler needs a scratch GPR saved because SP
// adjustments should not spill via the register scavenger.
static bool interruptNeedsScratchGPR(const MachineFunction &MF,
                                     const BitVector &SavedRegs) {
  if (!MF.getFunction().hasFnAttribute("interrupt"))
    return false;

  const MachineRegisterInfo &MRI = MF.getRegInfo();
  bool SavesVectorReg = false;
  for (MCRegister Reg : SavedRegs.set_bits()) {
    // Skip if an unreserved GPR is already saved.
    if (RISCV::GPRRegClass.contains(Reg) && !MRI.isReserved(Reg))
      return false;
    if (RISCV::VRRegClass.contains(Reg))
      SavesVectorReg = true;
  }

  // Saving a vector register requires a vlenb-based SP adjustment.
  if (SavesVectorReg)
    return true;

  // A large frame may need a scratch GPR for SP adjustments. Use the same
  // 11-bit estimate as processFunctionBeforeFrameFinalized.
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  if (!isInt<11>(MFI.estimateStackSize(MF)))
    return true;

  // Scalable vector objects on the stack also need a vlenb-based SP adjustment.
  for (int FI = 0, E = MFI.getObjectIndexEnd(); FI != E; ++FI)
    if (!MFI.isDeadObjectIndex(FI) &&
        MFI.getStackID(FI) == TargetStackID::ScalableVector)
      return true;

  return false;
}

// Push/pop and save/restore libcalls restore a contiguous range. Do not
// undo writes to a fixed register in that range, e.g. s1 when saving s2.
static bool hasReservedRegInSaveRange(const MachineFunction &MF,
                                      const BitVector &SavedRegs) {
  const auto &STI = MF.getSubtarget<RISCVSubtarget>();
  if (!STI.getUserReservedXRegs().any())
    return false;

  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  bool IsPush = RVFI->isPushable(MF);
  if (!IsPush && !RVFI->useSaveRestoreLibCalls(MF))
    return false;

  ArrayRef<MCPhysReg> Regs = FixedCSRFIMap;
  unsigned Count = Regs.size();
  while (Count && !SavedRegs.test(Regs[Count - 1]))
    --Count;

  if (IsPush) {
    // A push that saves s10 must also save s11.
    if (SavedRegs.test(RISCV::X26))
      Count = Regs.size();
  } else {
    // Libcalls share restore sequences for the same aligned frame size.
    // On RVE, libgcc may restore ra, s0 and s1 together.
    unsigned RegSize = STI.getXLen() / 8;
    unsigned GroupSize =
        RISCVABI::isRVE(STI.getTargetABI())
            ? 3
            : STI.getFrameLowering()->getStackAlignment() / RegSize;
    Count = alignTo(Count, GroupSize);
  }

  return llvm::any_of(Regs.take_front(Count), [&](MCPhysReg Reg) {
    return STI.isRegisterReservedByUser(Reg);
  });
}

void RISCVFrameLowering::determineCalleeSaves(MachineFunction &MF,
                                              BitVector &SavedRegs,
                                              RegScavenger *RS) const {
  TargetFrameLowering::determineCalleeSaves(MF, SavedRegs, RS);

  // In TargetFrameLowering::determineCalleeSaves, any vector register is marked
  // as saved if any of its subregister is clobbered, this is not correct in
  // vector registers. We only want the vector register to be marked as saved
  // if all of its subregisters are clobbered.
  // For example:
  // Original behavior: If v24 is marked, v24m2, v24m4, v24m8 are also marked.
  // Correct behavior: v24m2 is marked only if v24 and v25 are marked.
  MachineRegisterInfo &MRI = MF.getRegInfo();
  const MCPhysReg *CSRegs = MRI.getCalleeSavedRegs();
  const RISCVRegisterInfo &TRI = *STI.getRegisterInfo();
  for (unsigned i = 0; CSRegs[i]; ++i) {
    unsigned CSReg = CSRegs[i];
    // Only vector registers need special care.
    if (!RISCV::VRRegClass.contains(getRVVBaseRegister(TRI, CSReg)))
      continue;

    SavedRegs.reset(CSReg);

    auto SubRegs = TRI.subregs(CSReg);
    // Set the register and all its subregisters.
    if (!MRI.def_empty(CSReg) || MRI.getUsedPhysRegsMask().test(CSReg)) {
      SavedRegs.set(CSReg);
      for (unsigned Reg : SubRegs)
        SavedRegs.set(Reg);
    }

  }

  // Unconditionally spill RA and FP only if the function uses a frame
  // pointer.
  if (hasFP(MF)) {
    SavedRegs.set(RAReg);
    SavedRegs.set(FPReg);
  }
  // Mark BP as used if function has dedicated base pointer.
  if (hasBP(MF))
    SavedRegs.set(RISCVABI::getBPReg());

  // Account for SP adjustments before deciding whether X5 can hold a CSR.
  if (interruptNeedsScratchGPR(MF, SavedRegs))
    SavedRegs.set(RISCV::X5);

  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  // Keep the second saved CSR in X5 unless the handler needs X5 elsewhere.
  if (RVFI->isSiFivePreemptibleInterrupt(MF) ||
      RVFI->isACLICPreemptibleInterrupt(MF)) {
    RVFI->setSpillSecondInterruptCSR(SavedRegs.test(RISCV::X5) ||
                                     MRI.isPhysRegUsed(RISCV::X5));
    SavedRegs.set(RISCV::X5);
  }

  if (hasReservedRegInSaveRange(MF, SavedRegs))
    RVFI->forceIndividualGPRSaves();

  // When using cm.push/pop we must save X27 if we save X26.
  if (RVFI->isPushable(MF) && SavedRegs.test(RISCV::X26))
    SavedRegs.set(RISCV::X27);

  // For Zilsd on RV32, append GPRPair registers to the CSR list. This prevents
  // the need to create register sets for each abi which is a lot more complex.
  // Don't use Zilsd for callee-saved coalescing if the required alignment
  // exceeds the stack alignment or when Zcmp/Xqccmp or save/restore libcalls
  // are enabled. Falling back to individual saves must not enable pairing.
  bool UseZilsd = !STI.is64Bit() && STI.hasStdExtZilsd() &&
                  !RVFI->mustSaveGPRsIndividually() &&
                  STI.getZilsdAlign() <= getStackAlign() &&
                  !RVFI->isPushable(MF) && !RVFI->useSaveRestoreLibCalls(MF);
  if (UseZilsd) {
    SmallVector<MCPhysReg, 32> NewCSRs;
    SmallSet<MCPhysReg, 16> CSRSet;
    for (unsigned i = 0; CSRegs[i]; ++i) {
      NewCSRs.push_back(CSRegs[i]);
      CSRSet.insert(CSRegs[i]);
    }

    // Append GPRPair registers for pairs where both sub-registers are in CSR
    // list. Iterate through all GPRPairs and check if both sub-regs are CSRs.
    for (MCPhysReg Pair : RISCV::GPRPairRegClass) {
      // Do not append a pair that's already in the CSR list.
      if (CSRSet.contains(Pair))
        continue;
      MCRegister EvenReg = TRI.getSubReg(Pair, RISCV::sub_gpr_even);
      MCRegister OddReg = TRI.getSubReg(Pair, RISCV::sub_gpr_odd);
      if (CSRSet.contains(EvenReg.id()) && CSRSet.contains(OddReg.id())) {
        NewCSRs.push_back(Pair);
        CSRSet.insert(Pair);
      }
    }

    MRI.setCalleeSavedRegs(NewCSRs);
    CSRegs = MRI.getCalleeSavedRegs();
  }

  // Check if all subregisters are marked for saving. If so, set the super
  // register bit. For GPRPair, only check sub_gpr_even and sub_gpr_odd, not
  // aliases like X8_W or X8_H which are not set in SavedRegs.
  for (unsigned i = 0; CSRegs[i]; ++i) {
    MCRegister CSReg = CSRegs[i];
    bool CombineToSuperReg;
    if (RISCV::GPRPairRegClass.contains(CSReg)) {
      // Shrink wrapping may have already added pairs to the save list.
      if (RVFI->mustSaveGPRsIndividually()) {
        SavedRegs.reset(CSReg);
        continue;
      }
      MCRegister EvenReg = TRI.getSubReg(CSReg, RISCV::sub_gpr_even);
      MCRegister OddReg = TRI.getSubReg(CSReg, RISCV::sub_gpr_odd);
      CombineToSuperReg =
          SavedRegs.test(EvenReg.id()) && SavedRegs.test(OddReg.id());
      // If s0(x8) is used as FP we can't generate load/store pair because it
      // breaks the frame chain.
      if (hasFP(MF) && CSReg == RISCV::X8_X9)
        CombineToSuperReg = false;
      if (RVFI->useQCIInterrupt(MF) &&
          llvm::is_contained(llvm::make_first_range(FixedCSRFIQCIInterruptMap),
                             EvenReg))
        CombineToSuperReg = false;
      // a0-a5 are saved by the ACLIC hardware push.
      if (RVFI->isACLICPushPopInterrupt(MF) &&
          llvm::is_contained(
              llvm::make_first_range(FixedCSRFIACLICInterruptMap), EvenReg))
        CombineToSuperReg = false;
    } else {
      auto SubRegs = TRI.subregs(CSReg);
      CombineToSuperReg =
          !SubRegs.empty() && llvm::all_of(SubRegs, [&](unsigned Reg) {
            return SavedRegs.test(Reg);
          });
    }

    if (CombineToSuperReg)
      SavedRegs.set(CSReg);
  }

  // Preemptible interrupt handlers need additional frame entries.
  createPreemptibleInterruptFrameEntries(MF, *RVFI);
}

// An estimate of the number of instructions RISCVRegisterInfo::adjustReg emits
// to add NumVReg * vlenb to a register.
static unsigned getScalableOffsetCost(const RISCVSubtarget &ST,
                                      uint64_t NumVReg) {
  if (NumVReg == 0)
    return 0;
  // With a known VLEN the offset is a constant, added with the fixed offset.
  if (ST.getRealVLen())
    return 1;
  // Read vlenb and add, plus the multiplication by NumVReg below.
  unsigned Cost = 2;
  int Shift;
  if (isPowerOf2_64(NumVReg)) {
    // slli, unless NumVReg is 1.
    Cost += NumVReg != 1;
  } else if (ST.hasStdExtZba() && isShifted359(NumVReg, Shift)) {
    // sh1add, sh2add or sh3add, after an slli if shifted.
    Cost += 1 + (Shift != 0);
  } else if (isPowerOf2_64(NumVReg - 1) || isPowerOf2_64(NumVReg + 1)) {
    // slli, then add or sub.
    Cost += 2;
  } else if (ST.hasStdExtZmmul()) {
    // li and mul. li takes lui and addi above 12 bits.
    Cost += isInt<12>(NumVReg) ? 2 : 3;
  } else {
    // An slli and an add for each set bit, without the slli for bit 0.
    Cost += 2 * llvm::popcount(NumVReg) - (NumVReg & 1);
  }
  return Cost;
}

static Align getRVVObjectAlign(const MachineFrameInfo &MFI, int FI) {
  return std::max(Align(RISCV::RVVBytesPerBlock), MFI.getObjectAlign(FI));
}

// If the data type is the fractional vector type, reserve one vector register
// for it.
static int64_t getRVVObjectSize(const MachineFrameInfo &MFI, int FI) {
  return std::max<int64_t>(MFI.getObjectSize(FI), RISCV::RVVBytesPerBlock);
}

// The callee saved objects stay at the top of the RVV area.
static SmallVector<int, 8> getRVVAllocationOrder(ArrayRef<int> CalleeSaved,
                                                 ArrayRef<int> Locals,
                                                 bool FromTop) {
  SmallVector<int, 8> Order;
  if (FromTop)
    append_range(Order, CalleeSaved);
  append_range(Order, Locals);
  if (!FromTop)
    append_range(Order, llvm::reverse(CalleeSaved));
  return Order;
}

// Lay out Objects in order, starting from the base of the RVV area, and call
// Visit with each object and its distance from the base. Returns the size of
// the area.
static int64_t layoutRVVObjects(const MachineFrameInfo &MFI,
                                ArrayRef<int> Objects, bool FromTop,
                                function_ref<void(int, int64_t)> Visit) {
  int64_t Offset = 0;
  for (int FI : Objects) {
    Align Alignment = getRVVObjectAlign(MFI, FI);
    int64_t Size = getRVVObjectSize(MFI, FI);
    if (FromTop) {
      Offset = alignTo(Offset + Size, Alignment);
      Visit(FI, Offset);
    } else {
      Offset = alignTo(Offset, Alignment);
      Visit(FI, Offset);
      Offset += Size;
    }
  }
  return Offset;
}

namespace {
enum class RVVLocalOrder { LargestFirst, MostUsedFirst, SmallestFirst };
} // namespace

static void sortRVVLocals(SmallVectorImpl<int> &Locals, RVVLocalOrder Order,
                          const MachineFrameInfo &MFI,
                          ArrayRef<unsigned> NumUses, bool FromTop) {
  auto Key = [&](int FI) {
    Align Alignment = getRVVObjectAlign(MFI, FI);
    int64_t Size = getRVVObjectSize(MFI, FI), Uses = NumUses[FI];
    switch (Order) {
    case RVVLocalOrder::LargestFirst:
      return std::tuple(Alignment, Size, Uses);
    case RVVLocalOrder::MostUsedFirst:
      return std::tuple(Alignment, Uses, Size);
    case RVVLocalOrder::SmallestFirst:
      return std::tuple(Alignment, -Size, Uses);
    }
    llvm_unreachable("Unknown RVV local order");
  };
  // Most aligned first, which needs the least padding.
  llvm::sort(Locals, [&](int A, int B) {
    auto KeyA = Key(A), KeyB = Key(B);
    if (KeyA != KeyB)
      return KeyA > KeyB;
    return FromTop ? A < B : A > B;
  });
}

// Of a few orders of the RVV locals, return the one that spends the fewest
// instructions on K * vlenb over all uses of the objects.
static SmallVector<int, 8> orderRVVLocals(const MachineFunction &MF,
                                          ArrayRef<int> CalleeSaved,
                                          ArrayRef<int> Locals, bool FromTop) {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const auto &ST = MF.getSubtarget<RISCVSubtarget>();
  SmallVector<unsigned, 16> NumUses(MFI.getObjectIndexEnd(), 0);
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB) {
      if (MI.isDebugInstr())
        continue;
      for (const MachineOperand &MO : MI.operands())
        if (MO.isFI() && MO.getIndex() >= 0)
          ++NumUses[MO.getIndex()];
    }

  SmallVector<int, 8> Best;
  uint64_t BestCost = 0;
  for (RVVLocalOrder Order :
       {RVVLocalOrder::LargestFirst, RVVLocalOrder::MostUsedFirst,
        RVVLocalOrder::SmallestFirst}) {
    SmallVector<int, 8> Sorted(Locals);
    sortRVVLocals(Sorted, Order, MFI, NumUses, FromTop);
    uint64_t Cost = 0;
    layoutRVVObjects(MFI, getRVVAllocationOrder(CalleeSaved, Sorted, FromTop),
                     FromTop, [&](int FI, int64_t Distance) {
                       Cost += uint64_t(NumUses[FI]) *
                               getScalableOffsetCost(
                                   ST, Distance / RISCV::RVVBytesPerBlock);
                     });
    if (Best.empty() || Cost < BestCost) {
      BestCost = Cost;
      Best = std::move(Sorted);
    }
  }
  return Best;
}

// Assign offsets to the RVV stack objects. They are laid out starting from the
// end of the RVV area their base register points at, each at a multiple of its
// alignment from there, which keeps them aligned for any VLEN.
std::pair<int64_t, Align>
RISCVFrameLowering::assignRVVStackObjectOffsets(MachineFunction &MF) const {
  MachineFrameInfo &MFI = MF.getFrameInfo();
  auto pushRVVObjects = [&](SmallVectorImpl<int> &Objects, int FIBegin,
                            int FIEnd) {
    for (int I = FIBegin, E = FIEnd; I != E; ++I) {
      unsigned StackID = MFI.getStackID(I);
      if (StackID != TargetStackID::ScalableVector)
        continue;
      if (MFI.isDeadObjectIndex(I))
        continue;

      Objects.push_back(I);
    }
  };

  // Create buffers of RVV objects to allocate. RVV callee saved objects stay at
  // the top, only the others are sorted.
  SmallVector<int, 8> CalleeSaved, Locals;
  std::vector<CalleeSavedInfo> &CSI = MF.getFrameInfo().getCalleeSavedInfo();
  const auto &RVVCSI = getRVVCalleeSavedInfo(MF, CSI);
  if (!RVVCSI.empty())
    pushRVVObjects(CalleeSaved, RVVCSI[0].getFrameIdx(),
                   RVVCSI[RVVCSI.size() - 1].getFrameIdx() + 1);
  pushRVVObjects(Locals, 0, MFI.getObjectIndexEnd() - RVVCSI.size());

  // The minimum alignment is 16 bytes.
  Align RVVStackAlign(16);
  const auto &ST = MF.getSubtarget<RISCVSubtarget>();

  if (!ST.hasVInstructions()) {
    assert(CalleeSaved.empty() && Locals.empty() &&
           "Can't allocate scalable-vector objects without V instructions");
    return std::make_pair(0, RVVStackAlign);
  }

  // Update the maximum alignment of the RVV stack section.
  for (int FI : concat<const int>(CalleeSaved, Locals))
    RVVStackAlign = std::max(RVVStackAlign, getRVVObjectAlign(MFI, FI));

  // Ensure the entire stack is aligned to at least the RVV requirement: some
  // scalable-vector object alignments are not considered by the
  // target-independent code. This can change hasStackRealignment below.
  MFI.ensureMaxAlignment(RVVStackAlign);
  // RVV objects are addressed from above the area (FP) or from below it (SP
  // or BP), see getFrameIndexReference. In a realigned frame the callee saved
  // ones are still addressed from FP, but they need no extra alignment.
  const TargetRegisterInfo *RI = ST.getRegisterInfo();
  bool FromTop = hasFP(MF) && !RI->hasStackRealignment(MF);

  if (Locals.size() > 1)
    Locals = orderRVVLocals(MF, CalleeSaved, Locals, FromTop);

  // Allocate all RVV locals and spills
  SmallVector<int, 8> ObjectsToAllocate =
      getRVVAllocationOrder(CalleeSaved, Locals, FromTop);
  int64_t StackSize = layoutRVVObjects(
      MFI, ObjectsToAllocate, FromTop, [&](int FI, int64_t Distance) {
        MFI.setObjectOffset(FI, FromTop ? -Distance : Distance);
      });

  // Ensure the alignment of the RVV stack, padding the end far from the base.
  // Stack size and offsets are multiples of vscale, stack alignment is in
  // bytes, we can divide stack alignment by minimum vscale to get a maximum
  // stack alignment multiple of vscale.
  auto VScale =
      std::max<uint64_t>(ST.getRealMinVLen() / RISCV::RVVBitsPerBlock, 1);
  if (auto RVVStackAlignVScale = RVVStackAlign.value() / VScale)
    StackSize = alignTo(StackSize, RVVStackAlignVScale);

  // Object offsets are relative to the top of the RVV area.
  if (!FromTop)
    for (int FI : ObjectsToAllocate)
      MFI.setObjectOffset(FI, MFI.getObjectOffset(FI) - StackSize);

#ifndef NDEBUG
  SmallVector<std::pair<int64_t, int64_t>, 8> Ranges;
  for (int FI : ObjectsToAllocate) {
    int64_t Begin = MFI.getObjectOffset(FI);
    int64_t End = Begin + getRVVObjectSize(MFI, FI);
    assert(Begin >= -StackSize && End <= 0 &&
           "RVV object outside of the RVV area");
    int64_t FromBase = FromTop ? -Begin : Begin + StackSize;
    assert(isAligned(getRVVObjectAlign(MFI, FI), FromBase) &&
           "Misaligned RVV object");
    Ranges.emplace_back(Begin, End);
  }
  llvm::sort(Ranges);
  for (unsigned I = 1, E = Ranges.size(); I < E; ++I)
    assert(Ranges[I - 1].second <= Ranges[I].first &&
           "Overlapping RVV objects");
#endif

  return std::make_pair(StackSize, RVVStackAlign);
}

static unsigned getScavSlotsNumForRVV(MachineFunction &MF) {
  // For RVV spill, scalable stack offsets computing requires up to two scratch
  // registers
  static constexpr unsigned ScavSlotsNumRVVSpillScalableObject = 2;

  // For RVV spill, non-scalable stack offsets computing requires up to one
  // scratch register.
  static constexpr unsigned ScavSlotsNumRVVSpillNonScalableObject = 1;

  // ADDI instruction's destination register can be used for computing
  // offsets. So Scalable stack offsets require up to one scratch register.
  static constexpr unsigned ScavSlotsADDIScalableObject = 1;

  static constexpr unsigned MaxScavSlotsNumKnown =
      std::max({ScavSlotsADDIScalableObject, ScavSlotsNumRVVSpillScalableObject,
                ScavSlotsNumRVVSpillNonScalableObject});

  unsigned MaxScavSlotsNum = 0;
  if (!MF.getSubtarget<RISCVSubtarget>().hasVInstructions())
    return false;
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB) {
      bool IsRVVSpill = RISCV::isRVVSpill(MI);
      for (auto &MO : MI.operands()) {
        if (!MO.isFI())
          continue;
        bool IsScalableVectorID = MF.getFrameInfo().getStackID(MO.getIndex()) ==
                                  TargetStackID::ScalableVector;
        if (IsRVVSpill) {
          MaxScavSlotsNum = std::max(
              MaxScavSlotsNum, IsScalableVectorID
                                   ? ScavSlotsNumRVVSpillScalableObject
                                   : ScavSlotsNumRVVSpillNonScalableObject);
        } else if (MI.getOpcode() == RISCV::ADDI && IsScalableVectorID) {
          MaxScavSlotsNum =
              std::max(MaxScavSlotsNum, ScavSlotsADDIScalableObject);
        }
      }
      if (MaxScavSlotsNum == MaxScavSlotsNumKnown)
        return MaxScavSlotsNumKnown;
    }
  return MaxScavSlotsNum;
}

static bool hasRVVFrameObject(const MachineFunction &MF) {
  // Originally, the function will scan all the stack objects to check whether
  // if there is any scalable vector object on the stack or not. However, it
  // causes errors in the register allocator. In issue 53016, it returns false
  // before RA because there is no RVV stack objects. After RA, it returns true
  // because there are spilling slots for RVV values during RA. It will not
  // reserve BP during register allocation and generate BP access in the PEI
  // pass due to the inconsistent behavior of the function.
  //
  // The function is changed to use hasVInstructions() as the return value. It
  // is not precise, but it can make the register allocation correct.
  //
  // FIXME: Find a better way to make the decision or revisit the solution in
  // D103622.
  //
  // Refer to https://github.com/llvm/llvm-project/issues/53016.
  return MF.getSubtarget<RISCVSubtarget>().hasVInstructions();
}

static unsigned estimateFunctionSizeInBytes(const MachineFunction &MF,
                                            const RISCVInstrInfo &TII) {
  unsigned FnSize = 0;
  for (auto &MBB : MF) {
    for (auto &MI : MBB) {
      // Far branches over 20-bit offset will be relaxed in branch relaxation
      // pass. In the worst case, conditional branches will be relaxed into
      // the following instruction sequence. Unconditional branches are
      // relaxed in the same way, with the exception that there is no first
      // branch instruction.
      //
      //        foo
      //        bne     t5, t6, .rev_cond # `TII->getInstSizeInBytes(MI)` bytes
      //        sd      s11, 0(sp)        # 4 bytes, or 2 bytes with Zca
      //        jump    .restore, s11     # 8 bytes
      // .rev_cond
      //        bar
      //        j       .dest_bb          # 4 bytes, or 2 bytes with Zca
      // .restore:
      //        ld      s11, 0(sp)        # 4 bytes, or 2 bytes with Zca
      // .dest:
      //        baz
      if (MI.isConditionalBranch())
        FnSize += TII.getInstSizeInBytes(MI);
      if (MI.isConditionalBranch() || MI.isUnconditionalBranch()) {
        if (MF.getSubtarget<RISCVSubtarget>().hasStdExtZca())
          FnSize += 2 + 8 + 2 + 2;
        else
          FnSize += 4 + 8 + 4 + 4;
        continue;
      }

      FnSize += TII.getInstSizeInBytes(MI);
    }
  }
  return FnSize;
}

void RISCVFrameLowering::processFunctionBeforeFrameFinalized(
    MachineFunction &MF, RegScavenger *RS) const {
  const RISCVRegisterInfo *RegInfo =
      MF.getSubtarget<RISCVSubtarget>().getRegisterInfo();
  const RISCVInstrInfo *TII = MF.getSubtarget<RISCVSubtarget>().getInstrInfo();
  MachineFrameInfo &MFI = MF.getFrameInfo();
  const TargetRegisterClass *RC = &RISCV::GPRRegClass;
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  int64_t RVVStackSize;
  Align RVVStackAlign;
  std::tie(RVVStackSize, RVVStackAlign) = assignRVVStackObjectOffsets(MF);

  RVFI->setRVVStackSize(RVVStackSize);
  RVFI->setRVVStackAlign(RVVStackAlign);

  unsigned ScavSlotsNum = 0;

  // estimateStackSize has been observed to under-estimate the final stack
  // size, so give ourselves wiggle-room by checking for stack size
  // representable an 11-bit signed field rather than 12-bits.
  if (!isInt<11>(MFI.estimateStackSize(MF)))
    ScavSlotsNum = 1;

  // Far branches over 20-bit offset require a spill slot for scratch register.
  bool IsLargeFunction = !isInt<20>(estimateFunctionSizeInBytes(MF, *TII));
  if (IsLargeFunction)
    ScavSlotsNum = std::max(ScavSlotsNum, 1u);

  // RVV loads & stores have no capacity to hold the immediate address offsets
  // so we must always reserve an emergency spill slot if the MachineFunction
  // contains any RVV spills.
  ScavSlotsNum = std::max(ScavSlotsNum, getScavSlotsNumForRVV(MF));

  for (unsigned I = 0; I < ScavSlotsNum; I++) {
    int FI = MFI.CreateSpillStackObject(RegInfo->getSpillSize(*RC),
                                        RegInfo->getSpillAlign(*RC));
    RS->addScavengingFrameIndex(FI);

    if (IsLargeFunction && RVFI->getBranchRelaxationScratchFrameIndex() == -1)
      RVFI->setBranchRelaxationScratchFrameIndex(FI);
  }

  unsigned Size = RVFI->getReservedSpillsSize();
  for (const auto &Info : MFI.getCalleeSavedInfo()) {
    int FrameIdx = Info.getFrameIdx();
    if (FrameIdx < 0 || MFI.getStackID(FrameIdx) != TargetStackID::Default)
      continue;

    Size += MFI.getObjectSize(FrameIdx);
  }
  RVFI->setCalleeSavedStackSize(Size);
}

// Not preserve stack space within prologue for outgoing variables when the
// function contains variable size objects or there are vector objects accessed
// by the frame pointer.
// Let eliminateCallFramePseudoInstr preserve stack space for it.
bool RISCVFrameLowering::hasReservedCallFrame(const MachineFunction &MF) const {
  return !MF.getFrameInfo().hasVarSizedObjects() &&
         !(hasFP(MF) && hasRVVFrameObject(MF));
}

// Eliminate ADJCALLSTACKDOWN, ADJCALLSTACKUP pseudo instructions.
MachineBasicBlock::iterator RISCVFrameLowering::eliminateCallFramePseudoInstr(
    MachineFunction &MF, MachineBasicBlock &MBB,
    MachineBasicBlock::iterator MI) const {
  DebugLoc DL = MI->getDebugLoc();

  if (!hasReservedCallFrame(MF)) {
    // If space has not been reserved for a call frame, ADJCALLSTACKDOWN and
    // ADJCALLSTACKUP must be converted to instructions manipulating the stack
    // pointer. This is necessary when there is a variable length stack
    // allocation (e.g. alloca), which means it's not possible to allocate
    // space for outgoing arguments from within the function prologue.
    int64_t Amount = MI->getOperand(0).getImm();

    if (Amount != 0) {
      // Ensure the stack remains aligned after adjustment.
      Amount = alignSPAdjust(Amount);

      if (MI->getOpcode() == RISCV::ADJCALLSTACKDOWN)
        Amount = -Amount;

      const RISCVTargetLowering *TLI =
          MF.getSubtarget<RISCVSubtarget>().getTargetLowering();
      int64_t ProbeSize = TLI->getStackProbeSize(MF);
      if (TLI->hasInlineStackProbe(MF) &&
          -Amount > StackProbeMaxUnprobedStack) {
        // When stack probing is enabled, the decrement of SP may need to be
        // probed. We only need to do this if the call frame is larger than
        // what may be left unprobed at the call, as SP has been probed at
        // this point, either by the prologue or by the most recent dynamic
        // allocation. We can handle both the decrement and the probing in
        // allocateStack.
        allocateStack(MBB, MI, MF, -Amount, -Amount,
                      needsDwarfCFI(MF) && !hasFP(MF),
                      /*NeedProbe=*/true, ProbeSize, /*FollowupSize=*/0,
                      /*SpillsToSP=*/false, MachineInstr::NoFlags);
        inlineStackProbe(MF, MBB);
      } else {
        const RISCVRegisterInfo &RI = *STI.getRegisterInfo();
        RI.adjustReg(MBB, MI, DL, SPReg, SPReg, StackOffset::getFixed(Amount),
                     MachineInstr::NoFlags, getStackAlign());
      }
    }
  }

  return MBB.erase(MI);
}

// We would like to split the SP adjustment to reduce prologue/epilogue
// as following instructions. In this way, the offset of the callee saved
// register could fit in a single store. Supposed that the first sp adjust
// amount is 2032.
//   add     sp,sp,-2032
//   sw      ra,2028(sp)
//   sw      s0,2024(sp)
//   sw      s1,2020(sp)
//   sw      s3,2012(sp)
//   sw      s4,2008(sp)
//   add     sp,sp,-64
uint64_t
RISCVFrameLowering::getFirstSPAdjustAmount(const MachineFunction &MF) const {
  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const std::vector<CalleeSavedInfo> &CSI = MFI.getCalleeSavedInfo();
  uint64_t StackSize = getStackSizeWithRVVPadding(MF);

  // Disable SplitSPAdjust if save-restore libcall, push/pop or QCI interrupts
  // are used. The callee-saved registers will be pushed by the save-restore
  // libcalls, so we don't have to split the SP adjustment in this case.
  //
  // ACLIC push-pop interrupts deliberately allow the split: Smip/Ssip
  // only save a0-a5, so the remaining callee-saved registers are spilled in
  // software.
  if (RVFI->getLibCallStackSize() || RVFI->getRVPushStackSize() ||
      RVFI->getQCIInterruptStackSize())
    return 0;

  // Return the FirstSPAdjustAmount if the StackSize can not fit in a signed
  // 12-bit and there exists a callee-saved register needing to be pushed.
  if (!isInt<12>(StackSize) &&
      (CSI.size() > getACLICSavedInfo(MF, CSI).size())) {
    // FirstSPAdjustAmount is chosen at most as (2048 - StackAlign) because
    // 2048 will cause sp = sp + 2048 in the epilogue to be split into multiple
    // instructions. Offsets smaller than 2048 can fit in a single load/store
    // instruction, and we have to stick with the stack alignment. 2048 has
    // 16-byte alignment. The stack alignment for RV32 and RV64 is 16 and for
    // RV32E it is 4. So (2048 - StackAlign) will satisfy the stack alignment.
    const uint64_t StackAlign = getStackAlign().value();

    // Amount of (2048 - StackAlign) will prevent callee saved and restored
    // instructions be compressed, so try to adjust the amount to the largest
    // offset that stack compression instructions accept when target supports
    // compression instructions.
    if (STI.hasStdExtZca()) {
      // The compression extensions may support the following instructions:
      // riscv32: c.lwsp rd, offset[7:2] => 2^(6 + 2)
      //          c.swsp rs2, offset[7:2] => 2^(6 + 2)
      //          c.flwsp rd, offset[7:2] => 2^(6 + 2)
      //          c.fswsp rs2, offset[7:2] => 2^(6 + 2)
      // riscv64: c.ldsp rd, offset[8:3] => 2^(6 + 3)
      //          c.sdsp rs2, offset[8:3] => 2^(6 + 3)
      //          c.fldsp rd, offset[8:3] => 2^(6 + 3)
      //          c.fsdsp rs2, offset[8:3] => 2^(6 + 3)
      const uint64_t RVCompressLen = STI.getXLen() * 8;
      // Compared with amount (2048 - StackAlign), StackSize needs to
      // satisfy the following conditions to avoid using more instructions
      // to adjust the sp after adjusting the amount, such as
      // StackSize meets the condition (StackSize <= 2048 + RVCompressLen),
      // case1: Amount is 2048 - StackAlign: use addi + addi to adjust sp.
      // case2: Amount is RVCompressLen: use addi + addi to adjust sp.
      auto CanCompress = [&](uint64_t CompressLen) -> bool {
        if (StackSize <= 2047 + CompressLen ||
            (StackSize > 2048 * 2 - StackAlign &&
             StackSize <= 2047 * 2 + CompressLen) ||
            StackSize > 2048 * 3 - StackAlign)
          return true;

        return false;
      };
      // In the epilogue, addi sp, sp, 496 is used to recover the sp and it
      // can be compressed(C.ADDI16SP, offset can be [-512, 496]), but
      // addi sp, sp, 512 can not be compressed. So try to use 496 first.
      const uint64_t ADDI16SPCompressLen = 496;
      if (STI.is64Bit() && CanCompress(ADDI16SPCompressLen))
        return ADDI16SPCompressLen;
      if (CanCompress(RVCompressLen))
        return RVCompressLen;
    }
    return 2048 - StackAlign;
  }
  return 0;
}

bool RISCVFrameLowering::assignCalleeSavedSpillSlots(
    MachineFunction &MF, const TargetRegisterInfo *TRI,
    std::vector<CalleeSavedInfo> &CSI) const {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  MachineFrameInfo &MFI = MF.getFrameInfo();
  const TargetRegisterInfo *RegInfo = MF.getSubtarget().getRegisterInfo();

  if (RVFI->isACLICPushPopInterrupt(MF)) {
    uint64_t PushAmount = getACLICInterruptPushAmount(MF);
    RVFI->setACLICInterruptStackSize(PushAmount);
    MFI.CreateFixedSpillStackObject(PushAmount,
                                    -static_cast<int64_t>(PushAmount));
  }

  // Preemptible Interrupts have additional Callee-save Frame Indexes,
  // not tracked by `CSI`.
  for (int FI : RVFI->getInterruptCSRFrameIndexes())
    MFI.setIsCalleeSavedObjectIndex(FI, true);

  // Early exit if no callee saved registers are modified!
  if (CSI.empty())
    return true;

  if (RVFI->useQCIInterrupt(MF)) {
    RVFI->setQCIInterruptStackSize(QCIInterruptPushAmount);
  }

  if (RVFI->isPushable(MF)) {
    // Determine how many GPRs we need to push and save it to RVFI.
    unsigned PushedRegNum = getNumPushPopRegs(CSI);

    // `QC.C.MIENTER(.NEST)` will save `ra` and `s0`, so we should only push if
    // we want to push more than 2 registers. Otherwise, we should push if we
    // want to push more than 0 registers.
    unsigned OnlyPushIfMoreThan = RVFI->useQCIInterrupt(MF) ? 2 : 0;
    if (PushedRegNum > OnlyPushIfMoreThan) {
      RVFI->setRVPushRegs(PushedRegNum);
      RVFI->setRVPushStackSize(alignTo((STI.getXLen() / 8) * PushedRegNum, 16));
    }
  }

  for (auto &CS : CSI) {
    MCRegister Reg = CS.getReg();
    const TargetRegisterClass *RC = RegInfo->getMinimalPhysRegClass(Reg);
    unsigned Size = RegInfo->getSpillSize(*RC);

    if (RVFI->useQCIInterrupt(MF)) {
      const auto *FFI = llvm::find_if(FixedCSRFIQCIInterruptMap, [&](auto P) {
        return P.first == CS.getReg();
      });
      if (FFI != std::end(FixedCSRFIQCIInterruptMap)) {
        int64_t Offset = FFI->second * (int64_t)Size;

        int FrameIdx = MFI.CreateFixedSpillStackObject(Size, Offset);
        assert(FrameIdx < 0);
        CS.setFrameIdx(FrameIdx);
        continue;
      }
    }

    if (RVFI->isACLICPushPopInterrupt(MF)) {
      const auto *FFI = llvm::find_if(FixedCSRFIACLICInterruptMap, [&](auto P) {
        return P.first == CS.getReg();
      });
      if (FFI != std::end(FixedCSRFIACLICInterruptMap)) {
        int64_t Offset = FFI->second * (int64_t)Size;

        int FrameIdx = MFI.CreateFixedSpillStackObject(Size, Offset);
        assert(FrameIdx < 0);
        CS.setFrameIdx(FrameIdx);
        continue;
      }
    }

    if (RVFI->useSaveRestoreLibCalls(MF) || RVFI->isPushable(MF)) {
      const auto *FII = llvm::find_if(
          FixedCSRFIMap, [&](MCPhysReg P) { return P == CS.getReg(); });
      unsigned RegNum = std::distance(std::begin(FixedCSRFIMap), FII);

      if (FII != std::end(FixedCSRFIMap)) {
        int64_t Offset;
        if (RVFI->getPushPopKind(MF) ==
            RISCVMachineFunctionInfo::PushPopKind::StdExtZcmp)
          Offset = -int64_t(RVFI->getRVPushRegs() - RegNum) * Size;
        else
          Offset = -int64_t(RegNum + 1) * Size;

        if (RVFI->useQCIInterrupt(MF))
          Offset -= QCIInterruptPushAmount;

        int FrameIdx = MFI.CreateFixedSpillStackObject(Size, Offset);
        assert(FrameIdx < 0);
        CS.setFrameIdx(FrameIdx);
        continue;
      }
    }

    // For GPRPair registers, use 8-byte slots with required alignment by zilsd.
    if (!STI.is64Bit() && STI.hasStdExtZilsd() &&
        RISCV::GPRPairRegClass.contains(Reg)) {
      Align PairAlign = STI.getZilsdAlign();
      int FrameIdx = MFI.CreateStackObject(8, PairAlign, true);
      MFI.setIsCalleeSavedObjectIndex(FrameIdx, true);
      CS.setFrameIdx(FrameIdx);
      continue;
    }

    // Not a fixed slot.
    Align Alignment = RegInfo->getSpillAlign(*RC);
    // We may not be able to satisfy the desired alignment specification of
    // the TargetRegisterClass if the stack alignment is smaller. Use the
    // min.
    Alignment = std::min(Alignment, getStackAlign());
    int FrameIdx = MFI.CreateStackObject(Size, Alignment, true);
    MFI.setIsCalleeSavedObjectIndex(FrameIdx, true);
    CS.setFrameIdx(FrameIdx);
    if (RISCVRegisterInfo::isRVVRegClass(RC))
      MFI.setStackID(FrameIdx, TargetStackID::ScalableVector);
  }

  if (RVFI->useQCIInterrupt(MF)) {
    // Allocate a fixed object that covers the entire QCI stack allocation,
    // because there are gaps which are reserved for future use.
    MFI.CreateFixedSpillStackObject(
        QCIInterruptPushAmount, -static_cast<int64_t>(QCIInterruptPushAmount));
  }

  if (RVFI->isPushable(MF)) {
    int64_t QCIOffset = RVFI->useQCIInterrupt(MF) ? QCIInterruptPushAmount : 0;
    // Allocate a fixed object that covers the full push.
    if (int64_t PushSize = RVFI->getRVPushStackSize())
      MFI.CreateFixedSpillStackObject(PushSize, -PushSize - QCIOffset);
  } else if (int LibCallRegs = getLibCallID(MF, CSI) + 1) {
    // If libcalls are used to spill and restore callee-saved registers, the
    // frame has two sections; the opaque section managed by the libcalls, and
    // the section managed by MachineFrameInfo which can also hold callee saved
    // registers in fixed stack slots, both of which have negative frame
    // indices. This gets even more complicated when incoming arguments are
    // passed via the stack, as these too have negative frame indices. An
    // example is detailed below:
    //
    //  | incoming arg | <- FI[-3]
    //  | libcallspill |
    //  | calleespill  | <- FI[-2]
    //  | calleespill  | <- FI[-1]
    //  | this_frame   | <- FI[0]
    //
    // For negative frame indices, the offset from the frame pointer will differ
    // depending on which of these groups the frame index applies to.
    // The following calculates the correct offset knowing the number of callee
    // saved registers spilt by the two methods.
    unsigned LibCallFrameSize =
        alignTo((STI.getXLen() / 8) * LibCallRegs, getStackAlign());
    RVFI->setLibCallStackSize(LibCallFrameSize);
    // Allocate a fixed object that covers the entire libcall area.
    MFI.CreateFixedSpillStackObject(LibCallFrameSize,
                                    -static_cast<int64_t>(LibCallFrameSize));
  }

  return true;
}

bool RISCVFrameLowering::spillCalleeSavedRegisters(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MI,
    ArrayRef<CalleeSavedInfo> CSI, const TargetRegisterInfo *TRI) const {
  if (CSI.empty())
    return true;

  MachineFunction *MF = MBB.getParent();
  const TargetInstrInfo &TII = *MF->getSubtarget().getInstrInfo();
  DebugLoc DL;
  if (MI != MBB.end() && !MI->isDebugInstr())
    DL = MI->getDebugLoc();

  RISCVMachineFunctionInfo *RVFI = MF->getInfo<RISCVMachineFunctionInfo>();
  if (RVFI->useQCIInterrupt(*MF)) {
    // Emit QC.C.MIENTER(.NEST)
    BuildMI(
        MBB, MI, DL,
        TII.get(RVFI->getInterruptStackKind(*MF) ==
                        RISCVMachineFunctionInfo::InterruptStackKind::QCINest
                    ? RISCV::QC_C_MIENTER_NEST
                    : RISCV::QC_C_MIENTER))
        .setMIFlag(MachineInstr::FrameSetup);

    for (auto [Reg, _Offset] : FixedCSRFIQCIInterruptMap)
      MBB.addLiveIn(Reg);
  }

  if (RVFI->isPushable(*MF)) {
    // Emit CM.PUSH with base StackAdj & evaluate Push stack
    unsigned PushedRegNum = RVFI->getRVPushRegs();
    if (PushedRegNum > 0) {
      // Use encoded number to represent registers to spill.
      unsigned Opcode = getPushOpcode(
          RVFI->getPushPopKind(*MF), hasFP(*MF) && !RVFI->useQCIInterrupt(*MF));
      unsigned RegEnc = RISCVZC::encodeRegListNumRegs(PushedRegNum);
      MachineInstrBuilder PushBuilder =
          BuildMI(MBB, MI, DL, TII.get(Opcode))
              .setMIFlag(MachineInstr::FrameSetup);
      PushBuilder.addImm(RegEnc);
      PushBuilder.addImm(0);

      for (unsigned i = 0; i < PushedRegNum; i++)
        PushBuilder.addUse(FixedCSRFIMap[i], RegState::Implicit);
    }
  } else if (const char *SpillLibCall = getSpillLibCallName(*MF, CSI)) {
    // Add spill libcall via non-callee-saved register t0.
    MachineInstrBuilder NewMI =
        BuildMI(MBB, MI, DL, TII.get(RISCV::PseudoCALLReg), RISCV::X5)
            .addExternalSymbol(SpillLibCall, RISCVII::MO_CALL)
            .setMIFlag(MachineInstr::FrameSetup)
            .addUse(RISCV::X2, RegState::Implicit)
            .addDef(RISCV::X2, RegState::ImplicitDefine)
            // The libcall may use t1 as a scratch register.
            .addDef(RISCV::X6, RegState::ImplicitDefine | RegState::Dead)
            // libgcc may emit an lui t2, 0 to set a landing pad label.
            .addDef(RISCV::X7, RegState::ImplicitDefine | RegState::Dead);

    // Add registers spilled as implicit used.
    for (auto &CS : CSI)
      NewMI.addUse(CS.getReg(), RegState::Implicit);
  }

  // Manually spill values not spilled by libcall & Push/Pop.
  const auto &UnmanagedCSI =
      getUnmanagedInterruptCSI(*MF, CSI, STI.preferAscendingLoadStore());
  const auto &RVVCSI = getRVVCalleeSavedInfo(*MF, CSI);

  auto storeRegsToStackSlots = [&](ArrayRef<CalleeSavedInfo> CSInfo) {
    for (auto &CS : CSInfo) {
      // Insert the spill to the stack frame.
      MCRegister Reg = CS.getReg();
      const TargetRegisterClass *RC = TRI->getMinimalPhysRegClass(Reg);
      TII.storeRegToStackSlot(MBB, MI, Reg, !MBB.isLiveIn(Reg),
                              CS.getFrameIdx(), RC, Register(),
                              MachineInstr::FrameSetup);
    }
  };
  storeRegsToStackSlots(UnmanagedCSI);
  storeRegsToStackSlots(RVVCSI);

  return true;
}

static unsigned getCalleeSavedRVVNumRegs(const Register &BaseReg) {
  return RISCV::VRRegClass.contains(BaseReg)     ? 1
         : RISCV::VRM2RegClass.contains(BaseReg) ? 2
         : RISCV::VRM4RegClass.contains(BaseReg) ? 4
                                                 : 8;
}

void RISCVFrameLowering::emitCalleeSavedRVVPrologCFI(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MI) const {
  MachineFunction *MF = MBB.getParent();
  const MachineFrameInfo &MFI = MF->getFrameInfo();
  RISCVMachineFunctionInfo *RVFI = MF->getInfo<RISCVMachineFunctionInfo>();
  const RISCVRegisterInfo &TRI = *STI.getRegisterInfo();

  const auto &RVVCSI = getRVVCalleeSavedInfo(*MF, MFI.getCalleeSavedInfo());
  if (RVVCSI.empty())
    return;

  StackOffset CFAFromFP = StackOffset::getFixed(RVFI->getVarArgsSaveSize());
  StackOffset CFAFromSP = StackOffset::get(getStackSizeWithRVVPadding(*MF),
                                           RVFI->getRVVStackSize());

  CFIInstBuilder CFIBuilder(MBB, MI, MachineInstr::FrameSetup);
  for (auto &CS : RVVCSI) {
    Register FrameReg;
    StackOffset Offset =
        getFrameIndexReference(*MF, CS.getFrameIdx(), FrameReg);
    assert((FrameReg == FPReg || FrameReg == SPReg) &&
           "RVV callee-saved registers are saved relative to FP or SP");
    Offset -= FrameReg == FPReg ? CFAFromFP : CFAFromSP;
    MCRegister BaseReg = getRVVBaseRegister(TRI, CS.getReg());
    unsigned NumRegs = getCalleeSavedRVVNumRegs(CS.getReg());
    for (unsigned i = 0; i < NumRegs; ++i) {
      CFIBuilder.insertCFIInst(createDefCFAOffset(
          TRI, BaseReg + i,
          StackOffset::get(Offset.getFixed(), Offset.getScalable() / 8 + i)));
    }
  }
}

void RISCVFrameLowering::emitCalleeSavedRVVEpilogCFI(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MI) const {
  MachineFunction *MF = MBB.getParent();
  const MachineFrameInfo &MFI = MF->getFrameInfo();
  const RISCVRegisterInfo &TRI = *STI.getRegisterInfo();

  CFIInstBuilder CFIHelper(MBB, MI, MachineInstr::FrameDestroy);
  const auto &RVVCSI = getRVVCalleeSavedInfo(*MF, MFI.getCalleeSavedInfo());
  for (auto &CS : RVVCSI) {
    MCRegister BaseReg = getRVVBaseRegister(TRI, CS.getReg());
    unsigned NumRegs = getCalleeSavedRVVNumRegs(CS.getReg());
    for (unsigned i = 0; i < NumRegs; ++i)
      CFIHelper.buildRestore(BaseReg + i);
  }
}

bool RISCVFrameLowering::restoreCalleeSavedRegisters(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MI,
    MutableArrayRef<CalleeSavedInfo> CSI, const TargetRegisterInfo *TRI) const {
  if (CSI.empty())
    return true;

  MachineFunction *MF = MBB.getParent();
  const TargetInstrInfo &TII = *MF->getSubtarget().getInstrInfo();
  DebugLoc DL;
  if (MI != MBB.end() && !MI->isDebugInstr())
    DL = MI->getDebugLoc();

  // Manually restore values not restored by libcall & Push/Pop.
  // Reverse the restore order in epilog.  In addition, the return
  // address will be restored first in the epilogue. It increases
  // the opportunity to avoid the load-to-use data hazard between
  // loading RA and return by RA.  loadRegFromStackSlot can insert
  // multiple instructions.
  const auto &UnmanagedCSI =
      getUnmanagedInterruptCSI(*MF, CSI, STI.preferAscendingLoadStore());
  const auto &RVVCSI = getRVVCalleeSavedInfo(*MF, CSI);

  auto loadRegFromStackSlot = [&](ArrayRef<CalleeSavedInfo> CSInfo) {
    for (auto &CS : CSInfo) {
      MCRegister Reg = CS.getReg();
      const TargetRegisterClass *RC = TRI->getMinimalPhysRegClass(Reg);
      TII.loadRegFromStackSlot(MBB, MI, Reg, CS.getFrameIdx(), RC, Register(),
                               RISCV::NoSubRegister,
                               MachineInstr::FrameDestroy);
      assert(MI != MBB.begin() &&
             "loadRegFromStackSlot didn't insert any code!");
    }
  };
  loadRegFromStackSlot(RVVCSI);
  loadRegFromStackSlot(UnmanagedCSI);

  RISCVMachineFunctionInfo *RVFI = MF->getInfo<RISCVMachineFunctionInfo>();
  if (RVFI->useQCIInterrupt(*MF)) {
    // Don't emit anything here because restoration is handled by
    // QC.C.MILEAVERET which we already inserted to return.
    assert(MI->getOpcode() == RISCV::QC_C_MILEAVERET &&
           "Unexpected QCI Interrupt Return Instruction");
  }

  if (RVFI->isPushable(*MF)) {
    unsigned PushedRegNum = RVFI->getRVPushRegs();
    if (PushedRegNum > 0) {
      unsigned Opcode = getPopOpcode(RVFI->getPushPopKind(*MF));
      unsigned RegEnc = RISCVZC::encodeRegListNumRegs(PushedRegNum);
      MachineInstrBuilder PopBuilder =
          BuildMI(MBB, MI, DL, TII.get(Opcode))
              .setMIFlag(MachineInstr::FrameDestroy);
      // Use encoded number to represent registers to restore.
      PopBuilder.addImm(RegEnc);
      PopBuilder.addImm(0);

      for (unsigned i = 0; i < RVFI->getRVPushRegs(); i++)
        PopBuilder.addDef(FixedCSRFIMap[i], RegState::ImplicitDefine);
    }
  } else if (const char *RestoreLibCall = getRestoreLibCallName(*MF, CSI)) {
    assert(RVFI->useSaveRestoreLibCalls(*MF) &&
           "Expected restore with libcall to use save restore libcalls");

    // Restore is not compatible with shadow stacks, so do the restore manually.
    // This ensures we still get the code size saving of `__riscv_save_<N>`.
    if (RVFI->hasShadowStack(*MF)) {
      loadRegFromStackSlot(getPushOrLibCallsSavedInfo(*MF, CSI));
      return true;
    }

    // Add restore libcall via tail call. Use the software guarded variant when
    // cf-protection-branch is enabled because the restore function does not
    // contain an lpad.
    unsigned TailOpc =
        RVFI->hasCFProtectionBranch() ? RISCV::PseudoTAILX7 : RISCV::PseudoTAIL;
    MachineInstrBuilder NewMI =
        BuildMI(MBB, MI, DL, TII.get(TailOpc))
            .addExternalSymbol(RestoreLibCall, RISCVII::MO_CALL)
            .setMIFlag(MachineInstr::FrameDestroy)
            .addDef(RISCV::X2, RegState::ImplicitDefine);

    // Add registers restored as implicit defined.
    for (auto &CS : CSI)
      NewMI.addDef(CS.getReg(), RegState::ImplicitDefine);

    // Remove trailing returns, since the terminator is now a tail call to the
    // restore function.
    if (MI != MBB.end() && MI->getOpcode() == RISCV::PseudoRET) {
      NewMI.getInstr()->copyImplicitOps(*MF, *MI);
      MI->eraseFromParent();
    }
  }
  return true;
}

bool RISCVFrameLowering::enableShrinkWrapping(const MachineFunction &MF) const {
  const auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  if (RVFI->isACLICPreemptibleInterrupt(MF) ||
      RVFI->isACLICPushPopInterrupt(MF))
    return false;

  // QCI and SiFive CLIC interrupt entry sequences must precede all handler
  // code.
  if (RVFI->useQCIInterrupt(MF) || RVFI->useSiFiveInterrupt(MF))
    return false;

  // Keep the conventional code flow when not optimizing.
  if (MF.getFunction().hasOptNone())
    return false;

  return true;
}

bool RISCVFrameLowering::canUseAsPrologue(const MachineBasicBlock &MBB) const {
  MachineBasicBlock *TmpMBB = const_cast<MachineBasicBlock *>(&MBB);
  const MachineFunction *MF = MBB.getParent();
  const auto *RVFI = MF->getInfo<RISCVMachineFunctionInfo>();

  // Make sure VTYPE and VL are not live-in since we will use vsetvli in the
  // prologue to get the VLEN, and that will clobber these registers.
  //
  // We may do also check the stack contains objects with scalable vector type,
  // but this will require iterating over all the stack objects, but this may
  // not worth since the situation is rare, we could do further check in future
  // if we find it is necessary.
  if (STI.preferVsetvliOverReadVLENB() &&
      (MBB.isLiveIn(RISCV::VTYPE) || MBB.isLiveIn(RISCV::VL)))
    return false;

  if (!RVFI->useSaveRestoreLibCalls(*MF))
    return true;

  // Inserting a call to a __riscv_save libcall requires the use of the register
  // t0 (X5) to hold the return address. Therefore if this register is already
  // used we can't insert the call.
  // The libcall also clobbers t1 (X6) and t2 (X7), see emitPrologue.

  RegScavenger RS;
  RS.enterBasicBlock(*TmpMBB);
  return !RS.isRegUsed(RISCV::X5) && !RS.isRegUsed(RISCV::X6) &&
         !RS.isRegUsed(RISCV::X7);
}

bool RISCVFrameLowering::canUseAsEpilogue(const MachineBasicBlock &MBB) const {
  const MachineFunction *MF = MBB.getParent();
  MachineBasicBlock *TmpMBB = const_cast<MachineBasicBlock *>(&MBB);
  const auto *RVFI = MF->getInfo<RISCVMachineFunctionInfo>();

  // If we have a shadow stack, we don't use `__riscv_restore` libcalls.
  if (RVFI->hasShadowStack(*MF))
    return true;

  if (!RVFI->useSaveRestoreLibCalls(*MF))
    return true;

  // Using the __riscv_restore libcalls to restore CSRs requires a tail call.
  // This means if we still need to continue executing code within this function
  // the restore cannot take place in this basic block.

  if (MBB.succ_size() > 1)
    return false;

  MachineBasicBlock *SuccMBB =
      MBB.succ_empty() ? TmpMBB->getFallThrough() : *MBB.succ_begin();

  // Doing a tail call should be safe if there are no successors, because either
  // we have a returning block or the end of the block is unreachable, so the
  // restore will be eliminated regardless.
  if (!SuccMBB)
    return true;

  // The successor can only contain a return and debug instructions, since we
  // would effectively replace it with our own tail return at the end of this
  // block. The debug instructions would not execute on the tail-return path.
  return SuccMBB->isReturnBlock() &&
         llvm::count_if(SuccMBB->instrs(), [](const MachineInstr &MI) {
           return !MI.isDebugInstr();
         }) == 1;
}

bool RISCVFrameLowering::isSupportedStackID(TargetStackID::Value ID) const {
  return ID == TargetStackID::Default || ID == TargetStackID::ScalableVector;
}

TargetStackID::Value RISCVFrameLowering::getStackIDForScalableVectors() const {
  return TargetStackID::ScalableVector;
}

// Synthesize the probe loop.
static void emitStackProbeInline(MachineBasicBlock::iterator MBBI, DebugLoc DL,
                                 Register TargetReg, Register ScratchReg,
                                 bool IsRVV) {
  assert(TargetReg != RISCV::X2 && "New top of stack cannot already be in SP");
  assert(ScratchReg != RISCV::X2 && "Scratch register cannot be SP");
  assert(TargetReg != ScratchReg && "Target and scratch must be different");

  MachineBasicBlock &MBB = *MBBI->getParent();
  MachineFunction &MF = *MBB.getParent();

  auto &Subtarget = MF.getSubtarget<RISCVSubtarget>();
  const RISCVInstrInfo *TII = Subtarget.getInstrInfo();
  bool IsRV64 = Subtarget.is64Bit();
  const RISCVTargetLowering *TLI = Subtarget.getTargetLowering();
  uint64_t ProbeSize = TLI->getStackProbeSize(MF);

  MachineFunction::iterator MBBInsertPoint = std::next(MBB.getIterator());
  MachineBasicBlock *LoopTestMBB =
      MF.CreateMachineBasicBlock(MBB.getBasicBlock());
  MF.insert(MBBInsertPoint, LoopTestMBB);
  MachineBasicBlock *ExitMBB = MF.CreateMachineBasicBlock(MBB.getBasicBlock());
  MF.insert(MBBInsertPoint, ExitMBB);
  MachineInstr::MIFlag Flags = MachineInstr::FrameSetup;

  // ScratchReg = ProbeSize
  TII->movImm(MBB, MBBI, DL, ScratchReg, ProbeSize, Flags);

  // LoopTest:
  //   SUB SP, SP, ProbeSize
  BuildMI(*LoopTestMBB, LoopTestMBB->end(), DL, TII->get(RISCV::SUB), SPReg)
      .addReg(SPReg)
      .addReg(ScratchReg)
      .setMIFlags(Flags);

  //   s[d|w] zero, 0(sp)
  BuildMI(*LoopTestMBB, LoopTestMBB->end(), DL,
          TII->get(IsRV64 ? RISCV::SD : RISCV::SW))
      .addReg(RISCV::X0)
      .addReg(SPReg)
      .addImm(0)
      .setMIFlags(Flags);

  if (IsRVV) {
    //  SUB TargetReg, TargetReg, ProbeSize
    BuildMI(*LoopTestMBB, LoopTestMBB->end(), DL, TII->get(RISCV::SUB),
            TargetReg)
        .addReg(TargetReg)
        .addReg(ScratchReg)
        .setMIFlags(Flags);

    //  BGE TargetReg, ProbeSize, LoopTest
    BuildMI(*LoopTestMBB, LoopTestMBB->end(), DL, TII->get(RISCV::BGE))
        .addReg(TargetReg)
        .addReg(ScratchReg)
        .addMBB(LoopTestMBB)
        .setMIFlags(Flags);

  } else {
    //  BNE SP, TargetReg, LoopTest
    BuildMI(*LoopTestMBB, LoopTestMBB->end(), DL, TII->get(RISCV::BNE))
        .addReg(SPReg)
        .addReg(TargetReg)
        .addMBB(LoopTestMBB)
        .setMIFlags(Flags);
  }

  ExitMBB->splice(ExitMBB->end(), &MBB, std::next(MBBI), MBB.end());
  ExitMBB->transferSuccessorsAndUpdatePHIs(&MBB);

  LoopTestMBB->addSuccessor(ExitMBB);
  LoopTestMBB->addSuccessor(LoopTestMBB);
  MBB.addSuccessor(LoopTestMBB);
  // Update liveins.
  fullyRecomputeLiveIns({ExitMBB, LoopTestMBB});
}

void RISCVFrameLowering::inlineStackProbe(MachineFunction &MF,
                                          MachineBasicBlock &MBB) const {
  // Get the instructions that need to be replaced. We emit at most three of
  // these. Remember them in order to avoid complications coming from the need
  // to traverse the block while potentially creating more blocks.
  SmallVector<MachineInstr *, 4> ToReplace;
  for (MachineInstr &MI : MBB) {
    unsigned Opc = MI.getOpcode();
    if (Opc == RISCV::PROBED_STACKALLOC ||
        Opc == RISCV::PROBED_STACKALLOC_RVV) {
      ToReplace.push_back(&MI);
    }
  }

  for (MachineInstr *MI : ToReplace) {
    if (MI->getOpcode() == RISCV::PROBED_STACKALLOC ||
        MI->getOpcode() == RISCV::PROBED_STACKALLOC_RVV) {
      MachineBasicBlock::iterator MBBI = MI->getIterator();
      DebugLoc DL = MBB.findDebugLoc(MBBI);
      Register TargetReg = MI->getOperand(0).getReg();

      Register ScratchReg =
          findScratchNonCalleeSaveRegister(&MBB, RISCV::X7, TargetReg);

      assert(ScratchReg.isValid() &&
             "No available scratch register for stack probe loop");

      emitStackProbeInline(MBBI, DL, TargetReg, ScratchReg,
                           (MI->getOpcode() == RISCV::PROBED_STACKALLOC_RVV));
      MBBI->eraseFromParent();
    }
  }
}

int RISCVFrameLowering::getInitialCFAOffset(const MachineFunction &MF) const {
  return 0;
}

Register
RISCVFrameLowering::getInitialCFARegister(const MachineFunction &MF) const {
  return RISCV::X2;
}

// On 64-bit systems the fixed stack can hold INT64_MAX bytes, since
// stack-offset calculation is done in 2s-complement.
// NOTE: In theory a register can hold any 64-bit number, so this constraint
// might be relaxed to UINT64_MAX in the future, if anyone actually needs
// that.
uint64_t RISCVFrameLowering::getStackThreshold() const {
  return STI.is64Bit() ? INT64_MAX : UINT32_MAX;
}
