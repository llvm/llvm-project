//=- LoongArchInstrInfo.cpp - LoongArch Instruction Information -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the LoongArch implementation of the TargetInstrInfo class.
//
//===----------------------------------------------------------------------===//

#include "LoongArchInstrInfo.h"
#include "LoongArch.h"
#include "LoongArchMachineFunctionInfo.h"
#include "LoongArchRegisterInfo.h"
#include "MCTargetDesc/LoongArchBaseInfo.h"
#include "MCTargetDesc/LoongArchMCTargetDesc.h"
#include "MCTargetDesc/LoongArchMatInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/bit.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/RegisterScavenging.h"
#include "llvm/CodeGen/StackMaps.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInstBuilder.h"
#include <cassert>
#include <optional>

using namespace llvm;

#define GET_INSTRINFO_CTOR_DTOR
#include "LoongArchGenInstrInfo.inc"

LoongArchInstrInfo::LoongArchInstrInfo(const LoongArchSubtarget &STI)
    : LoongArchGenInstrInfo(STI, RegInfo, LoongArch::ADJCALLSTACKDOWN,
                            LoongArch::ADJCALLSTACKUP),
      RegInfo(STI.getHwMode()), STI(STI) {}

MCInst LoongArchInstrInfo::getNop() const {
  return MCInstBuilder(LoongArch::ANDI)
      .addReg(LoongArch::R0)
      .addReg(LoongArch::R0)
      .addImm(0);
}

void LoongArchInstrInfo::copyPhysReg(MachineBasicBlock &MBB,
                                     MachineBasicBlock::iterator MBBI,
                                     const DebugLoc &DL, Register DstReg,
                                     Register SrcReg, bool KillSrc,
                                     bool RenamableDest,
                                     bool RenamableSrc) const {
  if (LoongArch::GPRRegClass.contains(DstReg, SrcReg)) {
    BuildMI(MBB, MBBI, DL, get(LoongArch::OR), DstReg)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addReg(LoongArch::R0);
    return;
  }

  // VR->VR copies.
  if (LoongArch::LSX128RegClass.contains(DstReg, SrcReg)) {
    BuildMI(MBB, MBBI, DL, get(LoongArch::VORI_B), DstReg)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addImm(0);
    return;
  }

  // XR->XR copies.
  if (LoongArch::LASX256RegClass.contains(DstReg, SrcReg)) {
    BuildMI(MBB, MBBI, DL, get(LoongArch::XVORI_B), DstReg)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addImm(0);
    return;
  }

  // GPR->CFR copy.
  if (LoongArch::CFRRegClass.contains(DstReg) &&
      LoongArch::GPRRegClass.contains(SrcReg)) {
    BuildMI(MBB, MBBI, DL, get(LoongArch::MOVGR2CF), DstReg)
        .addReg(SrcReg, getKillRegState(KillSrc));
    return;
  }
  // CFR->GPR copy.
  if (LoongArch::GPRRegClass.contains(DstReg) &&
      LoongArch::CFRRegClass.contains(SrcReg)) {
    BuildMI(MBB, MBBI, DL, get(LoongArch::MOVCF2GR), DstReg)
        .addReg(SrcReg, getKillRegState(KillSrc));
    return;
  }
  // CFR->CFR copy.
  if (LoongArch::CFRRegClass.contains(DstReg, SrcReg)) {
    BuildMI(MBB, MBBI, DL, get(LoongArch::PseudoCopyCFR), DstReg)
        .addReg(SrcReg, getKillRegState(KillSrc));
    return;
  }

  // FPR->FPR copies.
  unsigned Opc;
  if (LoongArch::FPR32RegClass.contains(DstReg, SrcReg)) {
    Opc = LoongArch::FMOV_S;
  } else if (LoongArch::FPR64RegClass.contains(DstReg, SrcReg)) {
    Opc = LoongArch::FMOV_D;
  } else if (LoongArch::GPRRegClass.contains(DstReg) &&
             LoongArch::FPR32RegClass.contains(SrcReg)) {
    // FPR32 -> GPR copies
    Opc = LoongArch::MOVFR2GR_S;
  } else if (LoongArch::GPRRegClass.contains(DstReg) &&
             LoongArch::FPR64RegClass.contains(SrcReg)) {
    // FPR64 -> GPR copies
    Opc = LoongArch::MOVFR2GR_D;
  } else {
    // TODO: support other copies.
    llvm_unreachable("Impossible reg-to-reg copy");
  }

  BuildMI(MBB, MBBI, DL, get(Opc), DstReg)
      .addReg(SrcReg, getKillRegState(KillSrc));
}

void LoongArchInstrInfo::storeRegToStackSlot(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator I, Register SrcReg,
    bool IsKill, int FI, const TargetRegisterClass *RC,

    Register VReg, MachineInstr::MIFlag Flags) const {
  MachineFunction *MF = MBB.getParent();
  MachineFrameInfo &MFI = MF->getFrameInfo();

  unsigned Opcode;
  if (LoongArch::GPRRegClass.hasSubClassEq(RC))
    Opcode = TRI.getRegSizeInBits(LoongArch::GPRRegClass) == 32
                 ? LoongArch::ST_W
                 : LoongArch::ST_D;
  else if (LoongArch::FPR32RegClass.hasSubClassEq(RC))
    Opcode = LoongArch::FST_S;
  else if (LoongArch::FPR64RegClass.hasSubClassEq(RC))
    Opcode = LoongArch::FST_D;
  else if (LoongArch::LSX128RegClass.hasSubClassEq(RC))
    Opcode = LoongArch::VST;
  else if (LoongArch::LASX256RegClass.hasSubClassEq(RC))
    Opcode = LoongArch::XVST;
  else if (LoongArch::CFRRegClass.hasSubClassEq(RC))
    Opcode = LoongArch::PseudoST_CFR;
  else
    llvm_unreachable("Can't store this register to stack slot");

  MachineMemOperand *MMO = MF->getMachineMemOperand(
      MachinePointerInfo::getFixedStack(*MF, FI), MachineMemOperand::MOStore,
      MFI.getObjectSize(FI), MFI.getObjectAlign(FI));

  BuildMI(MBB, I, DebugLoc(), get(Opcode))
      .addReg(SrcReg, getKillRegState(IsKill))
      .addFrameIndex(FI)
      .addImm(0)
      .addMemOperand(MMO);
}

void LoongArchInstrInfo::loadRegFromStackSlot(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator I, Register DstReg,
    int FI, const TargetRegisterClass *RC, Register VReg, unsigned SubReg,
    MachineInstr::MIFlag Flags) const {
  MachineFunction *MF = MBB.getParent();
  MachineFrameInfo &MFI = MF->getFrameInfo();
  DebugLoc DL;
  if (I != MBB.end())
    DL = I->getDebugLoc();

  unsigned Opcode;
  if (LoongArch::GPRRegClass.hasSubClassEq(RC))
    Opcode = RegInfo.getRegSizeInBits(LoongArch::GPRRegClass) == 32
                 ? LoongArch::LD_W
                 : LoongArch::LD_D;
  else if (LoongArch::FPR32RegClass.hasSubClassEq(RC))
    Opcode = LoongArch::FLD_S;
  else if (LoongArch::FPR64RegClass.hasSubClassEq(RC))
    Opcode = LoongArch::FLD_D;
  else if (LoongArch::LSX128RegClass.hasSubClassEq(RC))
    Opcode = LoongArch::VLD;
  else if (LoongArch::LASX256RegClass.hasSubClassEq(RC))
    Opcode = LoongArch::XVLD;
  else if (LoongArch::CFRRegClass.hasSubClassEq(RC))
    Opcode = LoongArch::PseudoLD_CFR;
  else
    llvm_unreachable("Can't load this register from stack slot");

  MachineMemOperand *MMO = MF->getMachineMemOperand(
      MachinePointerInfo::getFixedStack(*MF, FI), MachineMemOperand::MOLoad,
      MFI.getObjectSize(FI), MFI.getObjectAlign(FI));

  BuildMI(MBB, I, DL, get(Opcode), DstReg)
      .addFrameIndex(FI)
      .addImm(0)
      .addMemOperand(MMO);
}

Register LoongArchInstrInfo::isLoadFromStackSlot(const MachineInstr &MI,
                                                 int &FrameIndex) const {
  TypeSize Dummy = TypeSize::getZero();
  return isLoadFromStackSlot(MI, FrameIndex, Dummy);
}

Register LoongArchInstrInfo::isLoadFromStackSlot(const MachineInstr &MI,
                                                 int &FrameIndex,
                                                 TypeSize &MemBytes) const {
  switch (MI.getOpcode()) {
  default:
    return Register();
  case LoongArch::LD_W:
  case LoongArch::FLD_S:
    MemBytes = TypeSize::getFixed(4);
    break;
  case LoongArch::LD_D:
  case LoongArch::FLD_D:
    MemBytes = TypeSize::getFixed(8);
    break;
  case LoongArch::VLD:
    MemBytes = TypeSize::getFixed(16);
    break;
  case LoongArch::XVLD:
    MemBytes = TypeSize::getFixed(32);
    break;
  }

  if ((MI.getOperand(1).isFI()) &&  // is a stack slot
      (MI.getOperand(2).isImm()) && // the imm is zero
      (MI.getOperand(2).getImm() == 0)) {
    FrameIndex = MI.getOperand(1).getIndex();
    return MI.getOperand(0).getReg();
  }

  return Register();
}

Register LoongArchInstrInfo::isStoreToStackSlot(const MachineInstr &MI,
                                                int &FrameIndex) const {
  TypeSize Dummy = TypeSize::getZero();
  return isStoreToStackSlot(MI, FrameIndex, Dummy);
}

Register LoongArchInstrInfo::isStoreToStackSlot(const MachineInstr &MI,
                                                int &FrameIndex,
                                                TypeSize &MemBytes) const {
  switch (MI.getOpcode()) {
  default:
    return Register();
  case LoongArch::ST_W:
  case LoongArch::FST_S:
    MemBytes = TypeSize::getFixed(4);
    break;
  case LoongArch::ST_D:
  case LoongArch::FST_D:
    MemBytes = TypeSize::getFixed(8);
    break;
  case LoongArch::VST:
    MemBytes = TypeSize::getFixed(16);
    break;
  case LoongArch::XVST:
    MemBytes = TypeSize::getFixed(32);
    break;
  }

  if ((MI.getOperand(1).isFI()) &&  // is a stack slot
      (MI.getOperand(2).isImm()) && // the imm is zero
      (MI.getOperand(2).getImm() == 0)) {
    FrameIndex = MI.getOperand(1).getIndex();
    return MI.getOperand(0).getReg();
  }

  return Register();
}

void LoongArchInstrInfo::movImm(MachineBasicBlock &MBB,
                                MachineBasicBlock::iterator MBBI,
                                const DebugLoc &DL, Register DstReg,
                                uint64_t Val, MachineInstr::MIFlag Flag) const {
  Register SrcReg = LoongArch::R0;

  if (!STI.is64Bit() && !isInt<32>(Val))
    report_fatal_error("Should only materialize 32-bit constants for LA32");

  auto Seq = LoongArchMatInt::generateInstSeq(Val);
  assert(!Seq.empty());

  for (auto &Inst : Seq) {
    switch (Inst.Opc) {
    case LoongArch::LU12I_W:
      BuildMI(MBB, MBBI, DL, get(Inst.Opc), DstReg)
          .addImm(Inst.Imm)
          .setMIFlag(Flag);
      break;
    case LoongArch::ADDI_W:
    case LoongArch::ORI:
    case LoongArch::LU32I_D: // "rj" is needed due to InstrInfo pattern
    case LoongArch::LU52I_D:
    case LoongArch::SLLI_D:
      BuildMI(MBB, MBBI, DL, get(Inst.Opc), DstReg)
          .addReg(SrcReg, RegState::Kill)
          .addImm(Inst.Imm)
          .setMIFlag(Flag);
      break;
    case LoongArch::BSTRINS_D:
      BuildMI(MBB, MBBI, DL, get(Inst.Opc), DstReg)
          .addReg(SrcReg, RegState::Kill)
          .addReg(SrcReg, RegState::Kill)
          .addImm(Inst.Imm >> 32)
          .addImm(Inst.Imm & 0xFF)
          .setMIFlag(Flag);
      break;
    default:
      assert(false && "Unknown insn emitted by LoongArchMatInt");
    }

    // Only the first instruction has $zero as its source.
    SrcReg = DstReg;
  }
}

unsigned LoongArchInstrInfo::getInstSizeInBytes(const MachineInstr &MI) const {
  unsigned Opcode = MI.getOpcode();

  if (Opcode == TargetOpcode::INLINEASM ||
      Opcode == TargetOpcode::INLINEASM_BR) {
    const MachineFunction *MF = MI.getParent()->getParent();
    const MCAsmInfo &MAI = MF->getTarget().getMCAsmInfo();
    return getInlineAsmLength(MI.getOperand(0).getSymbolName(), MAI);
  }

  unsigned NumBytes = 0;
  const MCInstrDesc &Desc = MI.getDesc();

  // Size should be preferably set in
  // llvm/lib/Target/LoongArch/LoongArch*InstrInfo.td (default case).
  // Specific cases handle instructions of variable sizes.
  switch (Desc.getOpcode()) {
  default:
    return Desc.getSize();
  case TargetOpcode::STATEPOINT:
    NumBytes = StatepointOpers(&MI).getNumPatchBytes();
    assert(NumBytes % 4 == 0 && "Invalid number of NOP bytes requested!");
    // No patch bytes means a normal call inst (i.e. `bl`) is emitted.
    if (NumBytes == 0)
      NumBytes = 4;
    break;
  case TargetOpcode::PATCHABLE_FUNCTION_ENTER: {
    const MachineFunction *MF = MI.getParent()->getParent();
    const Function &F = MF->getFunction();
    if (F.hasFnAttribute("patchable-function-entry")) {
      unsigned Num =
          F.getFnAttributeAsParsedInteger("patchable-function-entry");
      return Num * 4;
    }
    [[fallthrough]];
  }
  case TargetOpcode::PATCHABLE_FUNCTION_EXIT:
  case TargetOpcode::PATCHABLE_TAIL_CALL:
    // Size of xray sled (branch + 11 nops).
    return 12 * 4;
  case TargetOpcode::BUNDLE:
    return getInstBundleSize(MI);
  }
  return NumBytes;
}

bool LoongArchInstrInfo::isAsCheapAsAMove(const MachineInstr &MI) const {
  const unsigned Opcode = MI.getOpcode();
  switch (Opcode) {
  default:
    break;
  case LoongArch::ADDI_D:
  case LoongArch::ORI:
  case LoongArch::XORI:
    return (MI.getOperand(1).isReg() &&
            MI.getOperand(1).getReg() == LoongArch::R0) ||
           (MI.getOperand(2).isImm() && MI.getOperand(2).getImm() == 0);
  }
  return MI.isAsCheapAsAMove();
}

static bool isJumpTableLoad(const MachineInstr &MI) {
  return any_of(MI.memoperands(), [](const MachineMemOperand *MMO) {
    const PseudoSourceValue *PSV = MMO->getPseudoValue();
    return PSV && PSV->isJumpTable();
  });
}

// Return the index of the jump table whose address
// (or an entry loaded from it) is held in Reg, or -1.
static int getJumpTableIndexFromReg(const MachineRegisterInfo &MRI,
                                    Register Reg) {
  if (!Reg.isVirtual())
    return -1;
  const MachineInstr *MI = MRI.getUniqueVRegDef(Reg);
  if (!MI)
    return -1;

  int JTI;
  switch (MI->getOpcode()) {
  case LoongArch::ADDI_D:
  case LoongArch::ADDI_W:
  case LoongArch::PseudoLA_PCREL:
    for (const MachineOperand &MO : MI->operands())
      if (MO.isJTI())
        return MO.getIndex();
    return -1;
  case LoongArch::LDX_D:
  case LoongArch::LDX_W:
    // Check both $rj and $rk since AddrRegReg may swap them.
    JTI = getJumpTableIndexFromReg(MRI, MI->getOperand(1).getReg());
    if (JTI >= 0)
      return JTI;
    JTI = getJumpTableIndexFromReg(MRI, MI->getOperand(2).getReg());
    if (JTI >= 0)
      return JTI;
    break;
  default:
    return -1;
  }

  return -1;
}

// LA32 do not support register offset load instrunctions (LDX),
// so add another layer to get jump table address.
static int getJumpTableIndexFromLoadAddr(const MachineRegisterInfo &MRI,
                                         Register Reg) {
  if (!Reg.isVirtual())
    return -1;
  const MachineInstr *MI = MRI.getUniqueVRegDef(Reg);
  if (!MI)
    return -1;

  int JTI;
  switch (MI->getOpcode()) {
  case LoongArch::ADD_W:
    JTI = getJumpTableIndexFromReg(MRI, MI->getOperand(1).getReg());
    if (JTI >= 0)
      return JTI;
    JTI = getJumpTableIndexFromReg(MRI, MI->getOperand(2).getReg());
    if (JTI >= 0)
      return JTI;
    break;
  case LoongArch::ALSL_W:
    // For la32s, address could only stores in register $rk.
    return getJumpTableIndexFromReg(MRI, MI->getOperand(2).getReg());
  }

  return -1;
}

// Recursively search for %jump-table.N starting from PseudoBRIND,
// and return the index of &jump-table.N
//
// One common jump table:
//
//   %base = PseudoLA_PCREL %jump-table.N
//   %off  = LDX_W %base, %index
//   %tgt  = ADD_D %base, %off
//   %PseudoBRIND %tgt, 0
//
int LoongArchInstrInfo::getJumpTableIndex(const MachineInstr &MI) const {
  if (MI.getOpcode() != LoongArch::PseudoBRIND)
    return -1;

  Register Reg = MI.getOperand(0).getReg();
  if (!Reg.isVirtual())
    return -1;

  const MachineRegisterInfo &MRI = MI.getMF()->getRegInfo();
  MachineInstr *Def = MRI.getUniqueVRegDef(Reg);
  if (!Def)
    return -1;

  int JTI;
  switch (Def->getOpcode()) {
  case LoongArch::LD_W:
    if (!isJumpTableLoad(*Def))
      return -1;

    JTI = getJumpTableIndexFromLoadAddr(MRI, Def->getOperand(1).getReg());
    if (JTI >= 0)
      return JTI;
    break;
  case LoongArch::ADD_D:
  case LoongArch::ADD_W:
    JTI = getJumpTableIndexFromReg(MRI, Def->getOperand(1).getReg());
    if (JTI >= 0)
      return JTI;
    return getJumpTableIndexFromReg(MRI, Def->getOperand(2).getReg());
  }

  return getJumpTableIndexFromReg(MRI, Reg);
}

bool LoongArchInstrInfo::isAssociativeAndCommutative(const MachineInstr &Inst,
                                                     bool Invert) const {
  unsigned Opc = Inst.getOpcode();
  if (Invert) {
    auto InverseOpcode = getInverseOpcode(Opc);
    if (!InverseOpcode)
      return false;
    Opc = *InverseOpcode;
  }

  switch (Opc) {
  default:
    return false;
  case LoongArch::FADD_S:
  case LoongArch::FADD_D:
  case LoongArch::FMUL_S:
  case LoongArch::FMUL_D:
  case LoongArch::VFADD_S:
  case LoongArch::VFADD_D:
  case LoongArch::VFMUL_S:
  case LoongArch::VFMUL_D:
  case LoongArch::XVFADD_S:
  case LoongArch::XVFADD_D:
  case LoongArch::XVFMUL_S:
  case LoongArch::XVFMUL_D:
    return Inst.getFlag(MachineInstr::MIFlag::FmReassoc) &&
           Inst.getFlag(MachineInstr::MIFlag::FmNsz);
  // IEEE 754-2008 minNum/maxNum: an sNaN operand yields qNaN, which breaks
  // associativity (min(min(3,sNaN),1) = 1 but min(3,min(sNaN,1)) = 3).
  // Signed zeros are ordered (-0 < +0) and the result is exact, so no
  // reassoc/nsz requirement.
  case LoongArch::FMIN_S:
  case LoongArch::FMIN_D:
  case LoongArch::FMAX_S:
  case LoongArch::FMAX_D:
  case LoongArch::VFMIN_S:
  case LoongArch::VFMIN_D:
  case LoongArch::VFMAX_S:
  case LoongArch::VFMAX_D:
  case LoongArch::XVFMIN_S:
  case LoongArch::XVFMIN_D:
  case LoongArch::XVFMAX_S:
  case LoongArch::XVFMAX_D:
    return Inst.getFlag(MachineInstr::MIFlag::FmNoNans);
  case LoongArch::ADD_D:
  case LoongArch::ADD_W:
  case LoongArch::AND:
  case LoongArch::OR:
  case LoongArch::XOR:
  case LoongArch::MUL_D:
  case LoongArch::MUL_W:
  case LoongArch::VADD_B:
  case LoongArch::VADD_H:
  case LoongArch::VADD_W:
  case LoongArch::VADD_D:
  case LoongArch::VMUL_B:
  case LoongArch::VMUL_H:
  case LoongArch::VMUL_W:
  case LoongArch::VMUL_D:
  case LoongArch::VAND_V:
  case LoongArch::VOR_V:
  case LoongArch::VXOR_V:
  case LoongArch::VMIN_B:
  case LoongArch::VMIN_H:
  case LoongArch::VMIN_W:
  case LoongArch::VMIN_D:
  case LoongArch::VMIN_BU:
  case LoongArch::VMIN_HU:
  case LoongArch::VMIN_WU:
  case LoongArch::VMIN_DU:
  case LoongArch::VMAX_B:
  case LoongArch::VMAX_H:
  case LoongArch::VMAX_W:
  case LoongArch::VMAX_D:
  case LoongArch::VMAX_BU:
  case LoongArch::VMAX_HU:
  case LoongArch::VMAX_WU:
  case LoongArch::VMAX_DU:
  case LoongArch::XVADD_B:
  case LoongArch::XVADD_H:
  case LoongArch::XVADD_W:
  case LoongArch::XVADD_D:
  case LoongArch::XVMUL_B:
  case LoongArch::XVMUL_H:
  case LoongArch::XVMUL_W:
  case LoongArch::XVMUL_D:
  case LoongArch::XVAND_V:
  case LoongArch::XVOR_V:
  case LoongArch::XVXOR_V:
  case LoongArch::XVMIN_B:
  case LoongArch::XVMIN_H:
  case LoongArch::XVMIN_W:
  case LoongArch::XVMIN_D:
  case LoongArch::XVMIN_BU:
  case LoongArch::XVMIN_HU:
  case LoongArch::XVMIN_WU:
  case LoongArch::XVMIN_DU:
  case LoongArch::XVMAX_B:
  case LoongArch::XVMAX_H:
  case LoongArch::XVMAX_W:
  case LoongArch::XVMAX_D:
  case LoongArch::XVMAX_BU:
  case LoongArch::XVMAX_HU:
  case LoongArch::XVMAX_WU:
  case LoongArch::XVMAX_DU:
    return true;
  }

  return false;
}

std::optional<unsigned>
LoongArchInstrInfo::getInverseOpcode(unsigned Opcode) const {
  switch (Opcode) {
  default:
    return std::nullopt;
  case LoongArch::ADD_W:
    return LoongArch::SUB_W;
  case LoongArch::ADD_D:
    return LoongArch::SUB_D;
  case LoongArch::SUB_W:
    return LoongArch::ADD_W;
  case LoongArch::SUB_D:
    return LoongArch::ADD_D;
  case LoongArch::FADD_S:
    return LoongArch::FSUB_S;
  case LoongArch::FADD_D:
    return LoongArch::FSUB_D;
  case LoongArch::FSUB_S:
    return LoongArch::FADD_S;
  case LoongArch::FSUB_D:
    return LoongArch::FADD_D;
  case LoongArch::VADD_B:
    return LoongArch::VSUB_B;
  case LoongArch::VADD_H:
    return LoongArch::VSUB_H;
  case LoongArch::VADD_W:
    return LoongArch::VSUB_W;
  case LoongArch::VADD_D:
    return LoongArch::VSUB_D;
  case LoongArch::VSUB_B:
    return LoongArch::VADD_B;
  case LoongArch::VSUB_H:
    return LoongArch::VADD_H;
  case LoongArch::VSUB_W:
    return LoongArch::VADD_W;
  case LoongArch::VSUB_D:
    return LoongArch::VADD_D;
  case LoongArch::VFADD_S:
    return LoongArch::VFSUB_S;
  case LoongArch::VFADD_D:
    return LoongArch::VFSUB_D;
  case LoongArch::VFSUB_S:
    return LoongArch::VFADD_S;
  case LoongArch::VFSUB_D:
    return LoongArch::VFADD_D;
  case LoongArch::XVADD_B:
    return LoongArch::XVSUB_B;
  case LoongArch::XVADD_H:
    return LoongArch::XVSUB_H;
  case LoongArch::XVADD_W:
    return LoongArch::XVSUB_W;
  case LoongArch::XVADD_D:
    return LoongArch::XVSUB_D;
  case LoongArch::XVSUB_B:
    return LoongArch::XVADD_B;
  case LoongArch::XVSUB_H:
    return LoongArch::XVADD_H;
  case LoongArch::XVSUB_W:
    return LoongArch::XVADD_W;
  case LoongArch::XVSUB_D:
    return LoongArch::XVADD_D;
  case LoongArch::XVFADD_S:
    return LoongArch::XVFSUB_S;
  case LoongArch::XVFADD_D:
    return LoongArch::XVFSUB_D;
  case LoongArch::XVFSUB_S:
    return LoongArch::XVFADD_S;
  case LoongArch::XVFSUB_D:
    return LoongArch::XVFADD_D;
  }
}

MachineBasicBlock *
LoongArchInstrInfo::getBranchDestBlock(const MachineInstr &MI) const {
  assert(MI.getDesc().isBranch() && "Unexpected opcode!");
  // The branch target is always the last operand.
  return MI.getOperand(MI.getNumExplicitOperands() - 1).getMBB();
}

static void parseCondBranch(MachineInstr &LastInst, MachineBasicBlock *&Target,
                            SmallVectorImpl<MachineOperand> &Cond) {
  // Block ends with fall-through condbranch.
  assert(LastInst.getDesc().isConditionalBranch() &&
         "Unknown conditional branch");
  int NumOp = LastInst.getNumExplicitOperands();
  Target = LastInst.getOperand(NumOp - 1).getMBB();

  Cond.push_back(MachineOperand::CreateImm(LastInst.getOpcode()));
  for (int i = 0; i < NumOp - 1; i++)
    Cond.push_back(LastInst.getOperand(i));
}

bool LoongArchInstrInfo::analyzeBranch(MachineBasicBlock &MBB,
                                       MachineBasicBlock *&TBB,
                                       MachineBasicBlock *&FBB,
                                       SmallVectorImpl<MachineOperand> &Cond,
                                       bool AllowModify) const {
  TBB = FBB = nullptr;
  Cond.clear();

  // If the block has no terminators, it just falls into the block after it.
  MachineBasicBlock::iterator I = MBB.getLastNonDebugInstr();
  if (I == MBB.end() || !isUnpredicatedTerminator(*I))
    return false;

  // Count the number of terminators and find the first unconditional or
  // indirect branch.
  MachineBasicBlock::iterator FirstUncondOrIndirectBr = MBB.end();
  int NumTerminators = 0;
  for (auto J = I.getReverse(); J != MBB.rend() && isUnpredicatedTerminator(*J);
       J++) {
    NumTerminators++;
    if (J->getDesc().isUnconditionalBranch() ||
        J->getDesc().isIndirectBranch()) {
      FirstUncondOrIndirectBr = J.getReverse();
    }
  }

  // If AllowModify is true, we can erase any terminators after
  // FirstUncondOrIndirectBR.
  if (AllowModify && FirstUncondOrIndirectBr != MBB.end()) {
    while (std::next(FirstUncondOrIndirectBr) != MBB.end()) {
      std::next(FirstUncondOrIndirectBr)->eraseFromParent();
      NumTerminators--;
    }
    I = FirstUncondOrIndirectBr;
  }

  // Handle a single unconditional branch.
  if (NumTerminators == 1 && I->getDesc().isUnconditionalBranch()) {
    TBB = getBranchDestBlock(*I);
    return false;
  }

  // Handle a single conditional branch.
  if (NumTerminators == 1 && I->getDesc().isConditionalBranch()) {
    parseCondBranch(*I, TBB, Cond);
    return false;
  }

  // Handle a conditional branch followed by an unconditional branch.
  if (NumTerminators == 2 && std::prev(I)->getDesc().isConditionalBranch() &&
      I->getDesc().isUnconditionalBranch()) {
    parseCondBranch(*std::prev(I), TBB, Cond);
    FBB = getBranchDestBlock(*I);
    return false;
  }

  // Otherwise, we can't handle this.
  return true;
}

bool LoongArchInstrInfo::isBranchOffsetInRange(unsigned BranchOp,
                                               int64_t BrOffset) const {
  switch (BranchOp) {
  default:
    llvm_unreachable("Unknown branch instruction!");
  case LoongArch::BEQ:
  case LoongArch::BNE:
  case LoongArch::BLT:
  case LoongArch::BGE:
  case LoongArch::BLTU:
  case LoongArch::BGEU:
    return isInt<18>(BrOffset);
  case LoongArch::BEQZ:
  case LoongArch::BNEZ:
  case LoongArch::BCEQZ:
  case LoongArch::BCNEZ:
    return isInt<23>(BrOffset);
  case LoongArch::B:
  case LoongArch::PseudoBR:
    return isInt<28>(BrOffset);
  }
}

bool LoongArchInstrInfo::isSafeToMove(const MachineInstr &MI,
                                      const MachineBasicBlock *MBB,
                                      const MachineFunction &MF) const {
  if (!STI.getCLOpts().reloc_sched) {
    for (const MachineOperand &MO : MI.operands())
      if (MO.getTargetFlags())
        return false;
  }

  auto MII = MI.getIterator();
  auto MIE = MBB->end();

  // According to psABI v2.30:
  //
  // https://github.com/loongson/la-abi-specs/releases/tag/v2.30
  //
  // The following instruction patterns are prohibited from being reordered:
  //
  // * pcalau12i $a0, %pc_hi20(s)
  //   addi.d $a1, $zero, %pc_lo12(s)
  //   lu32i.d $a1, %pc64_lo20(s)
  //   lu52i.d $a1, $a1, %pc64_hi12(s)
  //
  // * pcalau12i $a0, %got_pc_hi20(s) | %ld_pc_hi20(s) | %gd_pc_hi20(s)
  //   addi.d $a1, $zero, %got_pc_lo12(s)
  //   lu32i.d $a1, %got64_pc_lo20(s)
  //   lu52i.d $a1, $a1, %got64_pc_hi12(s)
  //
  // * pcalau12i $a0, %ie_pc_hi20(s)
  //   addi.d $a1, $zero, %ie_pc_lo12(s)
  //   lu32i.d $a1, %ie64_pc_lo20(s)
  //   lu52i.d $a1, $a1, %ie64_pc_hi12(s)
  //
  // * pcalau12i $a0, %desc_pc_hi20(s)
  //   addi.d $a1, $zero, %desc_pc_lo12(s)
  //   lu32i.d $a1, %desc64_pc_lo20(s)
  //   lu52i.d $a1, $a1, %desc64_pc_hi12(s)
  //
  // For simplicity, only pcalau12i and lu52i.d are marked as scheduling
  // boundaries, and the instructions between them are guaranteed to be
  // ordered according to data dependencies.
  switch (MI.getOpcode()) {
  case LoongArch::PCALAU12I: {
    auto AddI = std::next(MII);
    if (AddI == MIE || AddI->getOpcode() != LoongArch::ADDI_D)
      break;
    auto Lu32I = std::next(AddI);
    if (Lu32I == MIE || Lu32I->getOpcode() != LoongArch::LU32I_D)
      break;
    auto MO0 = MI.getOperand(1).getTargetFlags();
    auto MO1 = AddI->getOperand(2).getTargetFlags();
    auto MO2 = Lu32I->getOperand(2).getTargetFlags();
    if (MO0 == LoongArchII::MO_PCREL_HI && MO1 == LoongArchII::MO_PCREL_LO &&
        MO2 == LoongArchII::MO_PCREL64_LO)
      return false;
    if ((MO0 == LoongArchII::MO_GOT_PC_HI || MO0 == LoongArchII::MO_LD_PC_HI ||
         MO0 == LoongArchII::MO_GD_PC_HI) &&
        MO1 == LoongArchII::MO_GOT_PC_LO && MO2 == LoongArchII::MO_GOT_PC64_LO)
      return false;
    if (MO0 == LoongArchII::MO_IE_PC_HI && MO1 == LoongArchII::MO_IE_PC_LO &&
        MO2 == LoongArchII::MO_IE_PC64_LO)
      return false;
    if (MO0 == LoongArchII::MO_DESC_PC_HI &&
        MO1 == LoongArchII::MO_DESC_PC_LO &&
        MO2 == LoongArchII::MO_DESC64_PC_LO)
      return false;
    break;
  }
  case LoongArch::LU52I_D: {
    auto MO = MI.getOperand(2).getTargetFlags();
    if (MO == LoongArchII::MO_PCREL64_HI || MO == LoongArchII::MO_GOT_PC64_HI ||
        MO == LoongArchII::MO_IE_PC64_HI || MO == LoongArchII::MO_DESC64_PC_HI)
      return false;
    break;
  }
  default:
    break;
  }

  const auto &STI = MF.getSubtarget<LoongArchSubtarget>();
  if (STI.hasFeature(LoongArch::FeatureRelax)) {
    // When linker relaxation enabled, the following instruction patterns are
    // prohibited from being reordered:
    //
    // * pcalau12i $a0, %pc_hi20(s)
    //   addi.w/d $a0, $a0, %pc_lo12(s)
    //
    // * pcalau12i $a0, %got_pc_hi20(s)
    //   ld.w/d $a0, $a0, %got_pc_lo12(s)
    //
    // * pcalau12i $a0, %ld_pc_hi20(s) | %gd_pc_hi20(s)
    //   addi.w/d $a0, $a0, %got_pc_lo12(s)
    //
    // * pcalau12i $a0, %desc_pc_hi20(s)
    //   addi.w/d  $a0, $a0, %desc_pc_lo12(s)
    //   ld.w/d    $ra, $a0, %desc_ld(s)
    //   jirl      $ra, $ra, %desc_call(s)
    unsigned AddiOp = STI.is64Bit() ? LoongArch::ADDI_D : LoongArch::ADDI_W;
    unsigned LdOp = STI.is64Bit() ? LoongArch::LD_D : LoongArch::LD_W;
    switch (MI.getOpcode()) {
    case LoongArch::PCALAU12I: {
      auto MO0 = LoongArchII::getDirectFlags(MI.getOperand(1));
      auto SecondOp = std::next(MII);
      if (MO0 == LoongArchII::MO_DESC_PC_HI) {
        if (SecondOp == MIE || SecondOp->getOpcode() != AddiOp)
          break;
        auto Ld = std::next(SecondOp);
        if (Ld == MIE || Ld->getOpcode() != LdOp)
          break;
        auto MO1 = LoongArchII::getDirectFlags(SecondOp->getOperand(2));
        auto MO2 = LoongArchII::getDirectFlags(Ld->getOperand(2));
        if (MO1 == LoongArchII::MO_DESC_PC_LO && MO2 == LoongArchII::MO_DESC_LD)
          return false;
        break;
      }
      if (SecondOp == MIE ||
          (SecondOp->getOpcode() != AddiOp && SecondOp->getOpcode() != LdOp))
        break;
      auto MO1 = LoongArchII::getDirectFlags(SecondOp->getOperand(2));
      if (MO0 == LoongArchII::MO_PCREL_HI && SecondOp->getOpcode() == AddiOp &&
          MO1 == LoongArchII::MO_PCREL_LO)
        return false;
      if (MO0 == LoongArchII::MO_GOT_PC_HI && SecondOp->getOpcode() == LdOp &&
          MO1 == LoongArchII::MO_GOT_PC_LO)
        return false;
      if ((MO0 == LoongArchII::MO_LD_PC_HI ||
           MO0 == LoongArchII::MO_GD_PC_HI) &&
          SecondOp->getOpcode() == AddiOp && MO1 == LoongArchII::MO_GOT_PC_LO)
        return false;
      break;
    }
    case LoongArch::ADDI_W:
    case LoongArch::ADDI_D: {
      auto MO = LoongArchII::getDirectFlags(MI.getOperand(2));
      if (MO == LoongArchII::MO_PCREL_LO || MO == LoongArchII::MO_GOT_PC_LO)
        return false;
      break;
    }
    case LoongArch::LD_W:
    case LoongArch::LD_D: {
      auto MO = LoongArchII::getDirectFlags(MI.getOperand(2));
      if (MO == LoongArchII::MO_GOT_PC_LO)
        return false;
      break;
    }
    case LoongArch::PseudoDESC_CALL: {
      auto MO = LoongArchII::getDirectFlags(MI.getOperand(2));
      if (MO == LoongArchII::MO_DESC_CALL)
        return false;
      break;
    }
    default:
      break;
    }
  }

  return true;
}

bool LoongArchInstrInfo::isSchedulingBoundary(const MachineInstr &MI,
                                              const MachineBasicBlock *MBB,
                                              const MachineFunction &MF) const {
  if (TargetInstrInfo::isSchedulingBoundary(MI, MBB, MF))
    return true;

  if (!isSafeToMove(MI, MBB, MF))
    return true;

  return false;
}

unsigned LoongArchInstrInfo::removeBranch(MachineBasicBlock &MBB,
                                          int *BytesRemoved) const {
  if (BytesRemoved)
    *BytesRemoved = 0;
  MachineBasicBlock::iterator I = MBB.getLastNonDebugInstr();
  if (I == MBB.end())
    return 0;

  if (!I->getDesc().isBranch())
    return 0;

  // Remove the branch.
  if (BytesRemoved)
    *BytesRemoved += getInstSizeInBytes(*I);
  I->eraseFromParent();

  I = MBB.end();

  if (I == MBB.begin())
    return 1;
  --I;
  if (!I->getDesc().isConditionalBranch())
    return 1;

  // Remove the branch.
  if (BytesRemoved)
    *BytesRemoved += getInstSizeInBytes(*I);
  I->eraseFromParent();
  return 2;
}

// Inserts a branch into the end of the specific MachineBasicBlock, returning
// the number of instructions inserted.
unsigned LoongArchInstrInfo::insertBranch(
    MachineBasicBlock &MBB, MachineBasicBlock *TBB, MachineBasicBlock *FBB,
    ArrayRef<MachineOperand> Cond, const DebugLoc &DL, int *BytesAdded) const {
  if (BytesAdded)
    *BytesAdded = 0;

  // Shouldn't be a fall through.
  assert(TBB && "insertBranch must not be told to insert a fallthrough");
  assert(Cond.size() <= 3 && Cond.size() != 1 &&
         "LoongArch branch conditions have at most two components!");

  // Unconditional branch.
  if (Cond.empty()) {
    MachineInstr &MI = *BuildMI(&MBB, DL, get(LoongArch::PseudoBR)).addMBB(TBB);
    if (BytesAdded)
      *BytesAdded += getInstSizeInBytes(MI);
    return 1;
  }

  // Either a one or two-way conditional branch.
  MachineInstrBuilder MIB = BuildMI(&MBB, DL, get(Cond[0].getImm()));
  for (unsigned i = 1; i < Cond.size(); ++i)
    MIB.add(Cond[i]);
  MIB.addMBB(TBB);
  if (BytesAdded)
    *BytesAdded += getInstSizeInBytes(*MIB);

  // One-way conditional branch.
  if (!FBB)
    return 1;

  // Two-way conditional branch.
  MachineInstr &MI = *BuildMI(&MBB, DL, get(LoongArch::PseudoBR)).addMBB(FBB);
  if (BytesAdded)
    *BytesAdded += getInstSizeInBytes(MI);
  return 2;
}

void LoongArchInstrInfo::insertIndirectBranch(MachineBasicBlock &MBB,
                                              MachineBasicBlock &DestBB,
                                              MachineBasicBlock &RestoreBB,
                                              const DebugLoc &DL,
                                              int64_t BrOffset,
                                              RegScavenger *RS) const {
  assert(RS && "RegScavenger required for long branching");
  assert(MBB.empty() &&
         "new block should be inserted for expanding unconditional branch");
  assert(MBB.pred_size() == 1);

  MachineFunction *MF = MBB.getParent();
  MachineRegisterInfo &MRI = MF->getRegInfo();
  const TargetRegisterInfo *TRI = MF->getSubtarget().getRegisterInfo();
  LoongArchMachineFunctionInfo *LAFI =
      MF->getInfo<LoongArchMachineFunctionInfo>();
  bool Has32S = STI.hasFeature(LoongArch::Feature32S);

  if (!isInt<32>(BrOffset))
    report_fatal_error(
        "Branch offsets outside of the signed 32-bit range not supported");

  Register ScratchReg = MRI.createVirtualRegister(&LoongArch::GPRRegClass);
  MachineInstr *PCAI = nullptr;
  MachineInstr *ADDI = nullptr;
  auto II = MBB.end();
  unsigned ADDIOp = STI.is64Bit() ? LoongArch::ADDI_D : LoongArch::ADDI_W;

  if (Has32S) {
    PCAI = BuildMI(MBB, II, DL, get(LoongArch::PCALAU12I), ScratchReg)
               .addMBB(&DestBB, LoongArchII::MO_PCREL_HI);
    ADDI = BuildMI(MBB, II, DL, get(ADDIOp), ScratchReg)
               .addReg(ScratchReg)
               .addMBB(&DestBB, LoongArchII::MO_PCREL_LO);
  } else {
    MCSymbol *PCAddSymbol = MF->getContext().createNamedTempSymbol("pcadd_hi");
    PCAI = BuildMI(MBB, II, DL, get(LoongArch::PCADDU12I), ScratchReg)
               .addMBB(&DestBB, LoongArchII::MO_PCADD_HI);
    PCAI->setPreInstrSymbol(*MF, PCAddSymbol);
    ADDI = BuildMI(MBB, II, DL, get(ADDIOp), ScratchReg)
               .addReg(ScratchReg)
               .addSym(PCAddSymbol, LoongArchII::MO_PCADD_LO);
  }
  BuildMI(MBB, II, DL, get(LoongArch::PseudoBRIND))
      .addReg(ScratchReg, RegState::Kill)
      .addImm(0);

  RS->enterBasicBlockEnd(MBB);
  Register Scav = RS->scavengeRegisterBackwards(
      LoongArch::GPRRegClass, PCAI->getIterator(), /*RestoreAfter=*/false,
      /*SPAdj=*/0, /*AllowSpill=*/false);
  if (Scav != LoongArch::NoRegister)
    RS->setRegUsed(Scav);
  else {
    // When there is no scavenged register, it needs to specify a register.
    // Specify t8 register because it won't be used too often.
    Scav = LoongArch::R20;
    int FrameIndex = LAFI->getBranchRelaxationSpillFrameIndex();
    if (FrameIndex == -1)
      report_fatal_error("The function size is incorrectly estimated.");
    storeRegToStackSlot(MBB, PCAI, Scav, /*IsKill=*/true, FrameIndex,
                        &LoongArch::GPRRegClass, Register());
    TRI->eliminateFrameIndex(std::prev(PCAI->getIterator()),
                             /*SpAdj=*/0, /*FIOperandNum=*/1);
    PCAI->getOperand(1).setMBB(&RestoreBB);
    if (Has32S)
      ADDI->getOperand(2).setMBB(&RestoreBB);
    loadRegFromStackSlot(RestoreBB, RestoreBB.end(), Scav, FrameIndex,
                         &LoongArch::GPRRegClass, Register());
    TRI->eliminateFrameIndex(RestoreBB.back(),
                             /*SpAdj=*/0, /*FIOperandNum=*/1);
  }
  MRI.replaceRegWith(ScratchReg, Scav);
  MRI.clearVirtRegs();
}

static unsigned getOppositeBranchOpc(unsigned Opc) {
  switch (Opc) {
  default:
    llvm_unreachable("Unrecognized conditional branch");
  case LoongArch::BEQ:
    return LoongArch::BNE;
  case LoongArch::BNE:
    return LoongArch::BEQ;
  case LoongArch::BEQZ:
    return LoongArch::BNEZ;
  case LoongArch::BNEZ:
    return LoongArch::BEQZ;
  case LoongArch::BCEQZ:
    return LoongArch::BCNEZ;
  case LoongArch::BCNEZ:
    return LoongArch::BCEQZ;
  case LoongArch::BLT:
    return LoongArch::BGE;
  case LoongArch::BGE:
    return LoongArch::BLT;
  case LoongArch::BLTU:
    return LoongArch::BGEU;
  case LoongArch::BGEU:
    return LoongArch::BLTU;
  }
}

bool LoongArchInstrInfo::reverseBranchCondition(
    SmallVectorImpl<MachineOperand> &Cond) const {
  assert((Cond.size() && Cond.size() <= 3) && "Invalid branch condition!");
  Cond[0].setImm(getOppositeBranchOpc(Cond[0].getImm()));
  return false;
}

std::pair<unsigned, unsigned>
LoongArchInstrInfo::decomposeMachineOperandsTargetFlags(unsigned TF) const {
  const unsigned Mask = LoongArchII::MO_DIRECT_FLAG_MASK;
  return std::make_pair(TF & Mask, TF & ~Mask);
}

ArrayRef<std::pair<unsigned, const char *>>
LoongArchInstrInfo::getSerializableDirectMachineOperandTargetFlags() const {
  using namespace LoongArchII;
  // TODO: Add more target flags.
  static const std::pair<unsigned, const char *> TargetFlags[] = {
      {MO_CALL, "loongarch-call"},
      {MO_CALL_PLT, "loongarch-call-plt"},
      {MO_PCREL_HI, "loongarch-pcrel-hi"},
      {MO_PCREL_LO, "loongarch-pcrel-lo"},
      {MO_PCREL64_LO, "loongarch-pcrel64-lo"},
      {MO_PCREL64_HI, "loongarch-pcrel64-hi"},
      {MO_GOT_PC_HI, "loongarch-got-pc-hi"},
      {MO_GOT_PC_LO, "loongarch-got-pc-lo"},
      {MO_GOT_PC64_LO, "loongarch-got-pc64-lo"},
      {MO_GOT_PC64_HI, "loongarch-got-pc64-hi"},
      {MO_LE_HI, "loongarch-le-hi"},
      {MO_LE_LO, "loongarch-le-lo"},
      {MO_LE64_LO, "loongarch-le64-lo"},
      {MO_LE64_HI, "loongarch-le64-hi"},
      {MO_IE_PC_HI, "loongarch-ie-pc-hi"},
      {MO_IE_PC_LO, "loongarch-ie-pc-lo"},
      {MO_IE_PC64_LO, "loongarch-ie-pc64-lo"},
      {MO_IE_PC64_HI, "loongarch-ie-pc64-hi"},
      {MO_LD_PC_HI, "loongarch-ld-pc-hi"},
      {MO_GD_PC_HI, "loongarch-gd-pc-hi"},
      {MO_CALL30, "loongarch-call30"},
      {MO_CALL36, "loongarch-call36"},
      {MO_DESC_PC_HI, "loongarch-desc-pc-hi"},
      {MO_DESC_PC_LO, "loongarch-desc-pc-lo"},
      {MO_DESC64_PC_LO, "loongarch-desc64-pc-lo"},
      {MO_DESC64_PC_HI, "loongarch-desc64-pc-hi"},
      {MO_DESC_LD, "loongarch-desc-ld"},
      {MO_DESC_CALL, "loongarch-desc-call"},
      {MO_LE_HI_R, "loongarch-le-hi-r"},
      {MO_LE_ADD_R, "loongarch-le-add-r"},
      {MO_LE_LO_R, "loongarch-le-lo-r"},
      {MO_PCADD_HI, "loongarch-pcadd-hi"},
      {MO_PCADD_LO, "loongarch-pcadd-lo"},
      {MO_GOT_PCADD_HI, "loongarch-got-pcadd-hi"},
      {MO_GOT_PCADD_LO, "loongarch-got-pcadd-lo"},
      {MO_IE_PCADD_HI, "loongarch-ie-pcadd-hi"},
      {MO_IE_PCADD_LO, "loongarch-ie-pcadd-lo"},
      {MO_LD_PCADD_HI, "loongarch-ld-pcadd-hi"},
      {MO_LD_PCADD_LO, "loongarch-ld-pcadd-lo"},
      {MO_GD_PCADD_HI, "loongarch-gd-pcadd-hi"},
      {MO_GD_PCADD_LO, "loongarch-gd-pcadd-lo"},
      {MO_DESC_PCADD_HI, "loongarch-pcadd-desc-hi"},
      {MO_DESC_PCADD_LO, "loongarch-pcadd-desc-lo"}};
  return ArrayRef(TargetFlags);
}

ArrayRef<std::pair<unsigned, const char *>>
LoongArchInstrInfo::getSerializableBitmaskMachineOperandTargetFlags() const {
  using namespace LoongArchII;
  static const std::pair<unsigned, const char *> TargetFlags[] = {
      {MO_RELAX, "loongarch-relax"}};
  return ArrayRef(TargetFlags);
}

bool LoongArchInstrInfo::canFoldIntoAddrMode(const MachineInstr &MemI,
                                             Register Reg,
                                             const MachineInstr &AddrI,
                                             ExtAddrMode &AM) const {
  enum MemIOffsetType {
    Imm14Shift2,
    Imm12,
    Imm11Shift1,
    Imm10Shift2,
    Imm9Shift3,
    Imm8,
    Imm8Shift1,
    Imm8Shift2,
    Imm8Shift3
  };

  MemIOffsetType OT;
  switch (MemI.getOpcode()) {
  default:
    return false;
  case LoongArch::LDPTR_W:
  case LoongArch::LDPTR_D:
  case LoongArch::STPTR_W:
  case LoongArch::STPTR_D:
    OT = Imm14Shift2;
    break;
  case LoongArch::LD_B:
  case LoongArch::LD_H:
  case LoongArch::LD_W:
  case LoongArch::LD_D:
  case LoongArch::LD_BU:
  case LoongArch::LD_HU:
  case LoongArch::LD_WU:
  case LoongArch::ST_B:
  case LoongArch::ST_H:
  case LoongArch::ST_W:
  case LoongArch::ST_D:
  case LoongArch::FLD_S:
  case LoongArch::FLD_D:
  case LoongArch::FST_S:
  case LoongArch::FST_D:
  case LoongArch::VLD:
  case LoongArch::VST:
  case LoongArch::XVLD:
  case LoongArch::XVST:
  case LoongArch::VLDREPL_B:
  case LoongArch::XVLDREPL_B:
    OT = Imm12;
    break;
  case LoongArch::VLDREPL_H:
  case LoongArch::XVLDREPL_H:
    OT = Imm11Shift1;
    break;
  case LoongArch::VLDREPL_W:
  case LoongArch::XVLDREPL_W:
    OT = Imm10Shift2;
    break;
  case LoongArch::VLDREPL_D:
  case LoongArch::XVLDREPL_D:
    OT = Imm9Shift3;
    break;
  case LoongArch::VSTELM_B:
  case LoongArch::XVSTELM_B:
    OT = Imm8;
    break;
  case LoongArch::VSTELM_H:
  case LoongArch::XVSTELM_H:
    OT = Imm8Shift1;
    break;
  case LoongArch::VSTELM_W:
  case LoongArch::XVSTELM_W:
    OT = Imm8Shift2;
    break;
  case LoongArch::VSTELM_D:
  case LoongArch::XVSTELM_D:
    OT = Imm8Shift3;
    break;
  }

  if (MemI.getOperand(0).getReg() == Reg)
    return false;

  if ((AddrI.getOpcode() != LoongArch::ADDI_W &&
       AddrI.getOpcode() != LoongArch::ADDI_D) ||
      !AddrI.getOperand(1).isReg() || !AddrI.getOperand(2).isImm())
    return false;

  int64_t OldOffset = MemI.getOperand(2).getImm();
  int64_t Disp = AddrI.getOperand(2).getImm();
  int64_t NewOffset = OldOffset + Disp;
  if (!STI.is64Bit())
    NewOffset = SignExtend64<32>(NewOffset);

  if (!(OT == Imm14Shift2 && isShiftedInt<14, 2>(NewOffset) && STI.hasUAL()) &&
      !(OT == Imm12 && isInt<12>(NewOffset)) &&
      !(OT == Imm11Shift1 && isShiftedInt<11, 1>(NewOffset)) &&
      !(OT == Imm10Shift2 && isShiftedInt<10, 2>(NewOffset)) &&
      !(OT == Imm9Shift3 && isShiftedInt<9, 3>(NewOffset)) &&
      !(OT == Imm8 && isInt<8>(NewOffset)) &&
      !(OT == Imm8Shift1 && isShiftedInt<8, 1>(NewOffset)) &&
      !(OT == Imm8Shift2 && isShiftedInt<8, 2>(NewOffset)) &&
      !(OT == Imm8Shift3 && isShiftedInt<8, 3>(NewOffset)))
    return false;

  AM.BaseReg = AddrI.getOperand(1).getReg();
  AM.ScaledReg = 0;
  AM.Scale = 0;
  AM.Displacement = NewOffset;
  AM.Form = ExtAddrMode::Formula::Basic;
  return true;
}

MachineInstr *
LoongArchInstrInfo::emitLdStWithAddr(MachineInstr &MemI,
                                     const ExtAddrMode &AM) const {
  const DebugLoc &DL = MemI.getDebugLoc();
  MachineBasicBlock &MBB = *MemI.getParent();

  assert(AM.ScaledReg == 0 && AM.Scale == 0 &&
         "Addressing mode not supported for folding");

  unsigned MemIOp = MemI.getOpcode();
  switch (MemIOp) {
  default:
    return BuildMI(MBB, MemI, DL, get(MemIOp))
        .addReg(MemI.getOperand(0).getReg(), getDefRegState(MemI.mayLoad()))
        .addReg(AM.BaseReg)
        .addImm(AM.Displacement)
        .setMemRefs(MemI.memoperands())
        .setMIFlags(MemI.getFlags());
  case LoongArch::VSTELM_B:
  case LoongArch::VSTELM_H:
  case LoongArch::VSTELM_W:
  case LoongArch::VSTELM_D:
  case LoongArch::XVSTELM_B:
  case LoongArch::XVSTELM_H:
  case LoongArch::XVSTELM_W:
  case LoongArch::XVSTELM_D:
    return BuildMI(MBB, MemI, DL, get(MemIOp))
        .addReg(MemI.getOperand(0).getReg())
        .addReg(AM.BaseReg)
        .addImm(AM.Displacement)
        .addImm(MemI.getOperand(3).getImm())
        .setMemRefs(MemI.memoperands())
        .setMIFlags(MemI.getFlags());
  }
}

std::optional<int64_t>
LoongArchInstrInfo::getDefinedConstant(const MachineInstr &MI) const {
  switch (MI.getOpcode()) {
  default:
    return std::nullopt;
  case LoongArch::COPY: {
    if (!MI.getOperand(0).isReg())
      return std::nullopt;
    const MachineOperand &Rj = MI.getOperand(1);
    if (!Rj.isReg() || Rj.getReg() != LoongArch::R0)
      return std::nullopt;
    return 0;
  }
  case LoongArch::ORI:
  case LoongArch::ADDI_W:
  case LoongArch::ADDI_D: {
    if (!MI.getOperand(0).isReg())
      return std::nullopt;
    const MachineOperand &Rj = MI.getOperand(1);
    if (!Rj.isReg() || Rj.getReg() != LoongArch::R0)
      return std::nullopt;
    if (!MI.getOperand(2).isImm() ||
        MI.getOperand(2).getTargetFlags() != LoongArchII::MO_None)
      return std::nullopt;
    return MI.getOperand(2).getImm();
  }
  case LoongArch::LU12I_W:
    if (!MI.getOperand(0).isReg())
      return std::nullopt;
    if (!MI.getOperand(1).isImm() ||
        MI.getOperand(1).getTargetFlags() != LoongArchII::MO_None)
      return std::nullopt;
    return SignExtend64<32>(static_cast<uint64_t>(MI.getOperand(1).getImm())
                            << 12);
  }
}

bool LoongArchInstrInfo::getConstValDefinedInReg(const MachineInstr &MI,
                                                 const Register Reg,
                                                 int64_t &ImmVal) const {
  if (MI.getNumDefs() != 1 || MI.getNumExplicitDefs() != 1 ||
      !MI.getOperand(0).isReg() || MI.getOperand(0).getReg() != Reg)
    return false;
  if (std::optional<int64_t> C = getDefinedConstant(MI)) {
    ImmVal = *C;
    return true;
  }
  return false;
}

bool LoongArchInstrInfo::foldZeroIntoR0(MachineInstr &MI, Register Reg) const {
  // AM* instructions have different behaviors per register encoding
  // combination.
  if (LoongArchII::isSubjectToAMORdConstraint(MI.getDesc().TSFlags))
    return false;

  // It's unlikely that there will be 4+ replaceable operands in one
  // instruction.
  SmallVector<unsigned, 4> Replaceables;

  for (const auto &[Idx, Op] : enumerate(MI.operands())) {
    if (!Op.isReg() || Op.getReg() != Reg)
      continue;
    if (Op.isDef() || MI.isRegTiedToDefOperand(static_cast<unsigned>(Idx)))
      continue;
    const TargetRegisterClass *RC =
        getRegClass(MI.getDesc(), static_cast<unsigned>(Idx));
    if (!RC || !RC->contains(LoongArch::R0))
      continue;
    Replaceables.emplace_back(Idx);
  }
  if (Replaceables.empty())
    return false;

  for (unsigned Idx : Replaceables)
    MI.getOperand(Idx).setReg(LoongArch::R0);
  return true;
}

bool LoongArchInstrInfo::foldConstantIntoImm(MachineInstr &MI, Register Reg,
                                             int64_t C) const {
  const auto foldRjRkCommutativeTo = [&](unsigned NewOpc) {
    MachineOperand &Rj = MI.getOperand(1);
    MachineOperand &Rk = MI.getOperand(2);
    assert(Rj.isReg() && Rk.isReg());
    if (Rj.getReg() == Reg) {
      if (!commuteInstruction(MI, /*NewMI=*/false, 1, 2))
        return false;
    } else if (Rk.getReg() != Reg) {
      return false;
    }
    MI.setDesc(get(NewOpc));
    Rk.ChangeToImmediate(C);
    return true;
  };
  const auto foldRjRkIndexedMemTo = [&](unsigned NewOpc) {
    MachineOperand &Rj = MI.getOperand(1);
    MachineOperand &Rk = MI.getOperand(2);
    assert(Rj.isReg() && Rk.isReg());
    if (Rj.getReg() == Reg) {
      // Put Rk into Rj to commute. We can't use commuteInstruction() here
      // because the LDX and STX family are not commutable in the arithmetic
      // sense. Their Rj and Rk may behave differently in performance. So we
      // roll our own poor people's version.
      Rj.setReg(Rk.getReg());
      Rj.setSubReg(Rk.getSubReg());
      Rj.setIsKill(Rk.isKill());
      Rj.setIsUndef(Rk.isUndef());
      Rj.setIsInternalRead(Rk.isInternalRead());
      if (Rk.getReg().isPhysical())
        Rj.setIsRenamable(Rk.isRenamable());
    } else if (Rk.getReg() != Reg) {
      return false;
    }
    MI.setDesc(get(NewOpc));
    Rk.ChangeToImmediate(C);
    return true;
  };
  const auto foldRkTo = [&](unsigned NewOpc) {
    MachineOperand &Rk = MI.getOperand(2);
    assert(Rk.isReg());
    if (Rk.getReg() != Reg)
      return false;
    MI.setDesc(get(NewOpc));
    Rk.ChangeToImmediate(C);
    return true;
  };

  switch (MI.getOpcode()) {
  default:
    return false;
  case LoongArch::ADD_D:
    if (!isInt<12>(C))
      return false;
    return foldRjRkCommutativeTo(LoongArch::ADDI_D);
  case LoongArch::ADD_W:
    if (!isInt<12>(C))
      return false;
    return foldRjRkCommutativeTo(LoongArch::ADDI_W);
  case LoongArch::AND:
    if (!isUInt<12>(C))
      return false;
    return foldRjRkCommutativeTo(LoongArch::ANDI);
  case LoongArch::OR:
    if (!isUInt<12>(C))
      return false;
    return foldRjRkCommutativeTo(LoongArch::ORI);
  case LoongArch::XOR:
    if (!isUInt<12>(C))
      return false;
    return foldRjRkCommutativeTo(LoongArch::XORI);
  case LoongArch::SLT:
    if (!isInt<12>(C))
      return false;
    return foldRkTo(LoongArch::SLTI);
  case LoongArch::SLTU:
    if (!isInt<12>(C))
      return false;
    return foldRkTo(LoongArch::SLTUI);
  case LoongArch::SLL_D:
    if (!isUInt<6>(C))
      return false;
    return foldRkTo(LoongArch::SLLI_D);
  case LoongArch::SLL_W:
    if (!isUInt<5>(C))
      return false;
    return foldRkTo(LoongArch::SLLI_W);
  case LoongArch::SRL_D:
    if (!isUInt<6>(C))
      return false;
    return foldRkTo(LoongArch::SRLI_D);
  case LoongArch::SRL_W:
    if (!isUInt<5>(C))
      return false;
    return foldRkTo(LoongArch::SRLI_W);
  case LoongArch::SRA_D:
    if (!isUInt<6>(C))
      return false;
    return foldRkTo(LoongArch::SRAI_D);
  case LoongArch::SRA_W:
    if (!isUInt<5>(C))
      return false;
    return foldRkTo(LoongArch::SRAI_W);
  case LoongArch::ROTR_D:
    if (!isUInt<6>(C))
      return false;
    return foldRkTo(LoongArch::ROTRI_D);
  case LoongArch::ROTR_W:
    if (!isUInt<5>(C))
      return false;
    return foldRkTo(LoongArch::ROTRI_W);
  case LoongArch::LDX_B:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::LD_B);
  case LoongArch::LDX_H:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::LD_H);
  case LoongArch::LDX_W:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::LD_W);
  case LoongArch::LDX_D:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::LD_D);
  case LoongArch::LDX_BU:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::LD_BU);
  case LoongArch::LDX_HU:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::LD_HU);
  case LoongArch::LDX_WU:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::LD_WU);
  case LoongArch::STX_B:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::ST_B);
  case LoongArch::STX_H:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::ST_H);
  case LoongArch::STX_W:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::ST_W);
  case LoongArch::STX_D:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::ST_D);
  case LoongArch::FLDX_S:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::FLD_S);
  case LoongArch::FLDX_D:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::FLD_D);
  case LoongArch::FSTX_S:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::FST_S);
  case LoongArch::FSTX_D:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::FST_D);
  case LoongArch::VLDX:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::VLD);
  case LoongArch::VSTX:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::VST);
  case LoongArch::XVLDX:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::XVLD);
  case LoongArch::XVSTX:
    if (!isInt<12>(C))
      return false;
    return foldRjRkIndexedMemTo(LoongArch::XVST);
  }
}

bool LoongArchInstrInfo::foldImmediate(MachineInstr &UseMI, MachineInstr &DefMI,
                                       Register Reg,
                                       MachineRegisterInfo *MRI) const {
  int64_t C;
  if (!getConstValDefinedInReg(DefMI, Reg, C))
    return false;

  bool Folded = foldConstantIntoImm(UseMI, Reg, C);
  if (C == 0)
    Folded |= foldZeroIntoR0(UseMI, Reg);
  if (!Folded)
    return false;

  if (Reg.isVirtual() && MRI->use_nodbg_empty(Reg))
    DefMI.eraseFromBundle();
  return true;
}

bool LoongArchInstrInfo::optimizeCondBranch(MachineInstr &MI) const {
  switch (MI.getOpcode()) {
  default:
    return false;
  case LoongArch::BEQZ:
  case LoongArch::BNEZ:
    break;
  }

  const MachineOperand &Cond = MI.getOperand(0);
  if (!Cond.isReg() || !Cond.getReg().isVirtual())
    return false;

  MachineBasicBlock *MBB = MI.getParent();
  const MachineRegisterInfo &MRI = MBB->getParent()->getRegInfo();
  if (!MRI.hasOneNonDBGUse(Cond.getReg()))
    return false;

  MachineInstr *DefMI = MRI.getVRegDef(Cond.getReg());
  if (!DefMI || DefMI->getParent() != MBB)
    return false;

  unsigned NewOpc;
  switch (DefMI->getOpcode()) {
  default:
    return false;
  case LoongArch::SLT:
    NewOpc =
        MI.getOpcode() == LoongArch::BNEZ ? LoongArch::BLT : LoongArch::BGE;
    break;
  case LoongArch::SLTU:
    NewOpc =
        MI.getOpcode() == LoongArch::BNEZ ? LoongArch::BLTU : LoongArch::BGEU;
    break;
  }

  MachineOperand &LHS = DefMI->getOperand(1);
  MachineOperand &RHS = DefMI->getOperand(2);
  Register LHSReg = LHS.getReg();
  Register RHSReg = RHS.getReg();

  if (!((LHSReg.isVirtual() && MRI.getVRegDef(LHSReg)) ||
        RegInfo.isConstantPhysReg(LHSReg)) ||
      !((RHSReg.isVirtual() && MRI.getVRegDef(RHSReg)) ||
        RegInfo.isConstantPhysReg(RHSReg)))
    return false;

  BuildMI(*MBB, MI, MI.getDebugLoc(), get(NewOpc))
      .addReg(LHSReg)
      .addReg(RHSReg)
      .addMBB(MI.getOperand(1).getMBB());
  MI.eraseFromParent();
  return true;
}

// Look for opportunities to combine patterns like (SLL.W Y (ANDI X 0b...11111))
// into (SLL.W Y X).
static bool getAndiShiftRegPatterns(const MachineInstr &Root,
                                    SmallVectorImpl<unsigned> &Patterns) {
  unsigned ShamtBits;
  switch (Root.getOpcode()) {
  default:
    return false;
  case LoongArch::SLL_W:
  case LoongArch::SRL_W:
  case LoongArch::SRA_W:
  case LoongArch::ROTR_W:
    ShamtBits = 5;
    break;
  case LoongArch::SLL_D:
  case LoongArch::SRL_D:
  case LoongArch::SRA_D:
  case LoongArch::ROTR_D:
    ShamtBits = 6;
    break;
  }

  const MachineOperand &Y = Root.getOperand(1);
  const MachineOperand &ShiftRkMO = Root.getOperand(2);
  if (!Y.isReg() || !Y.getReg().isVirtual() || !ShiftRkMO.isReg() ||
      !ShiftRkMO.getReg().isVirtual())
    return false;

  const MachineInstr *ShiftRkDefMI =
      Root.getMF()->getRegInfo().getVRegDef(ShiftRkMO.getReg());
  if (!ShiftRkDefMI || ShiftRkDefMI->getOpcode() != LoongArch::ANDI)
    return false;

  const MachineOperand &X = ShiftRkDefMI->getOperand(1);
  const MachineOperand &MaskMO = ShiftRkDefMI->getOperand(2);
  if (!X.isReg() || !X.getReg().isVirtual() || !MaskMO.isImm())
    return false;

  // Reject if LSBs of the shift's Rk are touched by ANDI.
  if (static_cast<unsigned>(
          llvm::countr_one(static_cast<uint64_t>(MaskMO.getImm()))) < ShamtBits)
    return false;

  Patterns.emplace_back(LoongArchMachineCombinerPattern::ANDI_SHIFTREG_OP2);
  return true;
}

bool LoongArchInstrInfo::getMachineCombinerPatterns(
    MachineInstr &Root, SmallVectorImpl<unsigned> &Patterns,
    bool DoRegPressureReduce) const {
  if (getAndiShiftRegPatterns(Root, Patterns))
    return true;

  return TargetInstrInfo::getMachineCombinerPatterns(Root, Patterns,
                                                     DoRegPressureReduce);
}

// (SLL.W Y (ANDI X 0b...11111))
// ->
// (SLL.W Y X)
static void genAndiShiftReg(const MachineRegisterInfo &MRI,
                            const TargetInstrInfo *TII, MachineInstr &Root,
                            unsigned Pattern,
                            SmallVectorImpl<MachineInstr *> &InsInstrs,
                            SmallVectorImpl<MachineInstr *> &DelInstrs) {
  assert(Pattern == LoongArchMachineCombinerPattern::ANDI_SHIFTREG_OP2);

  Register ShiftRk = Root.getOperand(2).getReg();
  MachineInstr *AndiMI = MRI.getVRegDef(ShiftRk);

  const MachineOperand &Dst = Root.getOperand(0);
  const MachineOperand &X = AndiMI->getOperand(1);
  const MachineOperand &Y = Root.getOperand(1);

  InsInstrs.emplace_back(BuildMI(*Root.getMF(), Root.getDebugLoc(),
                                 TII->get(Root.getOpcode()), Dst.getReg())
                             .addReg(Y.getReg())
                             .addReg(X.getReg()));

  if (MRI.hasOneNonDBGUse(ShiftRk))
    DelInstrs.emplace_back(AndiMI);
  DelInstrs.emplace_back(&Root);
}

void LoongArchInstrInfo::genAlternativeCodeSequence(
    MachineInstr &Root, unsigned Pattern,
    SmallVectorImpl<MachineInstr *> &InsInstrs,
    SmallVectorImpl<MachineInstr *> &DelInstrs,
    DenseMap<Register, unsigned> &InstIdxForVirtReg) const {
  MachineFunction *MF = Root.getMF();
  const MachineRegisterInfo &MRI = MF->getRegInfo();
  const TargetInstrInfo *TII = MF->getSubtarget().getInstrInfo();

  switch (Pattern) {
  default:
    TargetInstrInfo::genAlternativeCodeSequence(Root, Pattern, InsInstrs,
                                                DelInstrs, InstIdxForVirtReg);
    return;
  case LoongArchMachineCombinerPattern::ANDI_SHIFTREG_OP2:
    genAndiShiftReg(MRI, TII, Root, Pattern, InsInstrs, DelInstrs);
    break;
  }
}

std::optional<DestSourcePair>
LoongArchInstrInfo::isCopyInstrImpl(const MachineInstr &MI) const {
  const bool Is64 = STI.is64Bit();

  const auto isImm = [&](unsigned Idx, int64_t Value) {
    const MachineOperand &Operand = MI.getOperand(Idx);
    return Operand.isImm() &&
           Operand.getTargetFlags() == LoongArchII::MO_None &&
           Operand.getImm() == Value;
  };
  const auto isR0 = [&](unsigned Idx) {
    const MachineOperand &Operand = MI.getOperand(Idx);
    return Operand.isReg() && Operand.getReg() == LoongArch::R0;
  };

  if (MI.getNumOperands() == 0)
    return std::nullopt;

  // TableGen-classified moves.
  if (MI.isMoveReg())
    return DestSourcePair{MI.getOperand(0), MI.getOperand(1)};

  const MachineOperand &Rd = MI.getOperand(0);

  switch (MI.getOpcode()) {
  default:
    return std::nullopt;
  case LoongArch::OR: {
    const MachineOperand &Rj = MI.getOperand(1);
    const MachineOperand &Rk = MI.getOperand(2);
    if (Rj.isReg() && isR0(2))
      return DestSourcePair{Rd, Rj};
    if (isR0(1) && Rk.isReg())
      return DestSourcePair{Rd, Rk};
    return std::nullopt;
  }
  case LoongArch::ORI:
  case LoongArch::XORI:
  case LoongArch::VORI_B:
  case LoongArch::XVORI_B: {
    const MachineOperand &Rj = MI.getOperand(1);
    if (Rj.isReg() && isImm(2, 0))
      return DestSourcePair{Rd, Rj};
    return std::nullopt;
  }
  case LoongArch::ADDI_D:
  case LoongArch::ADDU16I_D:
  case LoongArch::SLLI_D:
  case LoongArch::SRLI_D:
  case LoongArch::SRAI_D:
  case LoongArch::ROTRI_D: {
    const MachineOperand &Rj = MI.getOperand(1);
    if (!Is64)
      return std::nullopt;
    if (Rj.isReg() && isImm(2, 0))
      return DestSourcePair{Rd, Rj};
    return std::nullopt;
  }
  case LoongArch::ADDI_W:
  case LoongArch::SLLI_W:
  case LoongArch::SRLI_W:
  case LoongArch::SRAI_W:
  case LoongArch::ROTRI_W: {
    const MachineOperand &Rj = MI.getOperand(1);
    if (Is64)
      return std::nullopt;
    if (Rj.isReg() && isImm(2, 0))
      return DestSourcePair{Rd, Rj};
    return std::nullopt;
  }
  case LoongArch::ADD_D: {
    const MachineOperand &Rj = MI.getOperand(1);
    const MachineOperand &Rk = MI.getOperand(2);
    if (!Is64)
      return std::nullopt;
    if (Rj.isReg() && isR0(2))
      return DestSourcePair{Rd, Rj};
    if (isR0(1) && Rk.isReg())
      return DestSourcePair{Rd, Rk};
    return std::nullopt;
  }
  case LoongArch::SUB_D:
  case LoongArch::SLL_D:
  case LoongArch::SRL_D:
  case LoongArch::SRA_D:
  case LoongArch::ROTR_D: {
    const MachineOperand &Rj = MI.getOperand(1);
    if (!Is64)
      return std::nullopt;
    if (Rj.isReg() && isR0(2))
      return DestSourcePair{Rd, Rj};
    return std::nullopt;
  }
  case LoongArch::ADD_W: {
    const MachineOperand &Rj = MI.getOperand(1);
    const MachineOperand &Rk = MI.getOperand(2);
    if (Is64)
      return std::nullopt;
    if (Rj.isReg() && isR0(2))
      return DestSourcePair{Rd, Rj};
    if (isR0(1) && Rk.isReg())
      return DestSourcePair{Rd, Rk};
    return std::nullopt;
  }
  case LoongArch::SUB_W:
  case LoongArch::SLL_W:
  case LoongArch::SRL_W:
  case LoongArch::SRA_W:
  case LoongArch::ROTR_W: {
    const MachineOperand &Rj = MI.getOperand(1);
    if (Is64)
      return std::nullopt;
    if (Rj.isReg() && isR0(2))
      return DestSourcePair{Rd, Rj};
    return std::nullopt;
  }
  }
}

// Returns true if this is the sext.w pattern, addi.w rd, rs, 0.
bool LoongArch::isSEXT_W(const MachineInstr &MI) {
  return MI.getOpcode() == LoongArch::ADDI_W && MI.getOperand(1).isReg() &&
         MI.getOperand(2).isImm() && MI.getOperand(2).getImm() == 0;
}
