//===-- RISCVRegisterInfo.h - RISC-V Register Information Impl --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the RISC-V implementation of the TargetRegisterInfo class.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVREGISTERINFO_H
#define LLVM_LIB_TARGET_RISCV_RISCVREGISTERINFO_H

#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/TargetParser/RISCVTargetParser.h"
#include <bitset>

#define GET_REGINFO_HEADER
#include "RISCVGenRegisterInfo.inc"

namespace llvm {

class CCValAssign;

namespace RISCVRI {
enum : uint8_t {
  // The IsVRegClass value of this RegisterClass.
  IsVRegClassShift = 0,
  IsVRegClassShiftMask = 0b1 << IsVRegClassShift,
  // The VLMul value of this RegisterClass. This value is valid iff IsVRegClass
  // is true.
  VLMulShift = IsVRegClassShift + 1,
  VLMulShiftMask = 0b11 << VLMulShift,

  // The NF value of this RegisterClass. This value is valid iff IsVRegClass is
  // true.
  NFShift = VLMulShift + 2,
  NFShiftMask = 0b111 << NFShift,
};

/// Register allocation hints for Zilsd register pairs
enum {
  // Used for Zilsd LD/SD register pairs
  RegPairOdd = 1,
  RegPairEven = 2,
};

/// \returns the IsVRegClass for the register class.
static inline bool isVRegClass(uint8_t TSFlags) {
  return (TSFlags & IsVRegClassShiftMask) >> IsVRegClassShift;
}

/// \returns the LMUL for the register class.
static inline RISCVVType::VLMUL getLMul(uint8_t TSFlags) {
  return static_cast<RISCVVType::VLMUL>((TSFlags & VLMulShiftMask) >>
                                        VLMulShift);
}

/// \returns the NF for the register class.
static inline unsigned getNF(uint8_t TSFlags) {
  return static_cast<unsigned>((TSFlags & NFShiftMask) >> NFShift) + 1;
}
} // namespace RISCVRI

struct RISCVRegisterInfo : public RISCVGenRegisterInfo {

  /// \p UserReservedXRegs is the set of X registers reserved by the reserve-xN
  /// features, indexed by N.
  RISCVRegisterInfo(unsigned HwMode, const std::bitset<32> &UserReservedXRegs);

  const uint32_t *getCallPreservedMask(const MachineFunction &MF,
                                       CallingConv::ID) const override;

  /// Return the call preserved mask of a preserve_mostcc callee, which does
  /// not preserve the registers it uses to return a value (\p RetLocs).
  const uint32_t *
  getPreserveMostCallPreservedMask(MachineFunction &MF,
                                   ArrayRef<CCValAssign> RetLocs) const;

  unsigned getCSRCost() const override {
    // The cost will be compared against BlockFrequency where entry has the
    // value of 1 << 14. A value of 5 will choose to spill or split cold
    // path instead of using a callee-saved register.
    return 5;
  }

  const MCPhysReg *getCalleeSavedRegs(const MachineFunction *MF) const override;

  const TargetRegisterClass *
  getConstrainedRegClassForReg(Register Reg,
                               const MachineRegisterInfo &MRI) const override;

  const TargetRegisterClass *
  getRegClassForTypeOnBank(LLT Ty, const RegisterBank &RB, bool Is64Bit) const;

  const MCPhysReg *getIPRACSRegs(const MachineFunction *MF) const override;

  BitVector getReservedRegs(const MachineFunction &MF) const override;

  /// Returns true if \p Reg is, or overlaps, a register reserved by the
  /// reserve-xN features, e.g. X10_W, X10_H or a GPRPair containing X10.
  bool isRegisterReservedByUser(MCRegister Reg) const {
    return UserReservedRegs.test(Reg.id());
  }
  bool isAsmClobberable(const MachineFunction &MF,
                        MCRegister PhysReg) const override;

  const uint32_t *getNoPreservedMask() const override;

  // Update DestReg to have the value SrcReg plus an offset.  This is
  // used during frame layout, and we may need to ensure that if we
  // split the offset internally that the DestReg is always aligned,
  // assuming that source reg was.
  void adjustReg(MachineBasicBlock &MBB, MachineBasicBlock::iterator II,
                 const DebugLoc &DL, Register DestReg, Register SrcReg,
                 StackOffset Offset, MachineInstr::MIFlag Flag,
                 MaybeAlign RequiredAlign) const;

  bool eliminateFrameIndex(MachineBasicBlock::iterator MI, int SPAdj,
                           unsigned FIOperandNum,
                           RegScavenger *RS = nullptr) const override;

  bool requiresVirtualBaseRegisters(const MachineFunction &MF) const override;

  bool needsFrameBaseReg(MachineInstr *MI, int64_t Offset) const override;

  bool isFrameOffsetLegal(const MachineInstr *MI, Register BaseReg,
                          int64_t Offset) const override;

  Register materializeFrameBaseRegister(MachineBasicBlock *MBB, int FrameIdx,
                                        int64_t Offset) const override;

  void resolveFrameIndex(MachineInstr &MI, Register BaseReg,
                         int64_t Offset) const override;

  int64_t getFrameIndexInstrOffset(const MachineInstr *MI,
                                   int Idx) const override;

  void lowerSegmentSpillReload(MachineBasicBlock::iterator II,
                               bool IsSpill) const;

  Register getFrameRegister(const MachineFunction &MF) const override;

  bool isArgumentRegister(const MachineFunction &MF,
                          MCRegister Reg) const override;

  StringRef getRegAsmName(MCRegister Reg) const override;

  bool requiresRegisterScavenging(const MachineFunction &MF) const override {
    return true;
  }

  bool requiresFrameIndexScavenging(const MachineFunction &MF) const override {
    return true;
  }

  const TargetRegisterClass *
  getLargestLegalSuperClass(const TargetRegisterClass *RC,
                            const MachineFunction &) const override;

  void getOffsetOpcodes(const StackOffset &Offset,
                        SmallVectorImpl<uint64_t> &Ops) const override;

  // Returns the even and odd GPRs that make up a GPRPair register. X0_Pair has
  // no real odd subregister, so both halves are X0.
  std::pair<Register, Register> getGPRPairSubRegs(MCRegister Pair) const;

  unsigned getRegisterCostTableIndex(const MachineFunction &MF) const override;

  float getSpillWeightScaleFactor(const TargetRegisterClass *RC) const override;

  bool getRegAllocationHints(Register VirtReg, ArrayRef<MCPhysReg> Order,
                             SmallSetVector<MCPhysReg, 16> &Hints,
                             const MachineFunction &MF, const VirtRegMap *VRM,
                             const LiveRegMatrix *Matrix) const override;

  void updateRegAllocHint(Register Reg, Register NewReg,
                          MachineFunction &MF) const override;

  MCRegister findVRegWithEncoding(const TargetRegisterClass &RegClass,
                                  uint16_t Encoding) const;

  static bool isVRRegClass(const TargetRegisterClass *RC) {
    return RISCVRI::isVRegClass(RC->TSFlags) &&
           RISCVRI::getNF(RC->TSFlags) == 1;
  }

  static bool isVRNRegClass(const TargetRegisterClass *RC) {
    return RISCVRI::isVRegClass(RC->TSFlags) && RISCVRI::getNF(RC->TSFlags) > 1;
  }

  static bool isRVVRegClass(const TargetRegisterClass *RC) {
    return RISCVRI::isVRegClass(RC->TSFlags);
  }

  static bool isFPRegister(MCRegister Reg) {
    return RISCV::FPR16RegClass.contains(Reg) ||
           RISCV::FPR32RegClass.contains(Reg) ||
           RISCV::FPR64RegClass.contains(Reg) ||
           RISCV::FPR128RegClass.contains(Reg);
  }

private:
  // The registers reserved by the reserve-xN features and all their aliases.
  BitVector UserReservedRegs;
};
} // namespace llvm

#endif
