//===-- AArch64MCTargetDesc.h - AArch64 Target Descriptions -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides AArch64 specific target descriptions.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AARCH64_MCTARGETDESC_AARCH64MCTARGETDESC_H
#define LLVM_LIB_TARGET_AARCH64_MCTARGETDESC_AARCH64MCTARGETDESC_H

#include "llvm/MC/MCInstrDesc.h"
#include "llvm/Support/DataTypes.h"

#include <memory>

namespace llvm {
class formatted_raw_ostream;
class MCAsmBackend;
class MCCodeEmitter;
class MCContext;
class MCInst;
class MCInstrDesc;
class MCInstrInfo;
class MCInstPrinter;
class MCRegisterInfo;
class MCObjectTargetWriter;
class MCStreamer;
struct MCSchedClassDesc;
class MCSubtargetInfo;
class MCTargetOptions;
class MCTargetStreamer;
class Target;
class Triple;

MCCodeEmitter *createAArch64MCCodeEmitter(const MCInstrInfo &MCII,
                                          MCContext &Ctx);
MCAsmBackend *createAArch64leAsmBackend(const Target &T,
                                        const MCSubtargetInfo &STI,
                                        const MCRegisterInfo &MRI,
                                        const MCTargetOptions &Options);
MCAsmBackend *createAArch64beAsmBackend(const Target &T,
                                        const MCSubtargetInfo &STI,
                                        const MCRegisterInfo &MRI,
                                        const MCTargetOptions &Options);

std::unique_ptr<MCObjectTargetWriter>
createAArch64ELFObjectWriter(uint8_t OSABI, bool IsILP32);

std::unique_ptr<MCObjectTargetWriter>
createAArch64MachObjectWriter(uint32_t CPUType, uint32_t CPUSubtype,
                              bool IsILP32);

std::unique_ptr<MCObjectTargetWriter>
createAArch64WinCOFFObjectWriter(const Triple &TheTriple);

MCTargetStreamer *createAArch64AsmTargetStreamer(MCStreamer &S,
                                                 formatted_raw_ostream &OS,
                                                 MCInstPrinter *InstPrint);

namespace AArch64_MC {
void initLLVMToCVRegMapping(MCRegisterInfo *MRI);
bool isHForm(const MCInst &MI, const MCInstrInfo *MCII);
bool isQForm(const MCInst &MI, const MCInstrInfo *MCII);
bool isFpOrNEON(const MCInst &MI, const MCInstrInfo *MCII);

/// Whether \p Opc is a multiply-accumulate whose accumulator, operand 3, the
/// Cortex-A53 forwards from an earlier multiply or multiply-accumulate.
bool isA53AccumulatingMAC(unsigned Opc);

/// The issue slots the Cortex-A53 multiply-accumulate forwarding window counts
/// for an instruction between the producer and the accumulating consumer: two
/// for one that uses the multiplier, for a bitfield insert, for a pair or
/// write-back load or store, for a 128-bit load or store and for an FP/ASIMD
/// operation that takes both FP/ASIMD lanes or cannot be the younger
/// instruction of a pair, one otherwise. The forwarding is lost once two slots
/// are counted. \p SCDesc is the resolved scheduling class of the instruction.
unsigned getA53MACForwardingSlots(const MCInstrDesc &Desc,
                                  const MCSubtargetInfo &STI,
                                  const MCSchedClassDesc &SCDesc);
} // namespace AArch64_MC

namespace AArch64 {
enum OperandType {
  OPERAND_IMPLICIT_IMM_0 = MCOI::OPERAND_FIRST_TARGET,
  OPERAND_SHIFT_MSL,
  OPERAND_SHIFTED_REGISTER,
  OPERAND_SHIFTED_IMMEDIATE,
  OPERAND_IMM_UINT1,
  OPERAND_IMM_UINT4plus1,
  OPERAND_IMM_UINT5,
  OPERAND_IMM_UINT8,
};
} // namespace AArch64

} // namespace llvm

// Defines symbolic names for AArch64 registers.  This defines a mapping from
// register name to register number.
//
#define GET_REGINFO_ENUM
#include "AArch64GenRegisterInfo.inc"

// Defines symbolic names for the AArch64 instructions.
//
#define GET_INSTRINFO_ENUM
#define GET_INSTRINFO_MC_HELPER_DECLS
#include "AArch64GenInstrInfo.inc"

#define GET_SUBTARGETINFO_ENUM
#include "AArch64GenSubtargetInfo.inc"

#endif
