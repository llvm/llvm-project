//===-- BPFAsmBackend.cpp - BPF Assembler Backend -------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/BPFMCFixups.h"
#include "MCTargetDesc/BPFMCTargetDesc.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAssembler.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/MathExtras.h"
#include <cassert>
#include <cstdint>

using namespace llvm;

namespace {

class BPFAsmBackend : public MCAsmBackend {
public:
  BPFAsmBackend(llvm::endianness Endian) : MCAsmBackend(Endian) {}
  ~BPFAsmBackend() override = default;

  void applyFixup(const MCFragment &, const MCFixup &, const MCValue &Target,
                  uint8_t *Data, uint64_t Value, bool IsResolved) override;

  std::unique_ptr<MCObjectTargetWriter>
  createObjectTargetWriter() const override;

  MCFixupKindInfo getFixupKindInfo(MCFixupKind Kind) const override;

  bool writeNopData(raw_ostream &OS, uint64_t Count,
                    const MCSubtargetInfo *STI) const override;

private:
  void reportValueTooLarge(const MCFixup &Fixup, uint64_t Value, unsigned Size);
};

} // end anonymous namespace

MCFixupKindInfo BPFAsmBackend::getFixupKindInfo(MCFixupKind Kind) const {
  const static MCFixupKindInfo Infos[BPF::NumTargetFixupKinds] = {
      {"FK_BPF_PCRel_4", 0, 32, 0},
  };

  if (Kind < FirstTargetFixupKind)
    return MCAsmBackend::getFixupKindInfo(Kind);

  assert(unsigned(Kind - FirstTargetFixupKind) < BPF::NumTargetFixupKinds &&
         "Invalid kind!");
  return Infos[Kind - FirstTargetFixupKind];
}

bool BPFAsmBackend::writeNopData(raw_ostream &OS, uint64_t Count,
                                 const MCSubtargetInfo *STI) const {
  if ((Count % 8) != 0)
    return false;

  for (uint64_t i = 0; i < Count; i += 8)
    support::endian::write<uint64_t>(OS, 0x15000000, Endian);

  return true;
}

void BPFAsmBackend::reportValueTooLarge(const MCFixup &Fixup, uint64_t Value,
                                        unsigned Size) {
  getContext().reportError(Fixup.getLoc(),
                           "value of " + Twine(int64_t(Value)) +
                               " is too large for field of " + Twine(Size) +
                               (Size == 1 ? " byte" : " bytes"));
}

void BPFAsmBackend::applyFixup(const MCFragment &F, const MCFixup &Fixup,
                               const MCValue &Target, uint8_t *Data,
                               uint64_t Value, bool IsResolved) {
  maybeAddReloc(F, Fixup, Target, Value, IsResolved);
  bool IsJump = (Fixup.getKind() == FK_Data_2 && Fixup.isPCRel()) ||
                Fixup.getKind() == BPF::FK_BPF_PCRel_4;
  // The object writer has reported an unresolved jump, and Value is then a
  // relocation addend rather than a displacement.
  if (IsJump && !IsResolved)
    return;
  bool IsData = (Fixup.getKind() == FK_Data_1 || Fixup.getKind() == FK_Data_2 ||
                 Fixup.getKind() == FK_Data_4) &&
                !Fixup.isPCRel();
  // BPF ELF uses REL relocations, so the addend of an unresolved fixup is
  // written to the field as well. The object writer has reported 1- and 2-byte
  // data relocations. As on X86, the signedness of an unresolved fixup is
  // unknown, so any magnitude that fits the field is accepted.
  if (IsData && (IsResolved || Fixup.getKind() == FK_Data_4)) {
    unsigned Bits = getFixupKindInfo(Fixup.getKind()).TargetSize;
    if (IsResolved ? !isIntN(Bits, int64_t(Value)) && !isUIntN(Bits, Value)
                   : !isUIntN(Bits, Value) && !isUIntN(Bits, -Value))
      reportValueTooLarge(Fixup, Value, Bits / 8);
  }
  if (Fixup.getKind() == FK_SecRel_8) {
    // The Value is 0 for global variables, and the in-section offset
    // for static variables. Write to the immediate field of the inst.
    // An unresolved value is the addend of an R_BPF_64_64 relocation, which
    // libbpf adds to the symbol offset modulo 2^32. A resolved value is a
    // constant, and its high word goes to the immediate of the second
    // instruction, as BPFMCCodeEmitter writes a constant operand.
    if (!IsResolved && !isUInt<32>(Value) && !isUInt<32>(-Value))
      reportValueTooLarge(Fixup, Value, 4);
    support::endian::write<uint32_t>(Data + 4, static_cast<uint32_t>(Value),
                                     Endian);
    if (IsResolved)
      support::endian::write<uint32_t>(
          Data + 12, static_cast<uint32_t>(Value >> 32), Endian);
  } else if (Fixup.getKind() == FK_Data_4 && !Fixup.isPCRel()) {
    support::endian::write<uint32_t>(Data, Value, Endian);
  } else if (Fixup.getKind() == FK_Data_8) {
    support::endian::write<uint64_t>(Data, Value, Endian);
  } else if (Fixup.getKind() == FK_Data_2 && !Fixup.isPCRel()) {
    support::endian::write<uint16_t>(Data, Value, Endian);
  } else if (Fixup.getKind() == FK_Data_1) {
    *Data = static_cast<uint8_t>(Value);
  } else if (Fixup.getKind() == FK_Data_4 && Fixup.isPCRel()) {
    Value = (uint32_t)((Value - 8) / 8);
    if (Endian == llvm::endianness::little) {
      Data[1] = 0x10;
      support::endian::write32le(Data + 4, Value);
    } else {
      Data[1] = 0x1;
      support::endian::write32be(Data + 4, Value);
    }
  } else if (Fixup.getKind() == BPF::FK_BPF_PCRel_4) {
    // The input Value represents the number of bytes.
    Value = (uint32_t)((Value - 8) / 8);
    support::endian::write<uint32_t>(Data + 4, Value, Endian);
  } else {
    assert(Fixup.getKind() == FK_Data_2 && Fixup.isPCRel());

    int64_t ByteOff = (int64_t)Value - 8;
    if (ByteOff > INT16_MAX * 8 || ByteOff < INT16_MIN * 8)
      report_fatal_error("Branch target out of insn range");

    Value = (uint16_t)((Value - 8) / 8);
    support::endian::write<uint16_t>(Data + 2, Value, Endian);
  }
}

std::unique_ptr<MCObjectTargetWriter>
BPFAsmBackend::createObjectTargetWriter() const {
  return createBPFELFObjectWriter(0);
}

MCAsmBackend *llvm::createBPFAsmBackend(const Target &T,
                                        const MCSubtargetInfo &STI,
                                        const MCRegisterInfo &MRI,
                                        const MCTargetOptions &) {
  return new BPFAsmBackend(llvm::endianness::little);
}

MCAsmBackend *llvm::createBPFbeAsmBackend(const Target &T,
                                          const MCSubtargetInfo &STI,
                                          const MCRegisterInfo &MRI,
                                          const MCTargetOptions &) {
  return new BPFAsmBackend(llvm::endianness::big);
}
