//===-- BPFELFObjectWriter.cpp - BPF ELF Writer ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/BPFMCFixups.h"
#include "MCTargetDesc/BPFMCTargetDesc.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/MC/MCELFObjectWriter.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCValue.h"
#include "llvm/Support/ErrorHandling.h"
#include <cstdint>

using namespace llvm;

namespace {

class BPFELFObjectWriter : public MCELFObjectTargetWriter {
public:
  BPFELFObjectWriter(uint8_t OSABI);
  ~BPFELFObjectWriter() override = default;

protected:
  unsigned getRelocType(const MCFixup &, const MCValue &,
                        bool IsPCRel) const override;
};

} // end anonymous namespace

BPFELFObjectWriter::BPFELFObjectWriter(uint8_t OSABI)
    : MCELFObjectTargetWriter(/*Is64Bit*/ true, OSABI, ELF::EM_BPF,
                              /*HasRelocationAddend*/ false) {}

unsigned BPFELFObjectWriter::getRelocType(const MCFixup &Fixup,
                                          const MCValue &Target,
                                          bool IsPCRel) const {
  // Fixup.isPCRel() marks the fixups of call and jump instructions, whose
  // operands are PC-relative by encoding. IsPCRel is set for those and also
  // for a data fixup whose value is a difference against a symbol in the
  // current section, such as `sym - .`, so the two can differ.

  // determine the type of the relocation
  switch (Fixup.getKind()) {
  default:
    llvm_unreachable("invalid fixup kind!");
  case FK_SecRel_8:
    // LD_imm64 instruction.
    if (IsPCRel) {
      reportError(Fixup.getLoc(), "unsupported PC-relative relocation");
      return ELF::R_BPF_NONE;
    }
    return ELF::R_BPF_64_64;
  case FK_Data_1:
    reportError(Fixup.getLoc(), "1-byte data relocations not supported");
    return ELF::R_BPF_NONE;
  case FK_Data_2:
    if (!Fixup.isPCRel()) {
      reportError(Fixup.getLoc(), "2-byte data relocations not supported");
      return ELF::R_BPF_NONE;
    }
    [[fallthrough]];
  case BPF::FK_BPF_PCRel_4:
    // Jump instruction. BPF has no jump relocation, so the assembler must
    // resolve the target, which ELF only allows for a local symbol.
    reportError(Fixup.getLoc(),
                "jump target must be a local label in the same section");
    return ELF::R_BPF_NONE;
  case FK_Data_8:
    if (IsPCRel) {
      // BPF has no PC-relative data relocation. An absolute relocation would
      // silently drop the subtraction.
      reportError(Fixup.getLoc(), "unsupported PC-relative relocation");
      return ELF::R_BPF_NONE;
    }
    return ELF::R_BPF_64_ABS64;
  case FK_Data_4:
    if (Fixup.isPCRel()) // CALL instruction
      return ELF::R_BPF_64_32;
    if (IsPCRel) {
      reportError(Fixup.getLoc(), "unsupported PC-relative relocation");
      return ELF::R_BPF_NONE;
    }
    if (const auto *A = Target.getAddSym()) {
      const MCSymbol &Sym = *A;

      if (Sym.isDefined()) {
        auto &Section = static_cast<const MCSectionELF &>(Sym.getSection());
        unsigned Flags = Section.getFlags();

        if (Sym.isTemporary()) {
          // .BTF.ext generates FK_Data_4 relocations for
          // insn offset by creating temporary labels.
          // The reloc symbol should be in text section.
          // Use a different relocation to instruct ExecutionEngine
          // RuntimeDyld not to do relocation for it, yet still to
          // allow lld to do proper adjustment when merging sections.
          if ((Flags & ELF::SHF_ALLOC) && (Flags & ELF::SHF_EXECINSTR))
            return ELF::R_BPF_64_NODYLD32;
        } else {
          // .BTF generates FK_Data_4 relocations for variable
          // offset in DataSec kind.
          // The reloc symbol should be in data section.
          if ((Flags & ELF::SHF_ALLOC) && (Flags & ELF::SHF_WRITE))
            return ELF::R_BPF_64_NODYLD32;
        }
      }
    }
    return ELF::R_BPF_64_ABS32;
  }
}

std::unique_ptr<MCObjectTargetWriter>
llvm::createBPFELFObjectWriter(uint8_t OSABI) {
  return std::make_unique<BPFELFObjectWriter>(OSABI);
}
