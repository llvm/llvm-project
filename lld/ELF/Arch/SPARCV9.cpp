//===- SPARCV9.cpp --------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RelocScan.h"
#include "Symbols.h"
#include "SyntheticSections.h"
#include "Target.h"
#include "llvm/Support/ELFAttrParserCompact.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/LEB128.h"

using namespace llvm;
using namespace llvm::object;
using namespace llvm::support::endian;
using namespace llvm::ELF;
using namespace lld;
using namespace lld::elf;

namespace {
class SPARCV9 final : public TargetInfo {
public:
  SPARCV9(Ctx &);
  RelExpr getRelExpr(RelType type, const Symbol &s,
                     const uint8_t *loc) const override;
  RelType getDynRel(RelType type) const override;
  int64_t getImplicitAddend(const uint8_t *buf, RelType type) const override;
  void writeGotHeader(uint8_t *buf) const override;
  void writePlt(uint8_t *buf, const Symbol &sym,
                uint64_t pltEntryAddr) const override;
  void scanSectionImpl(InputSection &sec, ArrayRef<Elf_Rela> rels,
                       unsigned shard) override;
  void relocate(uint8_t *loc, const Relocation &rel,
                uint64_t val) const override;
};
} // namespace

SPARCV9::SPARCV9(Ctx &ctx) : TargetInfo(ctx) {
  copyRel = R_SPARC_COPY;
  gotRel = R_SPARC_GLOB_DAT;
  pltRel = R_SPARC_JMP_SLOT;
  relativeRel = R_SPARC_RELATIVE;
  symbolicRel = R_SPARC_64;
  tlsGotRel = R_SPARC_TLS_TPOFF64;
  gotHeaderEntriesNum = 1;
  pltEntrySize = 32;
  pltHeaderSize = 4 * pltEntrySize;
  usesGotPlt = false;

  defaultCommonPageSize = 8192;
  defaultMaxPageSize = 0x100000;
  defaultImageBase = 0x100000;
}

// Only needed to support relocations used by relocateNonAlloc and
// preprocessRelocs.
RelExpr SPARCV9::getRelExpr(RelType type, const Symbol &s,
                            const uint8_t *loc) const {
  switch (type) {
  case R_SPARC_8:
  case R_SPARC_16:
  case R_SPARC_UA16:
  case R_SPARC_32:
  case R_SPARC_UA32:
  case R_SPARC_64:
  case R_SPARC_UA64:
    return R_ABS;
  case R_SPARC_DISP32:
    return R_PC;
  case R_SPARC_TLS_DTPOFF32:
  case R_SPARC_TLS_DTPOFF64:
    return R_DTPREL;
  case R_SPARC_NONE:
    return R_NONE;
  default:
    Err(ctx) << getErrorLoc(ctx, loc) << "unknown relocation (" << type.v
             << ") against symbol " << &s;
    return R_NONE;
  }
}

RelType SPARCV9::getDynRel(RelType type) const {
  if (type == R_SPARC_64)
    return type;
  return R_SPARC_NONE;
}

int64_t SPARCV9::getImplicitAddend(const uint8_t *buf, RelType type) const {
  switch (type) {
  case R_SPARC_64:
  case R_SPARC_GLOB_DAT:
  case R_SPARC_RELATIVE:
  case R_SPARC_TLS_TPOFF64:
    return read64be(buf);
  case R_SPARC_JMP_SLOT:
  case R_SPARC_NONE:
    // These relocations are defined as not having an implicit addend.
    return 0;
  default:
    InternalErr(ctx, buf) << "cannot read addend for relocation " << type;
    return 0;
  }
}

void SPARCV9::scanSectionImpl(InputSection &sec, ArrayRef<Elf_Rela> rels,
                              unsigned shard) {
  RelocScan rs(ctx, &sec, shard);
  sec.relocations.reserve(rels.size());
  for (auto it = rels.begin(); it != rels.end(); ++it) {
    const Elf_Rela &rel = *it;
    uint32_t symIdx = rel.getSymbol(false);
    Symbol &sym = sec.file->getSymbol(symIdx);
    uint64_t offset = rel.r_offset;
    RelType type = rel.getType(false);
    if (sym.isUndefined() && symIdx != 0 &&
        rs.maybeReportUndefined(cast<Undefined>(sym), offset))
      continue;
    int64_t addend = rel.r_addend;
    RelExpr expr;
    switch (type) {
    case R_SPARC_NONE:
    case R_SPARC_TLS_IE_ADD:
      continue;

    // Absolute relocations:
    case R_SPARC_8:
    case R_SPARC_16:
    case R_SPARC_UA16:
    case R_SPARC_32:
    case R_SPARC_UA32:
    case R_SPARC_64:
    case R_SPARC_UA64:
    case R_SPARC_H34:
    case R_SPARC_H44:
    case R_SPARC_M44:
    case R_SPARC_L44:
    case R_SPARC_HH22:
    case R_SPARC_HM10:
    case R_SPARC_LM22:
    case R_SPARC_HI22:
    case R_SPARC_22:
    case R_SPARC_13:
    case R_SPARC_11:
    case R_SPARC_10:
    case R_SPARC_7:
    case R_SPARC_6:
    case R_SPARC_5:
    case R_SPARC_LO10:
    case R_SPARC_HIX22:
    case R_SPARC_LOX10:
      expr = R_ABS;
      break;

    // PLT-generating relocations. R_SPARC_WDISP30 is only used by call.
    case R_SPARC_WDISP30:
    case R_SPARC_WPLT30:
      rs.processR_PLT_PC(type, offset, addend, sym);
      continue;

    // PC-relative relocations:
    case R_SPARC_DISP8:
    case R_SPARC_DISP16:
    case R_SPARC_DISP32:
    case R_SPARC_DISP64:
    case R_SPARC_PC10:
    case R_SPARC_PC22:
    case R_SPARC_PC_HH22:
    case R_SPARC_PC_HM10:
    case R_SPARC_PC_LM22:
    case R_SPARC_WDISP10:
    case R_SPARC_WDISP16:
    case R_SPARC_WDISP19:
    case R_SPARC_WDISP22:
      rs.processR_PC(type, offset, addend, sym);
      continue;

    // GOT relocations:
    case R_SPARC_GOT10:
    case R_SPARC_GOT13:
    case R_SPARC_GOT22:
      expr = R_GOT_OFF;
      break;

    // Optimize the GOT load to an add of the symbol's GOT-relative address if
    // applicable. Exclude absolute symbol, which can be arbitrarily far. %l7
    // points at .got, which must be retained.
    case R_SPARC_GOTDATA_OP_HIX22:
    case R_SPARC_GOTDATA_OP_LOX10:
    case R_SPARC_GOTDATA_OP:
      if (sym.isPreemptible || isAbsolute(sym)) {
        expr = R_GOT_OFF;
      } else {
        ctx.in.got->hasGotOffRel.store(true, std::memory_order_relaxed);
        expr = R_GOTREL;
      }
      break;

    // TLS LE relocations:
    case R_SPARC_TLS_LE_HIX22:
    case R_SPARC_TLS_LE_LOX10:
      if (rs.checkTlsLe(offset, sym, type))
        continue;
      expr = R_TPREL;
      break;

    // TLS IE relocations. In an executable, a non-preemptible symbol is
    // optimized to Local Exec: the add becomes an xor and the load becomes a
    // register move.
    case R_SPARC_TLS_IE_HI22:
    case R_SPARC_TLS_IE_LO10:
      rs.handleTlsIe(R_GOT_OFF, type, offset, addend, sym);
      continue;
    case R_SPARC_TLS_IE_LD:
    case R_SPARC_TLS_IE_LDX:
      if (!ctx.arg.shared && !sym.isPreemptible)
        sec.addReloc({R_TPREL, type, offset, addend, &sym});
      continue;

    default:
      // R_SPARC_OLO10 holds a secondary addend in the upper 24 bits of the
      // type field. Keep the whole field so that relocate() can apply it.
      if ((type & 0xff) == R_SPARC_OLO10) {
        expr = R_ABS;
        break;
      }
      Err(ctx) << getErrorLoc(ctx, sec.content().data() + offset)
               << "unknown relocation (" << type.v << ") against symbol "
               << &sym;
      continue;
    }
    rs.process(expr, type, offset, sym, addend);
  }
}

void SPARCV9::relocate(uint8_t *loc, const Relocation &rel,
                       uint64_t val) const {
  switch (rel.type) {
  case R_SPARC_8:
    // V-byte8
    checkIntUInt(ctx, loc, val, 8, rel);
    *loc = val;
    break;
  case R_SPARC_16:
  case R_SPARC_UA16:
    // V-half16
    checkIntUInt(ctx, loc, val, 16, rel);
    write16be(loc, val);
    break;
  case R_SPARC_32:
  case R_SPARC_UA32:
    // V-word32
    checkIntUInt(ctx, loc, val, 32, rel);
    write32be(loc, val);
    break;
  case R_SPARC_TLS_DTPOFF32:
    // V-word32
    checkInt(ctx, loc, val, 32, rel);
    write32be(loc, val);
    break;
  case R_SPARC_DISP8:
    // V-byte8
    checkInt(ctx, loc, val, 8, rel);
    *loc = val;
    break;
  case R_SPARC_DISP16:
    // V-half16
    checkInt(ctx, loc, val, 16, rel);
    write16be(loc, val);
    break;
  case R_SPARC_DISP32:
    // V-disp32
    checkInt(ctx, loc, val, 32, rel);
    write32be(loc, val);
    break;
  case R_SPARC_WDISP30:
  case R_SPARC_WPLT30:
    // V-disp30
    checkInt(ctx, loc, val, 32, rel);
    write32be(loc, (read32be(loc) & ~0x3fffffff) | ((val >> 2) & 0x3fffffff));
    break;
  case R_SPARC_22:
    // V-imm22
    checkIntUInt(ctx, loc, val, 22, rel);
    write32be(loc, (read32be(loc) & ~0x003fffff) | (val & 0x003fffff));
    break;
  case R_SPARC_13:
    // V-simm13
    checkIntUInt(ctx, loc, val, 13, rel);
    write32be(loc, (read32be(loc) & ~0x00001fff) | (val & 0x00001fff));
    break;
  case R_SPARC_11:
    // V-simm11
    checkIntUInt(ctx, loc, val, 11, rel);
    write32be(loc, (read32be(loc) & ~0x000007ff) | (val & 0x000007ff));
    break;
  case R_SPARC_10:
    // V-simm10
    checkIntUInt(ctx, loc, val, 10, rel);
    write32be(loc, (read32be(loc) & ~0x000003ff) | (val & 0x000003ff));
    break;
  case R_SPARC_7:
    // V-imm7
    checkIntUInt(ctx, loc, val, 7, rel);
    write32be(loc, (read32be(loc) & ~0x0000007f) | (val & 0x0000007f));
    break;
  case R_SPARC_6:
    // V-imm6
    checkIntUInt(ctx, loc, val, 6, rel);
    write32be(loc, (read32be(loc) & ~0x0000003f) | (val & 0x0000003f));
    break;
  case R_SPARC_5:
    // V-imm5
    checkIntUInt(ctx, loc, val, 5, rel);
    write32be(loc, (read32be(loc) & ~0x0000001f) | (val & 0x0000001f));
    break;
  case R_SPARC_GOT13:
    // V-simm13
    checkInt(ctx, loc, val, 13, rel);
    write32be(loc, (read32be(loc) & ~0x00001fff) | (val & 0x00001fff));
    break;
  case R_SPARC_GOT22:
  case R_SPARC_LM22:
  case R_SPARC_PC_LM22:
    // T-imm22
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((val >> 10) & 0x003fffff));
    break;
  case R_SPARC_PC22:
    // V-disp22
    checkIntUInt(ctx, loc, val, 32, rel);
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((val >> 10) & 0x003fffff));
    break;
  case R_SPARC_HI22:
    // V-imm22
    checkUInt(ctx, loc, val, 32, rel);
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((val >> 10) & 0x003fffff));
    break;
  case R_SPARC_WDISP22:
    // V-disp22
    checkInt(ctx, loc, val, 24, rel);
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((val >> 2) & 0x003fffff));
    break;
  case R_SPARC_WDISP19:
    // V-disp19
    checkInt(ctx, loc, val, 21, rel);
    write32be(loc, (read32be(loc) & ~0x0007ffff) | ((val >> 2) & 0x0007ffff));
    break;
  case R_SPARC_WDISP16:
    // V-d2/disp14
    checkInt(ctx, loc, val, 18, rel);
    write32be(loc, (read32be(loc) & ~0x00303fff) |
                       (((val >> 2) & 0x0000c000) << 6) |
                       ((val >> 2) & 0x00003fff));
    break;
  case R_SPARC_WDISP10:
    // V-d2/disp8. cbcond holds a 10-bit word displacement, so the reach is
    // 12 bits.
    checkInt(ctx, loc, val, 12, rel);
    write32be(loc, (read32be(loc) & ~0x00181fe0) |
                       (((val >> 2) & 0x00000300) << 11) |
                       (((val >> 2) & 0x000000ff) << 5));
    break;
  case R_SPARC_GOT10:
  case R_SPARC_PC10:
    // T-simm10
    write32be(loc, (read32be(loc) & ~0x000003ff) | (val & 0x000003ff));
    break;
  case R_SPARC_LO10:
    // T-simm13
    write32be(loc, (read32be(loc) & ~0x000003ff) | (val & 0x000003ff));
    break;
  case R_SPARC_64:
  case R_SPARC_DISP64:
  case R_SPARC_UA64:
  case R_SPARC_TLS_DTPOFF64:
    // V-xword64
    write64be(loc, val);
    break;
  case R_SPARC_HH22:
  case R_SPARC_PC_HH22:
    // V-imm22
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((val >> 42) & 0x003fffff));
    break;
  case R_SPARC_HM10:
  case R_SPARC_PC_HM10:
    // T-simm13
    write32be(loc, (read32be(loc) & ~0x000003ff) | ((val >> 32) & 0x000003ff));
    break;
  case R_SPARC_H34:
    // V-imm22
    checkUInt(ctx, loc, val, 34, rel);
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((val >> 12) & 0x003fffff));
    break;
  case R_SPARC_H44:
    // V-imm22
    checkUInt(ctx, loc, val, 44, rel);
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((val >> 22) & 0x003fffff));
    break;
  case R_SPARC_M44:
    // T-imm10
    write32be(loc, (read32be(loc) & ~0x000003ff) | ((val >> 12) & 0x000003ff));
    break;
  case R_SPARC_L44:
    // T-imm13
    write32be(loc, (read32be(loc) & ~0x00000fff) | (val & 0x00000fff));
    break;
  case R_SPARC_HIX22:
    // V-imm22
    checkUInt(ctx, loc, ~val, 32, rel);
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((~val >> 10) & 0x003fffff));
    break;
  case R_SPARC_TLS_LE_HIX22:
    // T-imm22
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((~val >> 10) & 0x003fffff));
    break;
  case R_SPARC_LOX10:
  case R_SPARC_TLS_LE_LOX10:
    // T-simm13
    write32be(loc, (read32be(loc) & ~0x00001fff) | (val & 0x000003ff) | 0x1C00);
    break;
  case R_SPARC_GOTDATA_OP_HIX22: {
    // V-imm22. sethi encodes the complement of a negative value, which the
    // paired xor undoes, so the encodable range is 33 bits.
    checkInt(ctx, loc, val, 33, rel);
    uint64_t v = int64_t(val) < 0 ? ~val : val;
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((v >> 10) & 0x003fffff));
    break;
  }
  case R_SPARC_GOTDATA_OP_LOX10:
    // T-simm13. Only a negative value needs the sign extension bits.
    write32be(loc, (read32be(loc) & ~0x00001fff) | (val & 0x000003ff) |
                       (int64_t(val) < 0 ? 0x1c00 : 0));
    break;
  case R_SPARC_GOTDATA_OP:
    // ldx [%rs1 + %rs2], %rd -> add %rs1, %rs2, %rd
    if (rel.expr == R_GOTREL)
      write32be(loc, (read32be(loc) & 0x3e07c01f) | 0x80000000);
    break;
  case R_SPARC_TLS_IE_HI22: {
    // T-imm22. Local Exec encodes the complement, as R_SPARC_TLS_LE_HIX22 does.
    uint64_t v = rel.expr == R_TPREL ? ~val : val;
    write32be(loc, (read32be(loc) & ~0x003fffff) | ((v >> 10) & 0x003fffff));
    break;
  }
  case R_SPARC_TLS_IE_LO10:
    if (rel.expr == R_TPREL)
      // add %rs1, imm, %rd -> xor %rs1, imm, %rd, T-simm13.
      write32be(loc, (read32be(loc) & ~0x00001fff) | 0x80182000 |
                         (val & 0x000003ff) | 0x1c00);
    else
      // T-simm10
      write32be(loc, (read32be(loc) & ~0x000003ff) | (val & 0x000003ff));
    break;
  case R_SPARC_TLS_IE_LD:
  case R_SPARC_TLS_IE_LDX: {
    // ld/ldx [%rs1 + %rs2], %rd -> mov %rs2, %rd, or nop if the move is
    // redundant. Only reached when the sequence is optimized to Local Exec.
    uint32_t insn = read32be(loc);
    write32be(loc, ((insn >> 25) & 0x1f) == (insn & 0x1f)
                       ? 0x01000000
                       : 0x80100000 | (insn & 0x3e00001f));
    break;
  }
  default:
    if ((rel.type & 0xff) == R_SPARC_OLO10) {
      // T-simm13. The low 10 bits of S + A plus the secondary addend.
      int64_t v = (val & 0x3ff) + SignExtend64<24>(rel.type >> 8);
      checkInt(ctx, loc, v, 13, rel);
      write32be(loc, (read32be(loc) & ~0x00001fff) | (v & 0x00001fff));
      break;
    }
    llvm_unreachable("unknown relocation");
  }
}

void SPARCV9::writeGotHeader(uint8_t *buf) const {
  // _GLOBAL_OFFSET_TABLE_[0] = _DYNAMIC
  write64be(buf, ctx.in.dynamic->getVA());
}

void SPARCV9::writePlt(uint8_t *buf, const Symbol & /*sym*/,
                       uint64_t pltEntryAddr) const {
  const uint8_t pltData[] = {
      0x03, 0x00, 0x00, 0x00, // sethi   (. - .PLT0), %g1
      0x30, 0x68, 0x00, 0x00, // ba,a    %xcc, .PLT1
      0x01, 0x00, 0x00, 0x00, // nop
      0x01, 0x00, 0x00, 0x00, // nop
      0x01, 0x00, 0x00, 0x00, // nop
      0x01, 0x00, 0x00, 0x00, // nop
      0x01, 0x00, 0x00, 0x00, // nop
      0x01, 0x00, 0x00, 0x00  // nop
  };
  memcpy(buf, pltData, sizeof(pltData));

  uint64_t off = pltEntryAddr - ctx.in.plt->getVA();
  relocateNoSym(buf, R_SPARC_22, off);
  relocateNoSym(buf + 4, R_SPARC_WDISP19, -(off + 4 - pltEntrySize));
}

namespace {
// The GNU attributes of a SPARC object: Tag_GNU_Sparc_HWCAPS and
// Tag_GNU_Sparc_HWCAPS2 are bit masks of the hardware capabilities that the
// code uses, such as VIS or VIS3.
enum : unsigned { Tag_GNU_Sparc_HWCAPS = 4, Tag_GNU_Sparc_HWCAPS2 = 8 };

class SparcAttributeParser final : public ELFCompactAttrParser {
  static constexpr TagNameItem tags[] = {
      {Tag_GNU_Sparc_HWCAPS, "Tag_GNU_Sparc_HWCAPS"},
      {Tag_GNU_Sparc_HWCAPS2, "Tag_GNU_Sparc_HWCAPS2"},
  };

  Error handler(uint64_t tag, bool &handled) override {
    handled = tag == Tag_GNU_Sparc_HWCAPS || tag == Tag_GNU_Sparc_HWCAPS2;
    return handled ? integerAttribute(tag) : Error::success();
  }

public:
  SparcAttributeParser() : ELFCompactAttrParser(tags, "gnu") {}
};

class SparcAttributesSection final : public SyntheticSection {
public:
  SparcAttributesSection(Ctx &ctx)
      : SyntheticSection(ctx, ".gnu.attributes", SHT_GNU_ATTRIBUTES, 0, 1) {}

  size_t getSize() const override { return size; }
  void writeTo(uint8_t *buf) override;

  static constexpr StringRef vendor = "gnu";
  uint64_t hwcaps = 0, hwcaps2 = 0;
  size_t size = 0;
};
} // namespace

void SparcAttributesSection::writeTo(uint8_t *buf) {
  uint8_t *const end = buf + size;
  *buf = ELFAttrs::Format_Version;
  write32(ctx, buf + 1, size - 1);
  buf += 5;

  memcpy(buf, vendor.data(), vendor.size());
  buf += vendor.size() + 1;

  *buf = ELFAttrs::File;
  write32(ctx, buf + 1, end - buf);
  buf += 5;

  for (auto [tag, value] : {std::pair(Tag_GNU_Sparc_HWCAPS, hwcaps),
                            std::pair(Tag_GNU_Sparc_HWCAPS2, hwcaps2)}) {
    if (!value)
      continue;
    buf += encodeULEB128(tag, buf);
    buf += encodeULEB128(value, buf);
  }
}

// Merge the .gnu.attributes sections into one, as GNU ld does: the output
// needs the union of the hardware capabilities of its inputs. Concatenating
// them would make an invalid section.
void elf::mergeSparcAttributesSections(Ctx &ctx) {
  // Find the first input SHT_GNU_ATTRIBUTES; return if not found.
  size_t place =
      llvm::find_if(ctx.inputSections,
                    [](auto *s) { return s->type == SHT_GNU_ATTRIBUTES; }) -
      ctx.inputSections.begin();
  if (place == ctx.inputSections.size())
    return;

  auto merged = std::make_unique<SparcAttributesSection>(ctx);
  llvm::erase_if(ctx.inputSections, [&](InputSection *s) {
    if (s->type != SHT_GNU_ATTRIBUTES)
      return false;
    SparcAttributeParser parser;
    if (Error e = parser.parse(s->content(), llvm::endianness::big))
      Warn(ctx) << s << ": " << std::move(e);
    merged->hwcaps |=
        parser.getAttributeValue(Tag_GNU_Sparc_HWCAPS).value_or(0);
    merged->hwcaps2 |=
        parser.getAttributeValue(Tag_GNU_Sparc_HWCAPS2).value_or(0);
    return true;
  });
  if (!merged->hwcaps && !merged->hwcaps2)
    return;

  // The total size of headers: format-version [ <section-length> "vendor-name"
  // [ <file-tag> <size>.
  merged->size = 5 + merged->vendor.size() + 1 + 5;
  if (merged->hwcaps)
    merged->size +=
        getULEB128Size(Tag_GNU_Sparc_HWCAPS) + getULEB128Size(merged->hwcaps);
  if (merged->hwcaps2)
    merged->size +=
        getULEB128Size(Tag_GNU_Sparc_HWCAPS2) + getULEB128Size(merged->hwcaps2);

  ctx.inputSections.insert(ctx.inputSections.begin() + place, merged.get());
  ctx.in.sparcAttributes = std::move(merged);
}

void elf::setSPARCV9TargetInfo(Ctx &ctx) { ctx.target.reset(new SPARCV9(ctx)); }
