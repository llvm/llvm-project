//===-- Hexagon.cpp -------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "InputFiles.h"
#include "OutputSections.h"
#include "RelocScan.h"
#include "SymbolTable.h"
#include "Symbols.h"
#include "SyntheticSections.h"
#include "Target.h"
#include "Thunks.h"
#include "lld/Common/ErrorHandler.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/ELFAttributes.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/HexagonAttributeParser.h"
#include "llvm/Support/HexagonAttributes.h"
#include "llvm/Support/LEB128.h"

using namespace llvm;
using namespace llvm::object;
using namespace llvm::support::endian;
using namespace llvm::ELF;
using namespace lld;
using namespace lld::elf;

namespace {
// The code that TLS calls are redirected to when they are relaxed.
class HexagonTlsStub final : public SyntheticSection {
public:
  HexagonTlsStub(Ctx &ctx, StringRef symName, ArrayRef<uint32_t> insns)
      : SyntheticSection(ctx, ".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR,
                         4),
        symName(symName), insns(insns) {}

  Defined &getSymbol() {
    if (!sym)
      sym = addSyntheticLocal(ctx, symName, STT_FUNC, 0, getSize(), *this);
    return *sym;
  }
  size_t getSize() const override { return insns.size() * 4; }
  bool isNeeded() const override { return sym; }
  void writeTo(uint8_t *buf) override {
    for (uint32_t insn : insns) {
      write32le(buf, insn);
      buf += 4;
    }
  }

private:
  StringRef symName;
  ArrayRef<uint32_t> insns;
  Defined *sym = nullptr;
};

// GD to IE: r0 holds the address of the GOT entry with the TP offset.
const uint32_t gdToIeStub[] = {
    0x6a0a401c, // { r28 = ugp
    0x9180c000, //   r0 = memw(r0+#0) }
    0xf3005c00, // { r0 = add(r0,r28)
    0x529fc000, //   jumpr r31 }
};

// LD to LE: return the TP. The DTPREL relocations are relaxed to TPREL, so the
// argument is not needed.
const uint32_t ldToLeStub[] = {
    0x6a0a4000, // { r0 = ugp
    0x529fc000, //   jumpr r31 }
};

class Hexagon final : public TargetInfo {
public:
  Hexagon(Ctx &);
  uint32_t calcEFlags() const override;
  RelExpr getRelExpr(RelType type, const Symbol &s,
                     const uint8_t *loc) const override;
  RelType getDynRel(RelType type) const override;
  int64_t getImplicitAddend(const uint8_t *buf, RelType type) const override;
  void initTargetSpecificSections() override;
  template <class RelTy>
  void scanSectionImpl(InputSectionBase &sec, Relocs<RelTy> rels,
                       unsigned shard);
  void scanSection(InputSectionBase &sec, unsigned shard) override {
    elf::scanSection1<ELF32LE>(*this, sec, shard);
  }
  void finalizeRelocScan() override;
  bool needsThunk(RelExpr expr, RelType type, const InputFile *file,
                  uint64_t branchAddr, const Symbol &s,
                  int64_t a) const override;
  uint32_t getThunkSectionSpacing() const override;
  bool inBranchRange(RelType type, uint64_t src, uint64_t dst) const override;
  void relocate(uint8_t *loc, const Relocation &rel,
                uint64_t val) const override;
  void writePltHeader(uint8_t *buf) const override;
  void writePlt(uint8_t *buf, const Symbol &sym,
                uint64_t pltEntryAddr) const override;

private:
  std::unique_ptr<HexagonTlsStub> gdToIe, ldToLe;
};
} // namespace

Hexagon::Hexagon(Ctx &ctx) : TargetInfo(ctx) {
  copyRel = R_HEX_COPY;
  pltRel = R_HEX_JMP_SLOT;
  relativeRel = R_HEX_RELATIVE;
  gotRel = R_HEX_GLOB_DAT;
  symbolicRel = R_HEX_32;

  gotBaseSymInGotPlt = true;
  // The zero'th GOT entry is reserved for the address of _DYNAMIC.  The
  // next 3 are reserved for the dynamic loader.
  gotPltHeaderEntriesNum = 4;

  pltEntrySize = 16;
  pltHeaderSize = 32;

  // Hexagon Linux uses 64K pages by default.
  defaultMaxPageSize = 0x10000;
  tlsGotRel = R_HEX_TPREL_32;
  tlsModuleIndexRel = R_HEX_DTPMOD_32;
  tlsOffsetRel = R_HEX_DTPREL_32;

  needsThunks = true;
}

uint32_t Hexagon::calcEFlags() const {
  // The architecture revision must always be equal to or greater than
  // greatest revision in the list of inputs.
  std::optional<uint32_t> ret;
  for (InputFile *f : ctx.objectFiles) {
    uint32_t eflags = cast<ObjFile<ELF32LE>>(f)->getObj().getHeader().e_flags;
    if (!ret || eflags > *ret)
      ret = eflags;
  }
  return ret.value_or(/* Default Arch Rev: */ EF_HEXAGON_MACH_V68);
}

static uint32_t applyMask(uint32_t mask, uint32_t data) {
  uint32_t result = 0;
  size_t off = 0;

  for (size_t bit = 0; bit != 32; ++bit) {
    uint32_t valBit = (data >> off) & 1;
    uint32_t maskBit = (mask >> bit) & 1;
    if (maskBit) {
      result |= (valBit << bit);
      ++off;
    }
  }
  return result;
}

// Only needed to support relocations used by relocateNonAlloc and
// preprocessRelocs.
RelExpr Hexagon::getRelExpr(RelType type, const Symbol &s,
                            const uint8_t *loc) const {
  switch (type) {
  case R_HEX_NONE:
    return R_NONE;
  case R_HEX_32:
    return R_ABS;
  case R_HEX_32_PCREL:
    return R_PC;
  case R_HEX_DTPREL_32:
    return R_DTPREL;
  default:
    Err(ctx) << getErrorLoc(ctx, loc) << "unknown relocation (" << type.v
             << ") against symbol " << &s;
    return R_NONE;
  }
}

template <class RelTy>
void Hexagon::scanSectionImpl(InputSectionBase &sec, Relocs<RelTy> rels,
                              unsigned shard) {
  RelocScan rs(ctx, &sec, shard);
  sec.relocations.reserve(rels.size());
  for (auto it = rels.begin(); it != rels.end(); ++it) {
    const RelTy &rel = *it;
    uint32_t symIdx = rel.getSymbol(false);
    Symbol &sym = sec.file->getSymbol(symIdx);
    uint64_t offset = rel.r_offset;
    RelType type = rel.getType(false);
    if (sym.isUndefined() && symIdx != 0 &&
        rs.maybeReportUndefined(cast<Undefined>(sym), offset))
      continue;
    int64_t addend = rs.getAddend(rel, type);
    RelExpr expr;
    // Relocation types that only need a RelExpr set `expr` and break out of
    // the switch to reach rs.process(). Types that need special handling
    // (fast-path helpers, TLS) call a handler and use `continue`.
    switch (type) {
    case R_HEX_NONE:
      continue;

    // Absolute relocations:
    case R_HEX_6_X:
    case R_HEX_8_X:
    case R_HEX_9_X:
    case R_HEX_10_X:
    case R_HEX_11_X:
    case R_HEX_12_X:
    case R_HEX_16_X:
    case R_HEX_32:
    case R_HEX_32_6_X:
    case R_HEX_HI16:
    case R_HEX_LO16:
      expr = R_ABS;
      break;

    // PC-relative relocations:
    case R_HEX_B9_PCREL:
    case R_HEX_B13_PCREL:
    case R_HEX_B15_PCREL:
    case R_HEX_6_PCREL_X:
    case R_HEX_32_PCREL:
      rs.processR_PC(type, offset, addend, sym);
      continue;

    // PLT-generating relocations:
    case R_HEX_B9_PCREL_X:
    case R_HEX_B15_PCREL_X:
    case R_HEX_B22_PCREL:
    case R_HEX_PLT_B22_PCREL:
    case R_HEX_B22_PCREL_X:
    case R_HEX_B32_PCREL_X:
      rs.processR_PLT_PC(type, offset, addend, sym);
      continue;
    case R_HEX_GD_PLT_B22_PCREL:
    case R_HEX_GD_PLT_B22_PCREL_X:
    case R_HEX_GD_PLT_B32_PCREL_X:
    case R_HEX_LD_PLT_B22_PCREL:
    case R_HEX_LD_PLT_B22_PCREL_X:
    case R_HEX_LD_PLT_B32_PCREL_X:
      // GD and LD PLT: call foo@GDPLT becomes call __tls_get_addr, or a call
      // to a stub if relaxed. Record R_PLT_PC on the TLS symbol;
      // finalizeRelocScan (called single-threaded after scanning) will rebind
      // these relocations. We cannot access the symbol table here because
      // scanSectionImpl runs in parallel.
      sec.addReloc({R_PLT_PC, type, offset, addend, &sym});
      continue;

    // GOT-generating relocations:
    case R_HEX_GOT_11_X:
    case R_HEX_GOT_16_X:
    case R_HEX_GOT_32_6_X:
      ctx.in.gotPlt->hasGotPltOffRel.store(true, std::memory_order_relaxed);
      expr = R_GOTPLT;
      break;

    // GOTREL relocations:
    case R_HEX_GOTREL_11_X:
    case R_HEX_GOTREL_16_X:
    case R_HEX_GOTREL_32_6_X:
    case R_HEX_GOTREL_HI16:
    case R_HEX_GOTREL_LO16:
      ctx.in.gotPlt->hasGotPltOffRel.store(true, std::memory_order_relaxed);
      expr = R_GOTPLTREL;
      break;

    // TLS relocations:
    case R_HEX_TPREL_11_X:
    case R_HEX_TPREL_16:
    case R_HEX_TPREL_16_X:
    case R_HEX_TPREL_32_6_X:
    case R_HEX_TPREL_HI16:
    case R_HEX_TPREL_LO16:
      if (rs.checkTlsLe(offset, sym, type))
        continue;
      expr = R_TPREL;
      break;
    case R_HEX_IE_32_6_X:
    case R_HEX_IE_16_X:
    case R_HEX_IE_HI16:
    case R_HEX_IE_LO16:
      // There is no IE to LE optimization.
      rs.handleTlsIe<false>(R_GOT, type, offset, addend, sym);
      continue;
    case R_HEX_IE_GOT_11_X:
    case R_HEX_IE_GOT_16_X:
    case R_HEX_IE_GOT_32_6_X:
    case R_HEX_IE_GOT_HI16:
    case R_HEX_IE_GOT_LO16:
      ctx.in.gotPlt->hasGotPltOffRel.store(true, std::memory_order_relaxed);
      rs.handleTlsIe<false>(R_GOTPLT, type, offset, addend, sym);
      continue;
    case R_HEX_GD_GOT_11_X:
    case R_HEX_GD_GOT_16:
    case R_HEX_GD_GOT_16_X:
    case R_HEX_GD_GOT_32:
    case R_HEX_GD_GOT_32_6_X:
    case R_HEX_GD_GOT_HI16:
    case R_HEX_GD_GOT_LO16:
      ctx.in.gotPlt->hasGotPltOffRel.store(true, std::memory_order_relaxed);
      if (ctx.arg.shared) {
        sym.setFlags(NEEDS_TLSGD);
        sec.addReloc({R_TLSGD_GOTPLT, type, offset, addend, &sym});
      } else {
        // Relax GD to IE.
        rs.handleTlsIe<false>(R_GOTPLT, type, offset, addend, sym);
      }
      continue;
    case R_HEX_LD_GOT_11_X:
    case R_HEX_LD_GOT_16:
    case R_HEX_LD_GOT_16_X:
    case R_HEX_LD_GOT_32:
    case R_HEX_LD_GOT_32_6_X:
    case R_HEX_LD_GOT_HI16:
    case R_HEX_LD_GOT_LO16:
      ctx.in.gotPlt->hasGotPltOffRel.store(true, std::memory_order_relaxed);
      rs.handleTlsLd(R_TLSLD_GOTPLT, type, offset, addend, sym);
      continue;
    case R_HEX_DTPREL_11_X:
    case R_HEX_DTPREL_16:
    case R_HEX_DTPREL_16_X:
    case R_HEX_DTPREL_32:
    case R_HEX_DTPREL_32_6_X:
    case R_HEX_DTPREL_HI16:
    case R_HEX_DTPREL_LO16:
      // These are relative to the TP when LD is relaxed to LE.
      sec.addReloc(
          {ctx.arg.shared ? R_DTPREL : R_TPREL, type, offset, addend, &sym});
      continue;

    default:
      Err(ctx) << getErrorLoc(ctx, sec.content().data() + offset)
               << "unknown relocation (" << type.v << ") against symbol "
               << &sym;
      continue;
    }
    rs.process(expr, type, offset, sym, addend);
  }
}

// There are (arguably too) many relocation masks for the DSP's
// R_HEX_6_X type.  The table below is used to select the correct mask
// for the given instruction.
struct InstructionMask {
  uint32_t cmpMask;
  uint32_t relocMask;
};
static const InstructionMask r6[] = {
    {0x38000000, 0x0000201f}, {0x39000000, 0x0000201f},
    {0x3e000000, 0x00001f80}, {0x3f000000, 0x00001f80},
    {0x40000000, 0x000020f8}, {0x41000000, 0x000007e0},
    {0x42000000, 0x000020f8}, {0x43000000, 0x000007e0},
    {0x44000000, 0x000020f8}, {0x45000000, 0x000007e0},
    {0x46000000, 0x000020f8}, {0x47000000, 0x000007e0},
    {0x6a000000, 0x00001f80}, {0x7c000000, 0x001f2000},
    {0x9a000000, 0x00000f60}, {0x9b000000, 0x00000f60},
    {0x9c000000, 0x00000f60}, {0x9d000000, 0x00000f60},
    {0x9f000000, 0x001f0100}, {0xab000000, 0x0000003f},
    {0xad000000, 0x0000003f}, {0xaf000000, 0x00030078},
    {0xd7000000, 0x006020e0}, {0xd8000000, 0x006020e0},
    {0xdb000000, 0x006020e0}, {0xdf000000, 0x006020e0}};

constexpr uint32_t instParsePacketEnd = 0x0000c000;

static bool isDuplex(uint32_t insn) {
  // Duplex forms have a fixed mask and parse bits 15:14 are always
  // zero.  Non-duplex insns will always have at least one bit set in the
  // parse field.
  return (instParsePacketEnd & insn) == 0;
}

static uint32_t findMaskR6(Ctx &ctx, uint32_t insn) {
  if (isDuplex(insn))
    return 0x03f00000;

  for (InstructionMask i : r6)
    if ((0xff000000 & insn) == i.cmpMask)
      return i.relocMask;

  Err(ctx) << "unrecognized instruction for 6_X relocation: 0x"
           << utohexstr(insn, true);
  return 0;
}

static uint32_t findMaskR8(uint32_t insn) {
  if (isDuplex(insn))
    return 0x03f00000;
  if ((0xff000000 & insn) == 0xde000000)
    return 0x00e020e8;
  if ((0xff000000 & insn) == 0x3c000000)
    return 0x0000207f;
  return 0x00001fe0;
}

static uint32_t findMaskR11(uint32_t insn) {
  if (isDuplex(insn))
    return 0x03f00000;
  if ((0xff000000 & insn) == 0xa1000000)
    return 0x060020ff;
  return 0x06003fe0;
}

static uint32_t findMaskR16(Ctx &ctx, uint32_t insn) {
  if (isDuplex(insn))
    return 0x03f00000;

  // Clear the end-packet-parse bits:
  insn = insn & ~instParsePacketEnd;

  if ((0xff000000 & insn) == 0x48000000)
    return 0x061f20ff;
  if ((0xff000000 & insn) == 0x49000000)
    return 0x061f3fe0;
  if ((0xff000000 & insn) == 0x78000000)
    return 0x00df3fe0;
  if ((0xff000000 & insn) == 0xb0000000)
    return 0x0fe03fe0;

  if ((0xff802000 & insn) == 0x74000000)
    return 0x00001fe0;
  if ((0xff802000 & insn) == 0x74002000)
    return 0x00001fe0;
  if ((0xff802000 & insn) == 0x74800000)
    return 0x00001fe0;
  if ((0xff802000 & insn) == 0x74802000)
    return 0x00001fe0;

  for (InstructionMask i : r6)
    if ((0xff000000 & insn) == i.cmpMask)
      return i.relocMask;

  Err(ctx) << "unrecognized instruction for 16_X type: 0x" << utohexstr(insn);
  return 0;
}

static void or32le(uint8_t *p, int32_t v) { write32le(p, read32le(p) | v); }

bool Hexagon::inBranchRange(RelType type, uint64_t src, uint64_t dst) const {
  int64_t offset = dst - src;
  switch (type) {
  case llvm::ELF::R_HEX_B22_PCREL:
  case llvm::ELF::R_HEX_PLT_B22_PCREL:
  case llvm::ELF::R_HEX_GD_PLT_B22_PCREL:
  case llvm::ELF::R_HEX_LD_PLT_B22_PCREL:
    return llvm::isInt<22>(offset >> 2);
  case llvm::ELF::R_HEX_B15_PCREL:
    return llvm::isInt<15>(offset >> 2);
    break;
  case llvm::ELF::R_HEX_B13_PCREL:
    return llvm::isInt<13>(offset >> 2);
    break;
  case llvm::ELF::R_HEX_B9_PCREL:
    return llvm::isInt<9>(offset >> 2);
  default:
    return true;
  }
  llvm_unreachable("unsupported relocation");
}

bool Hexagon::needsThunk(RelExpr expr, RelType type, const InputFile *file,
                         uint64_t branchAddr, const Symbol &s,
                         int64_t a) const {
  // Undefined weak symbols without PLT entries resolve to address zero.
  // Thunks are not needed since the branch target is fixed.
  if (s.isUndefined() && !s.isInPlt(ctx))
    return false;
  switch (type) {
  case R_HEX_B22_PCREL:
  case R_HEX_PLT_B22_PCREL:
  case R_HEX_GD_PLT_B22_PCREL:
  case R_HEX_LD_PLT_B22_PCREL:
  case R_HEX_B15_PCREL:
  case R_HEX_B13_PCREL:
  case R_HEX_B9_PCREL: {
    uint64_t dst = expr == R_PLT_PC ? s.getPltVA(ctx) : s.getVA(ctx, a);
    return !ctx.target->inBranchRange(type, branchAddr, dst);
  }
  default:
    return false;
  }
}

uint32_t Hexagon::getThunkSectionSpacing() const {
  // B22_PCREL has a range of +/- 8 MiB (22-bit signed offset * 4).
  // Pre-create ThunkSections at intervals below this to leave room for
  // thunk growth.
  return 0x800000 - 0x30000;
}

void Hexagon::relocate(uint8_t *loc, const Relocation &rel,
                       uint64_t val) const {
  switch (rel.type) {
  case R_HEX_NONE:
    break;
  case R_HEX_6_PCREL_X:
  case R_HEX_6_X:
    or32le(loc, applyMask(findMaskR6(ctx, read32le(loc)), val));
    break;
  case R_HEX_8_X:
    or32le(loc, applyMask(findMaskR8(read32le(loc)), val));
    break;
  case R_HEX_9_X:
    or32le(loc, applyMask(0x00003fe0, val & 0x3f));
    break;
  case R_HEX_10_X:
    or32le(loc, applyMask(0x00203fe0, val & 0x3f));
    break;
  case R_HEX_11_X:
  case R_HEX_DTPREL_11_X:
  case R_HEX_GD_GOT_11_X:
  case R_HEX_LD_GOT_11_X:
  case R_HEX_IE_GOT_11_X:
  case R_HEX_GOT_11_X:
  case R_HEX_GOTREL_11_X:
  case R_HEX_TPREL_11_X:
    or32le(loc, applyMask(findMaskR11(read32le(loc)), val & 0x3f));
    break;
  case R_HEX_12_X:
    or32le(loc, applyMask(0x000007e0, val));
    break;
  case R_HEX_16_X: // These relocs only have 6 effective bits.
  case R_HEX_IE_16_X:
  case R_HEX_IE_GOT_16_X:
  case R_HEX_DTPREL_16_X:
  case R_HEX_GD_GOT_16_X:
  case R_HEX_LD_GOT_16_X:
  case R_HEX_GOT_16_X:
  case R_HEX_GOTREL_16_X:
  case R_HEX_TPREL_16_X:
    or32le(loc, applyMask(findMaskR16(ctx, read32le(loc)), val & 0x3f));
    break;
  case R_HEX_DTPREL_16:
  case R_HEX_GD_GOT_16:
  case R_HEX_LD_GOT_16:
  case R_HEX_TPREL_16:
    // In an executable, R_HEX_LD_GOT_16 computes an argument that the stub
    // ignores, so its value is not checked.
    if (!(rel.type == R_HEX_LD_GOT_16 && rel.expr == R_TPREL))
      checkInt(ctx, loc, val, 16, rel);
    or32le(loc, applyMask(findMaskR16(ctx, read32le(loc)), val & 0xffff));
    break;
  case R_HEX_32:
  case R_HEX_32_PCREL:
  case R_HEX_DTPREL_32:
  case R_HEX_GD_GOT_32:
  case R_HEX_LD_GOT_32:
    or32le(loc, val);
    break;
  case R_HEX_32_6_X:
  case R_HEX_DTPREL_32_6_X:
  case R_HEX_GD_GOT_32_6_X:
  case R_HEX_LD_GOT_32_6_X:
  case R_HEX_GOT_32_6_X:
  case R_HEX_GOTREL_32_6_X:
  case R_HEX_IE_GOT_32_6_X:
  case R_HEX_IE_32_6_X:
  case R_HEX_TPREL_32_6_X:
    or32le(loc, applyMask(0x0fff3fff, val >> 6));
    break;
  case R_HEX_B9_PCREL:
    checkInt(ctx, loc, val, 11, rel);
    or32le(loc, applyMask(0x003000fe, val >> 2));
    break;
  case R_HEX_B9_PCREL_X:
    or32le(loc, applyMask(0x003000fe, val & 0x3f));
    break;
  case R_HEX_B13_PCREL:
    checkInt(ctx, loc, val, 15, rel);
    or32le(loc, applyMask(0x00202ffe, val >> 2));
    break;
  case R_HEX_B15_PCREL:
    checkInt(ctx, loc, val, 17, rel);
    or32le(loc, applyMask(0x00df20fe, val >> 2));
    break;
  case R_HEX_B15_PCREL_X:
    or32le(loc, applyMask(0x00df20fe, val & 0x3f));
    break;
  case R_HEX_B22_PCREL:
  case R_HEX_GD_PLT_B22_PCREL:
  case R_HEX_LD_PLT_B22_PCREL:
  case R_HEX_PLT_B22_PCREL:
    checkInt(ctx, loc, val, 24, rel);
    or32le(loc, applyMask(0x1ff3ffe, val >> 2));
    break;
  case R_HEX_B22_PCREL_X:
  case R_HEX_GD_PLT_B22_PCREL_X:
  case R_HEX_LD_PLT_B22_PCREL_X:
    or32le(loc, applyMask(0x1ff3ffe, val & 0x3f));
    break;
  case R_HEX_B32_PCREL_X:
  case R_HEX_GD_PLT_B32_PCREL_X:
  case R_HEX_LD_PLT_B32_PCREL_X:
    or32le(loc, applyMask(0x0fff3fff, val >> 6));
    break;
  case R_HEX_DTPREL_HI16:
  case R_HEX_GOTREL_HI16:
  case R_HEX_HI16:
  case R_HEX_GD_GOT_HI16:
  case R_HEX_LD_GOT_HI16:
  case R_HEX_IE_GOT_HI16:
  case R_HEX_IE_HI16:
  case R_HEX_TPREL_HI16:
    or32le(loc, applyMask(0x00c03fff, val >> 16));
    break;
  case R_HEX_DTPREL_LO16:
  case R_HEX_GOTREL_LO16:
  case R_HEX_LO16:
  case R_HEX_GD_GOT_LO16:
  case R_HEX_LD_GOT_LO16:
  case R_HEX_IE_GOT_LO16:
  case R_HEX_IE_LO16:
  case R_HEX_TPREL_LO16:
    or32le(loc, applyMask(0x00c03fff, val));
    break;
  default:
    llvm_unreachable("unknown relocation");
  }
}

void Hexagon::writePltHeader(uint8_t *buf) const {
  const uint8_t pltData[] = {
      0x00, 0x40, 0x00, 0x00, // { immext (#0)
      0x1c, 0xc0, 0x49, 0x6a, //   r28 = add (pc, ##GOT0@PCREL) } # @GOT0
      0x0e, 0x42, 0x9c, 0xe2, // { r14 -= add (r28, #16)  # offset of GOTn
      0x4f, 0x40, 0x9c, 0x91, //   r15 = memw (r28 + #8)  # object ID at GOT2
      0x3c, 0xc0, 0x9c, 0x91, //   r28 = memw (r28 + #4) }# dynamic link at GOT1
      0x0e, 0x42, 0x0e, 0x8c, // { r14 = asr (r14, #2)    # index of PLTn
      0x00, 0xc0, 0x9c, 0x52, //   jumpr r28 }            # call dynamic linker
      0x0c, 0xdb, 0x00, 0x54, // trap0(#0xdb) # bring plt0 into 16byte alignment
  };
  memcpy(buf, pltData, sizeof(pltData));

  // Offset from PLT0 to the GOT.
  uint64_t off = ctx.in.gotPlt->getVA() - ctx.in.plt->getVA();
  relocateNoSym(buf, R_HEX_B32_PCREL_X, off);
  relocateNoSym(buf + 4, R_HEX_6_PCREL_X, off);
}

void Hexagon::writePlt(uint8_t *buf, const Symbol &sym,
                       uint64_t pltEntryAddr) const {
  const uint8_t inst[] = {
      0x00, 0x40, 0x00, 0x00, // { immext (#0)
      0x0e, 0xc0, 0x49, 0x6a, //   r14 = add (pc, ##GOTn@PCREL) }
      0x1c, 0xc0, 0x8e, 0x91, // r28 = memw (r14)
      0x00, 0xc0, 0x9c, 0x52, // jumpr r28
  };
  memcpy(buf, inst, sizeof(inst));

  uint64_t gotPltEntryAddr = sym.getGotPltVA(ctx);
  relocateNoSym(buf, R_HEX_B32_PCREL_X, gotPltEntryAddr - pltEntryAddr);
  relocateNoSym(buf + 4, R_HEX_6_PCREL_X, gotPltEntryAddr - pltEntryAddr);
}

RelType Hexagon::getDynRel(RelType type) const {
  if (type == R_HEX_32)
    return type;
  return R_HEX_NONE;
}

int64_t Hexagon::getImplicitAddend(const uint8_t *buf, RelType type) const {
  switch (type) {
  case R_HEX_NONE:
  case R_HEX_GLOB_DAT:
  case R_HEX_JMP_SLOT:
    return 0;
  case R_HEX_32:
  case R_HEX_RELATIVE:
  case R_HEX_DTPMOD_32:
  case R_HEX_DTPREL_32:
  case R_HEX_TPREL_32:
    return SignExtend64<32>(read32(ctx, buf));
  default:
    InternalErr(ctx, buf) << "cannot read addend for relocation " << type;
    return 0;
  }
}

namespace {
class HexagonAttributesSection final : public SyntheticSection {
public:
  HexagonAttributesSection(Ctx &ctx)
      : SyntheticSection(ctx, ".hexagon.attributes", SHT_HEXAGON_ATTRIBUTES, 0,
                         1) {}

  size_t getSize() const override { return size; }
  void writeTo(uint8_t *buf) override;

  static constexpr StringRef vendor = "hexagon";
  DenseMap<unsigned, unsigned> intAttr;
  size_t size = 0;
};
} // namespace

static HexagonAttributesSection *
mergeAttributesSection(Ctx &ctx,
                       const SmallVector<InputSectionBase *, 0> &sections) {
  ctx.in.hexagonAttributes = std::make_unique<HexagonAttributesSection>(ctx);
  auto &merged =
      static_cast<HexagonAttributesSection &>(*ctx.in.hexagonAttributes);

  // Collect all tags values from attributes section.
  const auto &attributesTags = HexagonAttrs::getHexagonAttributeTags();
  for (const InputSectionBase *sec : sections) {
    HexagonAttributeParser parser;
    if (Error e = parser.parse(sec->content(), llvm::endianness::little))
      Warn(ctx) << sec << ": " << std::move(e);
    for (const auto &tag : attributesTags) {
      switch (HexagonAttrs::AttrType(tag.attr)) {
      case HexagonAttrs::ARCH:
      case HexagonAttrs::HVXARCH:
        if (auto i = parser.getAttributeValue(tag.attr)) {
          auto r = merged.intAttr.try_emplace(tag.attr, *i);
          if (!r.second)
            if (r.first->second < *i)
              r.first->second = *i;
        }
        continue;

      case HexagonAttrs::HVXIEEEFP:
      case HexagonAttrs::HVXQFLOAT:
      case HexagonAttrs::ZREG:
      case HexagonAttrs::AUDIO:
      case HexagonAttrs::CABAC:
        if (auto i = parser.getAttributeValue(tag.attr)) {
          auto r = merged.intAttr.try_emplace(tag.attr, *i);
          if (!r.second && r.first->second != *i) {
            r.first->second |= *i;
          }
        }
        continue;
      }
    }
  }

  // The total size of headers: format-version [ <section-length> "vendor-name"
  // [ <file-tag> <size>.
  size_t size = 5 + merged.vendor.size() + 1 + 5;
  for (auto &attr : merged.intAttr)
    if (attr.second != 0)
      size += getULEB128Size(attr.first) + getULEB128Size(attr.second);
  merged.size = size;
  return &merged;
}

void HexagonAttributesSection::writeTo(uint8_t *buf) {
  const size_t size = getSize();
  uint8_t *const end = buf + size;
  *buf = ELFAttrs::Format_Version;
  write32(ctx, buf + 1, size - 1);
  buf += 5;

  memcpy(buf, vendor.data(), vendor.size());
  buf += vendor.size() + 1;

  *buf = ELFAttrs::File;
  write32(ctx, buf + 1, end - buf);
  buf += 5;

  for (auto &attr : intAttr) {
    if (attr.second == 0)
      continue;
    buf += encodeULEB128(attr.first, buf);
    buf += encodeULEB128(attr.second, buf);
  }
}

void elf::mergeHexagonAttributesSections(Ctx &ctx) {
  // Find the first input SHT_HEXAGON_ATTRIBUTES; return if not found.
  size_t place =
      llvm::find_if(ctx.inputSections,
                    [](auto *s) { return s->type == SHT_HEXAGON_ATTRIBUTES; }) -
      ctx.inputSections.begin();
  if (place == ctx.inputSections.size())
    return;

  // Extract all SHT_HEXAGON_ATTRIBUTES sections into `sections`.
  SmallVector<InputSectionBase *, 0> sections;
  llvm::erase_if(ctx.inputSections, [&](InputSectionBase *s) {
    if (s->type != SHT_HEXAGON_ATTRIBUTES)
      return false;
    sections.push_back(s);
    return true;
  });

  // Add the merged section.
  ctx.inputSections.insert(ctx.inputSections.begin() + place,
                           mergeAttributesSection(ctx, sections));
}

static bool isGDPLT(RelType type) {
  switch (type) {
  case R_HEX_GD_PLT_B22_PCREL:
  case R_HEX_GD_PLT_B22_PCREL_X:
  case R_HEX_GD_PLT_B32_PCREL_X:
    return true;
  default:
    return false;
  }
}

static bool isLDPLT(RelType type) {
  switch (type) {
  case R_HEX_LD_PLT_B22_PCREL:
  case R_HEX_LD_PLT_B22_PCREL_X:
  case R_HEX_LD_PLT_B32_PCREL_X:
    return true;
  default:
    return false;
  }
}

void Hexagon::initTargetSpecificSections() {
  if (ctx.arg.shared)
    return;
  gdToIe = std::make_unique<HexagonTlsStub>(ctx, "__hexagon_ie_tls_get_addr",
                                            gdToIeStub);
  ldToLe = std::make_unique<HexagonTlsStub>(ctx, "__hexagon_le_tls_get_addr",
                                            ldToLeStub);
  ctx.inputSections.push_back(gdToIe.get());
  ctx.inputSections.push_back(ldToLe.get());
}

void Hexagon::finalizeRelocScan() {
  Symbol *tga = nullptr;

  // Scan for R_HEX_{GD,LD}_PLT_* relocations (recorded as R_PLT_PC by
  // scanSectionImpl) and rebind them to __tls_get_addr, or, in an executable,
  // to the stub for the relaxed sequence.
  for (ELFFileBase *f : ctx.objectFiles) {
    for (InputSectionBase *s : f->getSections()) {
      auto *isec = dyn_cast_or_null<InputSection>(s);
      if (!isec || !isec->isLive())
        continue;
      for (Relocation &rel : isec->relocs()) {
        if (rel.expr != R_PLT_PC || (!isGDPLT(rel.type) && !isLDPLT(rel.type)))
          continue;
        if (!ctx.arg.shared) {
          rel.expr = R_PC;
          rel.sym = &(isGDPLT(rel.type) ? gdToIe : ldToLe)->getSymbol();
          continue;
        }
        if (!tga) {
          tga = ctx.symtab->addSymbol(Undefined{ctx.internalFile,
                                                "__tls_get_addr", STB_GLOBAL,
                                                STV_DEFAULT, STT_FUNC});
          tga->isUsedInRegularObj = true;
          tga->isPreemptible = true;
          tga->setFlags(NEEDS_PLT | USED);
        }
        rel.sym = tga;
      }
    }
  }
}

void elf::setHexagonTargetInfo(Ctx &ctx) { ctx.target.reset(new Hexagon(ctx)); }
