//===- BPF.cpp ------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// BPF is a 64-bit RISC instruction set with fixed 8-byte instructions (the
// ld_imm64 instruction occupies two 8-byte slots). BPF object files use REL
// relocations, so addends are stored implicitly in the relocated location.
//
// The relocation types are described in the Linux kernel documentation
// Documentation/bpf/llvm_reloc.rst:
//
//   Type               Location        Width  Calculation
//   R_BPF_64_64        ld_imm64 insn   64     S + A (low 32 bits in the imm
//                                             field at r_offset + 4, high 32
//                                             bits at r_offset + 12)
//   R_BPF_64_ABS64     data            64     S + A
//   R_BPF_64_ABS32     data            32     S + A
//   R_BPF_64_NODYLD32  .BTF[.ext] data 32     S + A
//   R_BPF_64_32        call insn       32     (S + A - P) / 8 - 1 (imm field
//                                             at r_offset + 4)
//
// For R_BPF_64_32, the call target is at S + A and the imm field is the
// distance in instructions from the instruction following the call. The
// implicit addend is thus (imm + 1) * 8, e.g. imm == -1 for a call to a
// function symbol and imm == (off - 8) / 8 for a call to a section symbol plus
// offset off. This matches how libbpf interprets the call instructions in
// relocatable objects.
//
//===----------------------------------------------------------------------===//

#include "Symbols.h"
#include "Target.h"
#include "llvm/BinaryFormat/ELF.h"

using namespace llvm;
using namespace llvm::ELF;
using namespace lld;
using namespace lld::elf;

namespace {
class BPF final : public TargetInfo {
public:
  BPF(Ctx &);
  RelExpr getRelExpr(RelType type, const Symbol &s,
                     const uint8_t *loc) const override;
  int64_t getImplicitAddend(const uint8_t *buf, RelType type) const override;
  void relocate(uint8_t *loc, const Relocation &rel,
                uint64_t val) const override;
};
} // namespace

BPF::BPF(Ctx &ctx) : TargetInfo(ctx) { symbolicRel = R_BPF_64_ABS64; }

RelExpr BPF::getRelExpr(RelType type, const Symbol &s,
                        const uint8_t *loc) const {
  switch (type) {
  case R_BPF_NONE:
    return R_NONE;
  case R_BPF_64_64:
  case R_BPF_64_ABS64:
  case R_BPF_64_ABS32:
  case R_BPF_64_NODYLD32:
    return R_ABS;
  case R_BPF_64_32:
    return R_PC;
  default:
    Err(ctx) << getErrorLoc(ctx, loc) << "unknown relocation (" << type.v
             << ") against symbol " << &s;
    return R_NONE;
  }
}

int64_t BPF::getImplicitAddend(const uint8_t *buf, RelType type) const {
  switch (type) {
  case R_BPF_NONE:
    return 0;
  case R_BPF_64_64:
    return read32(ctx, buf + 4) | (uint64_t)read32(ctx, buf + 12) << 32;
  case R_BPF_64_ABS64:
    return read64(ctx, buf);
  case R_BPF_64_ABS32:
  case R_BPF_64_NODYLD32:
    return SignExtend64<32>(read32(ctx, buf));
  case R_BPF_64_32:
    return (SignExtend64<32>(read32(ctx, buf + 4)) + 1) * 8;
  default:
    InternalErr(ctx, buf) << "cannot read addend for relocation " << type;
    return 0;
  }
}

void BPF::relocate(uint8_t *loc, const Relocation &rel, uint64_t val) const {
  switch (rel.type) {
  case R_BPF_64_64:
    write32(ctx, loc + 4, val);
    write32(ctx, loc + 12, val >> 32);
    break;
  case R_BPF_64_ABS64:
    write64(ctx, loc, val);
    break;
  case R_BPF_64_ABS32:
  case R_BPF_64_NODYLD32:
    checkIntUInt(ctx, loc, val, 32, rel);
    write32(ctx, loc, val);
    break;
  case R_BPF_64_32: {
    checkAlignment(ctx, loc, val, 8, rel);
    int64_t imm = (int64_t)val / 8 - 1;
    checkInt(ctx, loc, imm, 32, rel);
    write32(ctx, loc + 4, imm);
    break;
  }
  default:
    llvm_unreachable("unknown relocation");
  }
}

void elf::setBPFTargetInfo(Ctx &ctx) { ctx.target.reset(new BPF(ctx)); }
