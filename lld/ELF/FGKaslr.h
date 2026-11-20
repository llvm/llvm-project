//===- FGKaslr.h ------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_ELF_FGKASLR_H
#define LLD_ELF_FGKASLR_H

#include "lld/Common/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include <array>
#include <cstdint>
#include <memory>

namespace lld::elf {
struct Ctx;
class InputSection;
class InputSectionBase;
class InputSectionDescription;
class OutputSection;
class SectionBase;
struct SectionCommand;
class Symbol;
struct SymbolAssignment;
class SyntheticSection;
class ThunkSection;

// Normative FG-KASLR v1 metadata constants (design sections 7 and 8).
constexpr uint32_t FGK_MAGIC = 0x524b4746u; // "FGKR"
constexpr uint16_t FGK_VERSION = 1;
constexpr uint32_t FGK_GRANULE_SHIFT = 12;
constexpr uint64_t FGK_GRANULE = 1ull << FGK_GRANULE_SHIFT;
constexpr uint32_t FGK_PRNG_CHACHA20_FY_V1 = 1;
constexpr uint32_t FGK_SR_ALLOC = 0x1;
constexpr uint32_t FGK_CHUNK_NONE = 0xffffffffu;
constexpr uint64_t FGK_GUARD = 16;

// Single FG-KASLR relocation namespace (design §7.6): transformations that are
// identical across architectures share a single FGK_* kind, and each kind is
// defined in terms of its architecture ELF psABI (e_machine, r_type) tuple(s).
enum FgkRelocKind : uint8_t {
  FGK_NONE = 0x00,

  // Cross-architecture transformations
  FGK_ABS64 = 0x01, // (EM_X86_64=62, R_X86_64_64=1), (EM_AARCH64=183,
                    // R_AARCH64_ABS64=257), (EM_RISCV=243, R_RISCV_64=2)
  FGK_ABS32 = 0x02, // (EM_X86_64=62, R_X86_64_32=10), (EM_AARCH64=183,
                    // R_AARCH64_ABS32=258), (EM_RISCV=243, R_RISCV_32=1)
  FGK_REL64 = 0x03, // (EM_X86_64=62, R_X86_64_PC64=24), (EM_AARCH64=183,
                    // R_AARCH64_PREL64=260)
  FGK_REL32 =
      0x04, // (EM_X86_64=62, R_X86_64_PC32=2), (EM_AARCH64=183,
            // R_AARCH64_PREL32=261), (EM_RISCV=243, R_RISCV_32_PCREL=57)

  // x86-64 (EM_X86_64 = 62)
  FGK_X86_64_32S = 0x10, // (EM_X86_64 = 62, R_X86_64_32S = 11)

  // AArch64 (EM_AARCH64 = 183)
  FGK_AARCH64_ADR_PREL_PG_HI21 =
      0x20, // (EM_AARCH64 = 183, R_AARCH64_ADR_PREL_PG_HI21 = 275)
  FGK_AARCH64_ADR_PREL_PG_HI21_NC =
      0x21, // (EM_AARCH64 = 183, R_AARCH64_ADR_PREL_PG_HI21_NC = 276)
  FGK_AARCH64_JUMP26 = 0x22, // (EM_AARCH64 = 183, R_AARCH64_JUMP26 = 282)
  FGK_AARCH64_CALL26 = 0x23, // (EM_AARCH64 = 183, R_AARCH64_CALL26 = 283)

  // RISC-V (EM_RISCV = 243)
  FGK_RISCV_PCREL_HI20 = 0x40, // (EM_RISCV = 243, R_RISCV_PCREL_HI20 = 23)
};

constexpr uint32_t FGK_IN_TABLE_MAGIC = 0x544b4746u; // "FGKT"
constexpr uint16_t FGK_IN_TABLE_VER = 1;

enum FgkFieldKind : uint8_t {
  FGK_FK_REL32 = 1,
  FGK_FK_SOFF32 = 2,
  FGK_FK_UOFF32 = 3,
  FGK_FK_ABS32 = 4,
  FGK_FK_ABS64 = 5,
};

constexpr uint8_t FGK_FF_KEY = 0x1;
constexpr uint8_t FGK_FF_BYADDR = 0x2;

enum FgkCompanionKind : uint8_t {
  FGK_CK_PARALLEL = 1,
  FGK_CK_ULEB_RECORDS = 2,
  FGK_CK_SAMPLED_OFFSETS = 3,
  FGK_CK_INDEX_REMAP = 4,
};

constexpr uint8_t FGK_CF_BIG_ENDIAN = 0x1;

struct FgkaslrThunkReloc {
  const ThunkSection *tsec;
  uint64_t offsetInThunkSec;
  uint8_t kind;
  const Symbol *dest;
  int64_t addend;
};

struct FgkaslrSlotInfo {
  uint32_t canonicalIdx = 0;
  uint32_t firstGranule = 0;
  uint32_t ngranules = 0;
  uint64_t startOff = 0;
  uint64_t contentEndOff = 0;
  uint64_t endOff = 0;
};

struct FgkaslrContext {
  bool active = false;
  bool hasExplicitBounds = false;
  OutputSection *textSec = nullptr;
  uint64_t pinnedHeadEndOff = 0;
  uint64_t randStartOff = 0;
  uint64_t randStartVA = 0;
  uint64_t randSize = 0;

  llvm::SmallVector<FgkaslrSlotInfo, 0> slots;
  llvm::DenseMap<const SectionBase *, uint32_t> sectionToChunk;
  llvm::SmallVector<FgkaslrThunkReloc, 0> thunkRelocs;

  // State retained so the randomized region can be re-packed once RISC-V
  // linker relaxation has converged (design §6.2).
  llvm::SmallVector<llvm::SmallVector<InputSection *, 1>, 0> groups;
  llvm::SmallVector<SectionCommand *, 0> headCmds;
  llvm::SmallVector<SectionCommand *, 0> tailCmds;
  InputSectionDescription *pinIsd = nullptr;
  SymbolAssignment *startAssign = nullptr;
  SymbolAssignment *endAssign = nullptr;
  // A post-relaxation re-pack is still due.
  bool repackPending = false;
  // The chunk layout was replaced; order-dependent content must be redone.
  bool reordered = false;
  // Relaxation pass at which the post-repack relaxation round started.
  int relaxPassBase = 0;
};

std::unique_ptr<SyntheticSection> createFgkaslrMetaSection(Ctx &ctx);
std::unique_ptr<SyntheticSection> createFgkaslrRelaSection(Ctx &ctx);

void fgkaslrCreateChunks(Ctx &ctx);
void fgkaslrRepackChunks(Ctx &ctx);

uint64_t fgkaslrTrapUnit(const Ctx &ctx);
void fgkaslrBeginAssignText(Ctx &ctx, OutputSection *sec);
void fgkaslrAlignRandStart(Ctx &ctx, OutputSection *sec, uint64_t &dot);
void fgkaslrRecordChunkLayout(Ctx &ctx, uint32_t slotIdx,
                              llvm::ArrayRef<InputSection *> secs,
                              uint64_t startOff, uint64_t contentEndOff,
                              uint64_t endOff);

bool fgkaslrIsTextSec(const Ctx &ctx, const OutputSection *sec);
void fgkaslrFillGap(const Ctx &ctx, uint8_t *secBuf, uint64_t gapStartOff,
                    uint64_t gapEndOff,
                    const std::array<uint8_t, 4> &defaultFiller,
                    bool defaultNonZero, bool nopFiller);

uint32_t fgkaslrGetSectionChunk(const Ctx &ctx, const SectionBase *sec);
uint64_t fgkaslrGetCanonicalVA(const Ctx &ctx, const InputSection *isec,
                               uint64_t off);
uint32_t fgkaslrGetChunkOfVA(const Ctx &ctx, uint64_t va);
uint32_t fgkaslrTargetChunk(const Ctx &ctx, const Symbol *sym, int64_t addend,
                            uint64_t targetVA);
bool fgkaslrSameChunk(Ctx &ctx, const SectionBase *placeSec, const Symbol &sym,
                      int64_t addend);

bool fgkaslrNeedsCrossChunkThunk(Ctx &ctx, uint64_t branchAddr, const Symbol &s,
                                 int64_t a);
bool fgkaslrCanUseShortThunk(Ctx &ctx, const SectionBase &thunkSec,
                             const Symbol &dest, int64_t addend);
void fgkaslrClearThunkRelocs(Ctx &ctx);
void fgkaslrRecordThunkReloc(Ctx &ctx, const ThunkSection &tsec,
                             uint64_t offInThunkSec, uint8_t kind,
                             const Symbol &dest, int64_t addend);

template <class ELFT> void fgkaslrFinalize(Ctx &ctx);
} // namespace lld::elf

#endif
