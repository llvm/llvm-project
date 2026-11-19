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
class OutputSection;
class SectionBase;
class SyntheticSection;

// Normative FG-KASLR v1 metadata constants.
constexpr uint32_t FGK_MAGIC = 0x524b4746u; // "FGKR"
constexpr uint16_t FGK_VERSION = 1;
constexpr uint32_t FGK_GRANULE_SHIFT = 12;
constexpr uint64_t FGK_GRANULE = 1ull << FGK_GRANULE_SHIFT;
constexpr uint32_t FGK_PRNG_CHACHA20_FY_V1 = 1;
constexpr uint32_t FGK_SR_ALLOC = 0x1;
constexpr uint32_t FGK_CHUNK_NONE = 0xffffffffu;
constexpr uint64_t FGK_GUARD = 16;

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
};

std::unique_ptr<SyntheticSection> createFgkaslrMetaSection(Ctx &ctx);

void fgkaslrCreateChunks(Ctx &ctx);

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

template <class ELFT> void fgkaslrFinalize(Ctx &ctx);
} // namespace lld::elf

#endif
