//===- UnwindInfoSection.h ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_MACHO_UNWIND_INFO_H
#define LLD_MACHO_UNWIND_INFO_H

#include "ConcatOutputSection.h"
#include "SyntheticSections.h"
#include "llvm/ADT/SmallVector.h"
#include <array>

namespace lld::macho {

class UnwindInfoSection : public SyntheticSection {
public:
  // Use 64 shards to provide ample parallelism for per-shard deduplication
  // while keeping per-chunk shard overhead small.
  static constexpr unsigned kShardBits = 6;
  static constexpr size_t kNumShards = 1 << kShardBits;
  using ShardedSymbols =
      std::array<llvm::SmallVector<const Defined *, 0>, kNumShards>;

  static void addShardedSymbol(ShardedSymbols &out, const Defined *d) {
    // At scanSymbols() time, ConcatInputSection::outSecOff holds the
    // deterministic inputSectionsOrder set by gatherInputSections(), so the
    // shard assignment is deterministic across runs and thread counts.
    uint64_t isecOrder = 0;
    if (const auto *cis = llvm::dyn_cast<ConcatInputSection>(d->isec()))
      isecOrder = cis->outSecOff;
    uint32_t key = static_cast<uint32_t>(isecOrder ^ (d->value >> 2));
    // Knuth's 32-bit multiplicative hash constant (floor(2^32 / phi)).
    size_t shard =
        static_cast<uint32_t>(key * 2654435761U) >> (32 - kShardBits);
    out[shard].push_back(d);
  }

  // If all functions are free of unwind info, we can omit the unwind info
  // section entirely.
  bool isNeeded() const override { return !allEntriesAreOmitted; }
  void addSymbols(llvm::ArrayRef<ShardedSymbols> chunks);
  virtual void prepare() = 0;

protected:
  UnwindInfoSection();

  llvm::SmallVector<const Defined *, 0> symbolsVec;
  bool allEntriesAreOmitted = true;
};

UnwindInfoSection *makeUnwindInfoSection();

} // namespace lld::macho

#endif
