//===-- BloomFilter.h -------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_UTILITY_BLOOMFILTER_H
#define LLDB_UTILITY_BLOOMFILTER_H

#include "lldb/lldb-forward.h"
#include "lldb/lldb-types.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace lldb_private {

/// A Bloom filter for strings: no false negatives, and a false positive rate
/// chosen when the filter is created.  The hash function and probing scheme
/// are part of the serialized format; changing them requires bumping
/// kFormatVersion.
///
/// A filter either owns its bits (when built, or decoded as a copy) or is a
/// read-only view of bits stored elsewhere (when decoded with a buffer to keep
/// alive, e.g. a memory mapped cache file).  A view never writes its bits, so
/// the mapped pages stay clean.
class BloomFilter {
public:
  /// The version that Encode() writes and the only one Decode() reads.  It
  /// covers the encoding, the hash function and the probing scheme: a filter
  /// probed differently from how it was built rules out names it has.  Cache
  /// file names should include it; see Symtab::GetBloomFilterCacheKey().
  static constexpr uint32_t kFormatVersion = 1;

  /// The probes map 32 bit values onto the bits, so a filter has at most 2^32
  /// bits: about 200 million strings at a 0.01% false positive rate.
  static constexpr uint64_t kMaxNumBits = uint64_t(1) << 32;

  BloomFilter() = default;

  /// Size a filter for \a num_entries strings at about
  /// \a false_positive_rate, which must be in (0, 1).  The rate is clamped to
  /// [2^-64, 1/2], the range the hash count allows.  The filter has at most
  /// kMaxNumBits bits; past that size, more strings mean a higher false
  /// positive rate.
  BloomFilter(size_t num_entries, double false_positive_rate);

  /// Return the size in bits of BloomFilter(\a num_entries,
  /// \a false_positive_rate), without allocating it.
  static uint64_t GetNumBitsFor(size_t num_entries, double false_positive_rate);

  /// Add \a str.  This does nothing for a read-only view or a filter without
  /// storage.
  void Insert(llvm::StringRef str);

  /// Return false if \a str was definitely not inserted, true if it may have
  /// been.  A filter without storage can't rule anything out, so it always
  /// returns true.
  bool MayContain(llvm::StringRef str) const;

  /// Return the hash that all of \a str's probes derive from.  It doesn't
  /// depend on the filter, so a lookup in several filters can hash a string
  /// once and call MayContainHash() on each.
  static uint64_t Hash(llvm::StringRef str);

  /// Like MayContain(), for a \a hash from Hash().
  bool MayContainHash(uint64_t hash) const;

  /// Return true if the filter has storage, i.e. it was sized or decoded.
  bool IsValid() const { return GetNumWords() != 0; }

  bool IsReadOnlyView() const { return m_backing != nullptr; }

  /// In 64 bits, as kMaxNumBits doesn't fit in a 32 bit size_t.
  uint64_t GetNumBits() const { return uint64_t(GetNumWords()) * 64; }
  uint32_t GetNumHashes() const { return m_num_hashes; }

  void Clear() {
    m_bits.clear();
    m_bits.shrink_to_fit();
    m_view = nullptr;
    m_view_num_words = 0;
    m_backing.reset();
    m_num_hashes = 0;
  }

  /// Write the filter to \a encoder, in the encoder's byte order.  The words
  /// are 8-byte aligned relative to the start of the encoder's data, so a
  /// filter written anywhere in a cache file can be used in place when the
  /// file is mapped.
  void Encode(DataEncoder &encoder) const;

  /// Decode a filter written by Encode().  \a data has to start where the
  /// encoder's data did, or a multiple of 8 bytes into it, as the padding
  /// before the words aligns them relative to that start.
  ///
  /// \param[in] backing
  ///     If not null, the filter becomes a read-only view of the words in
  ///     \a data and holds \a backing to keep them alive (e.g. the memory
  ///     mapped file \a data points into).  If the words aren't 8-byte
  ///     aligned in memory or aren't in the host's byte order, they are
  ///     copied instead and \a backing is dropped.
  ///
  /// \return
  ///     True if a valid filter was decoded; otherwise the filter is cleared.
  bool Decode(const DataExtractor &data, lldb::offset_t *offset_ptr,
              std::shared_ptr<const void> backing = nullptr);

private:
  /// Call \a callback with each bit position that \a hash probes, until it
  /// returns false.  Return false if it did.
  template <typename Callback>
  bool ForEachBit(uint64_t hash, Callback callback) const;

  size_t GetNumWords() const {
    return m_backing ? m_view_num_words : m_bits.size();
  }
  const uint64_t *GetWords() const {
    return m_backing ? m_view : m_bits.data();
  }

  /// The bits, when this filter owns them.
  std::vector<uint64_t> m_bits;
  /// The bits, when m_backing isn't null.
  const uint64_t *m_view = nullptr;
  size_t m_view_num_words = 0; // Number of 64-bit words
  /// Keeps the memory that m_view points into alive.  Not null exactly when
  /// this filter is a read-only view.
  std::shared_ptr<const void> m_backing;
  uint32_t m_num_hashes = 0;
};

} // namespace lldb_private

#endif // LLDB_UTILITY_BLOOMFILTER_H
