//===-- BloomFilter.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/BloomFilter.h"
#include "lldb/Utility/DataEncoder.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/Endian.h"

#include "llvm/Support/MathExtras.h"
#include "llvm/Support/xxhash.h"

#include <algorithm>
#include <cassert>
#include <cmath>

using namespace lldb_private;

namespace {
constexpr llvm::StringLiteral kIdentifierBloomFilter("BLMF");
// Alignment of the encoded words, so a mapped filter can use them in place.
// It is part of the format, not alignof(uint64_t), which is 4 for some 32-bit
// targets: builds that share a cache directory have to read each other's files.
constexpr size_t kWordAlignment = 8;
// Each hash is another probe in every lookup, and 64 already gives a rate of
// 2^-64.  Decode() rejects more as corrupt.
constexpr uint32_t kMaxNumHashes = 64;
constexpr uint64_t kMaxNumWords = BloomFilter::kMaxNumBits / 64;
// 2^64 divided by the golden ratio: the step of the splitmix64 sequence.
constexpr uint64_t kProbeStep = 0x9e3779b97f4a7c15ULL;

/// The splitmix64 finalizer.
inline uint64_t Remix(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

/// Map the top 32 bits of \a x onto [0, n) with a multiply instead of a
/// division.  \a n must be at most 2^32.
inline uint64_t ReduceToRange(uint64_t x, uint64_t n) {
  return ((x >> 32) * n) >> 32;
}

struct FilterSize {
  size_t num_words;
  uint32_t num_hashes;
};

FilterSize GetFilterSize(size_t num_entries, double false_positive_rate) {
  assert(false_positive_rate > 0 && false_positive_rate < 1 &&
         "the false positive rate must be between 0 and 1, exclusive");
  // This is the usual sizing for a Bloom filter that will hold n strings
  // (num_entries) with a false positive rate of p (false_positive_rate).  It
  // has m bits and is probed with k hashes:
  //
  //     m = n * -ln(p) / ln(2)^2
  //     k = (m / n) * ln(2) = -log2(p)
  //
  // With these, the false positive rate is about p once all n strings are in
  // the filter.  bits_per_entry below is m / n, the number of bits per string.
  //
  // For example, n = 1000 strings and p = 0.01 give m / n = 9.6 bits per
  // string, so m = 9585 bits, rounded up to 150 64-bit words, and k = 6.6
  // hashes, rounded to 7.
  //
  // The hash count is clamped to [1, kMaxNumHashes], so clamp p to the
  // matching [2^-kMaxNumHashes, 1/2]; that also keeps a NaN or out of range p
  // from making the size infinite or negative.  n is taken to be at least 1,
  // and m is capped at kMaxNumBits, past which more strings mean a higher
  // false positive rate than p.
  const double min_rate = std::ldexp(1.0, -static_cast<int>(kMaxNumHashes));
  if (!(false_positive_rate >= min_rate)) // Also true for a NaN.
    false_positive_rate = min_rate;
  false_positive_rate = std::min(false_positive_rate, 0.5);
  const double ln2 = std::log(2.0);
  const double bits_per_entry = -std::log(false_positive_rate) / (ln2 * ln2);
  FilterSize size;
  size.num_words = std::clamp<double>(
      std::ceil(std::max<size_t>(num_entries, 1) * bits_per_entry / 64.0), 1,
      kMaxNumWords);
  size.num_hashes =
      std::clamp<uint32_t>(std::lround(bits_per_entry * ln2), 1, kMaxNumHashes);
  return size;
}
} // namespace

BloomFilter::BloomFilter(size_t num_entries, double false_positive_rate) {
  const FilterSize size = GetFilterSize(num_entries, false_positive_rate);
  m_bits.assign(size.num_words, 0);
  m_num_hashes = size.num_hashes;
}

uint64_t BloomFilter::GetNumBitsFor(size_t num_entries,
                                    double false_positive_rate) {
  return uint64_t(GetFilterSize(num_entries, false_positive_rate).num_words) *
         64;
}

uint64_t BloomFilter::Hash(llvm::StringRef str) {
  return llvm::xxh3_64bits(str);
}

template <typename Callback>
bool BloomFilter::ForEachBit(uint64_t hash, Callback callback) const {
  // Probe i is the i-th value of the splitmix64 sequence seeded with the hash.
  // Unlike double hashing, this gives independent probes even in a filter of a
  // few words.
  const uint64_t num_bits = GetNumBits();
  assert(num_bits != 0 && "the filter must have storage");
  assert(num_bits <= kMaxNumBits && "too many bits for ReduceToRange()");
  for (uint32_t i = 0; i < m_num_hashes; ++i)
    if (!callback(ReduceToRange(Remix(hash + (i + 1) * kProbeStep), num_bits)))
      return false;
  return true;
}

void BloomFilter::Insert(llvm::StringRef str) {
  if (!IsValid() || IsReadOnlyView())
    return;
  ForEachBit(Hash(str), [this](uint64_t bit) {
    m_bits[bit / 64] |= uint64_t(1) << (bit % 64);
    return true;
  });
}

bool BloomFilter::MayContain(llvm::StringRef str) const {
  if (!IsValid())
    return true;
  return MayContainHash(Hash(str));
}

bool BloomFilter::MayContainHash(uint64_t hash) const {
  if (!IsValid())
    return true;
  const uint64_t *words = GetWords();
  return ForEachBit(hash, [words](uint64_t bit) {
    return (words[bit / 64] >> (bit % 64)) & 1;
  });
}

/// The encoding format for a Bloom filter is as follows:
///
/// Identifier four character code: 'BLMF'
/// uint32_t version;  // kFormatVersion
/// uint32_t num_hashes;
/// uint32_t num_words; // Number of 64-bit words
/// uint8_t padding[];  // Zeros, to align the words to 8 bytes
/// uint64_t words[num_words];
///
/// The words are in the byte order of the encoder.  The padding aligns them
/// relative to the start of the encoder's data, so a filter encoded to a file
/// can be used in place when the file is memory mapped (mappings are page
/// aligned).  Decode() has to be given data that starts at the same place.
void BloomFilter::Encode(DataEncoder &encoder) const {
  encoder.AppendData(kIdentifierBloomFilter);
  encoder.AppendU32(kFormatVersion);
  encoder.AppendU32(m_num_hashes);
  encoder.AppendU32(GetNumWords());
  while (encoder.GetData().size() % kWordAlignment != 0)
    encoder.AppendU8(0);
  const uint64_t *words = GetWords();
  for (size_t i = 0; i < GetNumWords(); ++i)
    encoder.AppendU64(words[i]);
}

bool BloomFilter::Decode(const DataExtractor &data, lldb::offset_t *offset_ptr,
                         std::shared_ptr<const void> backing) {
  Clear();
  if (!data.ValidOffsetForDataOfSize(*offset_ptr, 4))
    return false;
  llvm::StringRef identifier((const char *)data.GetData(offset_ptr, 4), 4);
  if (identifier != kIdentifierBloomFilter)
    return false;
  if (!data.ValidOffsetForDataOfSize(*offset_ptr, 12))
    return false;
  if (data.GetU32(offset_ptr) != kFormatVersion)
    return false;
  const uint32_t num_hashes = data.GetU32(offset_ptr);
  const uint32_t num_words = data.GetU32(offset_ptr);
  if (num_hashes == 0 || num_hashes > kMaxNumHashes || num_words == 0 ||
      num_words > kMaxNumWords)
    return false;
  // Skip Encode()'s padding.  It aligns the words relative to the start of
  // the data, which isn't always 8-byte aligned in memory.
  *offset_ptr = llvm::alignTo(*offset_ptr, kWordAlignment);
  if (!data.ValidOffsetForDataOfSize(*offset_ptr, uint64_t(num_words) * 8))
    return false;
  const uint8_t *bytes = data.GetDataStart() + *offset_ptr;
  if (backing && data.GetByteOrder() == endian::InlHostByteOrder() &&
      reinterpret_cast<uintptr_t>(bytes) % kWordAlignment == 0) {
    m_view = reinterpret_cast<const uint64_t *>(bytes);
    m_view_num_words = num_words;
    m_backing = std::move(backing);
    *offset_ptr += uint64_t(num_words) * 8;
  } else {
    m_bits.resize(num_words);
    for (uint64_t &word : m_bits)
      word = data.GetU64(offset_ptr);
  }
  m_num_hashes = num_hashes;
  return true;
}
