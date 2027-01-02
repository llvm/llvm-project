//===-- BloomFilterTest.cpp -----------------------------------------------===//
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
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Memory.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

using namespace lldb_private;

TEST(BloomFilterTest, EmptyFilterCannotRuleOutAnything) {
  BloomFilter filter;
  EXPECT_FALSE(filter.IsValid());
  EXPECT_TRUE(filter.MayContain("anything"));
}

TEST(BloomFilterTest, NoFalseNegatives) {
  const size_t count = 10000;
  BloomFilter filter(count, 0.01);
  for (size_t i = 0; i < count; ++i)
    filter.Insert("_symbol_" + llvm::utostr(i));
  for (size_t i = 0; i < count; ++i)
    EXPECT_TRUE(filter.MayContain("_symbol_" + llvm::utostr(i)));
}

TEST(BloomFilterTest, FalsePositiveRate) {
  const size_t count = 20000;
  BloomFilter filter(count, 0.01);
  for (size_t i = 0; i < count; ++i)
    filter.Insert("_symbol_" + llvm::utostr(i));
  size_t false_positives = 0;
  const size_t trials = 100000;
  for (size_t i = 0; i < trials; ++i)
    if (filter.MayContain("_other_" + llvm::utostr(i)))
      ++false_positives;
  // Target is 1%, leave some slack for statistical noise.
  EXPECT_LT(false_positives, trials * 12 / 1000);
}

// Small filters keep the false positive rate that they were sized for.  With
// plain double hashing, (h1 + i * h2) % num_bits, a filter of a few words has
// only a few thousand probe patterns, and about 20 times that rate.
TEST(BloomFilterTest, SmallFiltersFalsePositiveRate) {
  constexpr double kRate = 1e-4;
  constexpr size_t kNumChecks = 200000;
  for (size_t num_entries : {1, 3, 10, 30, 100}) {
    BloomFilter filter(num_entries, kRate);
    for (size_t i = 0; i < num_entries; ++i)
      filter.Insert("_inserted_" + llvm::utostr(i));
    size_t positives = 0;
    for (size_t i = 0; i < kNumChecks; ++i)
      positives += filter.MayContain("_not_inserted_" + llvm::utostr(i));
    // About 20 are expected, fewer for the smallest filters, whose size is
    // rounded up to a whole word.
    EXPECT_LT(positives, kNumChecks * 3 * kRate) << num_entries << " entries";
  }
}

// Symtab::PrepareForNameLookup() hashes a name once and checks the hash in
// several filters with different sizes and numbers of hashes.
TEST(BloomFilterTest, OneHashServesFiltersOfDifferentSizes) {
  BloomFilter small(10, 0.01);
  BloomFilter large(10000, 1e-6);
  ASSERT_NE(small.GetNumBits(), large.GetNumBits());
  ASSERT_NE(small.GetNumHashes(), large.GetNumHashes());
  for (int i = 0; i < 10; ++i) {
    small.Insert("_symbol_" + llvm::utostr(i));
    large.Insert("_symbol_" + llvm::utostr(i));
  }
  for (int i = 0; i < 10; ++i) {
    const uint64_t hash = BloomFilter::Hash("_symbol_" + llvm::utostr(i));
    EXPECT_TRUE(small.MayContainHash(hash)) << i;
    EXPECT_TRUE(large.MayContainHash(hash)) << i;
  }
}

TEST(BloomFilterTest, SizeIsCapped) {
  // A rate of 0.01% takes about 19.2 bits per string.
  EXPECT_LT(BloomFilter::GetNumBitsFor(100000000, 1e-4),
            BloomFilter::kMaxNumBits);
  EXPECT_EQ(BloomFilter::GetNumBitsFor(1000000000, 1e-4),
            BloomFilter::kMaxNumBits);
  EXPECT_EQ(
      BloomFilter::GetNumBitsFor(std::numeric_limits<size_t>::max(), 1e-4),
      BloomFilter::kMaxNumBits);
  for (size_t num_entries : {0, 1, 10, 1000})
    EXPECT_EQ(BloomFilter::GetNumBitsFor(num_entries, 0.01),
              BloomFilter(num_entries, 0.01).GetNumBits())
        << num_entries;
}

// The number of hash functions is -log2(rate), clamped to [1, 64], so rates
// beyond 2^-64 and 1/2 are clamped to those values.
TEST(BloomFilterTest, ExtremeRatesAreClamped) {
  const size_t count = 1000;
  const double min_rate = std::ldexp(1.0, -64);
  BloomFilter smallest(count, min_rate);
  EXPECT_EQ(smallest.GetNumHashes(), 64u);
  BloomFilter tiny(count, 1e-30);
  EXPECT_EQ(tiny.GetNumHashes(), 64u);
  EXPECT_EQ(tiny.GetNumBits(), smallest.GetNumBits());

  BloomFilter half(count, 0.5);
  EXPECT_EQ(half.GetNumHashes(), 1u);
  BloomFilter large(count, 0.9);
  EXPECT_EQ(large.GetNumHashes(), 1u);
  EXPECT_EQ(large.GetNumBits(), half.GetNumBits());

  for (BloomFilter *filter : {&tiny, &large}) {
    for (size_t i = 0; i < count; ++i)
      filter->Insert("_symbol_" + llvm::utostr(i));
    for (size_t i = 0; i < count; ++i)
      EXPECT_TRUE(filter->MayContain("_symbol_" + llvm::utostr(i)));
  }
}

// A rate outside (0, 1) is a bug in the caller. Builds without assertions
// clamp it rather than make a filter of an infinite or negative size.
TEST(BloomFilterTest, InvalidRates) {
  const double rates[] = {0.0,
                          -1.0,
                          1.0,
                          2.0,
                          std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()};
  for (double rate : rates) {
    SCOPED_TRACE(rate);
#ifndef NDEBUG
#if GTEST_HAS_DEATH_TEST
    EXPECT_DEATH({ BloomFilter filter(100, rate); }, "between 0 and 1");
#endif
#else
    BloomFilter filter(100, rate);
    EXPECT_TRUE(filter.IsValid());
    EXPECT_EQ(filter.GetNumHashes(), rate >= 1.0 ? 1u : 64u);
#endif
  }
}

TEST(BloomFilterTest, EncodeDecode) {
  const size_t count = 1000;
  BloomFilter filter(count, 0.01);
  for (size_t i = 0; i < count; ++i)
    filter.Insert("_symbol_" + llvm::utostr(i));

  DataEncoder encoder(lldb::eByteOrderLittle, /*addr_size=*/8);
  filter.Encode(encoder);
  llvm::ArrayRef<uint8_t> bytes = encoder.GetData();
  DataExtractor data(bytes.data(), bytes.size(), lldb::eByteOrderLittle, 8);

  BloomFilter decoded;
  lldb::offset_t offset = 0;
  ASSERT_TRUE(decoded.Decode(data, &offset));
  EXPECT_EQ(offset, bytes.size());
  EXPECT_EQ(filter.GetNumBits(), decoded.GetNumBits());
  EXPECT_EQ(filter.GetNumHashes(), decoded.GetNumHashes());
  for (size_t i = 0; i < count; ++i)
    EXPECT_TRUE(decoded.MayContain("_symbol_" + llvm::utostr(i)));
  for (size_t i = 0; i < count; ++i)
    EXPECT_EQ(filter.MayContain("_other_" + llvm::utostr(i)),
              decoded.MayContain("_other_" + llvm::utostr(i)));
}

TEST(BloomFilterTest, DecodeTruncated) {
  BloomFilter filter(100, 0.01);
  filter.Insert("a");
  DataEncoder encoder(lldb::eByteOrderLittle, /*addr_size=*/8);
  filter.Encode(encoder);
  llvm::ArrayRef<uint8_t> bytes = encoder.GetData();
  DataExtractor data(bytes.data(), bytes.size() - 1, lldb::eByteOrderLittle, 8);
  BloomFilter decoded;
  lldb::offset_t offset = 0;
  EXPECT_FALSE(decoded.Decode(data, &offset));
  EXPECT_FALSE(decoded.IsValid());
}

// Decode() rejects each header field that Encode() can't have written, rather
// than trusting it: the identifier, the version, the number of hashes and the
// number of words.
TEST(BloomFilterTest, DecodeRejectsABadHeader) {
  BloomFilter filter(100, 0.01);
  filter.Insert("a");
  DataEncoder encoder(lldb::eByteOrderLittle, /*addr_size=*/8);
  filter.Encode(encoder);
  const std::vector<uint8_t> good(encoder.GetData().begin(),
                                  encoder.GetData().end());
  // 'BLMF', then the version, the number of hashes and the number of words.
  constexpr size_t kIdentifierOffset = 0;
  constexpr size_t kVersionOffset = 4;
  constexpr size_t kNumHashesOffset = 8;
  constexpr size_t kNumWordsOffset = 12;

  auto decodes = [](const std::vector<uint8_t> &bytes) {
    DataExtractor data(bytes.data(), bytes.size(), lldb::eByteOrderLittle, 8);
    BloomFilter decoded;
    lldb::offset_t offset = 0;
    const bool result = decoded.Decode(data, &offset);
    EXPECT_EQ(result, decoded.IsValid());
    return result;
  };
  auto with_u32 = [&](size_t offset, uint32_t value) {
    std::vector<uint8_t> bytes = good;
    for (size_t i = 0; i < 4; ++i)
      bytes[offset + i] = uint8_t(value >> (8 * i));
    return bytes;
  };
  auto get_u32 = [&](size_t offset) {
    uint32_t value = 0;
    for (size_t i = 0; i < 4; ++i)
      value |= uint32_t(good[offset + i]) << (8 * i);
    return value;
  };

  ASSERT_TRUE(decodes(good));
  std::vector<uint8_t> bad_identifier = good;
  bad_identifier[kIdentifierOffset + 3] = 'X';
  EXPECT_FALSE(decodes(bad_identifier));
  ASSERT_EQ(get_u32(kVersionOffset), BloomFilter::kFormatVersion);
  EXPECT_FALSE(
      decodes(with_u32(kVersionOffset, BloomFilter::kFormatVersion + 1)));
  EXPECT_FALSE(decodes(with_u32(kVersionOffset, 0)));
  // At least one hash, and at most 64.
  EXPECT_FALSE(decodes(with_u32(kNumHashesOffset, 0)));
  EXPECT_FALSE(decodes(with_u32(kNumHashesOffset, 65)));
  // At least one word, and the words have to be in the data.
  const uint32_t num_words = get_u32(kNumWordsOffset);
  EXPECT_FALSE(decodes(with_u32(kNumWordsOffset, 0)));
  EXPECT_FALSE(decodes(with_u32(kNumWordsOffset, num_words + 1)));
  EXPECT_FALSE(decodes(with_u32(kNumWordsOffset, 0xffffffffu)));
}

TEST(BloomFilterTest, EncodedWordsAreAligned) {
  BloomFilter filter(100, 0.01);
  filter.Insert("a");
  // Encode after an odd number of bytes: the words must still be 8-byte
  // aligned relative to the start of the encoder's data.
  DataEncoder encoder(lldb::eByteOrderLittle, /*addr_size=*/8);
  encoder.AppendU8(1);
  filter.Encode(encoder);
  const size_t num_words = filter.GetNumBits() / 64;
  EXPECT_EQ((encoder.GetData().size() - num_words * 8) % 8, 0u);
}

TEST(BloomFilterTest, DecodeAsReadOnlyView) {
  const size_t count = 1000;
  BloomFilter filter(count, 0.01);
  for (size_t i = 0; i < count; ++i)
    filter.Insert("_symbol_" + llvm::utostr(i));

  DataEncoder encoder(endian::InlHostByteOrder(), /*addr_size=*/8);
  filter.Encode(encoder);
  // The vector's buffer comes from operator new, so it is aligned for
  // uint64_t.
  auto bytes_sp = std::make_shared<std::vector<uint8_t>>(
      encoder.GetData().begin(), encoder.GetData().end());
  DataExtractor data(bytes_sp->data(), bytes_sp->size(),
                     endian::InlHostByteOrder(), 8);

  BloomFilter view;
  lldb::offset_t offset = 0;
  ASSERT_TRUE(view.Decode(data, &offset, bytes_sp));
  EXPECT_EQ(offset, bytes_sp->size());
  EXPECT_TRUE(view.IsReadOnlyView());
  EXPECT_EQ(filter.GetNumBits(), view.GetNumBits());
  // The view reads the bytes where they are.
  EXPECT_GE(bytes_sp.use_count(), 2);
  for (size_t i = 0; i < count; ++i)
    EXPECT_TRUE(view.MayContain("_symbol_" + llvm::utostr(i)));
  for (size_t i = 0; i < count; ++i)
    EXPECT_EQ(filter.MayContain("_other_" + llvm::utostr(i)),
              view.MayContain("_other_" + llvm::utostr(i)));

  // Inserting into a view does nothing.
  const bool had_it = view.MayContain("_not_inserted_");
  view.Insert("_not_inserted_");
  EXPECT_EQ(had_it, view.MayContain("_not_inserted_"));

  view.Clear();
  EXPECT_EQ(bytes_sp.use_count(), 1);
  EXPECT_FALSE(view.IsValid());
}

// Decode() rejects a filter larger than kMaxNumBits bits, whose probes couldn't
// reach all of its bits. The words are mapped but untouched, apart from the
// one a probe reads, so the test doesn't use 512 MiB.
TEST(BloomFilterTest, DecodeChecksTheSizeLimit) {
  if (sizeof(void *) < 8)
    GTEST_SKIP() << "needs a 64 bit address space";
  constexpr uint64_t kMaxNumWords = BloomFilter::kMaxNumBits / 64;

  // The header of a one word filter: 'BLMF', the version, the number of hashes
  // and the number of words.
  DataEncoder encoder(endian::InlHostByteOrder(), /*addr_size=*/8);
  BloomFilter(1, 0.01).Encode(encoder);
  constexpr size_t kHeaderSize = 16;
  constexpr size_t kNumWordsOffset = 12;
  ASSERT_EQ(encoder.GetData().size(), kHeaderSize + 8);

  const size_t size = kHeaderSize + (kMaxNumWords + 1) * 8;
  std::error_code error;
  llvm::sys::MemoryBlock block = llvm::sys::Memory::allocateMappedMemory(
      size, nullptr, llvm::sys::Memory::MF_READ | llvm::sys::Memory::MF_WRITE,
      error);
  if (error)
    GTEST_SKIP() << "can't map " << size << " bytes: " << error.message();
  llvm::scope_exit release(
      [&] { llvm::sys::Memory::releaseMappedMemory(block); });
  uint8_t *bytes = static_cast<uint8_t *>(block.base());
  std::memcpy(bytes, encoder.GetData().data(), kHeaderSize);
  DataExtractor data(bytes, size, endian::InlHostByteOrder(), 8);
  // The mapping outlives the views, so their backing can be a dummy.
  auto backing = std::make_shared<int>(0);
  auto set_num_words = [&](uint32_t num_words) {
    std::memcpy(bytes + kNumWordsOffset, &num_words, sizeof(num_words));
  };

  set_num_words(kMaxNumWords);
  BloomFilter largest;
  lldb::offset_t offset = 0;
  ASSERT_TRUE(largest.Decode(data, &offset, backing));
  EXPECT_TRUE(largest.IsReadOnlyView());
  EXPECT_EQ(largest.GetNumBits(), BloomFilter::kMaxNumBits);
  EXPECT_EQ(offset, kHeaderSize + kMaxNumWords * 8);
  // Nothing was inserted; the words are zero.
  EXPECT_FALSE(largest.MayContain("anything"));

  set_num_words(kMaxNumWords + 1);
  BloomFilter too_large;
  offset = 0;
  EXPECT_FALSE(too_large.Decode(data, &offset, backing));
  EXPECT_FALSE(too_large.IsValid());
}

TEST(BloomFilterTest, DecodeCopiesWhenTheBitsCannotBeUsedInPlace) {
  BloomFilter filter(100, 0.01);
  filter.Insert("a");
  // Not the host's byte order, so the words can't be used in place.
  const lldb::ByteOrder other =
      endian::InlHostByteOrder() == lldb::eByteOrderLittle
          ? lldb::eByteOrderBig
          : lldb::eByteOrderLittle;
  DataEncoder encoder(other, /*addr_size=*/8);
  filter.Encode(encoder);
  auto bytes_sp = std::make_shared<std::vector<uint8_t>>(
      encoder.GetData().begin(), encoder.GetData().end());
  DataExtractor data(bytes_sp->data(), bytes_sp->size(), other, 8);
  BloomFilter decoded;
  lldb::offset_t offset = 0;
  ASSERT_TRUE(decoded.Decode(data, &offset, bytes_sp));
  EXPECT_FALSE(decoded.IsReadOnlyView());
  EXPECT_EQ(bytes_sp.use_count(), 1);
  EXPECT_TRUE(decoded.MayContain("a"));
}

// Decode() skips the padding that Encode() adds after other data, whatever
// the offset, and uses the words in place only if they are in memory at an
// aligned address.
TEST(BloomFilterTest, DecodeAfterOtherData) {
  BloomFilter filter(100, 0.01);
  for (int i = 0; i < 50; ++i)
    filter.Insert("name_" + llvm::utostr(i));
  for (size_t prefix = 1; prefix < 8; ++prefix) {
    SCOPED_TRACE(prefix);
    DataEncoder encoder(endian::InlHostByteOrder(), /*addr_size=*/8);
    for (size_t i = 0; i < prefix; ++i)
      encoder.AppendU8(0xee);
    filter.Encode(encoder);
    // The vector's buffer comes from operator new, so it is aligned for
    // uint64_t.
    auto bytes_sp = std::make_shared<std::vector<uint8_t>>(
        encoder.GetData().begin(), encoder.GetData().end());
    DataExtractor data(bytes_sp->data(), bytes_sp->size(),
                       endian::InlHostByteOrder(), 8);
    for (bool as_view : {false, true}) {
      SCOPED_TRACE(as_view);
      BloomFilter decoded;
      lldb::offset_t offset = prefix;
      ASSERT_TRUE(as_view ? decoded.Decode(data, &offset, bytes_sp)
                          : decoded.Decode(data, &offset));
      EXPECT_EQ(offset, bytes_sp->size());
      EXPECT_EQ(decoded.IsReadOnlyView(), as_view);
      EXPECT_EQ(decoded.GetNumBits(), filter.GetNumBits());
      for (int i = 0; i < 50; ++i)
        EXPECT_TRUE(decoded.MayContain("name_" + llvm::utostr(i)));
    }
  }
}

TEST(BloomFilterTest, DecodeCopiesWhenTheAddressIsNotAligned) {
  BloomFilter filter(100, 0.01);
  filter.Insert("a");
  DataEncoder encoder(endian::InlHostByteOrder(), /*addr_size=*/8);
  filter.Encode(encoder);
  // The encoded bytes follow one other byte, so their words are 8 byte aligned
  // from the start of the encoded bytes but not in memory.
  auto bytes_sp = std::make_shared<std::vector<uint8_t>>(1, 0);
  bytes_sp->insert(bytes_sp->end(), encoder.GetData().begin(),
                   encoder.GetData().end());
  DataExtractor data(bytes_sp->data() + 1, bytes_sp->size() - 1,
                     endian::InlHostByteOrder(), 8);
  BloomFilter decoded;
  lldb::offset_t offset = 0;
  ASSERT_TRUE(decoded.Decode(data, &offset, bytes_sp));
  EXPECT_FALSE(decoded.IsReadOnlyView());
  EXPECT_EQ(bytes_sp.use_count(), 1);
  EXPECT_TRUE(decoded.MayContain("a"));
}

// The hash function and the probing scheme are part of the format of the cache
// files, which lldb builds with different versions share: a change to either,
// or to LLVM's xxh3_64bits(), would make every existing file rule out names
// that it has.  The expected values here are fixed, so such a change fails this
// test; update them and kFormatVersion together.
TEST(BloomFilterTest, HashAndProbesAreTheFormat) {
  EXPECT_EQ(BloomFilter::kFormatVersion, 1u);
  // The hash of the empty string, a short one, and ones of different lengths,
  // including a mangled name.
  const std::pair<const char *, uint64_t> hashes[] = {
      {"", 0x2d06800538d394c2ULL},
      {"a", 0xe6c632b61e964e1fULL},
      {"main", 0x49de89cb7af55ee5ULL},
      {"_ZN3foo3barEv", 0xa171535eb41bc63dULL},
      {"a_symbol_with_a_name_longer_than_sixteen_bytes", 0xeaf42ed89d9dbcc2ULL},
  };
  for (const auto &[str, hash] : hashes)
    EXPECT_EQ(BloomFilter::Hash(str), hash) << str;

  // A small filter, as the bytes that Encode() writes in little endian.
  BloomFilter filter(/*num_entries=*/8, /*false_positive_rate=*/0.01);
  for (llvm::StringRef str :
       {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"})
    filter.Insert(str);
  DataEncoder encoder(lldb::eByteOrderLittle, /*addr_size=*/8);
  filter.Encode(encoder);
  llvm::ArrayRef<uint8_t> bytes = encoder.GetData();
  // "BLMF", the format version, 7 hashes and 2 words, then the words.
  EXPECT_EQ(llvm::toHex(bytes, /*LowerCase=*/true),
            "424c4d46010000000700000002000000"
            "823ae6204c0f65b21053850e44241608");
}
