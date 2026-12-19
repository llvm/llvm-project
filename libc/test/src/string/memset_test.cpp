//===-- Unittests for memset ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/signal_macros.h"
#include "memory_utils/memory_check_utils.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/os.h" // LIBC_TARGET_OS_IS_LINUX
#include "src/string/memset.h"
#include "test/UnitTest/Test.h"

#if !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)
#include "memory_utils/protected_pages.h"
#endif // !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)

namespace LIBC_NAMESPACE_DECL {

// Adapt CheckMemset signature to memset.
static inline void Adaptor(cpp::span<char> p1, uint8_t value, size_t size) {
  LIBC_NAMESPACE::memset(p1.begin(), value, size);
}

TEST(LlvmLibcMemsetTest, SizeSweep) {
  static constexpr size_t kMaxSize = 400;
  Buffer DstBuffer(kMaxSize);
  for (size_t size = 0; size < kMaxSize; ++size) {
    const uint8_t value = size % 10;
    auto dst = DstBuffer.span().subspan(0, size);
    ASSERT_TRUE((CheckMemset<Adaptor>(dst, value, size)));
  }
}

TEST(LlvmLibcMemsetTest, AlignmentAndLargeSizes) {
  static constexpr size_t GUARD = 64;
  static constexpr size_t MAX_ALIGN = 64;
  static constexpr size_t SIZES[] = {
      0,   1,   2,   3,   4,   7,   8,   9,    15,   16,   17,   31,
      32,  33,  63,  64,  65,  95,  96,  97,   127,  128,  129,  191,
      192, 193, 255, 256, 257, 258, 319, 320,  321,  383,  384,  385,
      447, 448, 449, 511, 512, 513, 768, 1023, 1024, 1025, 3840, 4096};
  static constexpr size_t MAX_SIZE = 4096;
  static constexpr uint8_t SENTINEL = 0xA5;
  static constexpr int VALUES[] = {0, 0x5A, 0x1200, 0x125A};

  Buffer buf(MAX_SIZE + MAX_ALIGN + 2 * GUARD);
  auto full = buf.span();

  for (int raw_val : VALUES) {
    const char EXPECTED = static_cast<char>(static_cast<uint8_t>(raw_val));
    const char FILL = static_cast<char>(SENTINEL);
    for (size_t size : SIZES) {
      for (size_t align = 0; align < MAX_ALIGN; ++align) {
        const size_t START = GUARD + align;
        // Fill region and surrounding guard bands with sentinel bytes.
        for (size_t i = START - GUARD; i < START + size + GUARD; ++i)
          full[i] = FILL;

        char *dst = full.data() + START;
        void *ret = LIBC_NAMESPACE::memset(dst, raw_val, size);
        ASSERT_EQ(ret, static_cast<void *>(dst));

        for (size_t i = START - GUARD; i < START; ++i)
          ASSERT_EQ(full[i], FILL);
        for (size_t i = 0; i < size; ++i)
          ASSERT_EQ(dst[i], EXPECTED);
        for (size_t i = START + size; i < START + size + GUARD; ++i)
          ASSERT_EQ(full[i], FILL);
      }
    }
  }
}

#if !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)

TEST(LlvmLibcMemsetTest, CheckAccess) {
  static constexpr size_t MAX_SIZE = 1024;
  LIBC_ASSERT(MAX_SIZE < GetPageSize());
  ProtectedPages pages;
  const Page write_buffer = pages.GetPageA().WithAccess(PROT_WRITE);
  const cpp::array<int, 2> fill_chars = {0, 0x7F};
  for (int fill_char : fill_chars) {
    for (size_t size = 0; size < MAX_SIZE; ++size) {
      // We cross-check the function with two destinations.
      // - The first of them (bottom) is always page aligned and faults when
      //   accessing bytes before it.
      // - The second one (top) is not necessarily aligned and faults when
      //   accessing bytes after it.
      uint8_t *destinations[2] = {write_buffer.bottom(size),
                                  write_buffer.top(size)};
      for (uint8_t *dst : destinations) {
        LIBC_NAMESPACE::memset(dst, fill_char, size);
      }
    }
  }
}

#endif // !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)

#if defined(LIBC_ADD_NULL_CHECKS)

TEST(LlvmLibcMemsetTest, CrashOnNullPtr) {
  ASSERT_DEATH([]() { LIBC_NAMESPACE::memset(nullptr, 0, 1); },
               WITH_SIGNAL(-1));
}

#endif // defined(LIBC_ADD_NULL_CHECKS)

} // namespace LIBC_NAMESPACE_DECL
