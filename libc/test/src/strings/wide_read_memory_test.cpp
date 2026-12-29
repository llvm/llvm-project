//===-- Memory bounds check test for wide-read functions ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// For performance, some vector-based libc functions read data outside of, but
// adjacent to, the input address. For example, string_length can read both
// before and after the data in its src parameter. As part of the
// implementation, it is allowed to do this. However, the code must take care to
// avoid address errors. The sanitizers can't distinguish between "the
// implementation" and user-code, and so report an error. Therefore we can't use
// them to check if functions like these have memory errors.
//
// This test uses mprotect to simulate address sanitization. Tests that read too
// far outside data will segfault.
//
// It creates three adjacent pages in memory. The outer two are mprotected
// unreadable, the middle usable normally. By placing test data at the edges
// between the middle page and the others, we can test for bad accesses.

#include "hdr/sys_mman_macros.h"
#include "src/__support/CPP/array.h"
#include "src/string/memory_utils/inline_memset.h"
#include "src/string/string_utils.h"
#include "src/sys/mman/mmap.h"
#include "src/sys/mman/mprotect.h"
#include "src/sys/mman/munmap.h"
#include "src/unistd/getpagesize.h"
#include "test/UnitTest/MemoryMatcher.h"
#include "test/UnitTest/Test.h"

namespace LIBC_NAMESPACE_DECL {

using TwoKilobyteBuffer = cpp::array<char, 2048>;
// This could be smaller on a target-basis, but that adds complexity and the
// extra testing is fine.
static constexpr unsigned long kLargestTestVectorSize = 512;

// All implementations, since the configured one is usually not vectorized.
// Other architectures should be added to this list when they get a
// target-specific string_length or find_first_character implementation.
static constexpr size_t (*STRING_LENGTH_IMPLS[])(const char *) = {
    internal::element::string_length,
    internal::word::string_length,
#if LIBC_HAS_VECTOR_TYPE
    clang_vector::string_length,
#endif // LIBC_HAS_VECTOR_TYPE
#if defined(LIBC_TARGET_ARCH_IS_X86) ||                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) &&                                   \
     (defined(LIBC_TARGET_CPU_HAS_SVE) || defined(__ARM_NEON)))
    internal::arch_vector::string_length,
#endif
};

static constexpr const void *(*kFindFirstCharImpls[])(const unsigned char *,
                                                      unsigned char, size_t) = {
    internal::element::find_first_character,
    internal::word::find_first_character,
#if LIBC_HAS_VECTOR_TYPE
    clang_vector::find_first_character,
#endif // LIBC_HAS_VECTOR_TYPE
#ifdef LIBC_TARGET_ARCH_IS_X86
    internal::arch_vector::find_first_character,
#endif // LIBC_TARGET_ARCH_IS_X86
};

class LlvmLibcWideAccessMemoryTest : public testing::Test {
protected:
  char *page0_;
  char *page1_;
  char *page2_;
  size_t page_size;

public:
  void SetUp() override {
    page_size = LIBC_NAMESPACE::getpagesize();
    page0_ = static_cast<char *>(
        LIBC_NAMESPACE::mmap(nullptr, page_size * 3, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(static_cast<void *>(page0_), MAP_FAILED);
    page1_ = page0_ + page_size;
    page2_ = page1_ + page_size;
    LIBC_NAMESPACE::mprotect(page0_, page_size, PROT_NONE);
    LIBC_NAMESPACE::mprotect(page2_, page_size, PROT_NONE);
  }

  void TearDown() override { LIBC_NAMESPACE::munmap(page0_, page_size * 3); }

  // Repeatedly runs "func" on copies of the data in "buf", each progressively
  // closer to the boundary of valid memory. Test will segfault if function
  // under test accesses invalid memory.
  //
  // Func should test the function in question just as normal. Recommend making
  // the amount of test data at least 1.5k, which guarantees a wind-up, multiple
  // iterations of the inner loop, and a wind-down, even on systems with
  // 512-byte vectors. The termination condition, eg, end-of string or character
  // being searched for, should be near the end of the data.
  template <typename TestFunc>
  void TestMemoryAccess(const TwoKilobyteBuffer &buf, TestFunc func) {
    // Run func on data near the start boundary of valid memory.
    for (unsigned long offset = 0; offset < kLargestTestVectorSize; ++offset) {
      char *test_addr = page1_ + offset;
      inline_memcpy(test_addr, buf.data(), buf.size());
      func(test_addr);
    }
    // Run func on data near the end boundary of valid memory.
    for (unsigned long offset = 0; offset < kLargestTestVectorSize; ++offset) {
      char *test_addr = page2_ - buf.size() - offset - 1;
      ASSERT_LE(test_addr + buf.size(), page2_);
      inline_memcpy(test_addr, buf.data(), buf.size());
      func(test_addr);
    }
  }
};

TEST_F(LlvmLibcWideAccessMemoryTest, StringLength) {
  // 1.5 k long vector of a's.
  TwoKilobyteBuffer buf;
  inline_memset(buf.data(), 'a', buf.size());
  // Make sure it is null terminated.
  buf[buf.size() - 1] = '\0';
  this->TestMemoryAccess(buf, [buf](const char *test_data) {
    // -1 for the null character.
    for (auto string_length : STRING_LENGTH_IMPLS)
      ASSERT_EQ(string_length(test_data), size_t(buf.size() - 1));
  });
}

static LIBC_NOINLINE size_t call_string_length(size_t (*fn)(const char *),
                                               const char *src) {
  return fn(src);
}

template <size_t N> static void check_string_length_stack_buffer() {
  char buf[N];
  inline_memset(buf, 'a', N - 1);
  buf[N - 1] = '\0';
  for (size_t offset = 0; offset < N && offset < 4; ++offset) {
    for (auto string_length : STRING_LENGTH_IMPLS)
      ASSERT_EQ(call_string_length(string_length, buf + offset),
                N - 1 - offset);
  }
}

TEST_F(LlvmLibcWideAccessMemoryTest, StringLengthStackBuffers) {
  check_string_length_stack_buffer<1>();
  check_string_length_stack_buffer<2>();
  check_string_length_stack_buffer<3>();
  check_string_length_stack_buffer<4>();
  check_string_length_stack_buffer<5>();
  check_string_length_stack_buffer<6>();
  check_string_length_stack_buffer<7>();
  check_string_length_stack_buffer<8>();
  check_string_length_stack_buffer<9>();
  check_string_length_stack_buffer<13>();
  check_string_length_stack_buffer<15>();
  check_string_length_stack_buffer<17>();
  check_string_length_stack_buffer<31>();
  check_string_length_stack_buffer<33>();
}

TEST_F(LlvmLibcWideAccessMemoryTest, FindFirstCharZeroLength) {
  // A zero-length search must not read the start of an inaccessible page.
  for (auto find_first_character : kFindFirstCharImpls)
    ASSERT_EQ(reinterpret_cast<const void *>(find_first_character(
                  reinterpret_cast<const unsigned char *>(page2_), 'a', 0)),
              nullptr);
}

TEST_F(LlvmLibcWideAccessMemoryTest, FindFirstChar) {
  // 1.5 k long vector of a's.
  TwoKilobyteBuffer buf;
  inline_memset(buf.data(), 'a', buf.size());
  buf[buf.size() - 1] = 'b';
  this->TestMemoryAccess(buf, [buf](const char *test_data) {
    // Found case
    ASSERT_EQ(
        reinterpret_cast<const void *>(internal::find_first_character_impl(
            reinterpret_cast<const unsigned char *>(test_data), 'b',
            size_t(buf.size()))),
        reinterpret_cast<const void *>(test_data + size_t(buf.size()) - 1));
    // Not found case
    ASSERT_EQ(
        reinterpret_cast<const void *>(internal::find_first_character_impl(
            reinterpret_cast<const unsigned char *>(test_data), 'c',
            size_t(buf.size()))),
        nullptr);
  });
}

TEST_F(LlvmLibcWideAccessMemoryTest, FindFirstCharAfterRange) {
  // 1.5 k long vector of a's.
  TwoKilobyteBuffer buf;
  inline_memset(buf.data(), 'a', buf.size());
  buf[buf.size() - 1] = 'b';
  this->TestMemoryAccess(buf, [buf](const char *test_data) {
    const unsigned char *b =
        reinterpret_cast<const unsigned char *>(test_data) + buf.size() - 1;
    for (auto find_first_character : kFindFirstCharImpls) {
      // The 'b' right after the searched range must not be found.
      for (size_t n = 0; n < 128; ++n)
        ASSERT_EQ(
            reinterpret_cast<const void *>(find_first_character(b - n, 'b', n)),
            nullptr);
      ASSERT_EQ(reinterpret_cast<const void *>(find_first_character(
                    b - (buf.size() - 1), 'b', buf.size() - 1)),
                nullptr);
    }
  });
}

TEST_F(LlvmLibcWideAccessMemoryTest, FindFirstCharStopsBeforePageBoundary) {
  inline_memset(page1_, 'a', page_size);
  auto *end = reinterpret_cast<unsigned char *>(page2_);
  end[-1] = 'b';
  const void *expected = end - 1;
  for (size_t dist = 1; dist <= kLargestTestVectorSize; ++dist) {
    unsigned char *s = end - dist;
    for (auto find_first_character : kFindFirstCharImpls) {
      ASSERT_EQ(find_first_character(s, 'b', dist + 1), expected);
      ASSERT_EQ(find_first_character(s, 'b', page_size), expected);
    }
  }
}

} // namespace LIBC_NAMESPACE_DECL
