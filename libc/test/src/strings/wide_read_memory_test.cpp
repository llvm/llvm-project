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

#include "hdr/signal_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/sys_mman_macros.h"
#include "src/__support/CPP/array.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/string/memory_utils/inline_memset.h"
#include "src/string/memory_utils/utils.h"
#include "src/string/string_utils.h"
#include "src/sys/mman/mmap.h"
#include "src/sys/mman/mprotect.h"
#include "src/sys/mman/munmap.h"
#include "src/unistd/getpagesize.h"
#include "test/UnitTest/MemoryMatcher.h"
#include "test/UnitTest/Test.h"

#if defined(LIBC_TARGET_ARCH_IS_AARCH64) && defined(__linux__)
#include "hdr/sys_auxv_macros.h"
#include "src/sys/auxv/getauxval.h"
#include "src/sys/prctl/prctl.h"
#endif // LIBC_TARGET_ARCH_IS_AARCH64 && __linux__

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

#if defined(LIBC_TARGET_ARCH_IS_AARCH64) && defined(__linux__)

// Linux AArch64 MTE ABI constants (defined here for compatibility with older
// kernel headers).
static constexpr int kProtMte = 0x20;
static constexpr unsigned long kHwcap2Mte = 1UL << 18;
static constexpr int kPrSetTaggedAddrCtrl = 55;
static constexpr int kPrGetTaggedAddrCtrl = 56;
static constexpr unsigned long kPrTaggedAddrEnable = 1UL << 0;
static constexpr unsigned long kPrMteTcfSync = 1UL << 1;
static constexpr unsigned long kPrMteTagShift = 3;

static constexpr size_t kMteGranuleSize = 16;
static constexpr uint8_t kMteActiveTag = 1;
static constexpr uint8_t kMteGuardTag = 2;

static_assert(SAFE_OVERREAD_GRANULE == kMteGranuleSize,
              "SAFE_OVERREAD_GRANULE must match the AArch64 MTE granule size");

// Tests wide-reading string functions against live synchronous AArch64 MTE
// 16-byte tag granules. On non-MTE hardware/kernels, setup detects the absence
// of HWCAP2_MTE or PROT_MTE and each test returns cleanly.
class LlvmLibcMteMemoryTest : public testing::Test {
protected:
  char *mte_page_ = nullptr;
  size_t page_size_ = 0;
  int prev_tagged_ctrl_ = -1;
  bool mte_enabled_ = false;

  static char *with_tag(void *ptr, uint8_t tag) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    addr = (addr & ~(uintptr_t(0xF) << 56)) |
           (static_cast<uintptr_t>(tag & 0xF) << 56);
    return reinterpret_cast<char *>(addr);
  }

  static void set_granule_tag(void *aligned_granule, uint8_t tag) {
    char *tagged = with_tag(aligned_granule, tag);
    asm volatile(".arch_extension memtag\n\t"
                 "stg %0, [%0]"
                 :
                 : "r"(tagged)
                 : "memory");
  }

  void tag_range(size_t start_granule, size_t num_granules, uint8_t tag) {
    for (size_t g = 0; g < num_granules; ++g)
      set_granule_tag(mte_page_ + (start_granule + g) * kMteGranuleSize, tag);
  }

  // Tags only the granules intersecting [start_granule*16 + offset, +len) with
  // kMteActiveTag while keeping all surrounding granules at kMteGuardTag.
  // Returns a kMteActiveTag-tagged pointer to the start of the window.
  char *open_window(size_t start_granule, size_t offset, size_t len,
                    size_t &tagged_granules_out) {
    size_t num_granules =
        len == 0 ? 0 : (offset + len + kMteGranuleSize - 1) / kMteGranuleSize;
    tag_range(start_granule, num_granules, kMteActiveTag);
    tagged_granules_out = num_granules;
    return with_tag(mte_page_ + start_granule * kMteGranuleSize + offset,
                    kMteActiveTag);
  }

  void close_window(size_t start_granule, size_t tagged_granules) {
    tag_range(start_granule, tagged_granules, kMteGuardTag);
  }

public:
  void SetUp() override {
    page_size_ = LIBC_NAMESPACE::getpagesize();
    if ((LIBC_NAMESPACE::getauxval(AT_HWCAP2) & kHwcap2Mte) == 0)
      return;

    prev_tagged_ctrl_ =
        LIBC_NAMESPACE::prctl(kPrGetTaggedAddrCtrl, 0UL, 0UL, 0UL, 0UL);
    if (prev_tagged_ctrl_ < 0)
      return;
    unsigned long ctrl =
        kPrTaggedAddrEnable | kPrMteTcfSync | (0xfffeUL << kPrMteTagShift);
    if (LIBC_NAMESPACE::prctl(kPrSetTaggedAddrCtrl, ctrl, 0UL, 0UL, 0UL) != 0)
      return;

    void *mem = LIBC_NAMESPACE::mmap(nullptr, page_size_,
                                     PROT_READ | PROT_WRITE | kProtMte,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mem, MAP_FAILED);

    mte_page_ = static_cast<char *>(mem);
    tag_range(0, page_size_ / kMteGranuleSize, kMteGuardTag);
    mte_enabled_ = true;
  }

  void TearDown() override {
    if (mte_page_ != nullptr) {
      LIBC_NAMESPACE::munmap(mte_page_, page_size_);
      mte_page_ = nullptr;
    }
    if (prev_tagged_ctrl_ >= 0) {
      LIBC_NAMESPACE::prctl(kPrSetTaggedAddrCtrl,
                            static_cast<unsigned long>(prev_tagged_ctrl_), 0UL,
                            0UL, 0UL);
      prev_tagged_ctrl_ = -1;
    }
    mte_enabled_ = false;
  }
};

TEST_F(LlvmLibcMteMemoryTest, GranuleFaultSelfTest) {
  if (!mte_enabled_)
    return;

  // Verify that crossing 1 byte before or after the active 16-byte granule
  // triggers a synchronous MTE tag fault (SIGSEGV).
  size_t num_g = 0;
  char *s =
      open_window(/*start_granule=*/2, /*offset=*/0, kMteGranuleSize, num_g);
  inline_memset(s, 'x', kMteGranuleSize);
  ASSERT_EQ(s[0], 'x');
  ASSERT_EQ(s[kMteGranuleSize - 1], 'x');
  EXPECT_DEATH(
      [s]() {
        volatile char c = s[-1];
        (void)c;
      },
      WITH_SIGNAL(SIGSEGV));
  EXPECT_DEATH(
      [s]() {
        volatile char c = s[kMteGranuleSize];
        (void)c;
      },
      WITH_SIGNAL(SIGSEGV));
  close_window(/*start_granule=*/2, num_g);
}

TEST_F(LlvmLibcMteMemoryTest, StringLengthGranuleSafety) {
  if (!mte_enabled_)
    return;

  // Test starting granules at all alignments mod 64 (so 4x-unrolled 64-byte
  // aligned loops are also exercised against a 1-granule string) and every
  // byte offset 0..15 within the first granule.
  const size_t start_granules[] = {1, 2, 3, 4};
  for (size_t start_g : start_granules) {
    for (size_t off = 0; off < kMteGranuleSize; ++off) {
      for (size_t len = 0; len <= 160; ++len) {
        size_t num_g = 0;
        char *s = open_window(start_g, off, len + 1, num_g);
        inline_memset(s, 'a', len);
        s[len] = '\0';
        for (auto fn : STRING_LENGTH_IMPLS)
          ASSERT_EQ(fn(s), len);
        close_window(start_g, num_g);
      }
    }
  }
}

#endif // LIBC_TARGET_ARCH_IS_AARCH64 && __linux__

} // namespace LIBC_NAMESPACE_DECL
