//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for wcstombs.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/types/size_t.h"
#include "hdr/types/wchar_t.h"
#include "src/stdlib/wcstombs.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/Test.h"

#ifdef LIBC_COPT_MBSTOWCS_WCSTOMBS_PTHREAD
#include "hdr/types/pthread_t.h"
#include "src/__support/CPP/atomic.h"
#include "src/__support/libc_errno.h"
#include "src/pthread/pthread_create.h"
#include "src/pthread/pthread_join.h"
#endif

using LlvmLibcWcstombs = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

// these tests are fairly simple as this function just calls into the internal
// wcsnrtombs which is more thoroughly tested

TEST_F(LlvmLibcWcstombs, AllMultibyteLengths) {
  /// clown emoji, sigma symbol, y with diaeresis, letter A
  const wchar_t src[] = {static_cast<wchar_t>(0x1f921),
                         static_cast<wchar_t>(0x2211),
                         static_cast<wchar_t>(0xff), static_cast<wchar_t>(0x41),
                         static_cast<wchar_t>(0x0)};
  char mbs[11];

  ASSERT_EQ(LIBC_NAMESPACE::wcstombs(mbs, src, 11), static_cast<size_t>(10));
  ASSERT_ERRNO_SUCCESS();
  ASSERT_EQ(mbs[0], '\xF0'); // clown begin
  ASSERT_EQ(mbs[1], '\x9F');
  ASSERT_EQ(mbs[2], '\xA4');
  ASSERT_EQ(mbs[3], '\xA1');
  ASSERT_EQ(mbs[4], '\xE2'); // sigma begin
  ASSERT_EQ(mbs[5], '\x88');
  ASSERT_EQ(mbs[6], '\x91');
  ASSERT_EQ(mbs[7], '\xC3'); // y diaeresis begin
  ASSERT_EQ(mbs[8], '\xBF');
  ASSERT_EQ(mbs[9], '\x41'); // A begin
  ASSERT_EQ(mbs[10], '\0');  // null terminator
}

TEST_F(LlvmLibcWcstombs, DestLimit) {
  /// clown emoji, sigma symbol, y with diaeresis, letter A
  const wchar_t src[] = {static_cast<wchar_t>(0x1f921),
                         static_cast<wchar_t>(0x2211),
                         static_cast<wchar_t>(0xff), static_cast<wchar_t>(0x41),
                         static_cast<wchar_t>(0x0)};
  char mbs[11];
  for (int i = 0; i < 11; ++i)
    mbs[i] = '\x01'; // dummy initial values

  ASSERT_EQ(LIBC_NAMESPACE::wcstombs(mbs, src, 4), static_cast<size_t>(4));
  ASSERT_ERRNO_SUCCESS();
  ASSERT_EQ(mbs[0], '\xF0');
  ASSERT_EQ(mbs[1], '\x9F');
  ASSERT_EQ(mbs[2], '\xA4');
  ASSERT_EQ(mbs[3], '\xA1');
  ASSERT_EQ(mbs[4], '\x01'); // didn't write more than 4 bytes

  for (int i = 0; i < 11; ++i)
    mbs[i] = '\x01'; // dummy initial values

  // not enough bytes to convert the second character, so only converts one
  ASSERT_EQ(LIBC_NAMESPACE::wcstombs(mbs, src, 6), static_cast<size_t>(4));
  ASSERT_ERRNO_SUCCESS();
  ASSERT_EQ(mbs[0], '\xF0');
  ASSERT_EQ(mbs[1], '\x9F');
  ASSERT_EQ(mbs[2], '\xA4');
  ASSERT_EQ(mbs[3], '\xA1');
  ASSERT_EQ(mbs[4], '\x01');
}

TEST_F(LlvmLibcWcstombs, ErrnoTest) {
  const wchar_t src[] = {static_cast<wchar_t>(0x1f921),
                         static_cast<wchar_t>(0x2211),
                         static_cast<wchar_t>(0x12ffff), // invalid widechar
                         static_cast<wchar_t>(0x0)};
  char mbs[11];

  // n parameter ignored when dest is null
  ASSERT_EQ(LIBC_NAMESPACE::wcstombs(mbs, src, 7), static_cast<size_t>(7));
  ASSERT_ERRNO_SUCCESS();
  ASSERT_EQ(LIBC_NAMESPACE::wcstombs(mbs, src, 100), static_cast<size_t>(-1));
  ASSERT_ERRNO_EQ(EILSEQ);
}

#ifdef LIBC_COPT_MBSTOWCS_WCSTOMBS_PTHREAD
static constexpr size_t WCSTOMBS_THREADS = 4;
static constexpr int WCSTOMBS_ITERATIONS = 25000;
static LIBC_NAMESPACE::cpp::Atomic<size_t> wcstombs_ready(0);
static LIBC_NAMESPACE::cpp::Atomic<int> wcstombs_failed(0);

static void *wcstombs_worker(void *) {
  constexpr wchar_t SRC[12] = {
      static_cast<wchar_t>(0x1f921), static_cast<wchar_t>(0x2211),
      static_cast<wchar_t>(0xff),    static_cast<wchar_t>('A'),
      static_cast<wchar_t>('B'),     static_cast<wchar_t>('C'),
      static_cast<wchar_t>(0),       static_cast<wchar_t>('Z')};
  constexpr char EXPECTED[13] = "\xf0\x9f\xa4\xa1\xe2\x88\x91\xc3\xbf"
                                "ABC";
  constexpr size_t EXPECTED_LEN = 12;

  wcstombs_ready.fetch_add(1, LIBC_NAMESPACE::cpp::MemoryOrder::ACQ_REL);
  while (wcstombs_ready.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE) <
             WCSTOMBS_THREADS &&
         wcstombs_failed.load(LIBC_NAMESPACE::cpp::MemoryOrder::RELAXED) == 0) {
  }

  char mbs[24];
  for (int i = 0;
       i < WCSTOMBS_ITERATIONS &&
       wcstombs_failed.load(LIBC_NAMESPACE::cpp::MemoryOrder::RELAXED) == 0;
       ++i) {
    LIBC_NAMESPACE::libc_errno = 0;
    for (size_t j = 0; j < 24; ++j)
      mbs[j] = 'X';
    size_t n = LIBC_NAMESPACE::wcstombs(mbs, SRC, sizeof(mbs));
    if (n != EXPECTED_LEN || LIBC_NAMESPACE::libc_errno != 0) {
      wcstombs_failed.store(1, LIBC_NAMESPACE::cpp::MemoryOrder::RELAXED);
      return nullptr;
    }
    for (size_t j = 0; j <= EXPECTED_LEN; ++j) {
      if (mbs[j] != EXPECTED[j]) {
        wcstombs_failed.store(2, LIBC_NAMESPACE::cpp::MemoryOrder::RELAXED);
        return nullptr;
      }
    }
    if (LIBC_NAMESPACE::wcstombs(nullptr, SRC, 0) != EXPECTED_LEN ||
        LIBC_NAMESPACE::libc_errno != 0) {
      wcstombs_failed.store(3, LIBC_NAMESPACE::cpp::MemoryOrder::RELAXED);
      return nullptr;
    }
  }
  return nullptr;
}

TEST_F(LlvmLibcWcstombs, ConcurrentConversions) {
  wcstombs_ready.store(0, LIBC_NAMESPACE::cpp::MemoryOrder::RELAXED);
  wcstombs_failed.store(0, LIBC_NAMESPACE::cpp::MemoryOrder::RELAXED);

  pthread_t threads[WCSTOMBS_THREADS];
  size_t started = 0;
  for (; started < WCSTOMBS_THREADS; ++started) {
    if (LIBC_NAMESPACE::pthread_create(&threads[started], nullptr,
                                       wcstombs_worker, nullptr) != 0) {
      wcstombs_failed.store(4, LIBC_NAMESPACE::cpp::MemoryOrder::RELAXED);
      break;
    }
  }
  for (size_t i = 0; i < started; ++i)
    EXPECT_EQ(LIBC_NAMESPACE::pthread_join(threads[i], nullptr), 0);

  EXPECT_EQ(wcstombs_failed.load(LIBC_NAMESPACE::cpp::MemoryOrder::RELAXED), 0);
}
#endif // LIBC_COPT_MBSTOWCS_WCSTOMBS_PTHREAD
