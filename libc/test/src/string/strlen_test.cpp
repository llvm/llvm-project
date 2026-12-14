//===-- Unittests for strlen ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/__support/macros/properties/os.h" // LIBC_TARGET_OS_IS_LINUX
#include "src/string/strlen.h"
#include "test/UnitTest/Test.h"

#if !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)
#include "memory_utils/protected_pages.h"
#endif // !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)

TEST(LlvmLibcStrLenTest, EmptyString) {
  const char *empty = "";

  size_t result = LIBC_NAMESPACE::strlen(empty);
  ASSERT_EQ((size_t)0, result);
}

TEST(LlvmLibcStrLenTest, AnyString) {
  const char *any = "Hello World!";

  size_t result = LIBC_NAMESPACE::strlen(any);
  ASSERT_EQ((size_t)12, result);
}

TEST(LlvmLibcStrLenTest, DataAfterNulString) {
  constexpr char A[10] = {'a', 'b', 'c', 'd', 'e', 'f', 0, 'h', 'i', 'j'};
  size_t result = LIBC_NAMESPACE::strlen(A);
  ASSERT_EQ((size_t)6, result);
}

TEST(LlvmLibcStrLenTest, MultipleNulsInOneWord) {
  constexpr char A[10] = {'a', 'b', 0, 'd', 'e', 'f', 0, 'h', 'i', 'j'};
  size_t result = LIBC_NAMESPACE::strlen(A);
  ASSERT_EQ((size_t)2, result);
}

#if !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)

TEST(LlvmLibcStrLenTest, CheckAccess) {
  static constexpr size_t MAX_SIZE = 700;
  ProtectedPages pages;
  const Page page = pages.GetPageA().WithAccess(PROT_READ | PROT_WRITE);
  for (size_t i = 0; i < page.page_size; ++i)
    page.page_ptr[i] = 'a';
  for (size_t size = 1; size < MAX_SIZE; ++size) {
    // The null byte is the last byte of the page. A read after it faults.
    char *top = reinterpret_cast<char *>(page.top(size));
    top[size - 1] = '\0';
    ASSERT_EQ(LIBC_NAMESPACE::strlen(top), size - 1);
    top[size - 1] = 'a';
    // The string starts at the first byte of the page. A read before it
    // faults.
    char *bottom = reinterpret_cast<char *>(page.bottom(size));
    bottom[size - 1] = '\0';
    ASSERT_EQ(LIBC_NAMESPACE::strlen(bottom), size - 1);
    bottom[size - 1] = 'a';
  }
}

#endif // !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)
