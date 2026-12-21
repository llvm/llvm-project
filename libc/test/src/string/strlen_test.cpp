//===-- Unittests for strlen ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/string/strlen.h"
#include "test/UnitTest/Test.h"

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

TEST(LlvmLibcStrLenTest, UnalignedStartAfterNul) {
  alignas(64) const char data[64] = "\0abc";
  ASSERT_EQ(size_t{3}, LIBC_NAMESPACE::strlen(data + 1));
}

TEST(LlvmLibcStrLenTest, AllAlignmentsAndLengths) {
  alignas(64) char buf[96];
  for (size_t offset = 0; offset < 16; ++offset) {
    for (size_t len = 0; len <= 32; ++len) {
      for (size_t i = 0; i < sizeof(buf); ++i)
        buf[i] = (i < offset) ? '\0' : 'a';
      buf[offset + len] = '\0';
      ASSERT_EQ(len, LIBC_NAMESPACE::strlen(buf + offset));
    }
  }
}

template <size_t N> static void check_exact_stack_buffer() {
  char buf[N];
  for (size_t i = 0; i + 1 < N; ++i)
    buf[i] = static_cast<char>('a' + (i % 26));
  buf[N - 1] = '\0';
  for (size_t offset = 0; offset < N && offset < 4; ++offset)
    ASSERT_EQ(N - 1 - offset, LIBC_NAMESPACE::strlen(buf + offset));
}

TEST(LlvmLibcStrLenTest, UnalignedEndStackBuffers) {
  check_exact_stack_buffer<1>();
  check_exact_stack_buffer<2>();
  check_exact_stack_buffer<3>();
  check_exact_stack_buffer<4>();
  check_exact_stack_buffer<5>();
  check_exact_stack_buffer<6>();
  check_exact_stack_buffer<7>();
  check_exact_stack_buffer<8>();
  check_exact_stack_buffer<9>();
  check_exact_stack_buffer<13>();
  check_exact_stack_buffer<15>();
  check_exact_stack_buffer<17>();
  check_exact_stack_buffer<31>();
  check_exact_stack_buffer<33>();
}
