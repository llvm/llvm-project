//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for the implementations of string_length on an array that the
/// compiler can see. The vector ones read outside the array, which must not
/// let the compiler drop the stores to it. This needs an optimized build.
///
//===----------------------------------------------------------------------===//

#include "hdr/types/size_t.h"
#include "src/string/string_length.h"
#include "test/UnitTest/Test.h"

// Inlines Length into a function that has just written the string.
template <size_t (*Length)(const char *)>
[[gnu::noinline]] static size_t length_of_local_array(char first) {
  char str[4];
  str[0] = first;
  str[1] = 'b';
  str[2] = 'c';
  str[3] = '\0';
  return Length(str);
}

TEST(LlvmLibcInlineStrlenTest, Element) {
  EXPECT_EQ(
      length_of_local_array<LIBC_NAMESPACE::internal::element::string_length>(
          'a'),
      size_t(3));
}

TEST(LlvmLibcInlineStrlenTest, Word) {
  EXPECT_EQ(
      length_of_local_array<LIBC_NAMESPACE::internal::word::string_length>('a'),
      size_t(3));
}

#if LIBC_HAS_VECTOR_TYPE
TEST(LlvmLibcInlineStrlenTest, ClangVector) {
  EXPECT_EQ(
      length_of_local_array<LIBC_NAMESPACE::clang_vector::string_length>('a'),
      size_t(3));
}
#endif

#if defined(LIBC_TARGET_ARCH_IS_X86)
TEST(LlvmLibcInlineStrlenTest, ArchVector) {
  EXPECT_EQ(length_of_local_array<
                LIBC_NAMESPACE::internal::arch_vector::string_length>('a'),
            size_t(3));
}
#endif
