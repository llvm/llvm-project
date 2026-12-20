//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for float_to_string.h using the long double Ryu table.
///
//===----------------------------------------------------------------------===//

#include "src/__support/macros/properties/types.h"

#ifdef LIBC_TYPES_LONG_DOUBLE_IS_FLOAT128
#define LIBC_COPT_FLOAT_TO_STR_NO_SPECIALIZE_LD
#endif

#include "src/__support/float_to_string.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::BlockInt;
template <typename T> using FloatToString = LIBC_NAMESPACE::FloatToString<T>;

TEST(LlvmLibcFloatToStringTest, DoublePositiveBlocks) {

  // for 1e170
  FloatToString<double> a(0x1.a7f5245e5a2cfp+564);
  ASSERT_EQ(a.get_positive_blocks(), size_t(19));
  EXPECT_EQ(a.get_positive_block(18), BlockInt(100000000));
  EXPECT_EQ(a.get_positive_block(17), BlockInt(3));
  EXPECT_EQ(a.get_positive_block(16), BlockInt(441905430));
  EXPECT_EQ(a.get_positive_block(15), BlockInt(931245280));

  // for DBL_MAX
  FloatToString<double> b(0x1.fffffffffffffp+1023);
  ASSERT_EQ(b.get_positive_blocks(), size_t(37));
  EXPECT_EQ(b.get_positive_block(36), BlockInt(0));
  EXPECT_EQ(b.get_positive_block(35), BlockInt(0));
  EXPECT_EQ(b.get_positive_block(34), BlockInt(179));
  EXPECT_EQ(b.get_positive_block(33), BlockInt(769313486));
}

TEST(LlvmLibcFloatToStringTest, DoubleNegativeBlocks) {

  // for 0.1
  FloatToString<double> a(0x1.999999999999ap-4);
  EXPECT_EQ(a.get_negative_block(0), BlockInt(100000000));
  EXPECT_EQ(a.get_negative_block(1), BlockInt(5));
  EXPECT_EQ(a.get_negative_block(2), BlockInt(551115123));

  // for DBL_MIN
  FloatToString<double> b(0x1.0p-1022);
  EXPECT_EQ(b.get_negative_block(34), BlockInt(22250738));
  EXPECT_EQ(b.get_negative_block(35), BlockInt(585072013));
  EXPECT_EQ(b.get_negative_block(36), BlockInt(830902327));
}

#ifdef LIBC_TYPES_LONG_DOUBLE_IS_FLOAT128
TEST(LlvmLibcFloatToStringTest, LongDoublePositiveBlocks) {

  // for 1e170 row 4
  FloatToString<long double> a(0x1.a7f5245e5a2cebe4851137132f23p+564L);
  ASSERT_EQ(a.get_positive_blocks(), size_t(22));
  EXPECT_EQ(a.get_positive_block(21), BlockInt(0));
  EXPECT_EQ(a.get_positive_block(20), BlockInt(0));
  EXPECT_EQ(a.get_positive_block(19), BlockInt(0));
  EXPECT_EQ(a.get_positive_block(18), BlockInt(100000000));

  FloatToString<long double> b(0x1.b7a5248baf85133c9b7bf3241f75p+11050L);
  ASSERT_EQ(b.get_positive_blocks(), size_t(373));
  EXPECT_EQ(b.get_positive_block(372), BlockInt(0));
  EXPECT_EQ(b.get_positive_block(371), BlockInt(0));
  EXPECT_EQ(b.get_positive_block(370), BlockInt(0));
  EXPECT_EQ(b.get_positive_block(369), BlockInt(413346));
}
#endif
