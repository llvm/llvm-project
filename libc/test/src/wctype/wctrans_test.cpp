//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for wctrans.
///
//===----------------------------------------------------------------------===//

#include "hdr/types/wctrans_t.h"
#include "src/wctype/wctrans.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcWctrans, ValidProperties) {
  EXPECT_NE(LIBC_NAMESPACE::wctrans("tolower"), static_cast<wctrans_t>(0));
  EXPECT_NE(LIBC_NAMESPACE::wctrans("toupper"), static_cast<wctrans_t>(0));
}

TEST(LlvmLibcWctrans, InvalidProperties) {
  EXPECT_EQ(LIBC_NAMESPACE::wctrans(""), static_cast<wctrans_t>(0));
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("invalid"), static_cast<wctrans_t>(0));
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("lower"), static_cast<wctrans_t>(0));
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("upper"), static_cast<wctrans_t>(0));
}

TEST(LlvmLibcWctrans, CaseSensitiveProperties) {
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("TOLOWER"), static_cast<wctrans_t>(0));
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("TOUPPER"), static_cast<wctrans_t>(0));
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("Tolower"), static_cast<wctrans_t>(0));
}

TEST(LlvmLibcWctrans, PartialProperties) {
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("tolowe"), static_cast<wctrans_t>(0));
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("touppe"), static_cast<wctrans_t>(0));
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("toupper1"), static_cast<wctrans_t>(0));
  EXPECT_EQ(LIBC_NAMESPACE::wctrans("tolower "), static_cast<wctrans_t>(0));
  EXPECT_EQ(LIBC_NAMESPACE::wctrans(" toupper"), static_cast<wctrans_t>(0));
}

TEST(LlvmLibcWctrans, DistinctDescriptors) {
  EXPECT_NE(LIBC_NAMESPACE::wctrans("tolower"),
            LIBC_NAMESPACE::wctrans("toupper"));
}

TEST(LlvmLibcWctrans, RepeatedCalls) {
  wctrans_t lower = LIBC_NAMESPACE::wctrans("tolower");
  wctrans_t upper = LIBC_NAMESPACE::wctrans("toupper");

  EXPECT_EQ(lower, LIBC_NAMESPACE::wctrans("tolower"));
  EXPECT_EQ(upper, LIBC_NAMESPACE::wctrans("toupper"));
}
