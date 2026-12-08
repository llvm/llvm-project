//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// \file
// This file contains unit tests for bytes.h
//
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "src/__support/bytes.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcBytesTest, HasZeroes64BitWordBlockTrue) {
  bool result =
      LIBC_NAMESPACE::internal::has_zeroes<uint64_t>(0x0011223344556677);
  ASSERT_TRUE(result);
}

TEST(LlvmLibcBytesTest, HasZeroes64BitWordFalse) {
  bool result =
      LIBC_NAMESPACE::internal::has_zeroes<uint64_t>(0x1122334455667788);
  ASSERT_FALSE(result);
}

TEST(LlvmLibcBytesTest, HasZeroes32BitWordBlockTrue) {
  bool result = LIBC_NAMESPACE::internal::has_zeroes<uint32_t>(0x00112233);
  ASSERT_TRUE(result);
}

TEST(LlvmLibcBytesTest, HasZeroes32BitWordBlockFalse) {
  bool result = LIBC_NAMESPACE::internal::has_zeroes<uint32_t>(0x11223344);
  ASSERT_FALSE(result);
}
