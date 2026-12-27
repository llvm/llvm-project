//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for times.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/types/clock_t.h"
#include "hdr/types/struct_tms.h"
#include "src/sys/times/times.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;

using LlvmLibcTimesTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcTimesTest, ValidBuffer) {
  tms info;
  ASSERT_NE(LIBC_NAMESPACE::times(&info), static_cast<clock_t>(-1));

  EXPECT_GE(info.tms_utime, 0l);
  EXPECT_GE(info.tms_stime, 0l);
  EXPECT_GE(info.tms_cutime, 0l);
  EXPECT_GE(info.tms_cstime, 0l);
}

TEST_F(LlvmLibcTimesTest, InvalidBuffer) {
  EXPECT_THAT(LIBC_NAMESPACE::times(reinterpret_cast<tms *>(-1)),
              Fails<clock_t>(EFAULT));
}
