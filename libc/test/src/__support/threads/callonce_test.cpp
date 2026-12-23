//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for internal callonce fast and slow paths.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/atomic.h"
#include "src/__support/threads/callonce.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcSupportThreadsCallOnceTest, ExecutesOnceAndUsesFastPath) {
  LIBC_NAMESPACE::CallOnceFlag flag = LIBC_NAMESPACE::callonce_impl::NOT_CALLED;
  int calls = 0;

  auto inc_calls = [&] { ++calls; };
  ASSERT_EQ(LIBC_NAMESPACE::callonce(&flag, inc_calls), 0);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(flag.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE),
            LIBC_NAMESPACE::callonce_impl::FINISH);

  // Subsequent calls hit callonce_fastpath and do not invoke the callback.
  ASSERT_EQ(LIBC_NAMESPACE::callonce(&flag, inc_calls), 0);
  EXPECT_EQ(calls, 1);
}

TEST(LlvmLibcSupportThreadsCallOnceTest, FastPathChecksFinishState) {
  LIBC_NAMESPACE::CallOnceFlag not_called =
      LIBC_NAMESPACE::callonce_impl::NOT_CALLED;
  LIBC_NAMESPACE::CallOnceFlag started = LIBC_NAMESPACE::callonce_impl::START;
  LIBC_NAMESPACE::CallOnceFlag waiting = LIBC_NAMESPACE::callonce_impl::WAITING;
  LIBC_NAMESPACE::CallOnceFlag finished = LIBC_NAMESPACE::callonce_impl::FINISH;

  EXPECT_FALSE(LIBC_NAMESPACE::callonce_impl::callonce_fastpath(&not_called));
  EXPECT_FALSE(LIBC_NAMESPACE::callonce_impl::callonce_fastpath(&started));
  EXPECT_FALSE(LIBC_NAMESPACE::callonce_impl::callonce_fastpath(&waiting));
  EXPECT_TRUE(LIBC_NAMESPACE::callonce_impl::callonce_fastpath(&finished));
}

TEST(LlvmLibcSupportThreadsCallOnceTest, SlowPathExitsWhenAlreadyFinished) {
  LIBC_NAMESPACE::CallOnceFlag flag = LIBC_NAMESPACE::callonce_impl::FINISH;
  int calls = 0;

  auto inc_calls = [&] { ++calls; };
  ASSERT_EQ(LIBC_NAMESPACE::callonce_impl::callonce_slowpath(&flag, inc_calls),
            0);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(flag.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE),
            LIBC_NAMESPACE::callonce_impl::FINISH);
}
