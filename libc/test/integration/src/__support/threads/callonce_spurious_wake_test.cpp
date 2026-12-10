//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Regression test: spurious FUTEX_WAKE must not let a callonce waiter return
/// before the active initialiser finishes.
///
/// Scenario:
///   Thread 1 enters the callonce callback and blocks before publishing
///   `published_value = 42`.  Thread 2 enters callonce on the same flag,
///   transitions START -> WAITING, and parks in FUTEX_WAIT.  The main thread
///   delivers two real kernel FUTEX_WAKE calls while Thread 1 is still blocked.
///
/// Failure mode without the fix:
///   A single-shot futex wait without a surrounding loop returns on the first
///   spurious wake, allowing Thread 2 to exit callonce and observe
///   `published_value == 0`.
///
//===----------------------------------------------------------------------===//

#include "src/__support/threads/callonce.h"
#include "test/IntegrationTest/test.h"
#include "test/integration/src/__support/threads/thread_test_support.h"

using LIBC_NAMESPACE::callonce;
using LIBC_NAMESPACE::CallOnceFlag;
using LIBC_NAMESPACE::callonce_impl::NOT_CALLED;
using LIBC_NAMESPACE::callonce_impl::WAITING;
using LIBC_NAMESPACE::testing::Event;
using LIBC_NAMESPACE::testing::ScopedThread;
using LIBC_NAMESPACE::testing::wait_until_eq;
using LIBC_NAMESPACE::testing::wake_parked_waiter;

TEST_MAIN() {
  CallOnceFlag flag = NOT_CALLED;
  Event in_callback;
  Event allow_finish;
  Event waiter_returned;
  unsigned int published_value = 0U;

  auto blocking_init = [&] {
    in_callback.signal();
    allow_finish.wait();
    published_value = 42U;
  };
  auto noop_init = [] {};

  ScopedThread init_thread([&] {
    int ret = callonce(&flag, blocking_init);
    ASSERT_EQ(ret, 0);
  });
  in_callback.wait();

  ScopedThread waiter_thread([&] {
    int ret = callonce(&flag, noop_init);
    ASSERT_EQ(ret, 0);
    ASSERT_EQ(published_value, 42U);
    waiter_returned.signal();
  });
  wait_until_eq(flag, WAITING);

  // Two confirmed kernel wakes while the callback is blocked prove the waiter
  // re-checked the flag and re-parked rather than returning early.
  ASSERT_TRUE(wake_parked_waiter(flag, waiter_returned));
  ASSERT_TRUE(wake_parked_waiter(flag, waiter_returned));
  ASSERT_FALSE(waiter_returned.is_signaled());

  allow_finish.signal();
  init_thread.join();
  waiter_thread.join();
  ASSERT_TRUE(waiter_returned.is_signaled());
  ASSERT_EQ(published_value, 42U);
  return 0;
}
