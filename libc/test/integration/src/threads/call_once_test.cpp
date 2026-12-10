//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integration tests for C11 call_once.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/atomic.h"
#include "src/__support/threads/callonce.h"
#include "src/threads/call_once.h"
#include "src/threads/mtx_destroy.h"
#include "src/threads/mtx_init.h"
#include "src/threads/mtx_lock.h"
#include "src/threads/mtx_unlock.h"
#include "src/threads/thrd_create.h"
#include "src/threads/thrd_join.h"

#include "test/IntegrationTest/test.h"
#include "test/integration/src/__support/threads/thread_test_support.h"

#include <threads.h>

static LIBC_NAMESPACE::CallOnceFlag *as_callonce_flag(once_flag *flag) {
  return reinterpret_cast<LIBC_NAMESPACE::CallOnceFlag *>(flag);
}

static constexpr unsigned int NUM_THREADS = 5;
static LIBC_NAMESPACE::cpp::Atomic<unsigned int> thread_count;

static unsigned int call_count;
static void call_once_func() { ++call_count; }

static int func(void *) {
  static once_flag flag = ONCE_FLAG_INIT;
  LIBC_NAMESPACE::call_once(&flag, call_once_func);
  ASSERT_EQ(call_count, 1U);

  thread_count.fetch_add(1);

  return 0;
}

void call_from_5_threads() {
  // Ensure the call count and thread count are 0 to begin with.
  call_count = 0;
  thread_count = 0;

  thrd_t threads[NUM_THREADS];
  for (unsigned int i = 0; i < NUM_THREADS; ++i) {
    ASSERT_EQ(LIBC_NAMESPACE::thrd_create(threads + i, func, nullptr),
              static_cast<int>(thrd_success));
  }

  for (unsigned int i = 0; i < NUM_THREADS; ++i) {
    int retval;
    ASSERT_EQ(LIBC_NAMESPACE::thrd_join(threads[i], &retval),
              static_cast<int>(thrd_success));
    ASSERT_EQ(retval, 0);
  }

  ASSERT_EQ(thread_count.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE), 5U);
  ASSERT_EQ(call_count, 1U);
}

static once_flag sync_flag = ONCE_FLAG_INIT;
static mtx_t once_func_blocker;
static unsigned int synced_value;
static void blocking_once_func() {
  LIBC_NAMESPACE::mtx_lock(&once_func_blocker);
  synced_value = 42U;
  LIBC_NAMESPACE::mtx_unlock(&once_func_blocker);
}

static LIBC_NAMESPACE::cpp::Atomic<unsigned int> start_count;
static LIBC_NAMESPACE::cpp::Atomic<unsigned int> done_count;
static int once_func_caller(void *) {
  start_count.fetch_add(1);
  LIBC_NAMESPACE::call_once(&sync_flag, blocking_once_func);
  ASSERT_EQ(synced_value, 42U);
  done_count.fetch_add(1);
  return 0;
}

// Verify call_once callers wait until the initialiser completes and observe its
// writes.  Deterministic kernel FUTEX_WAIT parking and spurious-wake resilience
// are verified in
// libc/test/integration/src/__support/threads/callonce_spurious_wake_test.cpp.
void test_synchronization() {
  synced_value = 0U;
  start_count = 0;
  done_count = 0;

  ASSERT_EQ(LIBC_NAMESPACE::mtx_init(&once_func_blocker, mtx_plain),
            static_cast<int>(thrd_success));
  // Lock the blocking mutex so that the once func blocks.
  ASSERT_EQ(LIBC_NAMESPACE::mtx_lock(&once_func_blocker),
            static_cast<int>(thrd_success));

  thrd_t t1, t2, t3;
  ASSERT_EQ(LIBC_NAMESPACE::thrd_create(&t1, once_func_caller, nullptr),
            static_cast<int>(thrd_success));
  ASSERT_EQ(LIBC_NAMESPACE::thrd_create(&t2, once_func_caller, nullptr),
            static_cast<int>(thrd_success));

  // Wait until one thread owns START and the second transitions it to WAITING.
  LIBC_NAMESPACE::testing::wait_until_eq(
      *as_callonce_flag(&sync_flag), LIBC_NAMESPACE::callonce_impl::WAITING);

  // Launch a third caller while once_func_blocker is still held to contend
  // against the already-WAITING flag.
  ASSERT_EQ(LIBC_NAMESPACE::thrd_create(&t3, once_func_caller, nullptr),
            static_cast<int>(thrd_success));
  LIBC_NAMESPACE::testing::wait_until_eq(start_count, 3U);

  // Since the once func is blocked, the threads should not be done yet.
  ASSERT_EQ(done_count.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE), 0U);

  // Unlock the blocking mutex so the callback finishes and wakes all waiters.
  ASSERT_EQ(LIBC_NAMESPACE::mtx_unlock(&once_func_blocker),
            static_cast<int>(thrd_success));

  int retval;
  ASSERT_EQ(LIBC_NAMESPACE::thrd_join(t1, &retval),
            static_cast<int>(thrd_success));
  ASSERT_EQ(retval, 0);
  ASSERT_EQ(LIBC_NAMESPACE::thrd_join(t2, &retval),
            static_cast<int>(thrd_success));
  ASSERT_EQ(retval, 0);
  ASSERT_EQ(LIBC_NAMESPACE::thrd_join(t3, &retval),
            static_cast<int>(thrd_success));
  ASSERT_EQ(retval, 0);

  ASSERT_EQ(done_count.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE), 3U);

  LIBC_NAMESPACE::mtx_destroy(&once_func_blocker);
}

TEST_MAIN() {
  call_from_5_threads();
  test_synchronization();
  return 0;
}
