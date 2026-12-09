//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integration tests for pthread_once.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/atomic.h"
#include "src/__support/threads/callonce.h"
#include "src/pthread/pthread_create.h"
#include "src/pthread/pthread_join.h"
#include "src/pthread/pthread_mutex_destroy.h"
#include "src/pthread/pthread_mutex_init.h"
#include "src/pthread/pthread_mutex_lock.h"
#include "src/pthread/pthread_mutex_unlock.h"
#include "src/pthread/pthread_once.h"
#include "test/IntegrationTest/test.h"
#include "test/integration/src/__support/threads/thread_test_support.h"

#include <pthread.h>

static LIBC_NAMESPACE::CallOnceFlag *as_callonce_flag(pthread_once_t *flag) {
  return reinterpret_cast<LIBC_NAMESPACE::CallOnceFlag *>(flag);
}

static constexpr unsigned int NUM_THREADS = 5;
static LIBC_NAMESPACE::cpp::Atomic<unsigned int> thread_count;

static unsigned int call_count;
static void pthread_once_func() { ++call_count; }

static void *func(void *) {
  static pthread_once_t flag = PTHREAD_ONCE_INIT;
  ASSERT_EQ(LIBC_NAMESPACE::pthread_once(&flag, pthread_once_func), 0);
  ASSERT_EQ(call_count, 1U);

  thread_count.fetch_add(1);

  return nullptr;
}

void call_from_5_threads() {
  // Ensure the call count and thread count are 0 to begin with.
  call_count = 0;
  thread_count = 0;

  pthread_t threads[NUM_THREADS];
  for (unsigned int i = 0; i < NUM_THREADS; ++i) {
    ASSERT_EQ(
        LIBC_NAMESPACE::pthread_create(threads + i, nullptr, func, nullptr), 0);
  }

  for (unsigned int i = 0; i < NUM_THREADS; ++i) {
    void *retval;
    ASSERT_EQ(LIBC_NAMESPACE::pthread_join(threads[i], &retval), 0);
    ASSERT_EQ(retval, nullptr);
  }

  ASSERT_EQ(thread_count.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE), 5U);
  ASSERT_EQ(call_count, 1U);
}

static pthread_once_t sync_flag = PTHREAD_ONCE_INIT;
static pthread_mutex_t once_func_blocker;
static unsigned int synced_value;
static void blocking_once_func() {
  LIBC_NAMESPACE::pthread_mutex_lock(&once_func_blocker);
  synced_value = 42U;
  LIBC_NAMESPACE::pthread_mutex_unlock(&once_func_blocker);
}

static LIBC_NAMESPACE::cpp::Atomic<unsigned int> start_count;
static LIBC_NAMESPACE::cpp::Atomic<unsigned int> done_count;
static void *once_func_caller(void *) {
  start_count.fetch_add(1);
  ASSERT_EQ(LIBC_NAMESPACE::pthread_once(&sync_flag, blocking_once_func), 0);
  ASSERT_EQ(synced_value, 42U);
  done_count.fetch_add(1);
  return nullptr;
}

// Verify pthread_once callers wait until the initialiser completes and observe
// its writes.  Deterministic kernel FUTEX_WAIT parking and spurious-wake
// resilience are verified in
// libc/test/integration/src/__support/threads/callonce_spurious_wake_test.cpp.
void test_synchronization() {
  synced_value = 0U;
  start_count = 0;
  done_count = 0;

  ASSERT_EQ(LIBC_NAMESPACE::pthread_mutex_init(&once_func_blocker, nullptr), 0);
  // Lock the blocking mutex so that the once func blocks.
  ASSERT_EQ(LIBC_NAMESPACE::pthread_mutex_lock(&once_func_blocker), 0);

  pthread_t t1, t2, t3;
  ASSERT_EQ(
      LIBC_NAMESPACE::pthread_create(&t1, nullptr, once_func_caller, nullptr),
      0);
  ASSERT_EQ(
      LIBC_NAMESPACE::pthread_create(&t2, nullptr, once_func_caller, nullptr),
      0);

  // Wait until one thread owns START and the second transitions it to WAITING.
  LIBC_NAMESPACE::testing::wait_until_eq(
      *as_callonce_flag(&sync_flag), LIBC_NAMESPACE::callonce_impl::WAITING);

  // Launch a third caller while once_func_blocker is still held to contend
  // against the already-WAITING flag.
  ASSERT_EQ(
      LIBC_NAMESPACE::pthread_create(&t3, nullptr, once_func_caller, nullptr),
      0);
  LIBC_NAMESPACE::testing::wait_until_eq(start_count, 3U);

  // Since the once func is blocked, the threads should not be done yet.
  ASSERT_EQ(done_count.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE), 0U);

  // Unlock the blocking mutex so the callback finishes and wakes all waiters.
  ASSERT_EQ(LIBC_NAMESPACE::pthread_mutex_unlock(&once_func_blocker), 0);

  void *retval;
  ASSERT_EQ(LIBC_NAMESPACE::pthread_join(t1, &retval), 0);
  ASSERT_EQ(retval, nullptr);
  ASSERT_EQ(LIBC_NAMESPACE::pthread_join(t2, &retval), 0);
  ASSERT_EQ(retval, nullptr);
  ASSERT_EQ(LIBC_NAMESPACE::pthread_join(t3, &retval), 0);
  ASSERT_EQ(retval, nullptr);

  ASSERT_EQ(done_count.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE), 3U);

  LIBC_NAMESPACE::pthread_mutex_destroy(&once_func_blocker);
}

TEST_MAIN() {
  call_from_5_threads();
  test_synchronization();
  return 0;
}
