//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Multi-threaded integration tests for FileMutex mutual exclusion, recursion
/// under contention, cross-thread ownership checks, and multi-waiter wakeups.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/atomic.h"
#include "src/__support/File/file_mutex.h"
#include "src/__support/threads/sleep.h"
#include "test/IntegrationTest/test.h"
#include "test/integration/src/__support/threads/thread_test_support.h"

using LIBC_NAMESPACE::FileMutex;
using LIBC_NAMESPACE::sleep_briefly;
using LIBC_NAMESPACE::cpp::Atomic;
using LIBC_NAMESPACE::cpp::MemoryOrder;
using LIBC_NAMESPACE::testing::Event;
using LIBC_NAMESPACE::testing::ScopedThread;
using LIBC_NAMESPACE::testing::spawn_threads;
using LIBC_NAMESPACE::testing::StartGate;
using LIBC_NAMESPACE::testing::wait_until_eq;

static void contended_recursive_mutual_exclusion() {
  constexpr unsigned NUM_WORKERS = 4;
  constexpr unsigned ITERS = 2000;

  FileMutex mutex;
  StartGate gate(NUM_WORKERS);
  unsigned shared_counter = 0;

  auto workers = spawn_threads<NUM_WORKERS>([&] {
    gate.arrive_and_wait();
    for (unsigned i = 0; i < ITERS; ++i) {
      mutex.lock();
      mutex.lock();
      ++shared_counter;
      mutex.unlock();
      mutex.unlock();
    }
  });

  gate.release_when_ready();
  workers.join_all();

  ASSERT_EQ(shared_counter, NUM_WORKERS * ITERS);
}

static void cross_thread_ownership() {
  FileMutex mutex;
  Event worker_checked_locked;
  Event first_unlock_done;
  Event worker_checked_still_locked;
  Event final_unlock_done;

  mutex.lock();
  mutex.lock();

  ScopedThread worker([&] {
    // Another thread must fail try_lock and its stray unlock must be ignored.
    ASSERT_FALSE(mutex.try_lock());
    mutex.unlock();
    ASSERT_FALSE(mutex.try_lock());
    worker_checked_locked.signal();

    // After the owner's first recursive unlock, the lock must still be held.
    first_unlock_done.wait();
    ASSERT_FALSE(mutex.try_lock());
    worker_checked_still_locked.signal();

    // After the owner's final unlock, the worker can acquire and release it.
    final_unlock_done.wait();
    ASSERT_TRUE(mutex.try_lock());
    mutex.unlock();
  });

  worker_checked_locked.wait();
  mutex.unlock();
  first_unlock_done.signal();

  worker_checked_still_locked.wait();
  mutex.unlock();
  final_unlock_done.signal();

  worker.join();
}

static void multiple_waiters_wakeup() {
  constexpr unsigned NUM_WORKERS = 4;

  FileMutex mutex;
  Atomic<unsigned> ready{0};
  unsigned entered = 0;

  mutex.lock();
  mutex.lock();

  auto workers = spawn_threads<NUM_WORKERS>([&] {
    ready.fetch_add(1, MemoryOrder::RELEASE);
    mutex.lock();
    ++entered;
    mutex.unlock();
  });

  wait_until_eq(ready, NUM_WORKERS);
  // Give workers a brief window to contend and park in the futex wait queue.
  for (unsigned i = 0; i < 10000; ++i)
    sleep_briefly();

  // First recursive unlock must not release the lock to any waiter.
  mutex.unlock();
  ASSERT_EQ(entered, 0U);

  // Final unlock must trigger the waiter chain so every worker completes.
  mutex.unlock();
  workers.join_all();

  ASSERT_EQ(entered, NUM_WORKERS);
}

TEST_MAIN() {
  contended_recursive_mutual_exclusion();
  cross_thread_ownership();
  multiple_waiters_wakeup();
  return 0;
}
