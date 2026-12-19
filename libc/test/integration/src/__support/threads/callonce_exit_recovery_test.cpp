//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Regression test: early thread exit inside a callonce callback must reset
/// the flag and wake parked waiters so another caller takes over.
///
/// Scenario:
///   - Solo exit: a thread exits via thread_exit inside the callback with no
///     waiters (flag == START); a subsequent caller runs and finishes.
///   - Contended exit: Thread 1 writes non-atomic state and exits inside the
///     callback after Thread 2 moves the flag to WAITING; Thread 2 wakes,
///     observes the published state across the rollback release-acquire edge,
///     runs the callback, and finishes.
///   - Cascading exit: with three contending threads, both the first and
///     second winners exit early while another waiter has moved the flag to
///     WAITING; the third thread wakes and completes.
///
/// Failure mode without the fix:
///   Without CleanupCallOnceGuard and outer-loop retry on NOT_CALLED, the flag
///   remains stuck in START or WAITING and waiters deadlock permanently.
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/atomic.h"
#include "src/__support/threads/callonce.h"
#include "src/__support/threads/callonce_cleanup.h"
#include "test/IntegrationTest/test.h"
#include "test/integration/src/__support/threads/thread_test_support.h"

using LIBC_NAMESPACE::callonce;
using LIBC_NAMESPACE::CallOnceFlag;
using LIBC_NAMESPACE::callonce_impl::CleanupCallOnceGuard;
using LIBC_NAMESPACE::callonce_impl::NOT_CALLED;
using LIBC_NAMESPACE::callonce_impl::WAITING;
using LIBC_NAMESPACE::cpp::Atomic;
using LIBC_NAMESPACE::cpp::MemoryOrder;
using LIBC_NAMESPACE::testing::Event;
using LIBC_NAMESPACE::testing::exit_thread_with_tag;
using LIBC_NAMESPACE::testing::ScopedThread;
using LIBC_NAMESPACE::testing::wait_until_eq;

static void test_solo_exit_resets_start_flag() {
  CallOnceFlag flag = NOT_CALLED;
  Atomic<unsigned int> attempts{0U};
  Atomic<unsigned int> completed{0U};

  auto init = [&] {
    if (attempts.fetch_add(1U, MemoryOrder::ACQ_REL) == 0U)
      exit_thread_with_tag(0x1111);
    completed.fetch_add(1U, MemoryOrder::ACQ_REL);
  };

  ScopedThread t1([&] {
    int ret = callonce<CleanupCallOnceGuard>(&flag, init);
    ASSERT_EQ(ret, 0);
  });
  ASSERT_EQ(reinterpret_cast<uintptr_t>(t1.join()),
            static_cast<uintptr_t>(0x1111));
  ASSERT_EQ(flag.load(MemoryOrder::ACQUIRE), NOT_CALLED);
  ASSERT_EQ(completed.load(MemoryOrder::ACQUIRE), 0U);

  ASSERT_EQ(callonce<CleanupCallOnceGuard>(&flag, init), 0);
  ASSERT_EQ(attempts.load(MemoryOrder::ACQUIRE), 2U);
  ASSERT_EQ(completed.load(MemoryOrder::ACQUIRE), 1U);

  // Fast path must not re-run the callback once FINISH is published.
  ASSERT_EQ(callonce<CleanupCallOnceGuard>(&flag, init), 0);
  ASSERT_EQ(completed.load(MemoryOrder::ACQUIRE), 1U);
}

static void test_contended_exit_wakes_waiter() {
  CallOnceFlag flag = NOT_CALLED;
  Atomic<unsigned int> attempts{0U};
  Atomic<unsigned int> completed{0U};
  unsigned int rollback_published = 0U;
  Event in_callback;
  Event allow_exit;

  auto init = [&] {
    if (attempts.fetch_add(1U, MemoryOrder::ACQ_REL) == 0U) {
      in_callback.signal();
      allow_exit.wait();
      // Non-atomic write before early exit must be visible to the retrying
      // caller via reset_after_abort's release exchange -> retry acquire CAS.
      rollback_published = 0xCAFEU;
      exit_thread_with_tag(0x1234);
    }
    ASSERT_EQ(rollback_published, 0xCAFEU);
    rollback_published = 0xBEEFU;
    completed.fetch_add(1U, MemoryOrder::ACQ_REL);
  };

  ScopedThread t1([&] {
    int ret = callonce<CleanupCallOnceGuard>(&flag, init);
    ASSERT_EQ(ret, 0);
  });
  in_callback.wait();

  ScopedThread t2([&] {
    int ret = callonce<CleanupCallOnceGuard>(&flag, init);
    ASSERT_EQ(ret, 0);
    return reinterpret_cast<void *>(0x5678);
  });
  wait_until_eq(flag, WAITING);

  allow_exit.signal();

  ASSERT_EQ(reinterpret_cast<uintptr_t>(t1.join()),
            static_cast<uintptr_t>(0x1234));
  ASSERT_EQ(reinterpret_cast<uintptr_t>(t2.join()),
            static_cast<uintptr_t>(0x5678));
  ASSERT_EQ(rollback_published, 0xBEEFU);
  ASSERT_EQ(completed.load(MemoryOrder::ACQUIRE), 1U);

  ASSERT_EQ(callonce<CleanupCallOnceGuard>(&flag, init), 0);
  ASSERT_EQ(completed.load(MemoryOrder::ACQUIRE), 1U);
}

static void test_cascading_exit_wakes_next_waiter() {
  CallOnceFlag flag = NOT_CALLED;
  Atomic<unsigned int> started{0U};
  Atomic<unsigned int> attempts{0U};
  Atomic<unsigned int> completed{0U};
  Event first_in;
  Event allow_first_exit;
  Event second_in;
  Event allow_second_exit;

  auto init = [&] {
    unsigned int attempt = attempts.fetch_add(1U, MemoryOrder::ACQ_REL);
    if (attempt == 0U) {
      first_in.signal();
      allow_first_exit.wait();
      exit_thread_with_tag(0x4001);
    }
    if (attempt == 1U) {
      second_in.signal();
      allow_second_exit.wait();
      exit_thread_with_tag(0x4002);
    }
    completed.fetch_add(1U, MemoryOrder::ACQ_REL);
  };

  auto worker = [&] {
    started.fetch_add(1U, MemoryOrder::ACQ_REL);
    int ret = callonce<CleanupCallOnceGuard>(&flag, init);
    ASSERT_EQ(ret, 0);
    return reinterpret_cast<void *>(0x4003);
  };

  ScopedThread t1(worker);
  first_in.wait();

  ScopedThread t2(worker);
  wait_until_eq(flag, WAITING);

  ScopedThread t3(worker);
  wait_until_eq(started, 3U);

  // Release winner #1 from WAITING; whichever of t2/t3 wins next pauses until
  // the remaining waiter also transitions START -> WAITING before exiting.
  allow_first_exit.signal();
  second_in.wait();
  wait_until_eq(flag, WAITING);
  allow_second_exit.signal();

  uintptr_t r1 = reinterpret_cast<uintptr_t>(t1.join());
  uintptr_t r2 = reinterpret_cast<uintptr_t>(t2.join());
  uintptr_t r3 = reinterpret_cast<uintptr_t>(t3.join());
  ASSERT_EQ(r1, static_cast<uintptr_t>(0x4001));
  ASSERT_TRUE((r2 == static_cast<uintptr_t>(0x4002) &&
               r3 == static_cast<uintptr_t>(0x4003)) ||
              (r2 == static_cast<uintptr_t>(0x4003) &&
               r3 == static_cast<uintptr_t>(0x4002)));
  ASSERT_EQ(attempts.load(MemoryOrder::ACQUIRE), 3U);
  ASSERT_EQ(completed.load(MemoryOrder::ACQUIRE), 1U);
}

TEST_MAIN() {
  test_solo_exit_resets_start_flag();
  test_contended_exit_wakes_waiter();
  test_cascading_exit_wakes_next_waiter();
  return 0;
}
