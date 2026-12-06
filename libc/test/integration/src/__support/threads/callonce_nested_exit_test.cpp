//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Regression test: nested callonce calls must maintain cleanup-frame
/// discipline when either the outer or inner callback exits early.
///
/// Scenario:
///   - Outer exits after inner completes: inner pops only its own cleanup
///     frame (LIFO), so inner stays FINISH while outer resets to NOT_CALLED.
///   - Inner exits early: thread_exit unwinds both cleanup frames so both
///     inner and outer flags reset to NOT_CALLED and a later call finishes
///     both.
///
/// Failure mode without the fix:
///   Corrupting the cleanup_stack order or skipping cleanup frames either
///   resets an already-finished inner flag or leaves outer/inner stuck in
///   START.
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
using LIBC_NAMESPACE::cpp::Atomic;
using LIBC_NAMESPACE::cpp::MemoryOrder;
using LIBC_NAMESPACE::testing::exit_thread_with_tag;
using LIBC_NAMESPACE::testing::ScopedThread;

static void test_outer_exit_preserves_completed_inner() {
  CallOnceFlag outer_flag = NOT_CALLED;
  CallOnceFlag inner_flag = NOT_CALLED;
  Atomic<unsigned int> outer_attempts{0U};
  Atomic<unsigned int> outer_completed{0U};
  Atomic<unsigned int> inner_runs{0U};

  auto inner_init = [&] { inner_runs.fetch_add(1U, MemoryOrder::ACQ_REL); };

  auto outer_init = [&] {
    unsigned int attempt = outer_attempts.fetch_add(1U, MemoryOrder::ACQ_REL);
    int ret = callonce<CleanupCallOnceGuard>(&inner_flag, inner_init);
    ASSERT_EQ(ret, 0);
    if (attempt == 0U)
      exit_thread_with_tag(0x2222);
    outer_completed.fetch_add(1U, MemoryOrder::ACQ_REL);
  };

  ScopedThread t1([&] {
    int ret = callonce<CleanupCallOnceGuard>(&outer_flag, outer_init);
    ASSERT_EQ(ret, 0);
  });
  ASSERT_EQ(reinterpret_cast<uintptr_t>(t1.join()),
            static_cast<uintptr_t>(0x2222));
  ASSERT_EQ(inner_runs.load(MemoryOrder::ACQUIRE), 1U);
  ASSERT_EQ(outer_completed.load(MemoryOrder::ACQUIRE), 0U);

  ASSERT_EQ(callonce<CleanupCallOnceGuard>(&outer_flag, outer_init), 0);
  ASSERT_EQ(inner_runs.load(MemoryOrder::ACQUIRE), 1U);
  ASSERT_EQ(outer_attempts.load(MemoryOrder::ACQUIRE), 2U);
  ASSERT_EQ(outer_completed.load(MemoryOrder::ACQUIRE), 1U);
}

static void test_inner_exit_resets_both_flags() {
  CallOnceFlag outer_flag = NOT_CALLED;
  CallOnceFlag inner_flag = NOT_CALLED;
  Atomic<unsigned int> inner_attempts{0U};
  Atomic<unsigned int> inner_completed{0U};
  Atomic<unsigned int> outer_completed{0U};

  auto inner_init = [&] {
    if (inner_attempts.fetch_add(1U, MemoryOrder::ACQ_REL) == 0U)
      exit_thread_with_tag(0x3333);
    inner_completed.fetch_add(1U, MemoryOrder::ACQ_REL);
  };

  auto outer_init = [&] {
    int ret = callonce<CleanupCallOnceGuard>(&inner_flag, inner_init);
    ASSERT_EQ(ret, 0);
    outer_completed.fetch_add(1U, MemoryOrder::ACQ_REL);
  };

  ScopedThread t1([&] {
    int ret = callonce<CleanupCallOnceGuard>(&outer_flag, outer_init);
    ASSERT_EQ(ret, 0);
  });
  ASSERT_EQ(reinterpret_cast<uintptr_t>(t1.join()),
            static_cast<uintptr_t>(0x3333));
  ASSERT_EQ(inner_completed.load(MemoryOrder::ACQUIRE), 0U);
  ASSERT_EQ(outer_completed.load(MemoryOrder::ACQUIRE), 0U);

  ASSERT_EQ(callonce<CleanupCallOnceGuard>(&outer_flag, outer_init), 0);
  ASSERT_EQ(inner_attempts.load(MemoryOrder::ACQUIRE), 2U);
  ASSERT_EQ(inner_completed.load(MemoryOrder::ACQUIRE), 1U);
  ASSERT_EQ(outer_completed.load(MemoryOrder::ACQUIRE), 1U);
}

TEST_MAIN() {
  test_outer_exit_preserves_completed_inner();
  test_inner_exit_resets_both_flags();
  return 0;
}
