//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Regression test: contended callonce callers must observe all non-atomic
/// writes performed by the callback across both fast and slow paths.
///
/// Scenario:
///   Repeatedly release four threads simultaneously onto a fresh CallOnceFlag
///   via StartGate so callers race across the initial CAS, START -> WAITING
///   transitions, slow-path wakeups, and fast-path FINISH loads.
///
/// Failure mode without the fix:
///   Relaxed loads on callonce_fastpath or the slow-path wait loop fail to
///   synchronise with the release exchange to FINISH on weakly ordered
///   architectures, permitting callers to read uninitialised data.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/atomic.h"
#include "src/__support/threads/callonce.h"
#include "test/IntegrationTest/test.h"
#include "test/integration/src/__support/threads/thread_test_support.h"

using LIBC_NAMESPACE::callonce;
using LIBC_NAMESPACE::CallOnceFlag;
using LIBC_NAMESPACE::callonce_impl::NOT_CALLED;
using LIBC_NAMESPACE::cpp::Atomic;
using LIBC_NAMESPACE::cpp::MemoryOrder;
using LIBC_NAMESPACE::testing::spawn_threads;
using LIBC_NAMESPACE::testing::StartGate;

TEST_MAIN() {
  constexpr unsigned int ITERS = 64U;
  constexpr unsigned int NUM_WORKERS = 4U;

  for (unsigned int iter = 0; iter < ITERS; ++iter) {
    CallOnceFlag flag = NOT_CALLED;
    StartGate gate(NUM_WORKERS);
    Atomic<unsigned int> cb_count{0U};
    unsigned int expected = iter + 1U;
    unsigned int published = 0U;

    auto publish = [&] {
      published = expected;
      cb_count.fetch_add(1U, MemoryOrder::RELAXED);
    };

    auto workers = spawn_threads<NUM_WORKERS>([&] {
      gate.arrive_and_wait();
      int ret = callonce(&flag, publish);
      ASSERT_EQ(ret, 0);
      ASSERT_EQ(published, expected);
    });

    gate.release_when_ready();
    workers.join_all();

    ASSERT_EQ(cb_count.load(MemoryOrder::RELAXED), 1U);
    ASSERT_EQ(published, expected);

    // Subsequent call exercises callonce_fastpath directly.
    int fast_ret = callonce(&flag, publish);
    ASSERT_EQ(fast_ret, 0);
    ASSERT_EQ(cb_count.load(MemoryOrder::RELAXED), 1U);
  }
  return 0;
}
