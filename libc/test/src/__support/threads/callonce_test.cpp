//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for internal callonce fast/slow paths and abort recovery.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/atomic.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/threads/callonce.h"
#include "test/UnitTest/Test.h"

namespace {

struct GuardTrace {
  int entered = 0;
  int dismissed = 0;
  int exited = 0;
  LIBC_NAMESPACE::CallOnceFlag::value_type state_on_enter = 0;
  LIBC_NAMESPACE::CallOnceFlag::value_type state_on_dismiss = 0;
  LIBC_NAMESPACE::CallOnceFlag::value_type state_on_exit = 0;
};

struct RecordingGuard {
  inline static GuardTrace *active_trace = nullptr;
  LIBC_NAMESPACE::CallOnceFlag *flag;

  explicit RecordingGuard(LIBC_NAMESPACE::CallOnceFlag *f) : flag(f) {
    ++active_trace->entered;
    active_trace->state_on_enter =
        flag->load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE);
  }

  RecordingGuard(const RecordingGuard &) = delete;
  RecordingGuard &operator=(const RecordingGuard &) = delete;

  void dismiss() {
    ++active_trace->dismissed;
    active_trace->state_on_dismiss =
        flag->load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE);
  }

  ~RecordingGuard() {
    ++active_trace->exited;
    active_trace->state_on_exit =
        flag->load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE);
  }
};

} // namespace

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

TEST(LlvmLibcSupportThreadsCallOnceTest, GuardWrapsCallbackBeforeFinish) {
  LIBC_NAMESPACE::CallOnceFlag flag = LIBC_NAMESPACE::callonce_impl::NOT_CALLED;
  GuardTrace trace{};
  RecordingGuard::active_trace = &trace;
  auto clear_trace = LIBC_NAMESPACE::cpp::scope_exit(
      [] { RecordingGuard::active_trace = nullptr; });

  int entered_during_cb = 0;
  int dismissed_during_cb = 0;
  int exited_during_cb = 0;

  auto record_guard_state = [&] {
    entered_during_cb = trace.entered;
    dismissed_during_cb = trace.dismissed;
    exited_during_cb = trace.exited;
  };
  int ret = LIBC_NAMESPACE::callonce<RecordingGuard>(&flag, record_guard_state);
  ASSERT_EQ(ret, 0);

  EXPECT_EQ(entered_during_cb, 1);
  EXPECT_EQ(dismissed_during_cb, 0);
  EXPECT_EQ(exited_during_cb, 0);
  EXPECT_EQ(trace.entered, 1);
  EXPECT_EQ(trace.dismissed, 1);
  EXPECT_EQ(trace.exited, 1);
  EXPECT_EQ(trace.state_on_enter, LIBC_NAMESPACE::callonce_impl::START);
  EXPECT_EQ(trace.state_on_dismiss, LIBC_NAMESPACE::callonce_impl::START);
  EXPECT_EQ(trace.state_on_exit, LIBC_NAMESPACE::callonce_impl::START);
  EXPECT_EQ(flag.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE),
            LIBC_NAMESPACE::callonce_impl::FINISH);

  // Fast path must not construct the guard on subsequent calls.
  auto noop = [] {};
  ASSERT_EQ(LIBC_NAMESPACE::callonce<RecordingGuard>(&flag, noop), 0);
  EXPECT_EQ(trace.entered, 1);
  EXPECT_EQ(trace.dismissed, 1);
  EXPECT_EQ(trace.exited, 1);

  // Slow path on an already-finished flag must not construct the guard either.
  ASSERT_EQ(LIBC_NAMESPACE::callonce_impl::callonce_slowpath<RecordingGuard>(
                &flag, noop),
            0);
  EXPECT_EQ(trace.entered, 1);
  EXPECT_EQ(trace.dismissed, 1);
  EXPECT_EQ(trace.exited, 1);
}

TEST(LlvmLibcSupportThreadsCallOnceTest, ResetAfterAbortAllowsRetry) {
  // Aborting from START (no parked waiters) resets the flag to NOT_CALLED.
  LIBC_NAMESPACE::CallOnceFlag flag = LIBC_NAMESPACE::callonce_impl::START;
  LIBC_NAMESPACE::callonce_impl::reset_after_abort(&flag);
  EXPECT_EQ(flag.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE),
            LIBC_NAMESPACE::callonce_impl::NOT_CALLED);

  int calls = 0;
  auto inc_calls = [&] { ++calls; };
  ASSERT_EQ(LIBC_NAMESPACE::callonce(&flag, inc_calls), 0);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(flag.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE),
            LIBC_NAMESPACE::callonce_impl::FINISH);

  // Aborting from WAITING also resets to NOT_CALLED and safely wakes waiters.
  LIBC_NAMESPACE::CallOnceFlag waiting_flag =
      LIBC_NAMESPACE::callonce_impl::WAITING;
  LIBC_NAMESPACE::callonce_impl::reset_after_abort(&waiting_flag);
  EXPECT_EQ(waiting_flag.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE),
            LIBC_NAMESPACE::callonce_impl::NOT_CALLED);

  int retry_calls = 0;
  auto inc_retry = [&] { ++retry_calls; };
  ASSERT_EQ(LIBC_NAMESPACE::callonce(&waiting_flag, inc_retry), 0);
  EXPECT_EQ(retry_calls, 1);
  EXPECT_EQ(waiting_flag.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE),
            LIBC_NAMESPACE::callonce_impl::FINISH);
}
