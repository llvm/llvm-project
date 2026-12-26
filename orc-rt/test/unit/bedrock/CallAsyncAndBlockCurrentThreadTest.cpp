//===- CallAsyncAndBlockCurrentThreadTest.cpp -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for the Session overload of callAsyncAndBlockCurrentThread.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/CallAsyncAndBlockCurrentThread.h"
#include "orc-rt/bedrock/QueueingTaskDispatcher.h"
#include "orc-rt/bedrock/Session.h"
#include "orc-rt/bedrock/ThreadPoolTaskDispatcher.h"

#include "BedrockTestUtils.h"
#include "CommonTestUtils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <future>
#include <memory>
#include <optional>

using namespace orc_rt;
using namespace orc_rt::test;
using ::testing::Eq;
using ::testing::Optional;

namespace {

using ReturnIntFn = move_only_function<void(int) noexcept>;

TEST(CallAsyncAndBlockCurrentThreadTest, UsesSessionDispatcher) {
  // The result is delivered by a task dispatched to the Session's dispatcher,
  // so the call can only complete if it drains the Session's work queue.
  QueueingTaskDispatcher<>::WorkQueue Tasks;
  Session S(mockExecutorProcessInfo(), queueingDispatch(Tasks), noErrors);

  int Result = callAsyncAndBlockCurrentThread(S, [&](ReturnIntFn Return) {
    S.dispatch([Return = std::move(Return)]() mutable { Return(42); });
  });

  EXPECT_EQ(Result, 42);
}

TEST(CallAsyncAndBlockCurrentThreadTest, ThreadPoolSessionFromClientThread) {
  // Call from a client thread, with the result delivered by a task run on the
  // Session's thread pool.
  Session S(mockExecutorProcessInfo(),
            std::make_unique<ThreadPoolTaskDispatcher>(2), noErrors);

  int Result = callAsyncAndBlockCurrentThread(S, [&](ReturnIntFn Return) {
    S.dispatch([Return = std::move(Return)]() mutable { Return(42); });
  });

  EXPECT_EQ(Result, 42);
}

TEST(CallAsyncAndBlockCurrentThreadTest, FromSessionTask) {
  // Call from a task running on the Session's only pool thread. The result is
  // delivered by another task on the same pool, so the dispatcher must
  // compensate for the blocked thread.
  std::promise<int> OuterResult;
  auto OuterResultF = OuterResult.get_future();

  Session S(mockExecutorProcessInfo(),
            std::make_unique<ThreadPoolTaskDispatcher>(1), noErrors);

  S.dispatch([&]() {
    OuterResult.set_value(
        callAsyncAndBlockCurrentThread(S, [&](ReturnIntFn Return) {
          S.dispatch([Return = std::move(Return)]() mutable { Return(42); });
        }));
  });

  EXPECT_EQ(OuterResultF.get(), 42);
}

TEST(CallAsyncAndBlockCurrentThreadTest, FromShutdownCallback) {
  // Shutdown callbacks run after the keepalive group has closed, but before
  // the Session's dispatcher is shut down, so they may still make blocking
  // calls.
  QueueingTaskDispatcher<>::WorkQueue Tasks;
  std::optional<int> Result;

  {
    Session S(mockExecutorProcessInfo(), queueingDispatch(Tasks), noErrors);
    S.shutdown([&]() noexcept {
      Result = callAsyncAndBlockCurrentThread(S, [&](ReturnIntFn Return) {
        S.dispatch([Return = std::move(Return)]() mutable { Return(42); });
      });
    });
  }

  EXPECT_THAT(Result, Optional(Eq(42)));
}

TEST(CallAsyncAndBlockCurrentThreadTest, FromShutdownCallbackThreadPool) {
  // As above, with the result delivered by a task run on the Session's thread
  // pool.
  std::optional<int> Result;

  {
    Session S(mockExecutorProcessInfo(),
              std::make_unique<ThreadPoolTaskDispatcher>(1), noErrors);
    S.shutdown([&]() noexcept {
      Result = callAsyncAndBlockCurrentThread(S, [&](ReturnIntFn Return) {
        S.dispatch([Return = std::move(Return)]() mutable { Return(42); });
      });
    });
  }

  EXPECT_THAT(Result, Optional(Eq(42)));
}

} // namespace
