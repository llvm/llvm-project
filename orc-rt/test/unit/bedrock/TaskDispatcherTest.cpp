//===- TaskDispatcherTest.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for the callAsyncAndBlockCurrentThread(TaskDispatcher &, ...) utility,
// independent of any particular dispatcher's ensureProgressUntil strategy.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/TaskDispatcher.h"
#include "orc-rt/bedrock/CallAsyncAndBlockCurrentThread.h"
#include "orc-rt/support/Error.h"

#include "ErrorMatchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <future>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>

using namespace orc_rt;
using namespace orc_rt::test;

namespace {

using ReadyFn = move_only_function<bool() const noexcept>;

/// TaskDispatcher whose ensureProgressUntil behavior is supplied by the test.
/// Tests using this dispatcher never dispatch tasks.
class TestDispatcher : public TaskDispatcher {
public:
  using EnsureProgressUntilFn = move_only_function<void(ReadyFn)>;

  TestDispatcher(EnsureProgressUntilFn EnsureProgressUntil)
      : EnsureProgressUntil(std::move(EnsureProgressUntil)) {}

  void dispatch(Task T) override {
    ADD_FAILURE() << "Unexpected dispatch";
    T();
  }
  void shutdown() override {}

  size_t NumEnsureProgressUntilCalls = 0;

private:
  void ensureProgressUntil(ReadyFn Ready) noexcept override {
    ++NumEnsureProgressUntilCalls;
    EnsureProgressUntil(std::move(Ready));
  }

  EnsureProgressUntilFn EnsureProgressUntil;
};

TEST(TaskDispatcherTest, CallAsyncAndBlockCurrentThreadSynchronousCompletion) {
  // Op calls its return function before returning, so the result is ready
  // as soon as Op returns and ensureProgressUntil should not be called.
  // NOTE: This tests an implementation detail (the early out), not the
  //       contract.
  TestDispatcher D([](ReadyFn) {
    ADD_FAILURE() << "Op completed synchronously, so ensureProgressUntil "
                     "should not be called";
  });

  int Result = callAsyncAndBlockCurrentThread(
      D, [](move_only_function<void(int) noexcept> Return) { Return(42); });

  EXPECT_EQ(Result, 42);
  EXPECT_EQ(D.NumEnsureProgressUntilCalls, 0U);
}

TEST(TaskDispatcherTest,
     CallAsyncAndBlockCurrentThreadReadyBecomesTrueWhenReturnCalled) {
  // Op stashes its return function; ensureProgressUntil calls it, standing in
  // for a dispatcher that runs the completion task on the calling thread. Ready
  // should be false before the return function is called, and true after.
  move_only_function<void(int) noexcept> PendingReturn;
  TestDispatcher D([&](ReadyFn Ready) {
    EXPECT_FALSE(Ready()) << "Return function not called yet";
    PendingReturn(7);
    EXPECT_TRUE(Ready()) << "Return function has been called";
  });

  int Result = callAsyncAndBlockCurrentThread(
      D, [&](move_only_function<void(int) noexcept> Return) {
        PendingReturn = std::move(Return);
      });

  EXPECT_EQ(Result, 7);
}

TEST(TaskDispatcherTest,
     CallAsyncAndBlockCurrentThreadCompletionOnAnotherThread) {
  // ensureProgressUntil returns immediately (standing in for a dispatcher that
  // makes progress elsewhere), and the result is delivered by another thread.
  // The calling thread should block until the result arrives.
  std::promise<void> EnsureProgressUntilEntered;
  std::thread Completer;

  TestDispatcher D([&](ReadyFn) { EnsureProgressUntilEntered.set_value(); });

  int Result = callAsyncAndBlockCurrentThread(
      D, [&](move_only_function<void(int) noexcept> Return) {
        Completer =
            std::thread([Entered = EnsureProgressUntilEntered.get_future(),
                         Return = std::move(Return)]() mutable {
              Entered.wait();
              Return(42);
            });
      });

  Completer.join();
  EXPECT_EQ(Result, 42);
}

TEST(TaskDispatcherTest, CallAsyncAndBlockCurrentThreadArgumentsForwarded) {
  // Args are forwarded to Op after the return function, including move-only
  // arguments.
  TestDispatcher D([](ReadyFn) {});

  auto X = std::make_unique<int>(3);
  int Result = callAsyncAndBlockCurrentThread(
      D,
      [](move_only_function<void(int) noexcept> Return, std::unique_ptr<int> X,
         int Y) { Return(*X + Y); },
      std::move(X), 4);

  EXPECT_EQ(Result, 7);
}

TEST(TaskDispatcherTest, CallAsyncAndBlockCurrentThreadMoveOnlyResult) {
  TestDispatcher D([](ReadyFn) {});

  std::unique_ptr<int> Result = callAsyncAndBlockCurrentThread(
      D, [](move_only_function<void(std::unique_ptr<int>) noexcept> Return) {
        Return(std::make_unique<int>(42));
      });

  ASSERT_TRUE(Result);
  EXPECT_EQ(*Result, 42);
}

TEST(TaskDispatcherTest, CallAsyncAndBlockCurrentThreadResultTypeIsDecayed) {
  // A return function taking its argument by const reference should yield a
  // result by value.
  TestDispatcher D([](ReadyFn) {});

  auto Result = callAsyncAndBlockCurrentThread(
      D, [](move_only_function<void(const std::string &) noexcept> Return) {
        Return("hello");
      });

  static_assert(std::is_same_v<decltype(Result), std::string>,
                "Result type should be the decayed return function argument");
  EXPECT_EQ(Result, "hello");
}

TEST(TaskDispatcherTest, CallAsyncAndBlockCurrentThreadErrorResultSuccess) {
  TestDispatcher D([](ReadyFn) {});

  Error Err = callAsyncAndBlockCurrentThread(
      D, [](move_only_function<void(Error) noexcept> Return) {
        Return(Error::success());
      });

  EXPECT_THAT_ERROR(std::move(Err), Succeeded());
}

TEST(TaskDispatcherTest, CallAsyncAndBlockCurrentThreadErrorResultFailure) {
  TestDispatcher D([](ReadyFn) {});

  Error Err = callAsyncAndBlockCurrentThread(
      D, [](move_only_function<void(Error) noexcept> Return) {
        Return(make_error<StringError>("boom"));
      });

  EXPECT_THAT_ERROR(std::move(Err),
                    FailedWithMessage(::testing::StrEq("boom")));
}

TEST(TaskDispatcherTest, CallAsyncAndBlockCurrentThreadExpectedResultValue) {
  TestDispatcher D([](ReadyFn) {});

  Expected<int> Result = callAsyncAndBlockCurrentThread(
      D, [](move_only_function<void(Expected<int>) noexcept> Return) {
        Return(42);
      });

  EXPECT_THAT_EXPECTED(std::move(Result), HasValue(42));
}

TEST(TaskDispatcherTest, CallAsyncAndBlockCurrentThreadExpectedResultError) {
  TestDispatcher D([](ReadyFn) {});

  Expected<int> Result = callAsyncAndBlockCurrentThread(
      D, [](move_only_function<void(Expected<int>) noexcept> Return) {
        Return(make_error<StringError>("boom"));
      });

  EXPECT_THAT_EXPECTED(std::move(Result),
                       FailedWithMessage(::testing::StrEq("boom")));
}

TEST(TaskDispatcherTest, CallAsyncAndBlockCurrentThreadReadyOutlivesCall) {
  // ensureProgressUntil may retain Ready (e.g. in a compensating thread) after
  // callAsyncAndBlockCurrentThread has returned. Ready must remain safe to call
  // and continue to report true.
  move_only_function<void(int) noexcept> PendingReturn;
  ReadyFn Retained;
  TestDispatcher D([&](ReadyFn Ready) {
    PendingReturn(1);
    Retained = std::move(Ready);
  });

  int Result = callAsyncAndBlockCurrentThread(
      D, [&](move_only_function<void(int) noexcept> Return) {
        PendingReturn = std::move(Return);
      });

  EXPECT_EQ(Result, 1);
  ASSERT_TRUE(Retained);
  EXPECT_TRUE(Retained())
      << "Ready should remain true after callAsyncAndBlockCurrentThread "
         "returns";
}

// Contract violations abort in all builds; the message comes from an assert,
// so it is only checked in +Asserts builds.
#ifndef NDEBUG
#define DEATH_MSG(MSG) MSG
#else
#define DEATH_MSG(MSG) ""
#endif

TEST(TaskDispatcherDeathTest,
     CallAsyncAndBlockCurrentThreadReturnFunctionDestroyedWithoutBeingCalled) {
  // Destroying the return function without calling it is a contract
  // violation.
  EXPECT_DEATH(
      {
        TestDispatcher D([](ReadyFn) {});
        (void)callAsyncAndBlockCurrentThread(
            D, [](move_only_function<void(int) noexcept> Return) {});
      },
      DEATH_MSG("return function destroyed without being called"));
}

TEST(TaskDispatcherDeathTest,
     CallAsyncAndBlockCurrentThreadReturnFunctionCalledTwice) {
  // Calling the return function more than once is a contract violation.
  EXPECT_DEATH(
      {
        TestDispatcher D([](ReadyFn) {});
        (void)callAsyncAndBlockCurrentThread(
            D, [](move_only_function<void(int) noexcept> Return) {
              Return(1);
              Return(2);
            });
      },
      DEATH_MSG("return function called more than once"));
}

#undef DEATH_MSG

} // namespace
