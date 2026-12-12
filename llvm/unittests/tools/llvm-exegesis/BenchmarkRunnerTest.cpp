//===-- BenchmarkRunnerTest.cpp ---------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "BenchmarkRunner.h"
#include "llvm/ADT/StringMap.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace llvm {
namespace exegesis {

namespace {

class MockFunctionExecutor : public BenchmarkRunner::FunctionExecutor {
public:
  explicit MockFunctionExecutor(StringMap<int64_t> MockValues)
      : MockValues(std::move(MockValues)) {}

  mutable std::vector<std::string> ReceivedValidationCounters;

protected:
  Expected<SmallVector<int64_t, 4>> runWithCounter(
      StringRef CounterName, ArrayRef<const char *> ValidationCounters,
      SmallVectorImpl<int64_t> &ValidationCounterValues) const override {
    for (size_t I = 0; I < ValidationCounters.size(); ++I) {
      ReceivedValidationCounters.emplace_back(ValidationCounters[I]);
      ValidationCounterValues[I] = MockValues.lookup(ValidationCounters[I]);
    }
    return SmallVector<int64_t, 4>{10};
  }

private:
  StringMap<int64_t> MockValues;
};

TEST(ScratchSpaceTest, Works) {
  BenchmarkRunner::ScratchSpace Space;
  EXPECT_EQ(reinterpret_cast<uintptr_t>(Space.ptr()) %
                BenchmarkRunner::ScratchSpace::kAlignment,
            0u);
  Space.ptr()[0] = 42;
  Space.ptr()[BenchmarkRunner::ScratchSpace::kSize - 1] = 43;
  Space.clear();
  EXPECT_EQ(Space.ptr()[0], 0);
  EXPECT_EQ(Space.ptr()[BenchmarkRunner::ScratchSpace::kSize - 1], 0);
}

TEST(FunctionExecutorTest, ValidationCounterSubtraction) {
  MockFunctionExecutor Executor({
      {"INSTRUCTIONS_RETIRED", 1000},
      {"MEM_LOAD:ALL", 300},
      {"MEM_LOAD:L1_HIT", 275},
  });

  SmallVector<const char *> ValCounters = {
      "INSTRUCTIONS_RETIRED",
      "MEM_LOAD:ALL - MEM_LOAD:L1_HIT",
  };
  SmallVector<int64_t> ValValues(ValCounters.size(), -1);

  Expected<SmallVector<int64_t, 4>> Result =
      Executor.runAndSample("CYCLES", ValCounters, ValValues);
  ASSERT_TRUE(static_cast<bool>(Result));
  EXPECT_THAT(Executor.ReceivedValidationCounters,
              testing::ElementsAre("INSTRUCTIONS_RETIRED", "MEM_LOAD:ALL",
                                   "MEM_LOAD:L1_HIT"));
  EXPECT_THAT(ValValues, testing::ElementsAre(1000, 25));
}

TEST(FunctionExecutorTest, InvalidValidationCounterExpressions) {
  MockFunctionExecutor Executor({});
  for (const char *Invalid :
       {"", "   ", " - COUNTER_B", "COUNTER_A - ", "A - B - C"}) {
    SmallVector<int64_t> ValValues(1, -1);
    Expected<SmallVector<int64_t, 4>> Result =
        Executor.runAndSample("CYCLES", {Invalid}, ValValues);
    EXPECT_FALSE(static_cast<bool>(Result))
        << "Expected failure for: " << Invalid;
    if (!Result)
      consumeError(Result.takeError());
  }
}

} // namespace
} // namespace exegesis
} // namespace llvm
