//===-- WorkshareTest.cpp - Worksharing loop tests ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"
#include <array>
#include <cstdint>

#define ASSERT(Condition, Message)                                             \
  do {                                                                         \
    EXPECT_TRUE((Condition)) << (Message);                                     \
  } while (false)
#include "StaticLoopChunker.h"
#undef ASSERT

namespace {
// Invoke the callback for every team and thread, supplying their IDs.
template <typename Fn>
void forEachTeamAndThread(uint32_t NumTeams, uint32_t TeamThreads,
                          const Fn &Callback) {
  for (uint32_t BlockId = 0; BlockId < NumTeams; ++BlockId)
    for (uint32_t ThreadId = 0; ThreadId < TeamThreads; ++ThreadId)
      Callback(BlockId, ThreadId);
}

template <typename Ty> class WorkshareTest : public testing::Test {};
using IVTypes = testing::Types<uint32_t, int32_t, uint64_t, int64_t>;
TYPED_TEST_SUITE(WorkshareTest, IVTypes);

TYPED_TEST(WorkshareTest, DistributeForNoLoopNumThreads) {
  static constexpr TypeParam NumIters = 4;
  static constexpr uint32_t TeamThreads = 2;
  static constexpr uint32_t NumTeams = 2;

  std::array<int, NumIters> Out = {0, 0, 0, 0};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // The requested thread count exceeds the actual team size. The no-loop
  // schedule must use the actual size when calculating each team's offset.
  forEachTeamAndThread(
      NumTeams, TeamThreads, [&](uint32_t BlockId, uint32_t ThreadId) {
        auto Body = [](TypeParam I, void *Arg) {
          ASSERT_GE(I, TypeParam{0});
          ASSERT_LT(I, NumIters);
          (*static_cast<decltype(Out) *>(Arg))[I]++;
        };
        ompx::StaticLoopChunker<TypeParam>::DistributeFor(
            +Body, &Out, NumIters, /*num_threads=*/256, ThreadId, NumTeams,
            BlockId, TeamThreads, /*block_chunk=*/0, /*thread_chunk=*/0,
            /*one_iteration_per_thread=*/true);
      });

  EXPECT_EQ(Out, Expected);
}

} // namespace
