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
uint32_t TeamThreads;
uint32_t NumTeams;
uint32_t BlockId;
uint32_t ThreadId;

// Simplified parallel launch mock: execute the region once per simulated
// thread.
template <typename Fn> void __kmpc_parallel_60(const Fn &Region) {
  uint32_t InitialBlockId = BlockId;
  uint32_t InitialThreadId = ThreadId;
  for (BlockId = 0; BlockId < NumTeams; ++BlockId)
    for (ThreadId = 0; ThreadId < TeamThreads; ++ThreadId)
      Region();
  BlockId = InitialBlockId;
  ThreadId = InitialThreadId;
}

struct MockWorkshareRuntime {
  static int getThreadNum() { return ThreadId; }
  static uint32_t getThreadIdInBlock() { return ThreadId; }
  static uint32_t getBlockIdInKernel() { return BlockId; }
  static uint32_t getNumberOfBlocksInKernel() { return NumTeams; }
  static uint32_t getMaxTeamThreads() { return TeamThreads; }

  // Simulate an active parallel region with no pending parallel work.
  static uint32_t getLevel() { return 1; }
  static uint32_t getActiveLevel() { return 1; }
  static auto getParallelRegionFn() { return nullptr; }
  static uint32_t getParallelTeamSize() { return TeamThreads; }
};

template <typename Ty> class WorkshareTest : public testing::Test {};
using IVTypes = testing::Types<uint32_t, int32_t, uint64_t, int64_t>;
TYPED_TEST_SUITE(WorkshareTest, IVTypes);

TYPED_TEST(WorkshareTest, DistributeForNoLoopNumThreads) {
  static constexpr TypeParam NumIters = 4;
  static constexpr TypeParam RequestedThreads = 256;
  TeamThreads = 2;
  NumTeams = 2;

  std::array<int, NumIters> Out = {0, 0, 0, 0};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // The requested thread count exceeds the actual team size. The no-loop
  // schedule must use the actual size when calculating each team's offset.
  __kmpc_parallel_60([&] {
    auto Body = [](TypeParam I, void *Arg) {
      ASSERT_GE(I, TypeParam{0});
      ASSERT_LT(I, NumIters);
      (*static_cast<decltype(Out) *>(Arg))[I]++;
    };
    ompx::StaticLoopChunker<TypeParam, MockWorkshareRuntime>::DistributeFor(
        nullptr, +Body, &Out, NumIters, RequestedThreads,
        /*block_chunk=*/TypeParam{0}, /*thread_chunk=*/TypeParam{0},
        /*one_iteration_per_thread=*/1);
  });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForThreadChunkOffset) {
  static constexpr TypeParam NumIters = 4;
  TeamThreads = 2;
  NumTeams = 1;

  std::array<int, NumIters> Out = {0, 0, 0, 0};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // One block chunk with one two-iteration chunk per thread isolates the
  // starting offset: thread 0 visits [0, 1], and thread 1 visits [2, 3].
  __kmpc_parallel_60([&] {
    auto Body = [](TypeParam I, void *Arg) {
      ASSERT_GE(I, TypeParam{0});
      ASSERT_LT(I, NumIters);
      (*static_cast<decltype(Out) *>(Arg))[I]++;
    };
    ompx::StaticLoopChunker<TypeParam, MockWorkshareRuntime>::DistributeFor(
        nullptr, +Body, &Out, NumIters, static_cast<TypeParam>(TeamThreads),
        /*block_chunk=*/NumIters, /*thread_chunk=*/TypeParam{2},
        /*one_iteration_per_thread=*/0);
  });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, ForThreadChunk) {
  static constexpr TypeParam NumIters = 4;
  TeamThreads = 2;
  NumTeams = 1;

  std::array<int, NumIters> Out = {0, 0, 0, 0};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // For must provide enough space in the block chunk for both thread chunks.
  __kmpc_parallel_60([&] {
    auto Body = [](TypeParam I, void *Arg) {
      ASSERT_GE(I, TypeParam{0});
      ASSERT_LT(I, NumIters);
      (*static_cast<decltype(Out) *>(Arg))[I]++;
    };
    ompx::StaticLoopChunker<TypeParam, MockWorkshareRuntime>::For(
        nullptr, +Body, &Out, NumIters, static_cast<TypeParam>(TeamThreads),
        /*thread_chunk=*/TypeParam{2}, /*one_iteration_per_thread=*/0);
  });

  EXPECT_EQ(Out, Expected);
}

} // namespace
