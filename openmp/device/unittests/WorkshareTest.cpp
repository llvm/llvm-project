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
struct MockRuntimeState {
  uint32_t TeamThreads = 1;
  uint32_t NumTeams = 1;
  uint32_t BlockId = 0;
  uint32_t ThreadId = 0;
  uint32_t Level = 0;
  uint32_t ActiveLevel = 0;
};

MockRuntimeState State;

// Simplified parallel launch mock: execute the region once per simulated
// thread.
template <typename Fn> void __kmpc_parallel_60(const Fn &Region) {
  MockRuntimeState InitialState = State;
  ++State.Level;
  ++State.ActiveLevel;
  for (State.BlockId = 0; State.BlockId < State.NumTeams; ++State.BlockId)
    for (State.ThreadId = 0; State.ThreadId < State.TeamThreads;
         ++State.ThreadId)
      Region();
  State = InitialState;
}

struct MockWorkshareRuntime {
  static int getThreadNum() { return State.ThreadId; }
  static uint32_t getThreadIdInBlock() { return State.ThreadId; }
  static uint32_t getBlockIdInKernel() { return State.BlockId; }
  static uint32_t getNumberOfBlocksInKernel() { return State.NumTeams; }
  static uint32_t getMaxTeamThreads() { return State.TeamThreads; }

  static uint32_t getLevel() { return State.Level; }
  static uint32_t getActiveLevel() { return State.ActiveLevel; }
  static auto getParallelRegionFn() { return nullptr; }
  static uint32_t getParallelTeamSize() { return State.TeamThreads; }
};

template <typename Ty> class WorkshareTest : public testing::Test {};
using IVTypes = testing::Types<uint32_t, int32_t, uint64_t, int64_t>;
TYPED_TEST_SUITE(WorkshareTest, IVTypes);

TYPED_TEST(WorkshareTest, DistributeForNoLoopNumThreads) {
  static constexpr TypeParam NumIters = 4;
  static constexpr TypeParam RequestedThreads = 256;
  State = {};
  State.TeamThreads = 2;
  State.NumTeams = 2;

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
  State = {};
  State.TeamThreads = 2;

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
        nullptr, +Body, &Out, NumIters,
        static_cast<TypeParam>(State.TeamThreads),
        /*block_chunk=*/NumIters, /*thread_chunk=*/TypeParam{2},
        /*one_iteration_per_thread=*/0);
  });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, ForThreadChunk) {
  static constexpr TypeParam NumIters = 4;
  State = {};
  State.TeamThreads = 2;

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
        nullptr, +Body, &Out, NumIters,
        static_cast<TypeParam>(State.TeamThreads),
        /*thread_chunk=*/TypeParam{2}, /*one_iteration_per_thread=*/0);
  });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeBlockChunk) {
  static constexpr TypeParam NumIters = 4;
  State = {};
  State.NumTeams = 2;

  std::array<int, NumIters> Out = {0, 0, 0, 0};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // Each team's single thread must execute its entire two-iteration block
  // chunk: team 0 visits [0, 1], and team 1 visits [2, 3].
  auto Body = [](TypeParam I, void *Arg) {
    ASSERT_GE(I, TypeParam{0});
    ASSERT_LT(I, NumIters);
    (*static_cast<decltype(Out) *>(Arg))[I]++;
  };
  for (State.BlockId = 0; State.BlockId < State.NumTeams; ++State.BlockId)
    ompx::StaticLoopChunker<TypeParam, MockWorkshareRuntime>::Distribute(
        nullptr, +Body, &Out, NumIters, /*block_chunk=*/TypeParam{2},
        /*one_iteration_per_thread=*/0);

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, ForThreadChunkStride) {
  static constexpr TypeParam NumIters = 9;
  State = {};

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1,
                                                         1, 1, 1, 1};

  // The single thread must visit successive chunks [0, 1], [2, 3], [4, 5],
  // [6, 7], and the final partial chunk [8].
  __kmpc_parallel_60([&] {
    auto Body = [](TypeParam I, void *Arg) {
      ASSERT_GE(I, TypeParam{0});
      ASSERT_LT(I, NumIters);
      (*static_cast<decltype(Out) *>(Arg))[I]++;
    };
    ompx::StaticLoopChunker<TypeParam, MockWorkshareRuntime>::For(
        nullptr, +Body, &Out, NumIters,
        static_cast<TypeParam>(State.TeamThreads),
        /*thread_chunk=*/TypeParam{2}, /*one_iteration_per_thread=*/0);
  });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeBlockChunkStride) {
  static constexpr TypeParam NumIters = 9;
  State = {};

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1,
                                                         1, 1, 1, 1};

  // The single team must execute every block chunk, including the final
  // partial chunk, without skipping iterations between chunks.
  auto Body = [](TypeParam I, void *Arg) {
    ASSERT_GE(I, TypeParam{0});
    ASSERT_LT(I, NumIters);
    (*static_cast<decltype(Out) *>(Arg))[I]++;
  };
  ompx::StaticLoopChunker<TypeParam, MockWorkshareRuntime>::Distribute(
      nullptr, +Body, &Out, NumIters, /*block_chunk=*/TypeParam{2},
      /*one_iteration_per_thread=*/0);

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForBlockChunkStride) {
  static constexpr TypeParam NumIters = 9;
  State = {};

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1,
                                                         1, 1, 1, 1};

  // One thread chunk per block chunk isolates advancement between block
  // chunks. Each next chunk must start two iterations after the previous start.
  __kmpc_parallel_60([&] {
    auto Body = [](TypeParam I, void *Arg) {
      ASSERT_GE(I, TypeParam{0});
      ASSERT_LT(I, NumIters);
      (*static_cast<decltype(Out) *>(Arg))[I]++;
    };
    ompx::StaticLoopChunker<TypeParam, MockWorkshareRuntime>::DistributeFor(
        nullptr, +Body, &Out, NumIters,
        static_cast<TypeParam>(State.TeamThreads),
        /*block_chunk=*/TypeParam{2}, /*thread_chunk=*/TypeParam{2},
        /*one_iteration_per_thread=*/0);
  });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForMultipleThreadChunks) {
  static constexpr TypeParam NumIters = 3;
  State = {};

  std::array<int, NumIters> Out = {0, 0, 0};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1};

  // The single thread must execute all three one-iteration thread chunks
  // within the block chunk.
  __kmpc_parallel_60([&] {
    auto Body = [](TypeParam I, void *Arg) {
      ASSERT_GE(I, TypeParam{0});
      ASSERT_LT(I, NumIters);
      (*static_cast<decltype(Out) *>(Arg))[I]++;
    };
    ompx::StaticLoopChunker<TypeParam, MockWorkshareRuntime>::DistributeFor(
        nullptr, +Body, &Out, NumIters,
        static_cast<TypeParam>(State.TeamThreads),
        /*block_chunk=*/NumIters, /*thread_chunk=*/TypeParam{1},
        /*one_iteration_per_thread=*/0);
  });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForMultipleThreadChunksPerThread) {
  static constexpr TypeParam NumIters = 7;
  State = {};
  State.TeamThreads = 2;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1, 1, 1};

  // Thread 0 visits [0, 1] and [4, 5]; thread 1 visits [2, 3] and the final
  // partial chunk [6].
  __kmpc_parallel_60([&] {
    auto Body = [](TypeParam I, void *Arg) {
      ASSERT_GE(I, TypeParam{0});
      ASSERT_LT(I, NumIters);
      EXPECT_EQ(State.ThreadId, (I / 2) % 2);
      (*static_cast<decltype(Out) *>(Arg))[I]++;
    };
    ompx::StaticLoopChunker<TypeParam, MockWorkshareRuntime>::DistributeFor(
        nullptr, +Body, &Out, NumIters,
        static_cast<TypeParam>(State.TeamThreads),
        /*block_chunk=*/NumIters, /*thread_chunk=*/TypeParam{2},
        /*one_iteration_per_thread=*/0);
  });

  EXPECT_EQ(Out, Expected);
}

} // namespace
