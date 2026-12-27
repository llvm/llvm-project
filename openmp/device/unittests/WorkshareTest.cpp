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

template <typename Ty, Ty NumIters> void recordIterationVisit(Ty I, void *Arg) {
  ASSERT_NE(Arg, nullptr);
  ASSERT_GE(I, Ty{0});
  ASSERT_LT(I, NumIters);
  (*static_cast<std::array<int, NumIters> *>(Arg))[I]++;
}

template <typename Ty> class WorkshareTest : public testing::Test {};
using IVTypes = testing::Types<uint32_t, int32_t, uint64_t, int64_t>;
TYPED_TEST_SUITE(WorkshareTest, IVTypes);

TYPED_TEST(WorkshareTest, DistributeForNoLoopNumThreads) {
  static constexpr TypeParam NumIters = 4;
  static constexpr uint32_t TeamThreads = 2;
  static constexpr uint32_t NumTeams = 2;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // The requested thread count exceeds the actual team size. The no-loop
  // schedule must use the actual size when calculating each team's offset.
  forEachTeamAndThread(
      NumTeams, TeamThreads, [&](uint32_t BlockId, uint32_t ThreadId) {
        ompx::StaticLoopChunker<TypeParam>::DistributeFor(
            recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
            /*num_threads=*/256, ThreadId, NumTeams, BlockId, TeamThreads,
            /*block_chunk=*/0, /*thread_chunk=*/0,
            /*one_iteration_per_thread=*/true);
      });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForLoopNumThreads) {
  static constexpr TypeParam NumIters = 11;
  static constexpr uint32_t RequestedThreads = 2;
  static constexpr uint32_t TeamThreads = 4;
  static constexpr uint32_t NumTeams = 2;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1, 1,
                                                         1, 1, 1, 1, 1};

  // Simulate num_threads reducing participation below the actual block size.
  // A regular loop must use the requested count for both team offsets and
  // iteration strides, including when the final round is only partially full.
  forEachTeamAndThread(
      NumTeams, RequestedThreads, [&](uint32_t BlockId, uint32_t ThreadId) {
        ompx::StaticLoopChunker<TypeParam>::DistributeFor(
            recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
            RequestedThreads, ThreadId, NumTeams, BlockId, TeamThreads,
            /*block_chunk=*/0, /*thread_chunk=*/0,
            /*one_iteration_per_thread=*/false);
      });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForThreadChunkOffset) {
  static constexpr TypeParam NumIters = 4;
  static constexpr uint32_t TeamThreads = 2;
  static constexpr uint32_t NumTeams = 1;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // One block chunk with one two-iteration chunk per thread isolates the
  // starting offset: thread 0 visits [0, 1], and thread 1 visits [2, 3].
  forEachTeamAndThread(
      NumTeams, TeamThreads, [&](uint32_t BlockId, uint32_t ThreadId) {
        ompx::StaticLoopChunker<TypeParam>::DistributeFor(
            recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
            TeamThreads, ThreadId, NumTeams, BlockId, TeamThreads,
            /*BlockChunk=*/NumIters, /*ThreadChunk=*/2,
            /*OneIterationPerThread=*/false);
      });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, ForThreadChunk) {
  static constexpr TypeParam NumIters = 4;
  static constexpr uint32_t TeamThreads = 2;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // For must provide enough space in the block chunk for both thread chunks.
  forEachTeamAndThread(
      /*NumTeams=*/1, TeamThreads, [&](uint32_t, uint32_t ThreadId) {
        ompx::StaticLoopChunker<TypeParam>::For(
            recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
            TeamThreads, ThreadId, /*ThreadChunk=*/2,
            /*OneIterationPerThread=*/false);
      });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeBlockChunk) {
  static constexpr TypeParam NumIters = 4;
  static constexpr uint32_t NumTeams = 2;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // Each team's single thread executes its entire two-iteration block chunk:
  // team 0 visits [0, 1], and team 1 visits [2, 3].
  forEachTeamAndThread(NumTeams, /*TeamThreads=*/1,
                       [&](uint32_t BlockId, uint32_t) {
                         ompx::StaticLoopChunker<TypeParam>::Distribute(
                             recordIterationVisit<TypeParam, NumIters>, &Out,
                             NumIters, NumTeams, BlockId, /*BlockChunk=*/2,
                             /*OneIterationPerThread=*/false);
                       });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, ForThreadChunkStride) {
  static constexpr TypeParam NumIters = 9;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1,
                                                         1, 1, 1, 1};

  // The single thread visits successive chunks [0, 1], [2, 3], [4, 5],
  // [6, 7], and the final partial chunk [8].
  ompx::StaticLoopChunker<TypeParam>::For(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
      /*NumThreads=*/1, /*TId=*/0, /*ThreadChunk=*/2,
      /*OneIterationPerThread=*/false);

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeBlockChunkStride) {
  static constexpr TypeParam NumIters = 9;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1,
                                                         1, 1, 1, 1};

  // The single team executes every block chunk, including the final partial
  // chunk, without skipping iterations between chunks.
  ompx::StaticLoopChunker<TypeParam>::Distribute(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
      /*NumBlocks=*/1, /*BId=*/0, /*BlockChunk=*/2,
      /*OneIterationPerThread=*/false);

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForBlockChunkStride) {
  static constexpr TypeParam NumIters = 9;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1,
                                                         1, 1, 1, 1};

  // One thread chunk per block chunk isolates advancement between block
  // chunks. Each next chunk starts two iterations after the previous start.
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
      /*NumThreads=*/1, /*TId=*/0, /*NumBlocks=*/1, /*BId=*/0,
      /*TeamThreads=*/1, /*BlockChunk=*/2, /*ThreadChunk=*/2,
      /*OneIterationPerThread=*/false);

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForMultipleThreadChunks) {
  static constexpr TypeParam NumIters = 3;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1};

  // The single thread executes all three one-iteration thread chunks within
  // the block chunk.
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
      /*NumThreads=*/1, /*TId=*/0, /*NumBlocks=*/1, /*BId=*/0,
      /*TeamThreads=*/1, /*BlockChunk=*/NumIters, /*ThreadChunk=*/1,
      /*OneIterationPerThread=*/false);

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForMultipleThreadChunksPerThread) {
  static constexpr TypeParam NumIters = 7;
  static constexpr uint32_t TeamThreads = 2;

  struct VisitState {
    std::array<int, NumIters> Out = {};
    uint32_t ThreadId = 0;
  } State;
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1, 1, 1};

  // Thread 0 visits [0, 1] and [4, 5]; thread 1 visits [2, 3] and the final
  // partial chunk [6].
  forEachTeamAndThread(
      /*NumTeams=*/1, TeamThreads, [&](uint32_t BlockId, uint32_t ThreadId) {
        State.ThreadId = ThreadId;
        auto Body = [](TypeParam I, void *Arg) {
          auto &State = *static_cast<VisitState *>(Arg);
          recordIterationVisit<TypeParam, NumIters>(I, &State.Out);
          EXPECT_EQ(State.ThreadId, (I / 2) % TeamThreads);
        };
        ompx::StaticLoopChunker<TypeParam>::DistributeFor(
            +Body, &State, NumIters, TeamThreads, ThreadId,
            /*NumBlocks=*/1, BlockId, TeamThreads, /*BlockChunk=*/NumIters,
            /*ThreadChunk=*/2, /*OneIterationPerThread=*/false);
      });

  EXPECT_EQ(State.Out, Expected);
}

} // namespace
