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
#include <limits>

#define ASSERT(Condition, Message)                                             \
  do {                                                                         \
    EXPECT_TRUE((Condition)) << (Message);                                     \
  } while (false)
#include "StaticLoopChunker.h"
#undef ASSERT

namespace {
// Invoke the callback for every team and thread, supplying their IDs.
template <typename Ty, typename Fn>
void forEachTeamAndThread(Ty NumTeams, Ty TeamThreads, const Fn &Callback) {
  for (Ty BlockId = 0; BlockId < NumTeams; ++BlockId)
    for (Ty ThreadId = 0; ThreadId < TeamThreads; ++ThreadId)
      Callback(BlockId, ThreadId);
}

template <typename Ty, Ty NumIters> void recordIterationVisit(Ty I, void *Arg) {
  ASSERT_NE(Arg, nullptr);
  ASSERT_GE(I, Ty{0});
  ASSERT_LT(I, NumIters);
  (*static_cast<std::array<int, NumIters> *>(Arg))[I]++;
}

template <typename Ty, Ty NumIters> void failUnexpectedIteration(Ty I, void *) {
  ASSERT_GE(I, Ty{0});
  ASSERT_LT(I, NumIters);
  ADD_FAILURE() << "Idle participant executed iteration " << I;
}

template <typename Ty> class WorkshareTest : public testing::Test {};
using IVTypes = testing::Types<uint32_t, int32_t, uint64_t, int64_t>;
TYPED_TEST_SUITE(WorkshareTest, IVTypes);

TYPED_TEST(WorkshareTest, DistributeForNoLoopNumThreads) {
  static constexpr TypeParam NumIters = 4;
  static constexpr TypeParam TeamThreads = 2;
  static constexpr TypeParam NumTeams = 2;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // The requested thread count exceeds the actual team size. The no-loop
  // schedule must use the actual size when calculating each team's offset.
  forEachTeamAndThread(
      NumTeams, TeamThreads, [&](TypeParam BlockId, TypeParam ThreadId) {
        ompx::StaticLoopChunker<TypeParam>::DistributeFor(
            recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
            /*NumThreads=*/256, ThreadId, NumTeams, BlockId, TeamThreads,
            /*BlockChunk=*/0, /*ThreadChunk=*/0,
            /*OneIterationPerThread=*/true);
      });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForLoopNumThreads) {
  static constexpr TypeParam NumIters = 11;
  static constexpr TypeParam RequestedThreads = 2;
  static constexpr TypeParam TeamThreads = 4;
  static constexpr TypeParam NumTeams = 2;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1, 1,
                                                         1, 1, 1, 1, 1};

  // Simulate num_threads reducing participation below the actual block size.
  // A regular loop must use the requested count for both team offsets and
  // iteration strides, including when the final round is only partially full.
  forEachTeamAndThread(
      NumTeams, RequestedThreads, [&](TypeParam BlockId, TypeParam ThreadId) {
        ompx::StaticLoopChunker<TypeParam>::DistributeFor(
            recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
            RequestedThreads, ThreadId, NumTeams, BlockId, TeamThreads,
            /*BlockChunk=*/0, /*ThreadChunk=*/0,
            /*OneIterationPerThread=*/false);
      });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForThreadChunkOffset) {
  static constexpr TypeParam NumIters = 4;
  static constexpr TypeParam TeamThreads = 2;
  static constexpr TypeParam NumTeams = 1;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // One block chunk with one two-iteration chunk per thread isolates the
  // starting offset: thread 0 visits [0, 1], and thread 1 visits [2, 3].
  forEachTeamAndThread(
      NumTeams, TeamThreads, [&](TypeParam BlockId, TypeParam ThreadId) {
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
  static constexpr TypeParam TeamThreads = 2;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // For must provide enough space in the block chunk for both thread chunks.
  forEachTeamAndThread(
      /*NumTeams=*/TypeParam{1}, TeamThreads,
      [&](TypeParam, TypeParam ThreadId) {
        ompx::StaticLoopChunker<TypeParam>::For(
            recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
            TeamThreads, ThreadId, /*ThreadChunk=*/2,
            /*OneIterationPerThread=*/false);
      });

  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeBlockChunk) {
  static constexpr TypeParam NumIters = 4;
  static constexpr TypeParam NumTeams = 2;

  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1};

  // Each team's single thread executes its entire two-iteration block chunk:
  // team 0 visits [0, 1], and team 1 visits [2, 3].
  forEachTeamAndThread(NumTeams, /*TeamThreads=*/TypeParam{1},
                       [&](TypeParam BlockId, TypeParam) {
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

TYPED_TEST(WorkshareTest, DistributeForThreadStrideBeyondLoop) {
  static constexpr TypeParam NumIters = 5;
  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1};

  // The thread stride is six, beyond the loop end, but thread 0 must still
  // visit successive block chunks starting at 0, 2, and 4.
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
      /*NumThreads=*/3, /*TId=*/0, /*NumBlocks=*/1, /*BId=*/0,
      /*TeamThreads=*/3, /*BlockChunk=*/2, /*ThreadChunk=*/2,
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
  static constexpr TypeParam TeamThreads = 2;

  struct VisitState {
    std::array<int, NumIters> Out = {};
    TypeParam ThreadId = 0;
  } State;
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1, 1, 1, 1, 1};

  // Thread 0 visits [0, 1] and [4, 5]; thread 1 visits [2, 3] and the final
  // partial chunk [6].
  forEachTeamAndThread(
      /*NumTeams=*/TypeParam{1}, TeamThreads,
      [&](TypeParam BlockId, TypeParam ThreadId) {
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

TYPED_TEST(WorkshareTest, ForLargeChunkFirstThread) {
  static constexpr TypeParam NumIters = 1;
  static constexpr TypeParam Chunk =
      std::numeric_limits<TypeParam>::max() / 2 + 1;
  std::array<int, NumIters> Out = {};

  // The first chunk covers the entire iteration space.
  ompx::StaticLoopChunker<TypeParam>::For(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters,
      /*NumThreads=*/2, /*TId=*/0, Chunk, /*OneIterationPerThread=*/false);
  EXPECT_EQ(Out[0], 1);
}

TYPED_TEST(WorkshareTest, ForLargeChunkIdleThread) {
  static constexpr TypeParam NumIters = 1;
  static constexpr TypeParam Chunk =
      std::numeric_limits<TypeParam>::max() / 2 + 1;

  // Thread 0 owns the only iteration, leaving thread 2 idle.
  ompx::StaticLoopChunker<TypeParam>::For(
      failUnexpectedIteration<TypeParam, NumIters>, nullptr, NumIters,
      /*NumThreads=*/3, /*TId=*/2, Chunk, /*OneIterationPerThread=*/false);
}

TYPED_TEST(WorkshareTest, DistributeLargeChunkIdleBlock) {
  static constexpr TypeParam NumIters = 1;
  static constexpr TypeParam Chunk =
      std::numeric_limits<TypeParam>::max() / 2 + 1;

  // Block 0 owns the only iteration, leaving block 2 idle.
  ompx::StaticLoopChunker<TypeParam>::Distribute(
      failUnexpectedIteration<TypeParam, NumIters>, nullptr, NumIters,
      /*NumBlocks=*/3, /*BId=*/2, Chunk, /*OneIterationPerThread=*/false);
}

TYPED_TEST(WorkshareTest, DistributeForThreadChunkLargerThanBlock) {
  static constexpr TypeParam TeamThreads = 2;
  static constexpr TypeParam NumIters = 3;
  static constexpr TypeParam Chunk =
      std::numeric_limits<TypeParam>::max() / 2 + 2;
  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 1};

  // Thread 0 should visit each iteration in the block exactly once.
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters, TeamThreads,
      /*TId=*/0, /*NumBlocks=*/1, /*BId=*/0, TeamThreads,
      /*BlockChunk=*/NumIters, Chunk,
      /*OneIterationPerThread=*/false);
  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeManyBlocksFirstChunk) {
  static constexpr TypeParam NumIters = 3;
  static constexpr TypeParam Blocks =
      std::numeric_limits<TypeParam>::max() / 2 + 2;
  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {1, 1, 0};

  // Block 0 owns the first two iterations. Block 1 owns the last.
  ompx::StaticLoopChunker<TypeParam>::Distribute(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters, Blocks,
      /*BId=*/0, /*BlockChunk=*/2, /*OneIterationPerThread=*/false);
  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, ForFinalIterationAtCounterLimit) {
  static constexpr TypeParam NumIters = std::numeric_limits<TypeParam>::max();
  unsigned Visits = 0;
  auto Body = [](TypeParam I, void *Arg) {
    EXPECT_EQ(I, NumIters - 1);
    ++*static_cast<unsigned *>(Arg);
  };

  // The final thread visits the last iteration, then advances to the largest
  // representable exclusive end without overflowing.
  ompx::StaticLoopChunker<TypeParam>::For(
      +Body, &Visits, NumIters, /*NumThreads=*/NumIters, /*TId=*/NumIters - 1,
      /*ThreadChunk=*/1, /*OneIterationPerThread=*/false);
  EXPECT_EQ(Visits, 1u);
}

TYPED_TEST(WorkshareTest, DistributeMaxBlocksUnitChunk) {
  static constexpr TypeParam NumIters = 2;
  static constexpr TypeParam Blocks = std::numeric_limits<TypeParam>::max();
  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {0, 1};

  // With one iteration per chunk, block 1 owns only iteration 1.
  ompx::StaticLoopChunker<TypeParam>::Distribute(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters, Blocks,
      /*BId=*/1, /*BlockChunk=*/1, /*OneIterationPerThread=*/false);
  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeManyBlocksSecondChunk) {
  static constexpr TypeParam NumIters = 4;
  static constexpr TypeParam Blocks = std::numeric_limits<TypeParam>::max() / 2;
  std::array<int, NumIters> Out = {};
  static constexpr std::array<int, NumIters> Expected = {0, 0, 1, 1};

  // Block 1 owns only the second pair of iterations.
  ompx::StaticLoopChunker<TypeParam>::Distribute(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters, Blocks,
      /*BId=*/1, /*BlockChunk=*/2, /*OneIterationPerThread=*/false);
  EXPECT_EQ(Out, Expected);
}

TYPED_TEST(WorkshareTest, DistributeForNoLoopManyBlocks) {
  static constexpr TypeParam TeamThreads = 2;
  static constexpr TypeParam NumIters = 1;
  static constexpr TypeParam Blocks =
      std::numeric_limits<TypeParam>::max() / 2 + 1;
  std::array<int, NumIters> Out = {};

  // Thread 0 of block 0 owns the only iteration in the no-loop schedule.
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      recordIterationVisit<TypeParam, NumIters>, &Out, NumIters, TeamThreads,
      /*TId=*/0, Blocks, /*BId=*/0, TeamThreads,
      /*BlockChunk=*/0, /*ThreadChunk=*/0, /*OneIterationPerThread=*/true);
  EXPECT_EQ(Out[0], 1);
}

TYPED_TEST(WorkshareTest, DistributeForNoChunkLargeBlockId) {
  static constexpr TypeParam TeamThreads = 3;
  static constexpr TypeParam NumIters = 1;
  static constexpr TypeParam BlockId =
      std::numeric_limits<TypeParam>::max() / TeamThreads;

  // Select the first thread whose starting index exceeds the counter range.
  static constexpr TypeParam ThreadId =
      std::numeric_limits<TypeParam>::max() % TeamThreads + 1;
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      failUnexpectedIteration<TypeParam, NumIters>, nullptr, NumIters,
      TeamThreads, ThreadId, /*NumBlocks=*/BlockId + 1, BlockId, TeamThreads,
      /*BlockChunk=*/0, /*ThreadChunk=*/0,
      /*OneIterationPerThread=*/false);
}

TYPED_TEST(WorkshareTest, DistributeForLargeChunksIdleThread) {
  static constexpr TypeParam TeamThreads = 2;
  static constexpr TypeParam NumIters = 1;
  static constexpr TypeParam Half =
      std::numeric_limits<TypeParam>::max() / 2 + 1;

  // The only iteration belongs to block 0, so thread 1 of block 1 is idle.
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      failUnexpectedIteration<TypeParam, NumIters>, nullptr, NumIters,
      TeamThreads, /*TId=*/1, /*NumBlocks=*/2, /*BId=*/1, TeamThreads,
      /*BlockChunk=*/Half + 1, /*ThreadChunk=*/Half - 1,
      /*OneIterationPerThread=*/false);
}

TYPED_TEST(WorkshareTest, DistributeForManyThreadsPartialLastBlock) {
  static constexpr TypeParam Half =
      std::numeric_limits<TypeParam>::max() / 2 + 1;
  static constexpr TypeParam NumIters = Half + 2;
  static constexpr TypeParam TeamThreads = Half - 1;
  static constexpr TypeParam BlockChunk = Half + 1;
  unsigned Visits = 0;

  // Block 1 has just one iteration left, assigned to thread 0.
  auto Body = [](TypeParam I, void *Arg) {
    EXPECT_EQ(I, BlockChunk);
    ++*static_cast<unsigned *>(Arg);
  };
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      +Body, &Visits, NumIters, TeamThreads, /*TId=*/0,
      /*NumBlocks=*/2, /*BId=*/1, TeamThreads, BlockChunk,
      /*ThreadChunk=*/1, /*OneIterationPerThread=*/false);
  EXPECT_EQ(Visits, 1u);
}

TYPED_TEST(WorkshareTest, DistributeForLargeChunksIdleThreadInPartialBlock) {
  static constexpr TypeParam TeamThreads = 2;
  static constexpr TypeParam Half =
      std::numeric_limits<TypeParam>::max() / 2 + 1;
  static constexpr TypeParam NumIters = std::numeric_limits<TypeParam>::max();

  // Block 1 starts within the loop, and thread 1's offset fits within the
  // block chunk. Their combined start is beyond the iteration space.
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      failUnexpectedIteration<TypeParam, NumIters>, nullptr, NumIters,
      TeamThreads, /*TId=*/1, /*NumBlocks=*/2, /*BId=*/1, TeamThreads,
      /*BlockChunk=*/Half + 1, /*ThreadChunk=*/Half - 1,
      /*OneIterationPerThread=*/false);
}

TYPED_TEST(WorkshareTest, DistributeForManyThreadsTwoIterationsInLastBlock) {
  static constexpr TypeParam Half =
      std::numeric_limits<TypeParam>::max() / 2 + 1;
  static constexpr TypeParam NumIters = Half + 3;
  static constexpr TypeParam TeamThreads = Half - 1;
  static constexpr TypeParam BlockChunk = Half + 1;
  unsigned Visits = 0;

  // The last block has two iterations, owned by threads 0 and 1. Thread 0
  // finishes its chunk before the loop end, but its next chunk is out of range.
  auto Body = [](TypeParam I, void *Arg) {
    EXPECT_EQ(I, BlockChunk);
    ++*static_cast<unsigned *>(Arg);
  };
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      +Body, &Visits, NumIters, TeamThreads, /*TId=*/0,
      /*NumBlocks=*/2, /*BId=*/1, TeamThreads, BlockChunk,
      /*ThreadChunk=*/1, /*OneIterationPerThread=*/false);
  EXPECT_EQ(Visits, 1u);
}

TYPED_TEST(WorkshareTest, DistributeForEmptyIterationSpace) {
  static constexpr TypeParam TeamThreads = 2;
  static constexpr TypeParam NumIters = 0;
  // Neither the unchunked nor the chunked path should execute the body.
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      failUnexpectedIteration<TypeParam, NumIters>, nullptr, NumIters,
      TeamThreads, /*TId=*/0, /*NumBlocks=*/1, /*BId=*/0, TeamThreads,
      /*BlockChunk=*/0, /*ThreadChunk=*/0,
      /*OneIterationPerThread=*/false);
  ompx::StaticLoopChunker<TypeParam>::DistributeFor(
      failUnexpectedIteration<TypeParam, NumIters>, nullptr, NumIters,
      TeamThreads, /*TId=*/0, /*NumBlocks=*/1, /*BId=*/0, TeamThreads,
      /*BlockChunk=*/4, /*ThreadChunk=*/2,
      /*OneIterationPerThread=*/false);
}

} // namespace
