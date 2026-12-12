#include "llvm/Transforms/Utils/CodeLayout.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

using namespace llvm;
using namespace llvm::codelayout;
using testing::ElementsAreArray;

namespace {
TEST(CodeLayout, ThreeFunctions) {
  // Place the most likely successor (2) first.
  {
    const uint64_t Counts[3] = {140, 40, 140};
    const std::vector<uint64_t> Sizes(std::size(Counts), 9);
    const EdgeCount Edges[] = {{0, 1, 40}, {0, 2, 100}, {1, 2, 40}};
    const std::vector<uint64_t> CallOffsets(std::size(Edges), 5);
    auto Order = computeCacheDirectedLayout(Sizes, Counts, Edges, CallOffsets);
    EXPECT_THAT(Order, ElementsAreArray({0, 2, 1}));
  }

  // Prefer fallthroughs even in the presence of a heavy successor.
  {
    const uint64_t Counts[3] = {180, 80, 180};
    const std::vector<uint64_t> Sizes(std::size(Counts), 9);
    const EdgeCount Edges[] = {{0, 1, 80}, {0, 2, 100}, {1, 2, 80}};
    const uint64_t CallOffsets[] = {9, 5, 9};
    auto Order = computeCacheDirectedLayout(Sizes, Counts, Edges, CallOffsets);
    EXPECT_THAT(Order, ElementsAreArray({0, 1, 2}));
  }
}

TEST(CodeLayout, HotChain) {
  // Place the hot chain (0,3,4,2) continuously.
  {
    const uint64_t Counts[5] = {22, 7, 22, 15, 46};
    const std::vector<uint64_t> Sizes(std::size(Counts), 9);
    const EdgeCount Edges[] = {{0, 1, 7},  {1, 2, 7},  {0, 3, 15},
                               {3, 4, 15}, {4, 4, 31}, {4, 2, 15}};
    const std::vector<uint64_t> CallOffsets(std::size(Edges), 5);
    auto Order = computeCacheDirectedLayout(Sizes, Counts, Edges, CallOffsets);
    EXPECT_THAT(Order, ElementsAreArray({0, 3, 4, 2, 1}));

    // -cdsort-max-chain-size disables forming a larger chain and therefore may
    // change the result.
    CDSortConfig Config;
    Config.MaxChainSize = 3;
    Order =
        computeCacheDirectedLayout(Config, Sizes, Counts, Edges, CallOffsets);
    EXPECT_THAT(Order, ElementsAreArray({0, 3, 4, 1, 2}));
  }
}

TEST(CodeLayout, BreakLoop) {
  // There are two loops (1,2,3) and (1,2,4). It is beneficial to place 4
  // elsewhere.
  const uint64_t Counts[6] = {177, 371, 196, 124, 70, 177};
  std::vector<uint64_t> Sizes(std::size(Counts), 9);
  const EdgeCount Edges[] = {{0, 1, 177}, {1, 2, 196}, {2, 3, 124}, {3, 1, 124},
                             {1, 5, 177}, {2, 4, 79},  {4, 1, 70}};
  const std::vector<uint64_t> CallOffsets(std::size(Edges), 5);
  auto Order = computeCacheDirectedLayout(Sizes, Counts, Edges, CallOffsets);
  EXPECT_THAT(Order, ElementsAreArray({4, 0, 1, 2, 3, 5}));

  // When node 0 is larger, it is beneficial to move node 4 closer to the
  // (1,2,3) loop.
  Sizes[0] = 18;
  Order = computeCacheDirectedLayout(Sizes, Counts, Edges, CallOffsets);
  EXPECT_THAT(Order, ElementsAreArray({0, 4, 1, 2, 3, 5}));
}

static std::vector<uint64_t> runHubHeavyGraph(size_t NumNodes, size_t NumEdges,
                                              uint64_t Seed) {
  auto Next = [&Seed]() {
    Seed ^= Seed << 13;
    Seed ^= Seed >> 7;
    Seed ^= Seed << 17;
    return Seed;
  };
  std::vector<uint64_t> Sizes(NumNodes);
  for (uint64_t &Size : Sizes)
    Size = 16 + (Next() % 512);
  std::vector<uint64_t> Counts(NumNodes, 0);
  std::vector<EdgeCount> Edges;
  std::vector<uint64_t> CallOffsets;
  Edges.reserve(NumEdges);
  CallOffsets.reserve(NumEdges);
  const size_t NumHubs = std::min<size_t>(8, NumNodes);
  for (size_t I = 0; I < NumEdges; ++I) {
    uint64_t Src = Next() % NumNodes;
    uint64_t Dst = (Next() % 10) < 6 ? (Next() % NumHubs) : (Next() % NumNodes);
    uint64_t Weight = (Next() % 25) == 0 ? 0 : 1 + (Next() % 200);
    uint64_t Offset = Next() % Sizes[Src];
    Edges.push_back({Src, Dst, Weight});
    CallOffsets.push_back(Offset);
    if (Src != Dst)
      Counts[Dst] += Weight;
  }
  return computeCacheDirectedLayout(Sizes, Counts, Edges, CallOffsets);
}

TEST(CodeLayout, HubHeavyOrder) {
  // Deterministic hub-heavy call graph with multi-edges, self-edges, and
  // zero-weight edges. Pinned against the reference order to catch regressions
  // in priority-queue tie-breaking, cached offsets, and edge merging.
  auto Order = runHubHeavyGraph(64, 320, 0x9E3779B97F4A7C15ULL);
  EXPECT_THAT(Order, ElementsAreArray(
                         {45, 25, 37, 56, 63, 24, 43, 7,  53, 29, 10, 14, 49,
                          52, 1,  22, 13, 61, 9,  26, 33, 57, 23, 2,  32, 27,
                          8,  28, 55, 0,  40, 4,  41, 11, 34, 3,  59, 42, 50,
                          39, 31, 18, 48, 20, 19, 5,  38, 36, 21, 51, 16, 58,
                          44, 35, 6,  17, 62, 47, 15, 54, 12, 60, 30, 46}));
}

TEST(CodeLayout, HubHeavyLargeCompaction) {
  // Large enough to exercise high-degree edge merging and priority-queue
  // compaction while checking exact order preservation.
  constexpr size_t NumNodes = 600;
  auto Order = runHubHeavyGraph(NumNodes, 4500, 0xD1B54A32D192ED03ULL);
  ASSERT_EQ(Order.size(), NumNodes);

  std::vector<uint64_t> Sorted = Order;
  std::sort(Sorted.begin(), Sorted.end());
  std::vector<uint64_t> Expected(NumNodes);
  std::iota(Expected.begin(), Expected.end(), 0);
  EXPECT_EQ(Sorted, Expected);

  uint64_t Hash = 14695981039346656037ULL;
  for (uint64_t Idx : Order) {
    Hash ^= Idx;
    Hash *= 1099511628211ULL;
  }
  EXPECT_EQ(Hash, 0x9d43f9e0075815c3ULL);
  EXPECT_THAT(ArrayRef<uint64_t>(Order).take_front(16),
              ElementsAreArray({440, 443, 551, 427, 75, 564, 431, 503, 598, 338,
                                25, 184, 285, 330, 482, 450}));
  EXPECT_THAT(ArrayRef<uint64_t>(Order).take_back(16),
              ElementsAreArray({254, 166, 415, 384, 107, 295, 224, 442, 497,
                                351, 164, 94, 305, 240, 135, 435}));
}
} // namespace
