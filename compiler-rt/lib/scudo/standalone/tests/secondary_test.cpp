//===-- secondary_test.cpp --------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "memtag.h"
#include "tests/scudo_unit_test.h"

#include "allocator_config.h"
#include "allocator_config_wrapper.h"
#include "secondary.h"

#include <string.h>

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

// Get this once to use through-out the tests.
const scudo::uptr PageSize = scudo::getPageSizeCached();

template <typename Config> static scudo::Options getOptionsForConfig() {
  if (!scudo::systemSupportsMemoryTagging())
    return {};
  scudo::AtomicOptions AO;
  AO.set(scudo::OptionBit::UseMemoryTagging);
  return AO.load();
}

template <class Config> struct AllocatorInfoType {
  std::unique_ptr<scudo::MapAllocator<scudo::SecondaryConfig<Config>>>
      Allocator;
  scudo::GlobalStats GlobalStats;
  scudo::Options Options;

  AllocatorInfoType(scudo::s32 ReleaseToOsInterval) {
    using SecondaryT = scudo::MapAllocator<scudo::SecondaryConfig<Config>>;
    Options = getOptionsForConfig<scudo::SecondaryConfig<Config>>();
    GlobalStats.init();
    Allocator.reset(new SecondaryT);
    Allocator->init(&GlobalStats, ReleaseToOsInterval);
  }

  AllocatorInfoType() : AllocatorInfoType(-1) {}

  ~AllocatorInfoType() {
    if (Allocator == nullptr) {
      return;
    }

    if (TEST_HAS_FAILURE) {
      // Print all of the stats if the test fails.
      scudo::ScopedString Str;
      Allocator->getStats(&Str);
      Str.output();
    }

    Allocator->unmapTestOnly();
  }
};

struct TestNoCacheConfig {
  static const bool MaySupportMemoryTagging = false;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename Config> using SecondaryT = scudo::MapAllocator<Config>;

  struct Secondary {
    template <typename Config>
    using CacheT = scudo::MapAllocatorNoCache<Config>;
  };
};

struct TestNoCacheNoGuardPageConfig {
  static const bool MaySupportMemoryTagging = false;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename Config> using SecondaryT = scudo::MapAllocator<Config>;

  struct Secondary {
    template <typename Config>
    using CacheT = scudo::MapAllocatorNoCache<Config>;
    static const bool EnableGuardPages = false;
  };
};

struct TestCacheConfig {
  static const bool MaySupportMemoryTagging = false;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename> using SecondaryT = void;

  struct Secondary {
    struct Cache {
      static const scudo::u32 EntriesArraySize = 128U;
      static const scudo::u32 QuarantineSize = 0U;
      static const scudo::u32 DefaultMaxEntriesCount = 64U;
      static const scudo::uptr DefaultMaxEntrySize = 1UL << 20;
      static const scudo::s32 MinReleaseToOsIntervalMs = INT32_MIN;
      static const scudo::s32 MaxReleaseToOsIntervalMs = INT32_MAX;
    };

    template <typename Config> using CacheT = scudo::MapAllocatorCache<Config>;
  };
};

struct TestCacheNoGuardPageConfig {
  static const bool MaySupportMemoryTagging = false;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename> using SecondaryT = void;

  struct Secondary {
    struct Cache {
      static const scudo::u32 EntriesArraySize = 128U;
      static const scudo::u32 QuarantineSize = 0U;
      static const scudo::u32 DefaultMaxEntriesCount = 64U;
      static const scudo::uptr DefaultMaxEntrySize = 1UL << 20;
      static const scudo::s32 MinReleaseToOsIntervalMs = INT32_MIN;
      static const scudo::s32 MaxReleaseToOsIntervalMs = INT32_MAX;
    };

    template <typename Config> using CacheT = scudo::MapAllocatorCache<Config>;
    static const bool EnableGuardPages = false;
  };
};

template <typename Config> static void testBasic() {
  AllocatorInfoType<Config> Info;

  const scudo::uptr Size = 1U << 16;
  void *P = Info.Allocator->allocate(Info.Options, Size);
  EXPECT_NE(P, nullptr);
  memset(P, 'A', Size);
  EXPECT_GE(Info.Allocator->getBlockSize(P), Size);
  Info.Allocator->deallocate(Info.Options, P, false);

  // If the Secondary can't cache that pointer, it will be unmapped.
  if (!Info.Allocator->canCache(Size)) {
    SCUDO_EXPECT_DEATH(
        {
          // Repeat few time to avoid missing crash if it's mmaped by unrelated
          // code.
          for (int i = 0; i < 10; ++i) {
            P = Info.Allocator->allocate(Info.Options, Size);
            Info.Allocator->deallocate(Info.Options, P, false);
            memset(P, 'A', Size);
          }
        },
        "");
  }

  const scudo::uptr Align = 1U << 16;
  P = Info.Allocator->allocate(Info.Options, Size + Align, Align);
  EXPECT_NE(P, nullptr);
  void *AlignedP = reinterpret_cast<void *>(
      scudo::roundUp(reinterpret_cast<scudo::uptr>(P), Align));
  memset(AlignedP, 'A', Size);
  Info.Allocator->deallocate(Info.Options, P, false);

  std::vector<void *> V;
  for (scudo::uptr I = 0; I < 32U; I++)
    V.push_back(Info.Allocator->allocate(Info.Options, Size));
  std::shuffle(V.begin(), V.end(), std::mt19937(std::random_device()()));
  while (!V.empty()) {
    Info.Allocator->deallocate(Info.Options, V.back(), false);
    V.pop_back();
  }
}

TEST(ScudoSecondaryTest, Basic) {
  testBasic<TestNoCacheConfig>();
  testBasic<TestNoCacheNoGuardPageConfig>();
  testBasic<TestCacheConfig>();
  testBasic<TestCacheNoGuardPageConfig>();
  testBasic<scudo::DefaultConfig>();
}

template <typename Config> static void testMteCacheRemapping() {
  using ConfigWrapper = scudo::SecondaryConfig<Config>;
  AllocatorInfoType<Config> Info;

  if (!scudo::useMemoryTagging<ConfigWrapper>(Info.Options) ||
      !Info.Allocator->canCache(1U << 16)) {
    TEST_SKIP("Memory tagging is not supported or can't cache");
  }

  const scudo::uptr PageSize = scudo::getPageSizeCached();
  const scudo::uptr LargeSize = 64 * 1024;
  // SmallSize must be at least 52KB to ensure it stays within the
  // 16KB (4 pages) cache fragmentation limit for reuse.
  const scudo::uptr SmallSize = 52 * 1024;

  // 1. Initial Allocation (64KB, page-aligned)
  void *P1 = Info.Allocator->allocate(Info.Options, LargeSize, PageSize);
  EXPECT_NE(P1, nullptr);
  memset(P1, 'A', LargeSize);
  const scudo::uptr AllocPos1 = reinterpret_cast<scudo::uptr>(P1);
  const scudo::uptr CommitBase1 =
      scudo::LargeBlock::getHeader<ConfigWrapper>(P1)->CommitBase;

  // Free P1 to cache it
  Info.Allocator->deallocate(Info.Options, P1, false);

  // 2. Reuse cached block for smaller allocation (52KB) -> Shift Forwards
  void *P2 = Info.Allocator->allocate(Info.Options, SmallSize, PageSize);
  EXPECT_NE(P2, nullptr);
  memset(P2, 'A', SmallSize);
  const scudo::uptr AllocPos2 = reinterpret_cast<scudo::uptr>(P2);
  const scudo::uptr CommitBase2 =
      scudo::LargeBlock::getHeader<ConfigWrapper>(P2)->CommitBase;

  // Verify that P2 reused P1's block
  EXPECT_EQ(CommitBase1, CommitBase2);

  // Since SmallSize < LargeSize, AllocPos2 must shift forwards (right)
  EXPECT_GT(AllocPos2, AllocPos1);

  // Verify MTE is disabled on the old header page
  {
    // P1 is AllocPos - 16. We add 16 (Chunk::getHeaderSize()) to get AllocPos,
    // and subtract PageSize to target the start of the old header page.
    const scudo::uptr OldHeaderPage = scudo::untagPointer(AllocPos1) +
                                      scudo::Chunk::getHeaderSize() - PageSize;
    *reinterpret_cast<volatile char *>(OldHeaderPage) = 'X';
    EXPECT_EQ(*reinterpret_cast<volatile char *>(OldHeaderPage), 'X');
  }

  // Free P2 to cache it again (now cached with P2's smaller layout)
  Info.Allocator->deallocate(Info.Options, P2, false);

  // 3. Reuse cached block for larger allocation (64KB) -> Shift Backwards
  void *P3 = Info.Allocator->allocate(Info.Options, LargeSize, PageSize);
  EXPECT_NE(P3, nullptr);
  memset(P3, 'A', LargeSize);
  const scudo::uptr AllocPos3 = reinterpret_cast<scudo::uptr>(P3);
  const scudo::uptr CommitBase3 =
      scudo::LargeBlock::getHeader<ConfigWrapper>(P3)->CommitBase;

  // Verify that P3 reused the same block
  EXPECT_EQ(CommitBase1, CommitBase3);

  // Since we went back to LargeSize, AllocPos3 must shift backwards (left)
  EXPECT_LT(AllocPos3, AllocPos2);

  // Verify MTE is disabled on the old header page of P2
  {
    // P2 is AllocPos - 16. We add 16 (Chunk::getHeaderSize()) to get AllocPos,
    // and subtract PageSize to target the start of the old header page of P2.
    const scudo::uptr OldHeaderPageB = scudo::untagPointer(AllocPos2) +
                                       scudo::Chunk::getHeaderSize() - PageSize;
    *reinterpret_cast<volatile char *>(OldHeaderPageB) = 'Y';
    EXPECT_EQ(*reinterpret_cast<volatile char *>(OldHeaderPageB), 'Y');
  }

  Info.Allocator->deallocate(Info.Options, P3, false);
}

TEST(ScudoSecondaryTest, MteCacheRemapping) {
  testMteCacheRemapping<scudo::DefaultConfig>();
}

// This exercises a variety of combinations of size and alignment for the
// MapAllocator. The size computation done here mimic the ones done by the
// combined allocator.
template <typename Config> void testAllocatorCombinations() {
  AllocatorInfoType<Config> Info;

  constexpr scudo::uptr MinAlign = FIRST_32_SECOND_64(8, 16);
  constexpr scudo::uptr HeaderSize = scudo::roundUp(8, MinAlign);
  for (scudo::uptr SizeLog = 0; SizeLog <= 20; SizeLog++) {
    for (scudo::uptr AlignLog = FIRST_32_SECOND_64(3, 4); AlignLog <= 16;
         AlignLog++) {
      const scudo::uptr Align = 1U << AlignLog;
      for (scudo::sptr Delta = -128; Delta <= 128; Delta += 8) {
        if ((1LL << SizeLog) + Delta <= 0)
          continue;
        const scudo::uptr UserSize = scudo::roundUp(
            static_cast<scudo::uptr>((1LL << SizeLog) + Delta), MinAlign);
        const scudo::uptr Size =
            HeaderSize + UserSize + (Align > MinAlign ? Align - HeaderSize : 0);
        void *P = Info.Allocator->allocate(Info.Options, Size, Align);
        EXPECT_NE(P, nullptr);
        void *AlignedP = reinterpret_cast<void *>(
            scudo::roundUp(reinterpret_cast<scudo::uptr>(P), Align));
        memset(AlignedP, 0xff, UserSize);
        Info.Allocator->deallocate(Info.Options, P, false);
      }
    }
  }
}

TEST(ScudoSecondaryTest, AllocatorCombinations) {
  testAllocatorCombinations<TestNoCacheConfig>();
  testAllocatorCombinations<TestNoCacheNoGuardPageConfig>();
}

template <typename Config> void testAllocatorIterate() {
  AllocatorInfoType<Config> Info;

  std::vector<void *> V;
  for (scudo::uptr I = 0; I < 32U; I++)
    V.push_back(Info.Allocator->allocate(
        Info.Options,
        (static_cast<scudo::uptr>(std::rand()) % 16U) * PageSize));
  auto Lambda = [&V](scudo::uptr Block) {
    EXPECT_NE(std::find(V.begin(), V.end(), reinterpret_cast<void *>(Block)),
              V.end());
  };
  Info.Allocator->disable();
  Info.Allocator->iterateOverBlocks(Lambda);
  Info.Allocator->enable();
  while (!V.empty()) {
    Info.Allocator->deallocate(Info.Options, V.back(), false);
    V.pop_back();
  }
}

TEST(ScudoSecondaryTest, AllocatorIterate) {
  testAllocatorIterate<TestNoCacheConfig>();
  testAllocatorIterate<TestNoCacheNoGuardPageConfig>();
}

template <typename Config> static void testHeaderCorruption() {
  using ConfigWrapper = scudo::SecondaryConfig<Config>;
  AllocatorInfoType<Config> Info;

  const scudo::uptr Size = 1U << 16;
  void *P = Info.Allocator->allocate(Info.Options, Size);
  ASSERT_NE(P, nullptr);
  void *Q = Info.Allocator->allocate(Info.Options, Size);
  ASSERT_NE(Q, nullptr);
  scudo::LargeBlock::Header *H = scudo::LargeBlock::getHeader<ConfigWrapper>(P);
  scudo::LargeBlock::Header *HQ =
      scudo::LargeBlock::getHeader<ConfigWrapper>(Q);

  // The fields that decide what gets cached or unmapped, and where the block
  // ends, are verified before they are used.
  H->CommitBase -= PageSize;
  SCUDO_EXPECT_DEATH(Info.Allocator->deallocate(Info.Options, P, false),
                     "corrupted secondary header");
  SCUDO_EXPECT_DEATH(Info.Allocator->getBlockSize(P),
                     "corrupted secondary header");
  H->CommitBase += PageSize;

  H->CommitSize += PageSize;
  SCUDO_EXPECT_DEATH(Info.Allocator->deallocate(Info.Options, P, false),
                     "corrupted secondary header");
  SCUDO_EXPECT_DEATH(Info.Allocator->getBlockSize(P),
                     "corrupted secondary header");
  H->CommitSize -= PageSize;

  scudo::LargeBlock::Header Saved = *H;
  H->MemMap = HQ->MemMap;
  SCUDO_EXPECT_DEATH(Info.Allocator->deallocate(Info.Options, P, false),
                     "corrupted secondary header");
  *H = Saved;

  // A valid header is only valid at its own address.
  Saved = *HQ;
  *HQ = *H;
  SCUDO_EXPECT_DEATH(Info.Allocator->deallocate(Info.Options, Q, false),
                     "corrupted secondary header");
  *HQ = Saved;

  EXPECT_GE(Info.Allocator->getBlockSize(P), Size);
  Info.Allocator->deallocate(Info.Options, Q, false);
  Info.Allocator->deallocate(Info.Options, P, false);
}

TEST(ScudoSecondaryDeathTest, HeaderCorruption) {
  testHeaderCorruption<TestNoCacheConfig>();
  testHeaderCorruption<TestCacheConfig>();
  testHeaderCorruption<scudo::DefaultConfig>();
}

template <typename Config> static void testHeaderCacheReuse() {
  using ConfigWrapper = scudo::SecondaryConfig<Config>;
  AllocatorInfoType<Config> Info;

  const scudo::uptr Size = 1U << 16;
  const scudo::uptr SmallSize = Size - 2 * PageSize;
  void *P = Info.Allocator->allocate(Info.Options, Size);
  ASSERT_NE(P, nullptr);
  const scudo::uptr CommitBase =
      scudo::LargeBlock::getHeader<ConfigWrapper>(P)->CommitBase;
  Info.Allocator->deallocate(Info.Options, P, false);

  // Q reuses the block, with its header further into it.
  void *Q = Info.Allocator->allocate(Info.Options, SmallSize);
  ASSERT_NE(Q, nullptr);
  scudo::LargeBlock::Header *HQ =
      scudo::LargeBlock::getHeader<ConfigWrapper>(Q);
  EXPECT_EQ(HQ->CommitBase, CommitBase);
  EXPECT_GT(reinterpret_cast<scudo::uptr>(Q), reinterpret_cast<scudo::uptr>(P));
  EXPECT_GE(Info.Allocator->getBlockSize(Q), SmallSize);
  Info.Allocator->deallocate(Info.Options, Q, false);

  // R reuses it again with its header back where the one of P was, which puts
  // the header of Q in the user data of R: its checksum was cleared.
  void *R = Info.Allocator->allocate(Info.Options, Size);
  ASSERT_EQ(R, P);
  EXPECT_GE(Info.Allocator->getBlockSize(R), Size);
  EXPECT_EQ(HQ->Checksum, 0U);
  Info.Allocator->deallocate(Info.Options, R, false);
}

TEST(ScudoSecondaryTest, HeaderCacheReuse) {
  testHeaderCacheReuse<TestCacheConfig>();
  testHeaderCacheReuse<TestCacheNoGuardPageConfig>();
}

template <typename Config> void testAllocatorWithReleaseThreadsRace() {
  AllocatorInfoType<Config> Info(/*ReleaseToOsInterval=*/0);

  std::mutex Mutex;
  std::condition_variable Cv;
  bool Ready = false;

  std::thread Threads[16];
  for (scudo::uptr I = 0; I < ARRAY_SIZE(Threads); I++)
    Threads[I] = std::thread([&Mutex, &Cv, &Ready, &Info]() {
      std::vector<void *> V;
      {
        std::unique_lock<std::mutex> Lock(Mutex);
        while (!Ready)
          Cv.wait(Lock);
      }
      for (scudo::uptr I = 0; I < 128U; I++) {
        // Deallocate 75% of the blocks.
        const bool Deallocate = (std::rand() & 3) != 0;
        void *P = Info.Allocator->allocate(
            Info.Options,
            (static_cast<scudo::uptr>(std::rand()) % 16U) * PageSize);
        if (Deallocate)
          Info.Allocator->deallocate(Info.Options, P, false);
        else
          V.push_back(P);
      }
      while (!V.empty()) {
        Info.Allocator->deallocate(Info.Options, V.back(), false);
        V.pop_back();
      }
    });

  {
    std::unique_lock<std::mutex> Lock(Mutex);
    Ready = true;
    Cv.notify_all();
  }
  for (auto &T : Threads)
    T.join();
}

TEST(ScudoSecondaryTest, AllocatorWithReleaseThreadsRace) {
  testAllocatorWithReleaseThreadsRace<TestNoCacheConfig>();
  testAllocatorWithReleaseThreadsRace<TestNoCacheNoGuardPageConfig>();
}

template <typename Config>
void testGetMappedSize(scudo::uptr Size, scudo::uptr *mapped,
                       scudo::uptr *guard_page_size) {
  AllocatorInfoType<Config> Info;

  scudo::uptr Stats[scudo::StatCount] = {};
  Info.GlobalStats.get(Stats);
  *mapped = Stats[scudo::StatMapped];
  Stats[scudo::StatMapped] = 0;

  // Make sure the allocation is aligned to a page boundary so that the checks
  // in the tests can avoid problems due to allocations having different
  // alignments.
  void *Ptr = Info.Allocator->allocate(Info.Options, Size, PageSize);
  EXPECT_NE(Ptr, nullptr);

  Info.GlobalStats.get(Stats);
  EXPECT_GE(Stats[scudo::StatMapped], *mapped);
  *mapped = Stats[scudo::StatMapped] - *mapped;

  Info.Allocator->deallocate(Info.Options, Ptr, false);

  // Cache is disabled therefore every deallocation is guaranteed to bypass the
  // cache and increment UncacheableUnmaps.
  scudo::ScopedString Str;
  Info.Allocator->getStats(&Str);
  EXPECT_NE(strstr(Str.data(), "Uncacheable unmaps: 1"), nullptr);

  *guard_page_size = Info.Allocator->getGuardPageSize();
}

TEST(ScudoSecondaryTest, VerifyGuardPageOption) {
  static scudo::uptr AllocSize = 1000 * PageSize;

  // Verify that a config with guard pages enabled:
  //  - Non-zero sized guard page
  //  - Mapped in at least the size of the allocation plus 2 * guard page size
  scudo::uptr guard_mapped = 0;
  scudo::uptr guard_page_size = 0;
  testGetMappedSize<TestNoCacheConfig>(AllocSize, &guard_mapped,
                                       &guard_page_size);
  EXPECT_GT(guard_page_size, 0U);
  EXPECT_GE(guard_mapped, AllocSize + 2 * guard_page_size);

  // Verify that a config with guard pages disabled:
  //  - Zero sized guard page
  //  - The total mapped in is greater than the allocation size
  scudo::uptr no_guard_mapped = 0;
  scudo::uptr no_guard_page_size = 0;
  testGetMappedSize<TestNoCacheNoGuardPageConfig>(AllocSize, &no_guard_mapped,
                                                  &no_guard_page_size);
  EXPECT_EQ(no_guard_page_size, 0U);
  EXPECT_GE(no_guard_mapped, AllocSize);

  // Verify that a guard page config mapped in at least twice the size of
  // their guard page when compared to a no guard page config.
  EXPECT_GE(guard_mapped, no_guard_mapped + guard_page_size * 2);
}

// Value written to cache entries that are unmapped.
static scudo::u32 UnmappedMarker = 0xDEADBEEF;

template <class Config> struct CacheInfoType {
  static void addMarkerToMapCallback(scudo::MemMapT &MemMap) {
    // When a cache entry is unmaped, don't unmap it write a special marker
    // to indicate the cache entry was released. The real unmap will happen
    // in the destructor. It is assumed that all of these maps will be in
    // the MemMaps vector.
    scudo::u32 *Ptr = reinterpret_cast<scudo::u32 *>(MemMap.getBase());
    *Ptr = UnmappedMarker;
  }

  using SecondaryConfig = scudo::SecondaryConfig<TestCacheConfig>;
  using CacheConfig = SecondaryConfig::CacheConfig;
  using CacheT = scudo::MapAllocatorCache<CacheConfig, addMarkerToMapCallback>;
  scudo::Options Options = getOptionsForConfig<SecondaryConfig>();
  std::unique_ptr<CacheT> Cache = std::make_unique<CacheT>();
  std::vector<scudo::MemMapT> MemMaps;
  // The current test allocation size is set to the maximum
  // cache entry size
  static constexpr scudo::uptr TestAllocSize =
      CacheConfig::getDefaultMaxEntrySize();

  CacheInfoType() { Cache->init(/*ReleaseToOsInterval=*/-1); }

  ~CacheInfoType() {
    if (Cache == nullptr) {
      return;
    }

    // Clean up MemMaps
    for (auto &MemMap : MemMaps)
      MemMap.unmap();
  }

  scudo::MemMapT allocate(scudo::uptr Size) {
    scudo::uptr MapSize = scudo::roundUp(Size, PageSize);
    scudo::ReservedMemoryT ReservedMemory;
    CHECK(ReservedMemory.create(0U, MapSize, nullptr, MAP_ALLOWNOMEM));

    scudo::MemMapT MemMap = ReservedMemory.dispatch(
        ReservedMemory.getBase(), ReservedMemory.getCapacity());
    MemMap.remap(MemMap.getBase(), MemMap.getCapacity(), "scudo:test",
                 MAP_RESIZABLE | MAP_ALLOWNOMEM);
    return MemMap;
  }

  void fillCacheWithSameSizeBlocks(scudo::uptr NumEntries, scudo::uptr Size) {
    for (scudo::uptr I = 0; I < NumEntries; I++) {
      MemMaps.emplace_back(allocate(Size));
      auto &MemMap = MemMaps[I];
      Cache->store(Options, MemMap.getBase(), MemMap.getCapacity(),
                   MemMap.getBase() + scudo::LargeBlock::getHeaderSize(),
                   MemMap, false);
    }
  }

  void storeMemMap(scudo::MemMapT &MemMap) {
    Cache->store(Options, MemMap.getBase(), MemMap.getCapacity(),
                 MemMap.getBase() + scudo::LargeBlock::getHeaderSize(), MemMap,
                 false);
  }

  void storeNewBlock(scudo::uptr Size) {
    MemMaps.emplace_back(allocate(Size));
    storeMemMap(MemMaps.back());
  }
};

TEST(ScudoSecondaryTest, AllocatorCacheEntryOrder) {
  CacheInfoType<TestCacheConfig> Info;
  using CacheConfig = CacheInfoType<TestCacheConfig>::CacheConfig;

  Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount,
                        CacheConfig::getEntriesArraySize());

  Info.fillCacheWithSameSizeBlocks(CacheConfig::getEntriesArraySize(),
                                   Info.TestAllocSize);

  // Retrieval order should be the inverse of insertion order
  for (scudo::uptr I = CacheConfig::getEntriesArraySize(); I > 0; I--) {
    scudo::uptr EntryHeaderPos;
    scudo::CachedBlock Entry = Info.Cache->retrieve(
        0, Info.TestAllocSize, PageSize, 0, EntryHeaderPos);
    EXPECT_EQ(Entry.MemMap.getBase(), Info.MemMaps[I - 1].getBase());
  }
}

TEST(ScudoSecondaryTest, AllocatorCachePartialChunkHeuristicRetrievalTest) {
  CacheInfoType<TestCacheConfig> Info;

  const scudo::uptr FragmentedPages =
      1 + scudo::CachedBlock::MaxReleasedCachePages;
  scudo::uptr EntryHeaderPos;
  scudo::CachedBlock Entry;
  scudo::MemMapT MemMap = Info.allocate(PageSize + FragmentedPages * PageSize);
  Info.Cache->store(Info.Options, MemMap.getBase(), MemMap.getCapacity(),
                    MemMap.getBase() + scudo::LargeBlock::getHeaderSize(),
                    MemMap, false);

  // FragmentedPages > MaxAllowedFragmentedPages so PageSize
  // cannot be retrieved from the cache
  Entry = Info.Cache->retrieve(/*MaxAllowedFragmentedPages=*/0, PageSize,
                               PageSize, 0, EntryHeaderPos);
  EXPECT_FALSE(Entry.isValid());

  // FragmentedPages == MaxAllowedFragmentedPages so PageSize
  // can be retrieved from the cache
  Entry = Info.Cache->retrieve(FragmentedPages, PageSize, PageSize, 0,
                               EntryHeaderPos);
  EXPECT_TRUE(Entry.isValid());

  MemMap.unmap();
}

TEST(ScudoSecondaryTest, AllocatorCacheMemoryLeakTest) {
  CacheInfoType<TestCacheConfig> Info;
  using CacheConfig = CacheInfoType<TestCacheConfig>::CacheConfig;

  // Fill the cache above MaxEntriesCount to force an eviction
  // The first cache entry should be evicted (because it is the oldest)
  // due to the maximum number of entries being reached
  Info.fillCacheWithSameSizeBlocks(CacheConfig::getDefaultMaxEntriesCount() + 1,
                                   Info.TestAllocSize);

  std::vector<scudo::CachedBlock> RetrievedEntries;

  // First MemMap should be evicted from cache because it was the first
  // inserted into the cache
  for (scudo::uptr I = CacheConfig::getDefaultMaxEntriesCount(); I > 0; I--) {
    scudo::uptr EntryHeaderPos;
    RetrievedEntries.push_back(Info.Cache->retrieve(
        0, Info.TestAllocSize, PageSize, 0, EntryHeaderPos));
    EXPECT_EQ(Info.MemMaps[I].getBase(),
              RetrievedEntries.back().MemMap.getBase());
  }

  // Evicted entry should be marked due to unmap callback
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()),
            UnmappedMarker);
  scudo::ScopedString Str;
  Info.Cache->getStats(&Str);
  Str.output();
  EXPECT_NE(strstr(Str.data(), "Unmapped due to eviction: 1"), nullptr);
}

TEST(ScudoSecondaryTest, AllocatorCacheOptions) {
  CacheInfoType<TestCacheConfig> Info;

  // Attempt to set a maximum number of entries higher than the array size.
  EXPECT_TRUE(
      Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 4096U));

  // Attempt to set an invalid (negative) number of entries
  EXPECT_FALSE(Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, -1));

  // Various valid combinations.
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 4U));
  EXPECT_TRUE(
      Info.Cache->setOption(scudo::Option::MaxCacheEntrySize, 1UL << 20));
  EXPECT_TRUE(Info.Cache->canCache(1UL << 18));
  EXPECT_TRUE(
      Info.Cache->setOption(scudo::Option::MaxCacheEntrySize, 1UL << 17));
  EXPECT_FALSE(Info.Cache->canCache(1UL << 18));
  EXPECT_TRUE(Info.Cache->canCache(1UL << 16));
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 0U));
  EXPECT_FALSE(Info.Cache->canCache(1UL << 16));
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 4U));
  EXPECT_TRUE(
      Info.Cache->setOption(scudo::Option::MaxCacheEntrySize, 1UL << 20));
  EXPECT_TRUE(Info.Cache->canCache(1UL << 16));
}

TEST(ScudoSecondaryTest, ReleaseOlderThanAllEntries) {
  CacheInfoType<TestCacheConfig> Info;
  using CacheConfig = CacheInfoType<TestCacheConfig>::CacheConfig;

  Info.Cache->releaseOlderThanTestOnly(UINT64_MAX);

  Info.fillCacheWithSameSizeBlocks(CacheConfig::getDefaultMaxEntriesCount(),
                                   1024);
  for (size_t I = 0; I < Info.MemMaps.size(); I++) {
    // Set the first u32 value to a non-zero value.
    *reinterpret_cast<scudo::u32 *>(Info.MemMaps[I].getBase()) = 10;
  }

  Info.Cache->releaseOlderThanTestOnly(UINT64_MAX);

  EXPECT_EQ(Info.MemMaps.size(), CacheConfig::getDefaultMaxEntriesCount());
  for (size_t I = 0; I < Info.MemMaps.size(); I++) {
    // All released maps will now be zero.
    EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[I].getBase()), 0U);
  }
}

// This test assumes that the timestamp comes from getMonotonicFast.
TEST(ScudoSecondaryTest, ReleaseOlderThanGroups) {
  CacheInfoType<TestCacheConfig> Info;

  // Disable the release interval so we can test the releaseOlderThan
  // function.
  Info.Cache->setOption(scudo::Option::ReleaseInterval, -1);

  // Create all of the maps we are going to use.
  for (size_t I = 0; I < 6; I++) {
    Info.MemMaps.emplace_back(Info.allocate(1024));
    // Set the first u32 value to a non-zero value.
    *reinterpret_cast<scudo::u32 *>(Info.MemMaps[I].getBase()) = 10;
  }

  // Create three groups of entries at three different intervals.
  Info.storeMemMap(Info.MemMaps[0]);
  Info.storeMemMap(Info.MemMaps[1]);
  scudo::u64 FirstTime = scudo::getMonotonicTimeFast();

  // Need to make sure the next set of entries are stamped with a newer time.
  while (scudo::getMonotonicTimeFast() <= FirstTime)
    ;

  Info.storeMemMap(Info.MemMaps[2]);
  Info.storeMemMap(Info.MemMaps[3]);
  scudo::u64 SecondTime = scudo::getMonotonicTimeFast();

  // Need to make sure the next set of entries are stamped with a newer time.
  while (scudo::getMonotonicTimeFast() <= SecondTime)
    ;

  Info.storeMemMap(Info.MemMaps[4]);
  Info.storeMemMap(Info.MemMaps[5]);
  scudo::u64 ThirdTime = scudo::getMonotonicTimeFast();

  Info.Cache->releaseOlderThanTestOnly(FirstTime);
  for (size_t I = 0; I < 2; I++) {
    EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[I].getBase()), 0U);
  }
  for (size_t I = 2; I < 6; I++) {
    EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[I].getBase()), 10U);
  }

  Info.Cache->releaseOlderThanTestOnly(SecondTime);
  for (size_t I = 0; I < 4; I++) {
    EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[I].getBase()), 0U);
  }
  for (size_t I = 4; I < 6; I++) {
    EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[I].getBase()), 10U);
  }

  Info.Cache->releaseOlderThanTestOnly(ThirdTime);
  for (size_t I = 0; I < 6; I++) {
    EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[I].getBase()), 0U);
  }
}

TEST(ScudoSecondaryTest, AllocatorCacheMaxResidentBytes) {
  CacheInfoType<TestCacheConfig> Info;

  // Set the interval to a large value so no entries are released.
  Info.Cache->setOption(scudo::Option::ReleaseInterval, 60000);
  Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 10);
  Info.Cache->setOption(scudo::Option::MaxCacheEntrySize, 1024 * 1024);

  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), 0U);
  EXPECT_EQ(Info.Cache->getMaxResidentBytesTestOnly(), 0U);

  Info.MemMaps.emplace_back(Info.allocate(1024));
  const scudo::uptr Size1 = Info.MemMaps[0].getCapacity();
  EXPECT_NE(0U, Size1);
  Info.storeMemMap(Info.MemMaps[0]);

  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size1);
  EXPECT_EQ(Info.Cache->getMaxResidentBytesTestOnly(), Size1);

  Info.MemMaps.emplace_back(Info.allocate(1024));
  const scudo::uptr Size2 = Info.MemMaps[1].getCapacity();
  EXPECT_NE(0U, Size2);
  Info.storeMemMap(Info.MemMaps[1]);

  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size1 + Size2);
  EXPECT_EQ(Info.Cache->getMaxResidentBytesTestOnly(), Size1 + Size2);

  const scudo::uptr PeakBytes = Size1 + Size2;

  // Releasing pages should drop CurrentResidentBytes to 0, while
  // MaxResidentBytes stays at peak
  Info.Cache->releaseOlderThanTestOnly(UINT64_MAX);
  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), 0U);
  EXPECT_EQ(Info.Cache->getMaxResidentBytesTestOnly(), PeakBytes);

  // Store a third map to verify CurrentResidentBytes increases again
  Info.MemMaps.emplace_back(Info.allocate(1024));
  const scudo::uptr Size3 = Info.MemMaps[2].getCapacity();
  EXPECT_NE(0U, Size3);
  Info.storeMemMap(Info.MemMaps[2]);

  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size3);
  EXPECT_EQ(Info.Cache->getMaxResidentBytesTestOnly(), PeakBytes);
}

TEST(ScudoSecondaryTest, AllocatorCacheMaxCacheResidentBytes) {
  CacheInfoType<TestCacheConfig> Info;

  // Set the interval to a large value so no entries are released.
  Info.Cache->setOption(scudo::Option::ReleaseInterval, 60000);
  Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 10);
  Info.Cache->setOption(scudo::Option::MaxCacheEntrySize, 1024 * 1024);

  EXPECT_FALSE(Info.Cache->setOption(scudo::Option::MaxCacheResidentBytes, -1));

  // Allocate 3 blocks
  Info.MemMaps.emplace_back(Info.allocate(1024));
  const scudo::uptr Size1 = Info.MemMaps[0].getCapacity();
  EXPECT_NE(0U, Size1);
  *reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()) = 0x1111;

  Info.MemMaps.emplace_back(Info.allocate(1024));
  const scudo::uptr Size2 = Info.MemMaps[1].getCapacity();
  EXPECT_NE(0U, Size2);
  *reinterpret_cast<scudo::u32 *>(Info.MemMaps[1].getBase()) = 0x2222;

  Info.MemMaps.emplace_back(Info.allocate(1024));
  const scudo::uptr Size3 = Info.MemMaps[2].getCapacity();
  EXPECT_NE(0U, Size3);
  *reinterpret_cast<scudo::u32 *>(Info.MemMaps[2].getBase()) = 0x3333;

  // Set MaxCacheResidentBytes to Size1 + Size2
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheResidentBytes,
                                    static_cast<scudo::sptr>(Size1 + Size2)));

  // Store first block: CurrentResidentBytes == Size1
  Info.storeMemMap(Info.MemMaps[0]);
  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size1);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()),
            0x1111U);

  // Store second block: CurrentResidentBytes == Size1 + Size2
  Info.storeMemMap(Info.MemMaps[1]);
  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size1 + Size2);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()),
            0x1111U);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[1].getBase()),
            0x2222U);

  // Store third block: would exceed Size1 + Size2.
  // The oldest block (MemMaps[0]) must have its physical pages released
  // (zeroed). CurrentResidentBytes becomes Size2 + Size3 (which is <= Size1 +
  // Size2).
  Info.storeMemMap(Info.MemMaps[2]);
  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size2 + Size3);
  EXPECT_EQ(Info.Cache->getMaxResidentBytesTestOnly(), Size1 + Size2 + Size3);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()), 0U);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[1].getBase()),
            0x2222U);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[2].getBase()),
            0x3333U);
}

TEST(ScudoSecondaryTest, AllocatorCacheMaxCacheResidentBytesDynamicShrink) {
  CacheInfoType<TestCacheConfig> Info;

  // Set the interval to a large value so no entries are released.
  Info.Cache->setOption(scudo::Option::ReleaseInterval, 60000);
  Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 10);
  Info.Cache->setOption(scudo::Option::MaxCacheEntrySize, 1024 * 1024);

  // Allocate and store 3 blocks without resident limit (limit = 0)
  Info.MemMaps.emplace_back(Info.allocate(1024));
  const scudo::uptr Size1 = Info.MemMaps[0].getCapacity();
  *reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()) = 0x1111;
  Info.storeMemMap(Info.MemMaps[0]);

  Info.MemMaps.emplace_back(Info.allocate(1024));
  const scudo::uptr Size2 = Info.MemMaps[1].getCapacity();
  *reinterpret_cast<scudo::u32 *>(Info.MemMaps[1].getBase()) = 0x2222;
  Info.storeMemMap(Info.MemMaps[1]);

  Info.MemMaps.emplace_back(Info.allocate(1024));
  const scudo::uptr Size3 = Info.MemMaps[2].getCapacity();
  *reinterpret_cast<scudo::u32 *>(Info.MemMaps[2].getBase()) = 0x3333;
  Info.storeMemMap(Info.MemMaps[2]);

  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(),
            Size1 + Size2 + Size3);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()),
            0x1111U);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[1].getBase()),
            0x2222U);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[2].getBase()),
            0x3333U);

  // Dynamically set MaxCacheResidentBytes to Size3 (enough to hold only 1
  // block)
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheResidentBytes,
                                    static_cast<scudo::sptr>(Size3)));

  // setOption must immediately trim the 2 oldest blocks (MemMaps[0] and
  // MemMaps[1])
  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size3);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()), 0U);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[1].getBase()), 0U);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[2].getBase()),
            0x3333U);
}

TEST(ScudoSecondaryTest, AllocatorCacheMaxResidentBytesDisabled) {
  CacheInfoType<TestCacheConfig> Info;

  // This should avoid doing any trimming.
  Info.Cache->setOption(scudo::Option::ReleaseInterval, -1);
  Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 10);
  scudo::uptr PageSize = scudo::getPageSizeCached();
  Info.Cache->setOption(scudo::Option::MaxCacheEntrySize,
                        static_cast<scudo::sptr>(4 * PageSize));
  Info.Cache->setOption(scudo::Option::MaxCacheResidentBytes,
                        static_cast<scudo::sptr>(4 * PageSize));

  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), 0U);

  Info.MemMaps.emplace_back(Info.allocate(2 * PageSize));
  const scudo::uptr Size1 = Info.MemMaps[0].getCapacity();
  EXPECT_NE(0U, Size1);
  Info.storeMemMap(Info.MemMaps[0]);
  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size1);

  // Releasing is disabled so it should not trim.
  Info.MemMaps.emplace_back(Info.allocate(3 * PageSize));
  const scudo::uptr Size2 = Info.MemMaps[1].getCapacity();
  EXPECT_NE(0U, Size2);
  Info.storeMemMap(Info.MemMaps[1]);
  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size1 + Size2);

  // Trimming should be triggered now and the first element should be trimmed.
  Info.Cache->setOption(scudo::Option::ReleaseInterval, 60000);
  EXPECT_EQ(Info.Cache->getCurrentResidentBytesTestOnly(), Size2);
}

TEST(ScudoSecondaryTest, ReleaseIntervalGreaterThanCurrentTime) {
  scudo::u64 CurTime = scudo::getMonotonicTimeFast();
  scudo::u64 CurTimeMs = CurTime / 1000000;
  if (CurTimeMs >= INT32_MAX) {
    TEST_SKIP(
        "Machine uptime too high to test release interval > current time");
  }

  CacheInfoType<TestCacheConfig> Info;

  // Set the interval to a value larger than the current time so that
  // no release should occur.
  Info.Cache->setOption(scudo::Option::ReleaseInterval, INT32_MAX);
  Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 10);
  Info.Cache->setOption(scudo::Option::MaxCacheEntrySize, 1024 * 1024);

  Info.MemMaps.emplace_back(Info.allocate(1024));
  // Set the first u32 value to a non-zero value.
  *reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()) = 10;

  Info.storeMemMap(Info.MemMaps[0]);

  // If the release was not skipped, the underflow in (Time - IntervalTime)
  // would cause this entry to be released and zeroed.
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()), 10U);

  scudo::ScopedString Str;
  Info.Cache->getStats(&Str);
  EXPECT_NE(strstr(Str.data(), "ReleaseToOsSkips: 1,"), nullptr);

  Info.MemMaps.emplace_back(Info.allocate(1024));
  *reinterpret_cast<scudo::u32 *>(Info.MemMaps[1].getBase()) = 20;

  Info.storeMemMap(Info.MemMaps[1]);

  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[0].getBase()), 10U);
  EXPECT_EQ(*reinterpret_cast<scudo::u32 *>(Info.MemMaps[1].getBase()), 20U);

  Str.clear();
  Info.Cache->getStats(&Str);
  EXPECT_NE(strstr(Str.data(), "ReleaseToOsSkips: 2,"), nullptr);
}

TEST(ScudoSecondaryTest, AllocatorCacheZeroed) {
  CacheInfoType<TestCacheConfig> Info;

  scudo::uptr EntryHeaderPos;
  scudo::CachedBlock Entry;

  scudo::MemMapT MemMap = Info.allocate(PageSize);
  Info.MemMaps.push_back(MemMap);

  const scudo::uptr HeaderSize = scudo::LargeBlock::getHeaderSize();
  Info.Cache->store(Info.Options, MemMap.getBase(), MemMap.getCapacity(),
                    MemMap.getBase() + HeaderSize, MemMap, /*Zero*/ true);

  Entry = Info.Cache->retrieve(0, PageSize, PageSize, 0, EntryHeaderPos);
  EXPECT_TRUE(Entry.isValid());
  EXPECT_TRUE(Entry.isZero());

  scudo::MemMapT MemMap2 = Info.allocate(PageSize);
  Info.MemMaps.push_back(MemMap2);

  Info.Cache->store(Info.Options, MemMap2.getBase(), MemMap2.getCapacity(),
                    MemMap2.getBase() + HeaderSize, MemMap2, /*Zero*/ false);

  Entry = Info.Cache->retrieve(0, PageSize, PageSize, 0, EntryHeaderPos);
  EXPECT_TRUE(Entry.isValid());
  EXPECT_FALSE(Entry.isZero());
}

TEST(ScudoSecondaryTest, AllocatorCacheReleaseOlderThanSetsZero) {
  CacheInfoType<TestCacheConfig> Info;

  Info.Cache->setOption(scudo::Option::ReleaseInterval, -1);

  scudo::MemMapT MemMap = Info.allocate(PageSize);
  Info.MemMaps.push_back(MemMap);

  // Verify that the release older than will zero the entry.
  Info.Cache->store(Info.Options, MemMap.getBase(), MemMap.getCapacity(),
                    MemMap.getBase(), MemMap, /*Zero*/ false);

  Info.Cache->releaseOlderThanTestOnly(UINT64_MAX);

  scudo::uptr EntryHeaderPos;
  scudo::CachedBlock Entry =
      Info.Cache->retrieve(0, PageSize, PageSize, 0, EntryHeaderPos);
  EXPECT_TRUE(Entry.isValid());
  EXPECT_TRUE(Entry.isZero());
}

TEST(ScudoSecondaryTest, AllocatorCacheLazyAllocOnInitAndSetOption) {
  CacheInfoType<TestCacheConfig> Info;
  using CacheConfig = CacheInfoType<TestCacheConfig>::CacheConfig;

  constexpr scudo::u32 DefaultMax = CacheConfig::getDefaultMaxEntriesCount();
  constexpr scudo::u32 ArraySize = CacheConfig::getEntriesArraySize();
  static_assert(DefaultMax < ArraySize, "");

  // No entries should be allocated after init() or setOption() calls.
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), 0U);
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount,
                                    static_cast<scudo::sptr>(ArraySize)));
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), 0U);
  EXPECT_TRUE(
      Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 4096U));
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), 0U);
#if SCUDO_WORDSIZE == 64U
  // Values above UINT32_MAX must clamp to ArraySize rather than truncating to
  // zero.
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount,
                                    static_cast<scudo::sptr>(1ULL << 32)));
  EXPECT_TRUE(Info.Cache->canCache(PageSize));
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), 0U);
#endif
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount,
                                    static_cast<scudo::sptr>(DefaultMax)));
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), 0U);
}

TEST(ScudoSecondaryTest, AllocatorCacheLazyAllocReuseOnRetrieve) {
  CacheInfoType<TestCacheConfig> Info;

  constexpr scudo::u32 StoredCount = 8U;
  for (scudo::u32 I = 0; I < StoredCount; I++)
    Info.storeNewBlock(PageSize);
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), StoredCount);

  // Draining and refilling the same number of entries must reuse AvailEntries
  // without allocating new slots.
  for (scudo::u32 I = 0; I < StoredCount; I++) {
    scudo::uptr EntryHeaderPos;
    scudo::CachedBlock Entry =
        Info.Cache->retrieve(0, PageSize, PageSize, 0, EntryHeaderPos);
    EXPECT_TRUE(Entry.isValid());
  }
  for (scudo::u32 I = 0; I < StoredCount; I++)
    Info.storeNewBlock(PageSize);
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), StoredCount);
}

TEST(ScudoSecondaryTest, AllocatorCacheLazyAllocReuseOnEvict) {
  CacheInfoType<TestCacheConfig> Info;

  constexpr scudo::u32 InitialStored = 8U;
  for (scudo::u32 I = 0; I < InitialStored; I++)
    Info.storeNewBlock(PageSize);
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), InitialStored);

  // Shrinking MaxCacheEntriesCount and triggering evictions must reuse evicted
  // slots without allocating new ones.
  constexpr scudo::u32 ShrunkMax = 4U;
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount,
                                    static_cast<scudo::sptr>(ShrunkMax)));
  for (scudo::u32 I = 0; I < 6U; I++)
    Info.storeNewBlock(PageSize);
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), InitialStored);
}

TEST(ScudoSecondaryTest, AllocatorCacheLazyAllocGrowToMaxEntries) {
  CacheInfoType<TestCacheConfig> Info;
  using CacheConfig = CacheInfoType<TestCacheConfig>::CacheConfig;

  constexpr scudo::u32 DefaultMax = CacheConfig::getDefaultMaxEntriesCount();
  constexpr scudo::u32 ArraySize = CacheConfig::getEntriesArraySize();
  static_assert(DefaultMax < ArraySize, "");

  constexpr scudo::u32 InitialStored = 8U;
  for (scudo::u32 I = 0; I < InitialStored; I++)
    Info.storeNewBlock(PageSize);
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), InitialStored);

  // Growing MaxCacheEntriesCount above DefaultMax must not eagerly allocate
  // slots until concurrent stored entries exceed the previous peak.
  constexpr scudo::u32 MidMax = DefaultMax + (ArraySize - DefaultMax) / 2;
  EXPECT_TRUE(Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount,
                                    static_cast<scudo::sptr>(MidMax)));
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), InitialStored);

  for (scudo::u32 I = InitialStored; I < MidMax; I++)
    Info.storeNewBlock(PageSize);
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), MidMax);

  // Drain, grow past ArraySize (clamped), and verify all ArraySize slots can
  // be filled and retrieved in LIFO order.
  for (scudo::u32 I = 0; I < MidMax; I++) {
    scudo::uptr EntryHeaderPos;
    scudo::CachedBlock Entry =
        Info.Cache->retrieve(0, PageSize, PageSize, 0, EntryHeaderPos);
    EXPECT_TRUE(Entry.isValid());
  }
  EXPECT_TRUE(
      Info.Cache->setOption(scudo::Option::MaxCacheEntriesCount, 4096U));
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), MidMax);

  const scudo::uptr BaseOffset = Info.MemMaps.size();
  for (scudo::u32 I = 0; I < ArraySize; I++)
    Info.storeNewBlock(PageSize);
  EXPECT_EQ(Info.Cache->getAllocatedEntriesCountTestOnly(), ArraySize);

  for (scudo::u32 I = ArraySize; I > 0; I--) {
    scudo::uptr EntryHeaderPos;
    scudo::CachedBlock Entry =
        Info.Cache->retrieve(0, PageSize, PageSize, 0, EntryHeaderPos);
    EXPECT_TRUE(Entry.isValid());
    EXPECT_EQ(Entry.MemMap.getBase(),
              Info.MemMaps[BaseOffset + I - 1].getBase());
  }
}
