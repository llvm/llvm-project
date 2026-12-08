//===-- primary_test.cpp ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "tests/scudo_unit_test.h"

#include "allocator_config.h"
#include "allocator_config_wrapper.h"
#include "condition_variable.h"
#include "primary32.h"
#include "primary64.h"
#include "size_class_map.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <random>
#include <set>
#include <stdlib.h>
#include <thread>
#include <vector>

#if !SCUDO_FUCHSIA
#include <sys/mman.h>
#endif

// Note that with small enough regions, the SizeClassAllocator64 also works on
// 32-bit architectures. It's not something we want to encourage, but we still
// should ensure the tests pass.

template <typename SizeClassMapT> struct TestConfig1 {
  static const bool MaySupportMemoryTagging = false;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename> using SecondaryT = void;

  struct Primary {
    using SizeClassMap = SizeClassMapT;
    static const scudo::uptr RegionSizeLog = 18U;
    static const scudo::uptr GroupSizeLog = 18U;
    static const scudo::s32 MinReleaseToOsIntervalMs = INT32_MIN;
    static const scudo::s32 MaxReleaseToOsIntervalMs = INT32_MAX;
    typedef scudo::uptr CompactPtrT;
    static const scudo::uptr CompactPtrScale = 0;
    static const bool EnableRandomOffset = true;
    static const scudo::uptr MapSizeIncrement = 1UL << 18;
  };
};

template <typename SizeClassMapT> struct TestConfig2 {
  static const bool MaySupportMemoryTagging = false;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename> using SecondaryT = void;

  struct Primary {
    using SizeClassMap = SizeClassMapT;
#if defined(__mips__)
    // Unable to allocate greater size on QEMU-user.
    static const scudo::uptr RegionSizeLog = 23U;
#else
    static const scudo::uptr RegionSizeLog = 24U;
#endif
    static const scudo::uptr GroupSizeLog = 20U;
    static const scudo::s32 MinReleaseToOsIntervalMs = INT32_MIN;
    static const scudo::s32 MaxReleaseToOsIntervalMs = INT32_MAX;
    typedef scudo::uptr CompactPtrT;
    static const scudo::uptr CompactPtrScale = 0;
    static const bool EnableRandomOffset = true;
    static const scudo::uptr MapSizeIncrement = 1UL << 18;
  };
};

template <typename SizeClassMapT> struct TestConfig3 {
  static const bool MaySupportMemoryTagging = true;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename> using SecondaryT = void;

  struct Primary {
    using SizeClassMap = SizeClassMapT;
#if defined(__mips__)
    // Unable to allocate greater size on QEMU-user.
    static const scudo::uptr RegionSizeLog = 23U;
#else
    static const scudo::uptr RegionSizeLog = 24U;
#endif
    static const scudo::uptr GroupSizeLog = 20U;
    static const scudo::s32 MinReleaseToOsIntervalMs = INT32_MIN;
    static const scudo::s32 MaxReleaseToOsIntervalMs = INT32_MAX;
    typedef scudo::uptr CompactPtrT;
    static const scudo::uptr CompactPtrScale = 0;
    static const bool EnableContiguousRegions = false;
    static const bool EnableRandomOffset = true;
    static const scudo::uptr MapSizeIncrement = 1UL << 18;
  };
};

template <typename SizeClassMapT> struct TestConfig4 {
  static const bool MaySupportMemoryTagging = true;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename> using SecondaryT = void;

  struct Primary {
    using SizeClassMap = SizeClassMapT;
#if defined(__mips__)
    // Unable to allocate greater size on QEMU-user.
    static const scudo::uptr RegionSizeLog = 23U;
#else
    static const scudo::uptr RegionSizeLog = 24U;
#endif
    static const scudo::s32 MinReleaseToOsIntervalMs = INT32_MIN;
    static const scudo::s32 MaxReleaseToOsIntervalMs = INT32_MAX;
    static const scudo::uptr CompactPtrScale = 3U;
    static const scudo::uptr GroupSizeLog = 20U;
    typedef scudo::u32 CompactPtrT;
    static const bool EnableRandomOffset = true;
    static const scudo::uptr MapSizeIncrement = 1UL << 18;
  };
};

// This is the only test config that enables the condition variable.
template <typename SizeClassMapT> struct TestConfig5 {
  static const bool MaySupportMemoryTagging = true;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename> using SecondaryT = void;

  struct Primary {
    using SizeClassMap = SizeClassMapT;
#if defined(__mips__)
    // Unable to allocate greater size on QEMU-user.
    static const scudo::uptr RegionSizeLog = 23U;
#else
    static const scudo::uptr RegionSizeLog = 24U;
#endif
    static const scudo::s32 MinReleaseToOsIntervalMs = INT32_MIN;
    static const scudo::s32 MaxReleaseToOsIntervalMs = INT32_MAX;
    static const scudo::uptr CompactPtrScale = SCUDO_MIN_ALIGNMENT_LOG;
    static const scudo::uptr GroupSizeLog = 18U;
    typedef scudo::u32 CompactPtrT;
    static const bool EnableRandomOffset = true;
    static const scudo::uptr MapSizeIncrement = 1UL << 18;
#if SCUDO_LINUX
    using ConditionVariableT = scudo::ConditionVariableLinux;
#else
    using ConditionVariableT = scudo::ConditionVariableDummy;
#endif
  };
};

template <template <typename> class BaseConfig, typename SizeClassMapT>
struct Config : public BaseConfig<SizeClassMapT> {};

template <template <typename> class BaseConfig, typename SizeClassMapT>
struct SizeClassAllocator
    : public scudo::SizeClassAllocator64<
          scudo::PrimaryConfig<Config<BaseConfig, SizeClassMapT>>> {};
template <typename SizeClassMapT>
struct SizeClassAllocator<TestConfig1, SizeClassMapT>
    : public scudo::SizeClassAllocator32<
          scudo::PrimaryConfig<Config<TestConfig1, SizeClassMapT>>> {};

template <template <typename> class BaseConfig, typename SizeClassMapT>
struct TestAllocator : public SizeClassAllocator<BaseConfig, SizeClassMapT> {
  ~TestAllocator() {
    this->verifyAllBlocksAreReleasedTestOnly();
    this->unmapTestOnly();
  }

  void *operator new(size_t size) {
    void *p = nullptr;
    EXPECT_EQ(0, posix_memalign(&p, alignof(TestAllocator), size));
    return p;
  }

  void operator delete(void *ptr) { free(ptr); }
};

template <template <typename> class BaseConfig>
struct ScudoPrimaryTest : public Test {};

#if SCUDO_FUCHSIA
#define SCUDO_TYPED_TEST_ALL_TYPES(FIXTURE, NAME)                              \
  SCUDO_TYPED_TEST_TYPE(FIXTURE, NAME, TestConfig2)                            \
  SCUDO_TYPED_TEST_TYPE(FIXTURE, NAME, TestConfig3)
#else
#define SCUDO_TYPED_TEST_ALL_TYPES(FIXTURE, NAME)                              \
  SCUDO_TYPED_TEST_TYPE(FIXTURE, NAME, TestConfig1)                            \
  SCUDO_TYPED_TEST_TYPE(FIXTURE, NAME, TestConfig2)                            \
  SCUDO_TYPED_TEST_TYPE(FIXTURE, NAME, TestConfig3)                            \
  SCUDO_TYPED_TEST_TYPE(FIXTURE, NAME, TestConfig4)                            \
  SCUDO_TYPED_TEST_TYPE(FIXTURE, NAME, TestConfig5)
#endif

#define SCUDO_TYPED_TEST_TYPE(FIXTURE, NAME, TYPE)                             \
  using FIXTURE##NAME##_##TYPE = FIXTURE##NAME<TYPE>;                          \
  TEST_F(FIXTURE##NAME##_##TYPE, NAME) { FIXTURE##NAME<TYPE>::Run(); }

#define SCUDO_TYPED_TEST(FIXTURE, NAME)                                        \
  template <template <typename> class TypeParam>                               \
  struct FIXTURE##NAME : public FIXTURE<TypeParam> {                           \
    void Run();                                                                \
  };                                                                           \
  SCUDO_TYPED_TEST_ALL_TYPES(FIXTURE, NAME)                                    \
  template <template <typename> class TypeParam>                               \
  void FIXTURE##NAME<TypeParam>::Run()

SCUDO_TYPED_TEST(ScudoPrimaryTest, BasicPrimary) {
  using Primary = TestAllocator<TypeParam, scudo::DefaultSizeClassMap>;
  std::unique_ptr<Primary> Allocator(new Primary);
  Allocator->init(/*ReleaseToOsInterval=*/-1);
  typename Primary::SizeClassAllocatorT SizeClassAllocator;
  SizeClassAllocator.init(nullptr, Allocator.get());
  const scudo::uptr NumberOfAllocations = 32U;
  for (scudo::uptr I = 0; I <= 16U; I++) {
    const scudo::uptr Size = 1UL << I;
    if (!Primary::canAllocate(Size))
      continue;
    const scudo::uptr ClassId = Primary::SizeClassMap::getClassIdBySize(Size);
    void *Pointers[NumberOfAllocations];
    for (scudo::uptr J = 0; J < NumberOfAllocations; J++) {
      void *P = SizeClassAllocator.allocate(ClassId);
      memset(P, 'B', Size);
      Pointers[J] = P;
    }
    for (scudo::uptr J = 0; J < NumberOfAllocations; J++)
      SizeClassAllocator.deallocate(ClassId, Pointers[J]);
  }
  SizeClassAllocator.destroy(nullptr);
  Allocator->releaseToOS(scudo::ReleaseToOS::Force);
  if (TEST_HAS_FAILURE) {
    scudo::ScopedString Str;
    Allocator->getStats(&Str);
    Str.output();
  }
}

SCUDO_TYPED_TEST(ScudoPrimaryTest, FindNearestBlock) {
  using Primary = TestAllocator<TypeParam, scudo::DefaultSizeClassMap>;
  std::unique_ptr<Primary> Allocator(new Primary);
  Allocator->init(/*ReleaseToOsInterval=*/-1);
  typename Primary::SizeClassAllocatorT SizeClassAllocator;
  SizeClassAllocator.init(nullptr, Allocator.get());

  const scudo::uptr Size = 64U;
  if (Primary::canAllocate(Size)) {
    const scudo::uptr ClassId = Primary::SizeClassMap::getClassIdBySize(Size);
    void *P = SizeClassAllocator.allocate(ClassId);
    ASSERT_NE(P, nullptr);

    scudo::uptr Ptr = reinterpret_cast<scudo::uptr>(P);
    scudo::BlockInfo Info = Allocator->findNearestBlock(Ptr);

    if (Info.BlockSize != 0) {
      EXPECT_EQ(Info.BlockBegin, Ptr);
      EXPECT_EQ(Info.BlockSize,
                Primary::SizeClassMap::getSizeByClassId(ClassId));

      scudo::BlockInfo Info2 = Allocator->findNearestBlock(Ptr + 10);
      EXPECT_EQ(Info2.BlockBegin, Ptr);
    }

    SizeClassAllocator.deallocate(ClassId, P);
  }

  SizeClassAllocator.destroy(nullptr);
}

struct SmallRegionsConfig {
  static const bool MaySupportMemoryTagging = false;
  template <typename> using TSDRegistryT = void;
  template <typename> using PrimaryT = void;
  template <typename> using SecondaryT = void;

  struct Primary {
    using SizeClassMap = scudo::DefaultSizeClassMap;
    static const scudo::uptr RegionSizeLog = 21U;
    static const scudo::s32 MinReleaseToOsIntervalMs = INT32_MIN;
    static const scudo::s32 MaxReleaseToOsIntervalMs = INT32_MAX;
    typedef scudo::uptr CompactPtrT;
    static const scudo::uptr CompactPtrScale = 0;
    static const bool EnableRandomOffset = true;
    static const scudo::uptr MapSizeIncrement = 1UL << 18;
    static const scudo::uptr GroupSizeLog = 20U;
  };
};

// The 64-bit SizeClassAllocator can be easily OOM'd with small region sizes.
// For the 32-bit one, it requires actually exhausting memory, so we skip it.
TEST(ScudoPrimaryTest, Primary64OOM) {
  using Primary =
      scudo::SizeClassAllocator64<scudo::PrimaryConfig<SmallRegionsConfig>>;
  Primary Allocator;
  Allocator.init(/*ReleaseToOsInterval=*/-1);
  typename Primary::SizeClassAllocatorT SizeClassAllocator;
  scudo::GlobalStats Stats;
  Stats.init();
  SizeClassAllocator.init(&Stats, &Allocator);
  bool AllocationFailed = false;
  std::vector<void *> Blocks;
  const scudo::uptr ClassId = Primary::SizeClassMap::LargestClassId;
  const scudo::uptr Size = Primary::getSizeByClassId(ClassId);
  const scudo::u16 MaxCachedBlockCount =
      Primary::SizeClassAllocatorT::getMaxCached(Size);

  for (scudo::uptr I = 0; I < 10000U; I++) {
    for (scudo::uptr J = 0; J < MaxCachedBlockCount; ++J) {
      void *Ptr = SizeClassAllocator.allocate(ClassId);
      if (Ptr == nullptr) {
        AllocationFailed = true;
        break;
      }
      memset(Ptr, 'B', Size);
      Blocks.push_back(Ptr);
    }
  }

  for (auto *Ptr : Blocks)
    SizeClassAllocator.deallocate(ClassId, Ptr);

  SizeClassAllocator.destroy(nullptr);
  Allocator.releaseToOS(scudo::ReleaseToOS::Force);
  EXPECT_EQ(AllocationFailed, true);
  if (TEST_HAS_FAILURE) {
    scudo::ScopedString Str;
    Allocator.getStats(&Str);
    Str.output();
  }
  Allocator.unmapTestOnly();
}

SCUDO_TYPED_TEST(ScudoPrimaryTest, PrimaryIterate) {
  using Primary = TestAllocator<TypeParam, scudo::DefaultSizeClassMap>;
  std::unique_ptr<Primary> Allocator(new Primary);
  Allocator->init(/*ReleaseToOsInterval=*/-1);
  typename Primary::SizeClassAllocatorT SizeClassAllocator;
  SizeClassAllocator.init(nullptr, Allocator.get());
  std::vector<std::pair<scudo::uptr, void *>> V;
  for (scudo::uptr I = 0; I < 64U; I++) {
    const scudo::uptr Size =
        static_cast<scudo::uptr>(std::rand()) % Primary::SizeClassMap::MaxSize;
    const scudo::uptr ClassId = Primary::SizeClassMap::getClassIdBySize(Size);
    void *P = SizeClassAllocator.allocate(ClassId);
    V.push_back(std::make_pair(ClassId, P));
  }
  scudo::uptr Found = 0;
  auto Lambda = [&V, &Found](scudo::uptr Block) {
    for (const auto &Pair : V) {
      if (Pair.second == reinterpret_cast<void *>(Block))
        Found++;
    }
  };
  Allocator->disable();
  Allocator->iterateOverBlocks(Lambda);
  Allocator->enable(/*IsChild*/ false);
  EXPECT_EQ(Found, V.size());
  while (!V.empty()) {
    auto Pair = V.back();
    SizeClassAllocator.deallocate(Pair.first, Pair.second);
    V.pop_back();
  }
  SizeClassAllocator.destroy(nullptr);
  Allocator->releaseToOS(scudo::ReleaseToOS::Force);
  if (TEST_HAS_FAILURE) {
    scudo::ScopedString Str;
    Allocator->getStats(&Str);
    Str.output();
  }
}

SCUDO_TYPED_TEST(ScudoPrimaryTest, PrimaryThreaded) {
  using Primary = TestAllocator<TypeParam, scudo::Config::Primary::SizeClassMap>;
  std::unique_ptr<Primary> Allocator(new Primary);
  Allocator->init(/*ReleaseToOsInterval=*/-1);
  std::mutex Mutex;
  std::condition_variable Cv;
  bool Ready = false;
  std::thread Threads[32];
  for (scudo::uptr I = 0; I < ARRAY_SIZE(Threads); I++) {
    Threads[I] = std::thread([&]() {
      static thread_local
          typename Primary::SizeClassAllocatorT SizeClassAllocator;
      SizeClassAllocator.init(nullptr, Allocator.get());
      std::vector<std::pair<scudo::uptr, void *>> V;
      {
        std::unique_lock<std::mutex> Lock(Mutex);
        while (!Ready)
          Cv.wait(Lock);
      }
      for (scudo::uptr I = 0; I < 256U; I++) {
        const scudo::uptr Size = static_cast<scudo::uptr>(std::rand()) %
                                 Primary::SizeClassMap::MaxSize / 4;
        const scudo::uptr ClassId =
            Primary::SizeClassMap::getClassIdBySize(Size);
        void *P = SizeClassAllocator.allocate(ClassId);
        if (P)
          V.push_back(std::make_pair(ClassId, P));
      }

      // Try to interleave pushBlocks(), popBlocks() and releaseToOS().
      Allocator->releaseToOS(scudo::ReleaseToOS::Force);

      while (!V.empty()) {
        auto Pair = V.back();
        SizeClassAllocator.deallocate(Pair.first, Pair.second);
        V.pop_back();
        // This increases the chance of having non-full Batches and it will jump
        // into the code path of merging Batches.
        if (std::rand() % 8 == 0)
          SizeClassAllocator.drain();
      }
      SizeClassAllocator.destroy(nullptr);
    });
  }
  {
    std::unique_lock<std::mutex> Lock(Mutex);
    Ready = true;
    Cv.notify_all();
  }
  for (auto &T : Threads)
    T.join();
  Allocator->releaseToOS(scudo::ReleaseToOS::Force);
  if (TEST_HAS_FAILURE) {
    scudo::ScopedString Str;
    Allocator->getStats(&Str);
    Allocator->getFragmentationInfo(&Str);
    Allocator->getMemoryGroupFragmentationInfo(&Str);
    Str.output();
  }
}

// Through a simple allocation that spans two pages, verify that releaseToOS
// actually releases some bytes (at least one page worth). This is a regression
// test for an error in how the release criteria were computed.
SCUDO_TYPED_TEST(ScudoPrimaryTest, ReleaseToOS) {
  using Primary = TestAllocator<TypeParam, scudo::DefaultSizeClassMap>;
  std::unique_ptr<Primary> Allocator(new Primary);
  Allocator->init(/*ReleaseToOsInterval=*/-1);
  typename Primary::SizeClassAllocatorT SizeClassAllocator;
  SizeClassAllocator.init(nullptr, Allocator.get());
  const scudo::uptr Size = scudo::getPageSizeCached() * 2;
  EXPECT_TRUE(Primary::canAllocate(Size));
  const scudo::uptr ClassId = Primary::SizeClassMap::getClassIdBySize(Size);
  void *P = SizeClassAllocator.allocate(ClassId);
  EXPECT_NE(P, nullptr);
  SizeClassAllocator.deallocate(ClassId, P);
  SizeClassAllocator.destroy(nullptr);
  EXPECT_GT(Allocator->releaseToOS(scudo::ReleaseToOS::ForceAll), 0U);
}

SCUDO_TYPED_TEST(ScudoPrimaryTest, ConcurrentReleaseToOSAndAllocate) {
  using Primary = TestAllocator<TypeParam, scudo::DefaultSizeClassMap>;
  std::unique_ptr<Primary> Allocator(new Primary);
  Allocator->init(/*ReleaseToOsInterval=*/-1);

  scudo::GlobalStats Stats;
  Stats.init();

  const scudo::uptr ClassId = Primary::SizeClassMap::getClassIdBySize(16384U);
  typename Primary::SizeClassAllocatorT InitCache;
  InitCache.init(&Stats, Allocator.get());
  void *InitPtr = InitCache.allocate(ClassId);
  ASSERT_NE(InitPtr, nullptr);
  InitCache.deallocate(ClassId, InitPtr);
  InitCache.destroy(&Stats);
  scudo::StatCounters InitialCounters = {};
  Stats.get(InitialCounters);

  std::atomic<bool> Stop{false};
  std::thread AllocThread([&]() {
    typename Primary::SizeClassAllocatorT LocalCache;
    LocalCache.init(&Stats, Allocator.get());
    while (!Stop.load(std::memory_order_relaxed)) {
      void *P = LocalCache.allocate(ClassId);
      EXPECT_NE(P, nullptr);
      LocalCache.deallocate(ClassId, P);
      LocalCache.drain();
    }
    LocalCache.destroy(&Stats);
  });

  for (scudo::uptr I = 0; I < 1000U; ++I)
    Allocator->releaseToOS(scudo::ReleaseToOS::ForceAll);

  Stop.store(true, std::memory_order_relaxed);
  AllocThread.join();

  // Only one block of ClassId is ever live at a time, so concurrent ForceAll
  // calls should reuse the existing freelist blocks rather than mapping more.
  scudo::StatCounters FinalCounters = {};
  Stats.get(FinalCounters);
  EXPECT_EQ(FinalCounters[scudo::StatMapped],
            InitialCounters[scudo::StatMapped]);
  EXPECT_EQ(FinalCounters[scudo::StatFree], InitialCounters[scudo::StatFree]);
}

SCUDO_TYPED_TEST(ScudoPrimaryTest, MemoryGroup) {
  using Primary = TestAllocator<TypeParam, scudo::DefaultSizeClassMap>;
  std::unique_ptr<Primary> Allocator(new Primary);
  Allocator->init(/*ReleaseToOsInterval=*/-1);
  typename Primary::SizeClassAllocatorT SizeClassAllocator;
  SizeClassAllocator.init(nullptr, Allocator.get());
  const scudo::uptr Size = 32U;
  const scudo::uptr ClassId = Primary::SizeClassMap::getClassIdBySize(Size);

  // We will allocate 4 times the group size memory and release all of them. We
  // expect the free blocks will be classified with groups. Then we will
  // allocate the same amount of memory as group size and expect the blocks will
  // have the max address difference smaller or equal to 2 times the group size.
  // Note that it isn't necessary to be in the range of single group size
  // because the way we get the group id is doing compact pointer shifting.
  // According to configuration, the compact pointer may not align to group
  // size. As a result, the blocks can cross two groups at most.
  const scudo::uptr GroupSizeMem = (1ULL << Primary::GroupSizeLog);
  const scudo::uptr PeakAllocationMem = 4 * GroupSizeMem;
  const scudo::uptr PeakNumberOfAllocations = PeakAllocationMem / Size;
  const scudo::uptr FinalNumberOfAllocations = GroupSizeMem / Size;
  std::vector<scudo::uptr> Blocks;
  std::mt19937 R;

  for (scudo::uptr I = 0; I < PeakNumberOfAllocations; ++I)
    Blocks.push_back(
        reinterpret_cast<scudo::uptr>(SizeClassAllocator.allocate(ClassId)));

  std::shuffle(Blocks.begin(), Blocks.end(), R);

  // Release all the allocated blocks, including those held by local cache.
  while (!Blocks.empty()) {
    SizeClassAllocator.deallocate(ClassId,
                                  reinterpret_cast<void *>(Blocks.back()));
    Blocks.pop_back();
  }
  SizeClassAllocator.drain();

  for (scudo::uptr I = 0; I < FinalNumberOfAllocations; ++I)
    Blocks.push_back(
        reinterpret_cast<scudo::uptr>(SizeClassAllocator.allocate(ClassId)));

  EXPECT_LE(*std::max_element(Blocks.begin(), Blocks.end()) -
                *std::min_element(Blocks.begin(), Blocks.end()),
            GroupSizeMem * 2);

  while (!Blocks.empty()) {
    SizeClassAllocator.deallocate(ClassId,
                                  reinterpret_cast<void *>(Blocks.back()));
    Blocks.pop_back();
  }
  SizeClassAllocator.drain();
}

#if !defined(GWP_ASAN_HOOKS)
// This test doesn't work when GWP-Asan is enabled.
TEST(ScudoPrimaryTest, PushBlocksDifferentGroups) {
  using Primary = TestAllocator<TestConfig2, scudo::DefaultSizeClassMap>;
  std::unique_ptr<Primary> Allocator(new Primary);
  Allocator->init(/*ReleaseToOsInterval=*/-1);
  typename Primary::SizeClassAllocatorT SizeClassAllocator;
  SizeClassAllocator.init(nullptr, Allocator.get());

  static_assert(
      TestConfig2<scudo::DefaultSizeClassMap>::Primary::GroupSizeLog <
      TestConfig2<scudo::DefaultSizeClassMap>::Primary::RegionSizeLog);

  const scudo::uptr GroupScale =
      TestConfig2<scudo::DefaultSizeClassMap>::Primary::GroupSizeLog -
      TestConfig2<scudo::DefaultSizeClassMap>::Primary::CompactPtrScale;
  const scudo::uptr Mask = (static_cast<scudo::uptr>(1) << GroupScale) - 1;

  scudo::uptr ClassId = 1;
  for (scudo::uptr C = 1; C < Primary::SizeClassMap::NumClasses; ++C) {
    if (Primary::SizeClassMap::getSizeByClassId(C) >= 64 * 1024) {
      ClassId = C;
      break;
    }
  }
  EXPECT_NE(1U, ClassId);

  std::vector<void *> Pointers;
  size_t SecondGroupIndex = 0;
  for (scudo::uptr FirstGroup = 0, I = 0; I < 100; ++I) {
    void *P = SizeClassAllocator.allocate(ClassId);
    EXPECT_NE(P, nullptr);
    Pointers.push_back(P);
    typename Primary::CompactPtrT CompactP =
        Allocator->compactPtr(ClassId, reinterpret_cast<scudo::uptr>(P));
    scudo::uptr Group = static_cast<scudo::uptr>(CompactP) & ~Mask;
    if (I == 0) {
      FirstGroup = Group;
    } else if (Group != FirstGroup) {
      SecondGroupIndex = I;
      break;
    }
  }
  EXPECT_NE(0U, SecondGroupIndex);

  std::vector<typename Primary::CompactPtrT> Array;
  for (void *P : Pointers) {
    Array.push_back(
        Allocator->compactPtr(ClassId, reinterpret_cast<scudo::uptr>(P)));
  }
  EXPECT_GT(Array.size(), 1U);

  std::swap(Array[0], Array[SecondGroupIndex]);

  Allocator->pushBlocks(&SizeClassAllocator, ClassId, Array.data(),
                        static_cast<scudo::u32>(Array.size()));

  for (size_t I = 1; I < Array.size(); I++)
    EXPECT_LE(Array[I - 1] & ~Mask, Array[I] & ~Mask)
        << "Array not ordered: index " << I - 1 << " is < index " << I;

  SizeClassAllocator.destroy(nullptr);
}
#endif

// After abandonFreeLists(), blocks that were free before the call must not be
// handed out again, new blocks must not share a page with any block carved
// before the call (in a forked child those pages are still shared with the
// parent), and dropped blocks must stay unused even after
// ReleaseToOS::ForceAll or a subsequent abandonFreeLists() (double-fork).
SCUDO_TYPED_TEST(ScudoPrimaryTest, AbandonFreeLists) {
  using Base = SizeClassAllocator<TypeParam, scudo::DefaultSizeClassMap>;
  // The blocks skipped up to the page boundary are never pushed back, so the
  // "all blocks released" check of TestAllocator does not apply here.
  struct Primary : public Base {
    ~Primary() { this->unmapTestOnly(); }
    void *operator new(size_t size) {
      void *p = nullptr;
      EXPECT_EQ(0, posix_memalign(&p, alignof(Primary), size));
      return p;
    }
    void operator delete(void *ptr) { free(ptr); }
  };
  std::unique_ptr<Primary> Allocator(new Primary);
  Allocator->init(/*ReleaseToOsInterval=*/-1);
  typename Primary::SizeClassAllocatorT SizeClassAllocator;
  SizeClassAllocator.init(nullptr, Allocator.get());
  const scudo::uptr PageSize = scudo::getPageSizeCached();
  const scudo::uptr Size = 48U;
  const scudo::uptr ClassId = Primary::SizeClassMap::getClassIdBySize(Size);
  const scudo::uptr BlockSize =
      Primary::SizeClassMap::getSizeByClassId(ClassId);

  std::vector<void *> Old;
  for (scudo::uptr I = 0; I < 1000U; I++)
    Old.push_back(SizeClassAllocator.allocate(ClassId));
  // Free every other block and push everything back to the primary so the
  // free list is non-empty.
  std::set<void *> Freed;
  for (scudo::uptr I = 0; I < Old.size(); I += 2) {
    SizeClassAllocator.deallocate(ClassId, Old[I]);
    Freed.insert(Old[I]);
  }
  SizeClassAllocator.drain();

  std::set<scudo::uptr> OldPages;
  for (void *P : Old) {
    const scudo::uptr B = reinterpret_cast<scudo::uptr>(P);
    OldPages.insert(B / PageSize);
    OldPages.insert((B + BlockSize - 1) / PageSize);
  }

  const scudo::uptr Dropped1 = Allocator->abandonFreeLists();
  if (Primary::SupportsAbandonFreeLists) {
    EXPECT_GE(Dropped1, Freed.size() * BlockSize);
    // Freelists are now empty, so immediate release or a back-to-back abandon
    // must report zero free bytes.
    EXPECT_EQ(Allocator->releaseToOS(scudo::ReleaseToOS::ForceAll), 0U);
    EXPECT_EQ(Allocator->abandonFreeLists(), 0U);
  } else {
    EXPECT_EQ(Dropped1, 0U);
  }

  std::vector<void *> New;
  for (scudo::uptr I = 0; I < 1000U; I++) {
    void *P = SizeClassAllocator.allocate(ClassId);
    ASSERT_NE(P, nullptr);
    memset(P, 'A', Size);
    New.push_back(P);
    if (Primary::SupportsAbandonFreeLists) {
      const scudo::uptr B = reinterpret_cast<scudo::uptr>(P);
      EXPECT_EQ(OldPages.count(B / PageSize), 0U);
    }
  }

  // Blocks freed after the abandon are reused as usual, and stats/release
  // paths remain consistent without re-exposing abandoned blocks.
  for (void *P : New)
    SizeClassAllocator.deallocate(ClassId, P);
  SizeClassAllocator.drain();
  scudo::ScopedString Stats;
  Allocator->getStats(&Stats);
  Allocator->getFragmentationInfo(&Stats);
  Allocator->releaseToOS(scudo::ReleaseToOS::ForceAll);

  scudo::uptr Reused = 0;
  std::vector<void *> Again;
  for (scudo::uptr I = 0; I < 3000U; I++) {
    void *P = SizeClassAllocator.allocate(ClassId);
    ASSERT_NE(P, nullptr);
    Reused += Freed.count(P);
    Again.push_back(P);
  }
  if (Primary::SupportsAbandonFreeLists)
    EXPECT_EQ(Reused, 0U);

  // Verify a second abandonFreeLists() (e.g. after a second fork) only reports
  // newly freed blocks and drops them cleanly as well.
  std::set<void *> Freed2;
  for (scudo::uptr I = 0; I < Again.size(); I += 2) {
    SizeClassAllocator.deallocate(ClassId, Again[I]);
    Freed2.insert(Again[I]);
  }
  SizeClassAllocator.drain();
  const scudo::uptr Dropped2 = Allocator->abandonFreeLists();
  if (Primary::SupportsAbandonFreeLists)
    EXPECT_GE(Dropped2, Freed2.size() * BlockSize);
  else
    EXPECT_EQ(Dropped2, 0U);

  std::vector<void *> Gen3;
  scudo::uptr Reused2 = 0;
  for (scudo::uptr I = 0; I < 1000U; I++) {
    void *P = SizeClassAllocator.allocate(ClassId);
    ASSERT_NE(P, nullptr);
    Reused2 += Freed.count(P) + Freed2.count(P);
    Gen3.push_back(P);
  }
  if (Primary::SupportsAbandonFreeLists)
    EXPECT_EQ(Reused2, 0U);

  for (void *P : Gen3)
    SizeClassAllocator.deallocate(ClassId, P);
  for (scudo::uptr I = 1; I < Again.size(); I += 2)
    SizeClassAllocator.deallocate(ClassId, Again[I]);
  for (scudo::uptr I = 1; I < Old.size(); I += 2)
    SizeClassAllocator.deallocate(ClassId, Old[I]);

  // Also exercise a >= PageSize size class (>= 64 KB) so multi-page blocks
  // work identically across page boundaries.
  scudo::uptr LargeClassId = 0;
  for (scudo::uptr C = 1; C < Primary::SizeClassMap::NumClasses; ++C) {
    if (Primary::SizeClassMap::getSizeByClassId(C) >= 64U * 1024U) {
      LargeClassId = C;
      break;
    }
  }
  if (LargeClassId != 0) {
    const scudo::uptr LargeBlockSize =
        Primary::SizeClassMap::getSizeByClassId(LargeClassId);
    void *L1 = SizeClassAllocator.allocate(LargeClassId);
    void *L2 = SizeClassAllocator.allocate(LargeClassId);
    ASSERT_NE(L1, nullptr);
    ASSERT_NE(L2, nullptr);
    SizeClassAllocator.deallocate(LargeClassId, L1);
    SizeClassAllocator.drain();
    const scudo::uptr LargeDropped = Allocator->abandonFreeLists();
    if (Primary::SupportsAbandonFreeLists)
      EXPECT_GE(LargeDropped, LargeBlockSize);
    void *L3 = SizeClassAllocator.allocate(LargeClassId);
    ASSERT_NE(L3, nullptr);
    if (Primary::SupportsAbandonFreeLists)
      EXPECT_NE(L3, L1);
    SizeClassAllocator.deallocate(LargeClassId, L2);
    SizeClassAllocator.deallocate(LargeClassId, L3);
  }

  SizeClassAllocator.destroy(nullptr);
}

#if !SCUDO_FUCHSIA
// Abandoning an already-empty local cache must not write to its memory, so
// untouched TSD cache pages stay shared copy-on-write across fork().
SCUDO_TYPED_TEST(ScudoPrimaryTest, AbandonEmptyCacheDoesNotDirtyPages) {
  using Primary = SizeClassAllocator<TypeParam, scudo::DefaultSizeClassMap>;
  using CacheT = typename Primary::SizeClassAllocatorT;
  const scudo::uptr PageSize = scudo::getPageSizeCached();
  const scudo::uptr MapSize = scudo::roundUp(sizeof(CacheT), PageSize);
  void *Mem = ::mmap(nullptr, MapSize, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(Mem, MAP_FAILED);
  auto *Cache = reinterpret_cast<CacheT *>(Mem);
  Cache->init(nullptr, nullptr);
  ASSERT_EQ(::mprotect(Mem, MapSize, PROT_READ), 0);
  // Any store to an already-zero PerClass entry faults on the read-only
  // mapping.
  EXPECT_EQ(Cache->abandon(), 0U);
  ASSERT_EQ(::munmap(Mem, MapSize), 0);
}
#endif
