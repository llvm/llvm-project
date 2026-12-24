//===-- tsd_test.cpp --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "tests/scudo_unit_test.h"

#include "tsd_exclusive.h"
#include "tsd_shared.h"

#include <stdlib.h>

#include <condition_variable>
#include <mutex>
#include <set>
#include <thread>
#include <type_traits>

// We mock out an allocator with a TSD registry, mostly using empty stubs. The
// cache contains a single volatile uptr, to be able to test that several
// concurrent threads will not access or modify the same cache at the same time.
template <class Config> class MockAllocator {
public:
  using ThisT = MockAllocator<Config>;
  using TSDRegistryT = typename Config::template TSDRegistryT<ThisT>;
  using SizeClassAllocatorT = struct MockSizeClassAllocator {
    volatile scudo::uptr Canary;
  };
  using QuarantineCacheT = struct MockQuarantine {};

  void init() {
    // This should only be called once by the registry.
    EXPECT_FALSE(Initialized);
    Initialized = true;
  }

  void unmapTestOnly() {
    TSDRegistry.unmapTestOnly(this);
    Initialized = false;
  }
  void initAllocator(SizeClassAllocatorT *SizeClassAllocator) {
    *SizeClassAllocator = {};
    scudo::atomic_fetch_add(&InitAllocatorCount, 1U,
                            scudo::memory_order_relaxed);
  }
  void commitBack(UNUSED scudo::TSD<MockAllocator> *TSD) {
    scudo::atomic_fetch_add(&CommitBackCount, 1U, scudo::memory_order_relaxed);
  }
  TSDRegistryT *getTSDRegistry() { return &TSDRegistry; }
  void callPostInitCallback() {}

  bool isInitialized() { return Initialized; }
  scudo::u32 getInitAllocatorCount() const {
    return scudo::atomic_load_relaxed(&InitAllocatorCount);
  }
  scudo::u32 getCommitBackCount() const {
    return scudo::atomic_load_relaxed(&CommitBackCount);
  }

  void *operator new(size_t Size) {
    void *P = nullptr;
    EXPECT_EQ(0, posix_memalign(&P, alignof(ThisT), Size));
    return P;
  }
  void operator delete(void *P) { free(P); }

private:
  bool Initialized = false;
  scudo::atomic_u32 InitAllocatorCount = {};
  scudo::atomic_u32 CommitBackCount = {};
  TSDRegistryT TSDRegistry;
};

struct OneCache {
  template <class Allocator>
  using TSDRegistryT = scudo::TSDRegistrySharedT<Allocator, 1U, 1U>;
};

struct SharedCaches {
  template <class Allocator>
  using TSDRegistryT = scudo::TSDRegistrySharedT<Allocator, 16U, 8U>;
};

struct ExclusiveCaches {
  template <class Allocator>
  using TSDRegistryT = scudo::TSDRegistryExT<Allocator>;
};

TEST(ScudoTSDTest, TSDRegistryInit) {
  using AllocatorT = MockAllocator<OneCache>;
  auto Deleter = [](AllocatorT *A) {
    A->unmapTestOnly();
    delete A;
  };
  std::unique_ptr<AllocatorT, decltype(Deleter)> Allocator(new AllocatorT,
                                                           Deleter);
  EXPECT_FALSE(Allocator->isInitialized());

  auto Registry = Allocator->getTSDRegistry();
  Registry->initOnceMaybe(Allocator.get());
  EXPECT_TRUE(Allocator->isInitialized());
}

template <class AllocatorT>
static void testRegistry() NO_THREAD_SAFETY_ANALYSIS {
  auto Deleter = [](AllocatorT *A) {
    A->unmapTestOnly();
    delete A;
  };
  std::unique_ptr<AllocatorT, decltype(Deleter)> Allocator(new AllocatorT,
                                                           Deleter);
  EXPECT_FALSE(Allocator->isInitialized());

  auto Registry = Allocator->getTSDRegistry();
  Registry->initThreadMaybe(Allocator.get(), /*MinimalInit=*/true);
  EXPECT_TRUE(Allocator->isInitialized());

  {
    typename AllocatorT::TSDRegistryT::ScopedTSD TSD(*Registry);
    EXPECT_EQ(TSD->getSizeClassAllocator().Canary, 0U);
  }

  Registry->initThreadMaybe(Allocator.get(), /*MinimalInit=*/false);
  {
    typename AllocatorT::TSDRegistryT::ScopedTSD TSD(*Registry);
    EXPECT_EQ(TSD->getSizeClassAllocator().Canary, 0U);
    memset(&TSD->getSizeClassAllocator(), 0x42,
           sizeof(TSD->getSizeClassAllocator()));
  }
}

TEST(ScudoTSDTest, TSDRegistryBasic) {
  testRegistry<MockAllocator<OneCache>>();
  testRegistry<MockAllocator<SharedCaches>>();
#if !SCUDO_FUCHSIA
  testRegistry<MockAllocator<ExclusiveCaches>>();
#endif
}

static std::mutex Mutex;
static std::condition_variable Cv;
static bool Ready;

// Accessing `TSD->getSizeClassAllocator()` requires `TSD::Mutex` which isn't
// easy to test using thread-safety analysis. Alternatively, we verify the
// thread safety through a runtime check in ScopedTSD and mark the test body
// with NO_THREAD_SAFETY_ANALYSIS.
template <typename AllocatorT>
static void stressCache(AllocatorT *Allocator) NO_THREAD_SAFETY_ANALYSIS {
  auto Registry = Allocator->getTSDRegistry();
  {
    std::unique_lock<std::mutex> Lock(Mutex);
    while (!Ready)
      Cv.wait(Lock);
  }
  Registry->initThreadMaybe(Allocator, /*MinimalInit=*/false);
  typename AllocatorT::TSDRegistryT::ScopedTSD TSD(*Registry);
  // For an exclusive TSD, the cache should be empty. We cannot guarantee the
  // same for a shared TSD.
  if (std::is_same<typename AllocatorT::TSDRegistryT,
                   scudo::TSDRegistryExT<AllocatorT>>()) {
    EXPECT_EQ(TSD->getSizeClassAllocator().Canary, 0U);
  }
  // Transform the thread id to a uptr to use it as canary.
  const scudo::uptr Canary = static_cast<scudo::uptr>(
      std::hash<std::thread::id>{}(std::this_thread::get_id()));
  TSD->getSizeClassAllocator().Canary = Canary;
  // Loop a few times to make sure that a concurrent thread isn't modifying it.
  for (scudo::uptr I = 0; I < 4096U; I++)
    EXPECT_EQ(TSD->getSizeClassAllocator().Canary, Canary);
}

template <class AllocatorT> static void testRegistryThreaded() {
  Ready = false;
  auto Deleter = [](AllocatorT *A) {
    A->unmapTestOnly();
    delete A;
  };
  std::unique_ptr<AllocatorT, decltype(Deleter)> Allocator(new AllocatorT,
                                                           Deleter);
  std::thread Threads[32];
  for (scudo::uptr I = 0; I < ARRAY_SIZE(Threads); I++)
    Threads[I] = std::thread(stressCache<AllocatorT>, Allocator.get());
  {
    std::unique_lock<std::mutex> Lock(Mutex);
    Ready = true;
    Cv.notify_all();
  }
  for (auto &T : Threads)
    T.join();
}

TEST(ScudoTSDTest, TSDRegistryThreaded) {
  testRegistryThreaded<MockAllocator<OneCache>>();
  testRegistryThreaded<MockAllocator<SharedCaches>>();
#if !SCUDO_FUCHSIA
  testRegistryThreaded<MockAllocator<ExclusiveCaches>>();
#endif
}

static std::set<void *> Pointers;

static void stressSharedRegistry(MockAllocator<SharedCaches> *Allocator) {
  std::set<void *> Set;
  auto Registry = Allocator->getTSDRegistry();
  {
    std::unique_lock<std::mutex> Lock(Mutex);
    while (!Ready)
      Cv.wait(Lock);
  }
  Registry->initThreadMaybe(Allocator, /*MinimalInit=*/false);
  for (scudo::uptr I = 0; I < 4096U; I++) {
    typename MockAllocator<SharedCaches>::TSDRegistryT::ScopedTSD TSD(
        *Registry);
    Set.insert(reinterpret_cast<void *>(&*TSD));
  }
  {
    std::unique_lock<std::mutex> Lock(Mutex);
    Pointers.insert(Set.begin(), Set.end());
  }
}

TEST(ScudoTSDTest, TSDRegistryTSDsCount) {
  Ready = false;
  Pointers.clear();
  using AllocatorT = MockAllocator<SharedCaches>;
  auto Deleter = [](AllocatorT *A) {
    A->unmapTestOnly();
    delete A;
  };
  std::unique_ptr<AllocatorT, decltype(Deleter)> Allocator(new AllocatorT,
                                                           Deleter);
  // We attempt to use as many TSDs as the shared cache offers by creating a
  // decent amount of threads that will be run concurrently and attempt to get
  // and lock TSDs. We put them all in a set and count the number of entries
  // after we are done.
  std::thread Threads[32];
  for (scudo::uptr I = 0; I < ARRAY_SIZE(Threads); I++)
    Threads[I] = std::thread(stressSharedRegistry, Allocator.get());
  {
    std::unique_lock<std::mutex> Lock(Mutex);
    Ready = true;
    Cv.notify_all();
  }
  for (auto &T : Threads)
    T.join();
  // The initial number of TSDs we get will be the minimum of the default count
  // and the number of CPUs.
  const scudo::u32 NumCPUs = scudo::getNumberOfCPUs();
  const scudo::u32 ExpectedInitialTSDs =
      (NumCPUs == 0) ? 8U : scudo::Min(NumCPUs, 8U);
  EXPECT_LE(Pointers.size(), ExpectedInitialTSDs);
  EXPECT_EQ(Allocator->getInitAllocatorCount(), ExpectedInitialTSDs);
  Pointers.clear();
  auto Registry = Allocator->getTSDRegistry();
  // Check that disable()/enable() stay balanced while only some of the 16 TSDs
  // are active; a TSD left locked would hang the stress run below.
  Registry->disable();
  Registry->enable();
  // Increase the number of TSDs to 16 and check the balance again.
  EXPECT_TRUE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount, 16));
  EXPECT_EQ(Allocator->getInitAllocatorCount(), 16U);
  Registry->disable();
  Registry->enable();
  Ready = false;
  for (scudo::uptr I = 0; I < ARRAY_SIZE(Threads); I++)
    Threads[I] = std::thread(stressSharedRegistry, Allocator.get());
  {
    std::unique_lock<std::mutex> Lock(Mutex);
    Ready = true;
    Cv.notify_all();
  }
  for (auto &T : Threads)
    T.join();
  // We should get 16 distinct TSDs back.
  EXPECT_EQ(Pointers.size(), 16U);
}

TEST(ScudoTSDTest, TSDRegistrySharedLazyInitAndSetOption) {
  using AllocatorT = MockAllocator<SharedCaches>;
  auto Deleter = [](AllocatorT *A) {
    A->unmapTestOnly();
    delete A;
  };
  std::unique_ptr<AllocatorT, decltype(Deleter)> Allocator(new AllocatorT,
                                                           Deleter);
  auto Registry = Allocator->getTSDRegistry();
  const scudo::u32 NumCPUs = scudo::getNumberOfCPUs();
  const scudo::u32 ExpectedInitialTSDs =
      (NumCPUs == 0) ? 8U : scudo::Min(NumCPUs, 8U);

  // Invalid values should fail without initializing the registry.
  EXPECT_FALSE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount, 0));
  EXPECT_FALSE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount, -1));
  if constexpr (sizeof(scudo::sptr) > sizeof(scudo::u32)) {
    EXPECT_FALSE(Registry->setOption(Allocator.get(),
                                     scudo::Option::MaxTSDsCount,
                                     static_cast<scudo::sptr>(UINT32_MAX) + 1));
  }
  EXPECT_FALSE(Allocator->isInitialized());
  EXPECT_EQ(Allocator->getInitAllocatorCount(), 0U);

  // Initial init should only initialize the initial number of TSDs, not all 16.
  Registry->initOnceMaybe(Allocator.get());
  EXPECT_TRUE(Allocator->isInitialized());
  EXPECT_EQ(Allocator->getInitAllocatorCount(), ExpectedInitialTSDs);

  // Setting to the same value is a no-op.
  EXPECT_TRUE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount,
                          static_cast<scudo::sptr>(ExpectedInitialTSDs)));
  EXPECT_EQ(Allocator->getInitAllocatorCount(), ExpectedInitialTSDs);

  // Decreasing the count is disallowed.
  if (ExpectedInitialTSDs > 1U) {
    EXPECT_FALSE(Registry->setOption(
        Allocator.get(), scudo::Option::MaxTSDsCount,
        static_cast<scudo::sptr>(ExpectedInitialTSDs - 1U)));
    EXPECT_EQ(Allocator->getInitAllocatorCount(), ExpectedInitialTSDs);
  }

  // Increasing to 10 initializes only the newly added TSDs.
  EXPECT_TRUE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount, 10));
  EXPECT_EQ(Allocator->getInitAllocatorCount(), 10U);
  EXPECT_FALSE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount, 9));
  EXPECT_TRUE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount, 10));
  EXPECT_EQ(Allocator->getInitAllocatorCount(), 10U);

  // Values above TSDsArraySize clamp to 16 without re-initializing.
  EXPECT_TRUE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount, 100));
  EXPECT_EQ(Allocator->getInitAllocatorCount(), 16U);
  EXPECT_TRUE(Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount,
                                  INT32_MAX));
  EXPECT_EQ(Allocator->getInitAllocatorCount(), 16U);
  if constexpr (sizeof(scudo::sptr) > sizeof(scudo::u32)) {
    EXPECT_TRUE(Registry->setOption(Allocator.get(),
                                    scudo::Option::MaxTSDsCount,
                                    static_cast<scudo::sptr>(UINT32_MAX)));
    EXPECT_EQ(Allocator->getInitAllocatorCount(), 16U);
  }
}

TEST(ScudoTSDTest, TSDRegistrySharedSetOptionBeforeInit) {
  using AllocatorT = MockAllocator<SharedCaches>;
  auto Deleter = [](AllocatorT *A) {
    A->unmapTestOnly();
    delete A;
  };
  std::unique_ptr<AllocatorT, decltype(Deleter)> Allocator(new AllocatorT,
                                                           Deleter);
  auto Registry = Allocator->getTSDRegistry();
  EXPECT_FALSE(Allocator->isInitialized());

  EXPECT_TRUE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount, 12));
  EXPECT_TRUE(Allocator->isInitialized());
  EXPECT_EQ(Allocator->getInitAllocatorCount(), 12U);

  Registry->initThreadMaybe(Allocator.get(), /*MinimalInit=*/false);
  {
    typename AllocatorT::TSDRegistryT::ScopedTSD TSD(*Registry);
    EXPECT_EQ(TSD->DestructorIterations, PTHREAD_DESTRUCTOR_ITERATIONS);
  }
}

TEST(ScudoTSDTest, TSDRegistrySharedUnmapAndReinit) {
  using AllocatorT = MockAllocator<SharedCaches>;
  auto Deleter = [](AllocatorT *A) {
    A->unmapTestOnly();
    delete A;
  };
  std::unique_ptr<AllocatorT, decltype(Deleter)> Allocator(new AllocatorT,
                                                           Deleter);
  auto Registry = Allocator->getTSDRegistry();
  const scudo::u32 NumCPUs = scudo::getNumberOfCPUs();
  const scudo::u32 ExpectedInitialTSDs =
      (NumCPUs == 0) ? 8U : scudo::Min(NumCPUs, 8U);

  Registry->initThreadMaybe(Allocator.get(), /*MinimalInit=*/false);
  EXPECT_EQ(Allocator->getInitAllocatorCount(), ExpectedInitialTSDs);
  EXPECT_TRUE(
      Registry->setOption(Allocator.get(), scudo::Option::MaxTSDsCount, 10));
  EXPECT_EQ(Allocator->getInitAllocatorCount(), 10U);

  // unmapTestOnly should only commit back active TSDs and reset state so
  // re-initialization initializes TSDs cleanly.
  Allocator->unmapTestOnly();
  EXPECT_FALSE(Allocator->isInitialized());
  EXPECT_EQ(Allocator->getCommitBackCount(), 10U);

  Registry->initThreadMaybe(Allocator.get(), /*MinimalInit=*/false);
  EXPECT_TRUE(Allocator->isInitialized());
  EXPECT_EQ(Allocator->getInitAllocatorCount(), 10U + ExpectedInitialTSDs);
  {
    typename AllocatorT::TSDRegistryT::ScopedTSD TSD(*Registry);
    EXPECT_EQ(TSD->DestructorIterations, PTHREAD_DESTRUCTOR_ITERATIONS);
  }
}
