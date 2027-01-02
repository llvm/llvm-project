//===-- primary64.h ---------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef SCUDO_PRIMARY64_H_
#define SCUDO_PRIMARY64_H_

#include "allocator_common.h"
#include "bytemap.h"
#include "common.h"
#include "condition_variable.h"
#include "list.h"
#include "mem_map.h"
#include "memtag.h"
#include "options.h"
#include "release.h"
#include "size_class_allocator.h"
#include "stats.h"
#include "string_utils.h"
#include "thread_annotations.h"
#include "tracing.h"

#include <inttypes.h>

namespace scudo {

// SizeClassAllocator64 is an allocator tuned for 64-bit address space.
//
// It starts by reserving NumClasses * 2^RegionSizeLog bytes, equally divided in
// Regions, specific to each size class. Note that the base of that mapping is
// random (based to the platform specific map() capabilities). If
// PrimaryEnableRandomOffset is set, each Region actually starts at a random
// offset from its base.
//
// Regions are mapped incrementally on demand to fulfill allocation requests,
// those mappings being split into equally sized Blocks based on the size class
// they belong to. The Blocks created are shuffled to prevent predictable
// address patterns (the predictability increases with the size of the Blocks).
//
// The 1st Region (for size class 0) holds the Batches. This is a
// structure used to transfer arrays of available pointers from the class size
// freelist to the thread specific freelist, and back.
//
// The memory used by this allocator is never unmapped, but can be partially
// released if the platform allows for it.

template <typename Config> class SizeClassAllocator64 {
public:
  typedef typename Config::CompactPtrT CompactPtrT;
  typedef typename Config::SizeClassMap SizeClassMap;
  typedef typename Config::ConditionVariableT ConditionVariableT;
  static const uptr CompactPtrScale = Config::getCompactPtrScale();
  static const uptr RegionSizeLog = Config::getRegionSizeLog();
  static const uptr GroupSizeLog = Config::getGroupSizeLog();
  static_assert(RegionSizeLog >= GroupSizeLog,
                "Group size shouldn't be greater than the region size");
  static const uptr GroupScale = GroupSizeLog - CompactPtrScale;
  // The local cache stores pointers in the compacted pointer type and the
  // compaction is done by calculating the offset to the base address of a
  // region. When multi-region support is enabled, compact pointer
  // compaction is disabled due to performance concerns.
  // TODO(cferris): Allow the local cache to store the raw pointer and keep
  // storing the compacted pointers in each region to save memory.
  static const bool DisablePtrCompaction = Config::getEnableMultiRegions();
  static_assert(!DisablePtrCompaction || sizeof(CompactPtrT) == sizeof(uptr),
                "Pointer compaction is disabled, `CompactPtrT` needs to be the "
                "same size as `uptr`");
  static_assert(!Config::getEnableRandomOffset() ||
                    !Config::getEnableMultiRegions(),
                "MultiRegion support does not support random offsets");
  typedef SizeClassAllocator64<Config> ThisT;
  typedef Batch<ThisT> BatchT;
  typedef BatchGroup<ThisT> BatchGroupT;
  using SizeClassAllocatorT =
      typename Conditional<Config::getEnableBlockCache(),
                           SizeClassAllocatorLocalCache<ThisT>,
                           SizeClassAllocatorNoCache<ThisT>>::type;
  static const u16 MaxNumBlocksInBatch = SizeClassMap::MaxNumCachedHint;

  static constexpr uptr getSizeOfBatchClass() {
    const uptr HeaderSize = sizeof(BatchT);
    return roundUp(HeaderSize + sizeof(CompactPtrT) * MaxNumBlocksInBatch,
                   1 << CompactPtrScale);
  }

  static_assert(sizeof(BatchGroupT) <= getSizeOfBatchClass(),
                "BatchGroupT also uses BatchClass");

  // BachClass is used to store internal metadata so it needs to be at least as
  // large as the largest data structure.
  static uptr getSizeByClassId(uptr ClassId) {
    return (ClassId == SizeClassMap::BatchClassId)
               ? getSizeOfBatchClass()
               : SizeClassMap::getSizeByClassId(ClassId);
  }

  static bool canAllocate(uptr Size) { return Size <= SizeClassMap::MaxSize; }
  static constexpr bool conditionVariableEnabled() {
    return Config::hasConditionVariableT();
  }

  static void reportRegionExhausted(uptr ClassId) {
    if (Config::getEnableMultiRegions()) {
      // In order to avoid slowing down creating new regions, only display
      // this message when debugging is enabled.
      if (SCUDO_DEBUG) {
        Printf("Region for class id %zu size class %zu exhausted.\n", ClassId,
               getSizeByClassId(ClassId));
      }
    } else {
      Printf("Can't populate more pages for class id %zu size class %zu.\n",
             ClassId, getSizeByClassId(ClassId));
    }
  }

  BlockInfo findNearestBlock(uptr Ptr);

  void init(s32 ReleaseToOsInterval) NO_THREAD_SAFETY_ANALYSIS;

  // Write all free blocks to zero.
  void zeroFreeBlocks();

  void unmapTestOnly();

  // When all blocks are freed, it has to be the same size as `AllocatedUser`.
  void verifyAllBlocksAreReleasedTestOnly();

  u16 popBlocks(SizeClassAllocatorT *SizeClassAllocator, uptr ClassId,
                CompactPtrT *ToArray, const u16 MaxBlockCount);

  // Push the array of free blocks to the designated batch group.
  void pushBlocks(SizeClassAllocatorT *SizeClassAllocator, uptr ClassId,
                  CompactPtrT *Array, u32 Size);

  void disable() NO_THREAD_SAFETY_ANALYSIS;
  void enable(bool IsChild) NO_THREAD_SAFETY_ANALYSIS;

  template <typename F> void iterateOverBlocks(F Callback);

  void getStats(ScopedString *Str);
  void getFragmentationInfo(ScopedString *Str);
  void getMemoryGroupFragmentationInfo(ScopedString *Str);

  bool setOption(Option O, sptr Value);

  // These are used for returning unused pages. Note that it doesn't unmap the
  // pages, it only suggests that the physical pages can be released.
  uptr tryReleaseToOS(uptr ClassId, ReleaseToOS ReleaseType);
  uptr releaseToOS(ReleaseToOS ReleaseType);

  uptr getCompactPtrBaseByClassId(uptr ClassId) {
    return RegionInfoManager.getCurRegionInfo(ClassId)->RegionBeg;
  }

  CompactPtrT compactPtr(uptr ClassId, uptr Ptr) {
    DCHECK_LE(ClassId, SizeClassMap::LargestClassId);
    if constexpr (DisablePtrCompaction)
      return static_cast<CompactPtrT>(Ptr);
    return compactPtrInternal(getCompactPtrBaseByClassId(ClassId), Ptr);
  }

  void *decompactPtr(uptr ClassId, CompactPtrT CompactPtr) {
    DCHECK_LE(ClassId, SizeClassMap::LargestClassId);
    if constexpr (DisablePtrCompaction)
      return reinterpret_cast<void *>(static_cast<uptr>(CompactPtr));
    return reinterpret_cast<void *>(
        decompactPtrInternal(getCompactPtrBaseByClassId(ClassId), CompactPtr));
  }

  AtomicOptions Options;

private:
  static const uptr RegionSize = 1UL << RegionSizeLog;
  static const uptr NumClasses = SizeClassMap::NumClasses;
  static const uptr MapSizeIncrement = Config::getMapSizeIncrement();
  // Fill at most this number of batches from the newly map'd memory.
  static const u32 MaxNumBatches = SCUDO_ANDROID ? 4U : 8U;

  struct ReleaseToOsInfo {
    uptr BytesInFreeListAtLastCheckpoint;
    uptr NumReleasesAttempted;
    uptr LastReleasedBytes;
    // The minimum size of pushed blocks to trigger page release.
    uptr TryReleaseThreshold;
    // The number of bytes not triggering `releaseToOSMaybe()` because of
    // the length of release interval.
    uptr PendingPushedBytesDelta;
    u64 LastReleaseAtNs;
  };

  struct BlocksInfo {
    SinglyLinkedList<BatchGroupT> BlockList = {};
    uptr PoppedBlocks = 0;
    uptr PushedBlocks = 0;
  };

  struct PagesInfo {
    MemMapT MemMap = {};
    // Bytes mapped for user memory.
    uptr MappedUser = 0;
    // Bytes allocated for user memory.
    uptr AllocatedUser = 0;
  };

  struct UnpaddedRegionInfo {
    // Mutex for operations on freelist
    HybridMutex FLLock;
    ConditionVariableT FLLockCV GUARDED_BY(FLLock);
    // Mutex for memmap operations
    HybridMutex MMLock ACQUIRED_BEFORE(FLLock);
    // `RegionBeg` is initialized before thread creation and won't be changed.
    uptr RegionBeg = 0;
    BlocksInfo FreeListInfo GUARDED_BY(FLLock);
    PagesInfo MemMapInfo GUARDED_BY(MMLock);
    ReleaseToOsInfo ReleaseInfo GUARDED_BY(MMLock) = {};
    bool Exhausted GUARDED_BY(MMLock) = false;
    bool IsPopulatingFreeList GUARDED_BY(FLLock) = false;
    u16 NumWaiting GUARDED_BY(FLLock) = 0;
    u32 RandState GUARDED_BY(MMLock) = 0;
  };
  struct RegionInfo;
  // Scudo requires data members to be constant-initializable. Wrap
  // `atomic_uptr` so region pointers support lock-free acquire/release reads
  // alongside constant initialization.
  struct RegionInfoPointer {
    atomic_uptr P = {};

    ALWAYS_INLINE RegionInfo *load(memory_order MO) const {
      return reinterpret_cast<RegionInfo *>(atomic_load(&P, MO));
    }
    ALWAYS_INLINE void store(RegionInfo *Region, memory_order MO) {
      atomic_store(&P, reinterpret_cast<uptr>(Region), MO);
    }
  };
  // gcc cannot compile a template <> value, so add a Dummy type.
  template <bool IsMultiRegions, typename Dummy = void>
  struct RegionInfoBase : UnpaddedRegionInfo {};

  // gcc cannot compile a template <> value, so add a Dummy type.
  template <typename Dummy>
  struct RegionInfoBase<true, Dummy> : UnpaddedRegionInfo {
    // Writes are serialized by `RegionInfoManager`'s `RegionInfoLock`; reads
    // use acquire ordering for lock-free traversal.
    RegionInfoPointer Next;
  };

  struct RegionInfo : RegionInfoBase<Config::getEnableMultiRegions()> {
    using BaseT = RegionInfoBase<Config::getEnableMultiRegions()>;
    char Padding[SCUDO_CACHE_LINE_SIZE -
                 (sizeof(BaseT) % SCUDO_CACHE_LINE_SIZE)] = {};
  };
  static_assert(sizeof(RegionInfo) % SCUDO_CACHE_LINE_SIZE == 0, "");

  // gcc cannot compile a template <> value, so add a Dummy type.
  template <bool ConditionVariableEnabled = false, typename Dummy = void>
  class SCOPED_CAPABILITY ScopedFLLockBase {
  public:
    ScopedFLLockBase(HybridMutex &M, UNUSED RegionInfo *Region) ACQUIRE(M)
        : Mutex(M) {
      Mutex.lock();
    }
    ~ScopedFLLockBase() RELEASE() { Mutex.unlock(); }

  private:
    HybridMutex &Mutex;

    ScopedFLLockBase(const ScopedFLLockBase &) = delete;
    void operator=(const ScopedFLLockBase &) = delete;
  };

  // gcc cannot compile a template <> value, so add a Dummy type.
  template <typename Dummy>
  class SCOPED_CAPABILITY ScopedFLLockBase<true, Dummy> {
  public:
    ScopedFLLockBase(HybridMutex &M, RegionInfo *Region) ACQUIRE(M)
        : Mutex(M), Region(Region) {
      Mutex.lock();
    }
    ~ScopedFLLockBase() RELEASE() {
      if (Region->NumWaiting > 0)
        Region->FLLockCV.notifyAll(Mutex);
      Mutex.unlock();
    }

  private:
    HybridMutex &Mutex;
    RegionInfo *Region;

    ScopedFLLockBase(const ScopedFLLockBase &) = delete;
    void operator=(const ScopedFLLockBase &) = delete;
  };

  using ScopedFLLock = ScopedFLLockBase<conditionVariableEnabled()>;

  // gcc cannot compile a template <> value, so add a Dummy type.
  template <bool IsMultiRegions = false, typename Dummy = void>
  struct RegionInfoAlloc {
    RegionInfo *allocate() {
      UNREACHABLE("RegionInfo is statically allocated");
    }

    void verifyRegionInfoTestOnly(uptr NumRegionInfo) {
      DCHECK_EQ(NumRegionInfo, NumClasses);
    }
  };

  // gcc cannot compile a template <> value, so add a Dummy type.
  template <typename Dummy>
  struct RegionInfoAlloc</*isMultiRegions=*/true, Dummy> {
    RegionInfo *allocate() {
      ScopedLock L(M);
      return S.pop();
    }

    void verifyRegionInfoTestOnly(uptr NumRegionInfo) {
      ScopedLock L(M);
      DCHECK_EQ(NumRegionInfo, S.Size);
    }

    HybridMutex M;
    // According to the following,
    //   DR1351: If the brace-or-equal-initializer of a non-static data
    //   member invokes a defaulted default constructor of its class or of an
    //   enclosing class in a potentially evaluated subexpression, the program
    //   is ill-formed.
    // So we have to `outline` the `Size`/`Array` into another struct `Storage`.
    struct Storage {
      RegionInfo *pop() {
        if (Size == NumEntries)
          return nullptr;
        return &Array[Size++];
      }
      // The amount of memory used by this allocator is about (NumEntries *
      // RegionSize). For example, a 256 KB region will have 2GB space
      // available.
      // TODO(cferris): Make this configurable.
      static constexpr uptr NumEntries = 1UL << 13;
      uptr Size = 0;
      alignas(SCUDO_CACHE_LINE_SIZE) RegionInfo Array[NumEntries];
    } S GUARDED_BY(M);
  };

  // gcc cannot compile a template <> value, so add a Dummy type.
  template <bool IsMultiRegions = false, typename Dummy = void>
  struct RegionInfoInterface {
    struct RegionInfoIter {
      RegionInfoIter(RegionInfo *Region) : CurRegionInfo(Region) {}
      RegionInfo *operator->() { return CurRegionInfo; }
      RegionInfoIter &operator++() {
        CurRegionInfo = nullptr;
        return *this;
      }
      RegionInfo *get() { return CurRegionInfo; }
      bool end() { return CurRegionInfo == nullptr; }
      RegionInfo *CurRegionInfo = nullptr;
    };

    void init(UNUSED RegionInfoAlloc<IsMultiRegions> &Allocator) {
      // The RegionInfo storage is statically initialized.
    }

    void lock(UNUSED uptr ClassId) {}
    void unlock(UNUSED uptr ClassId) {}

    ALWAYS_INLINE RegionInfo *getCurRegionInfo(uptr ClassId) {
      DCHECK_LT(ClassId, NumClasses);
      return &RegionInfoArray[ClassId];
    }
    ALWAYS_INLINE RegionInfoIter getRegionInfoIter(uptr ClassId) {
      return RegionInfoIter(getCurRegionInfo(ClassId));
    }

    void pushRegionInfo(UNUSED RegionInfo *Region, UNUSED uptr ClassId) {
      UNREACHABLE("Only MultiRegions supports this operation\n");
    }
    void shuffle(u32 *Seed) {
      scudo::shuffle(RegionInfoArray, NumClasses, Seed);
    }

    alignas(SCUDO_CACHE_LINE_SIZE) RegionInfo RegionInfoArray[NumClasses];
  };

  // gcc cannot compile a template <> value, so add a Dummy type.
  template <typename Dummy>
  struct RegionInfoInterface</*isMultiRegions=*/true, Dummy> {
    struct RegionInfoIter {
      RegionInfoIter(RegionInfo *Region) : CurRegionInfo(Region) {}
      RegionInfo *operator->() { return CurRegionInfo; }
      RegionInfoIter &operator++() {
        CurRegionInfo = CurRegionInfo->Next.load(memory_order_acquire);
        return *this;
      }
      RegionInfo *get() { return CurRegionInfo; }
      bool end() { return CurRegionInfo == nullptr; }
      RegionInfo *CurRegionInfo = nullptr;
    };

    void init(RegionInfoAlloc</*isMultiRegions=*/true> &Allocator) {
      for (uptr I = 0; I < NumClasses; I++) {
        RegionInfo *Region = Allocator.allocate();
        CHECK(Region != nullptr);
        LowestAddrRegionInfo[I].store(Region, memory_order_relaxed);
        CurrentRegionInfo[I].store(Region, memory_order_relaxed);
      }
    }

    void lock(uptr ClassId) NO_THREAD_SAFETY_ANALYSIS {
      DCHECK_LT(ClassId, NumClasses);
      RegionInfoLock[ClassId].lock();
    }
    void unlock(uptr ClassId) NO_THREAD_SAFETY_ANALYSIS {
      DCHECK_LT(ClassId, NumClasses);
      RegionInfoLock[ClassId].unlock();
    }
    HybridMutex &getLock(uptr ClassId) {
      DCHECK_LT(ClassId, NumClasses);
      return RegionInfoLock[ClassId];
    }

    // Return the last pushed RegionInfo. For one size class, the current
    // RegionInfo is responsible for the page mapping and the other RegionInfos
    // will have been exhausted already.
    ALWAYS_INLINE RegionInfo *getCurRegionInfo(uptr ClassId) {
      DCHECK_LT(ClassId, NumClasses);
      return CurrentRegionInfo[ClassId].load(memory_order_acquire);
    }

    ALWAYS_INLINE RegionInfoIter getRegionInfoIter(uptr ClassId) {
      DCHECK_LT(ClassId, NumClasses);
      return RegionInfoIter(
          LowestAddrRegionInfo[ClassId].load(memory_order_acquire));
    }

    // RegionInfos for the same size class will be ordered by base address.
    // Every RegionInfo will start from lowest address and aligns with how
    // pointer grouping works. Caller must hold `RegionInfoLock[ClassId]`.
    void pushRegionInfo(RegionInfo *Region, uptr ClassId)
        REQUIRES(Region->MMLock) {
      DCHECK_LT(ClassId, NumClasses);
      DCHECK(Region->MemMapInfo.MemMap.isAllocated());
      RegionInfoLock[ClassId].assertHeld();

      RegionInfo *RegionCursor =
          LowestAddrRegionInfo[ClassId].load(memory_order_relaxed);
      DCHECK_NE(RegionCursor, nullptr);
      if (Region->RegionBeg < RegionCursor->RegionBeg) {
        DCHECK(Region->Next.load(memory_order_relaxed) == nullptr);

        Region->Next.store(RegionCursor, memory_order_relaxed);
        LowestAddrRegionInfo[ClassId].store(Region, memory_order_release);
      } else {
        while (true) {
          RegionInfo *Next = RegionCursor->Next.load(memory_order_relaxed);
          if (Next == nullptr || Region->RegionBeg <= Next->RegionBeg)
            break;
          RegionCursor = Next;
        }

        Region->Next.store(RegionCursor->Next.load(memory_order_relaxed),
                           memory_order_relaxed);
        RegionCursor->Next.store(Region, memory_order_release);
      }

      if (SCUDO_DEBUG) {
        // Verify the regions are ordered from lowest to highest.
        RegionInfo *R =
            LowestAddrRegionInfo[ClassId].load(memory_order_relaxed);
        while (true) {
          RegionInfo *Next = R->Next.load(memory_order_relaxed);
          if (Next == nullptr)
            break;
          DCHECK_LT(R->RegionBeg, Next->RegionBeg);
          R = Next;
        }
      }

      CurrentRegionInfo[ClassId].store(Region, memory_order_release);
    }

    void shuffle(u32 *Seed) {
      if (SCUDO_DEBUG) {
        // We don't support shuffling two arrays with the same randomness.
        // This is supposed to be done at the initialization stage so that
        // we can simply update the `LowestAddrRegionInfo` by copying
        // `CurrentRegionInfo`.
        // Verify that the current region is the lowest region.
        for (uptr I = 0; I < NumClasses; ++I) {
          CHECK_EQ(CurrentRegionInfo[I].load(memory_order_relaxed),
                   LowestAddrRegionInfo[I].load(memory_order_relaxed));
        }
      }
      RegionInfo *Tmp[NumClasses];
      for (uptr I = 0; I < NumClasses; ++I)
        Tmp[I] = CurrentRegionInfo[I].load(memory_order_relaxed);
      scudo::shuffle(Tmp, NumClasses, Seed);
      for (uptr I = 0; I < NumClasses; ++I) {
        CurrentRegionInfo[I].store(Tmp[I], memory_order_release);
        LowestAddrRegionInfo[I].store(Tmp[I], memory_order_release);
      }
    }

    alignas(SCUDO_CACHE_LINE_SIZE)
        RegionInfoPointer CurrentRegionInfo[NumClasses];
    RegionInfoPointer LowestAddrRegionInfo[NumClasses];
    // Writer-only lock serializing region creation/insertion for each class.
    // Must be acquired before any `Region->MMLock` for the same class.
    HybridMutex RegionInfoLock[NumClasses];
  };

  uptr getRegionBase(RegionInfo *Region) {
    Region->MMLock.assertHeld();

    if (!Config::getEnableContiguousRegions() &&
        !Region->MemMapInfo.MemMap.isAllocated()) {
      return 0U;
    }
    return Region->MemMapInfo.MemMap.getBase();
  }

  CompactPtrT compactPtrInternal(uptr Base, uptr Ptr) const {
    DCHECK(!DisablePtrCompaction);
    return static_cast<CompactPtrT>((Ptr - Base) >> CompactPtrScale);
  }

  uptr decompactPtrInternal(uptr Base, CompactPtrT CompactPtr) const {
    DCHECK(!DisablePtrCompaction);
    return Base + (static_cast<uptr>(CompactPtr) << CompactPtrScale);
  }

  uptr compactPtrGroup(CompactPtrT CompactPtr) const {
    const uptr ShiftScale = DisablePtrCompaction ? GroupSizeLog : GroupScale;
    const uptr Mask = (static_cast<uptr>(1) << ShiftScale) - 1;
    return static_cast<uptr>(CompactPtr) & ~Mask;
  }

  uptr decompactGroupBase(uptr Base, uptr CompactPtrGroupBase) const {
    if constexpr (DisablePtrCompaction)
      return CompactPtrGroupBase;
    DCHECK_EQ(CompactPtrGroupBase % (static_cast<uptr>(1) << (GroupScale)), 0U);
    return Base + (CompactPtrGroupBase << CompactPtrScale);
  }

  ALWAYS_INLINE bool isSmallBlock(uptr BlockSize) const {
    const uptr PageSize = getPageSizeCached();
    return BlockSize < PageSize / 16U;
  }

  ALWAYS_INLINE uptr getMinReleaseAttemptSize(uptr BlockSize) {
    return roundUp(BlockSize, getPageSizeCached());
  }

  template <bool EnableRandomOffset>
  ALWAYS_INLINE void initRegion(RegionInfo *Region, uptr ClassId,
                                MemMapT MemMap) REQUIRES(Region->MMLock);

  void pushBlocksImpl(SizeClassAllocatorT *SizeClassAllocator, uptr ClassId,
                      RegionInfo *Region, CompactPtrT *Array, u32 Size,
                      bool SameGroup = false) REQUIRES(Region->FLLock);

  // Similar to `pushBlocksImpl` but has some logics specific to BatchClass.
  void pushBatchClassBlocks(RegionInfo *Region, CompactPtrT *Array, u32 Size)
      REQUIRES(Region->FLLock);

  // Pop at most `MaxBlockCount` from the freelist of the given region.
  u16 popBlocksImpl(SizeClassAllocatorT *SizeClassAllocator, uptr ClassId,
                    RegionInfo *Region, CompactPtrT *ToArray,
                    const u16 MaxBlockCount) REQUIRES(Region->FLLock);
  // Same as `popBlocksImpl` but is used when conditional variable is enabled.
  u16 popBlocksWithCV(SizeClassAllocatorT *SizeClassAllocator, uptr ClassId,
                      RegionInfo *Region, CompactPtrT *ToArray,
                      const u16 MaxBlockCount, bool *RegionExhausted);

  RegionInfo *populateNewRegion(uptr ClassId);

  // When there's no blocks available in the freelist, it tries to prepare more
  // blocks by mapping more pages.
  NOINLINE u16 populateFreeListAndPopBlocks(
      SizeClassAllocatorT *SizeClassAllocator, uptr ClassId, RegionInfo *Region,
      CompactPtrT *ToArray, const u16 MaxBlockCount) REQUIRES(Region->MMLock)
      EXCLUDES(Region->FLLock);

  void getStats(ScopedString *Str, uptr ClassId, RegionInfo *Region)
      REQUIRES(Region->MMLock, Region->FLLock);
  void getRegionFragmentationInfo(RegionInfo *Region, uptr ClassId,
                                  ScopedString *Str) REQUIRES(Region->MMLock);
  void getMemoryGroupFragmentationInfoInRegion(RegionInfo *Region, uptr ClassId,
                                               ScopedString *Str)
      REQUIRES(Region->MMLock) EXCLUDES(Region->FLLock);

  NOINLINE uptr releaseToOSMaybe(RegionInfo *Region, uptr ClassId,
                                 ReleaseToOS ReleaseType = ReleaseToOS::Normal)
      REQUIRES(Region->MMLock) EXCLUDES(Region->FLLock);
  bool hasChanceToReleasePages(RegionInfo *Region, uptr BlockSize,
                               uptr BytesInFreeList, ReleaseToOS ReleaseType)
      REQUIRES(Region->MMLock, Region->FLLock);
  SinglyLinkedList<BatchGroupT>
  collectGroupsToRelease(RegionInfo *Region, const uptr BlockSize,
                         const uptr AllocatedUserEnd, const uptr CompactPtrBase)
      REQUIRES(Region->MMLock, Region->FLLock);
  PageReleaseContext
  markFreeBlocks(RegionInfo *Region, const uptr BlockSize,
                 const uptr AllocatedUserEnd, const uptr CompactPtrBase,
                 SinglyLinkedList<BatchGroupT> &GroupsToRelease)
      REQUIRES(Region->MMLock) EXCLUDES(Region->FLLock);

  void mergeGroupsToReleaseBack(RegionInfo *Region,
                                SinglyLinkedList<BatchGroupT> &GroupsToRelease)
      REQUIRES(Region->MMLock) EXCLUDES(Region->FLLock);

  // The minimum size of pushed blocks that we will try to release the pages in
  // that size class.
  uptr SmallerBlockReleasePageDelta = 0;
  atomic_s32 ReleaseToOsIntervalMs = {};
  RegionInfoAlloc<Config::getEnableMultiRegions()> RegionInfoAllocator;
  RegionInfoInterface<Config::getEnableMultiRegions()> RegionInfoManager;
};

template <typename Config>
void SizeClassAllocator64<Config>::init(s32 ReleaseToOsInterval)
    NO_THREAD_SAFETY_ANALYSIS {
  DCHECK(isAligned(reinterpret_cast<uptr>(this), alignof(ThisT)));

  const uptr PageSize = getPageSizeCached();
  const uptr GroupSize = (1UL << GroupSizeLog);
  const uptr PagesInGroup = GroupSize / PageSize;
  const uptr MinSizeClass = getSizeByClassId(1);
  // When trying to release pages back to memory, visiting smaller size
  // classes is expensive. Therefore, we only try to release smaller size
  // classes when the amount of free blocks goes over a certain threshold (See
  // the comment in releaseToOSMaybe() for more details). For example, for
  // size class 32, we only do the release when the size of free blocks is
  // greater than 97% of pages in a group. However, this may introduce another
  // issue that if the number of free blocks is bouncing between 97% ~ 100%.
  // Which means we may try many page releases but only release very few of
  // them (less than 3% in a group). Even though we have
  // `&ReleaseToOsIntervalMs` which slightly reduce the frequency of these
  // calls but it will be better to have another guard to mitigate this issue.
  //
  // Here we add another constraint on the minimum size requirement. The
  // constraint is determined by the size of in-use blocks in the minimal size
  // class. Take size class 32 as an example,
  //
  //   +-     one memory group      -+
  //   +----------------------+------+
  //   |  97% of free blocks  |      |
  //   +----------------------+------+
  //                           \    /
  //                      3% in-use blocks
  //
  //   * The release size threshold is 97%.
  //
  // The 3% size in a group is about 7 pages. For two consecutive
  // releaseToOSMaybe(), we require the difference between `PushedBlocks`
  // should be greater than 7 pages. This mitigates the page releasing
  // thrashing which is caused by memory usage bouncing around the threshold.
  // The smallest size class takes longest time to do the page release so we
  // use its size of in-use blocks as a heuristic.
  SmallerBlockReleasePageDelta = PagesInGroup * (1 + MinSizeClass / 16U) / 100;

  RegionInfoManager.init(RegionInfoAllocator);

  u32 Seed = getRandomSeedU32();
  for (uptr I = 0; I < NumClasses; I++)
    RegionInfoManager.getCurRegionInfo(I)->RandState = getRandomU32(&Seed);

  if (Config::getEnableContiguousRegions()) {
    ReservedMemoryT ReservedMemory = {};
    // Reserve the space required for the Primary.
    const char *PrimaryReserveName =
        SCUDO_FUCHSIA ? "scudo:primary" : "scudo:primary_reserve";
    if constexpr (DisablePtrCompaction) {
      // Block grouping requires the base address of a Region to be aligned
      // with GroupSize. A pointer is compacted according to the offset to the
      // base of a region so that it always meets the requirement. As a result
      // when compaction is disabled, it relies on the base address to be
      // aligned.
      CHECK(ReservedMemory.createAligned(/*Addr=*/0U, RegionSize * NumClasses,
                                         GroupSize, PrimaryReserveName));
    } else {
      CHECK(ReservedMemory.create(/*Addr=*/0U, RegionSize * NumClasses,
                                  PrimaryReserveName));
    }
    const uptr PrimaryBase = ReservedMemory.getBase();

    for (uptr I = 0; I < NumClasses; I++) {
      MemMapT RegionMemMap = ReservedMemory.dispatch(
          PrimaryBase + (I << RegionSizeLog), RegionSize);
      RegionInfo *Region = RegionInfoManager.getCurRegionInfo(I);

      initRegion<Config::getEnableRandomOffset()>(Region, I, RegionMemMap);
    }
    RegionInfoManager.shuffle(&Seed);
  }

  if constexpr (SCUDO_DEBUG && conditionVariableEnabled()) {
    // The binding should be done after region shuffling so that it won't bind
    // the FLLock from the wrong region.
    // This is only used for verification purposes when debugging is enabled.
    for (uptr I = 0; I < NumClasses; I++)
      RegionInfoManager.getCurRegionInfo(I)->FLLockCV.bindTestOnly(
          RegionInfoManager.getCurRegionInfo(I)->FLLock);
  }

  // The default value in the primary config has the higher priority.
  if (Config::getDefaultReleaseToOsIntervalMs() != INT32_MIN)
    ReleaseToOsInterval = Config::getDefaultReleaseToOsIntervalMs();
  setOption(Option::ReleaseInterval, static_cast<sptr>(ReleaseToOsInterval));
}

template <typename Config>
template <bool EnableRandomOffset>
void SizeClassAllocator64<Config>::initRegion(RegionInfo *Region, uptr ClassId,
                                              MemMapT MemMap)
    REQUIRES(Region->MMLock) {
  DCHECK(!Region->MemMapInfo.MemMap.isAllocated());
  DCHECK(MemMap.isAllocated());

  const uptr PageSize = getPageSizeCached();

  Region->MemMapInfo.MemMap = MemMap;

  Region->RegionBeg = MemMap.getBase();
  if constexpr (EnableRandomOffset) {
    Region->RegionBeg += (getRandomModN(&Region->RandState, 16) + 1) * PageSize;
  }

  const uptr BlockSize = getSizeByClassId(ClassId);
  // Releasing small blocks is expensive, set a higher threshold to avoid
  // frequent page releases.
  if (isSmallBlock(BlockSize)) {
    Region->ReleaseInfo.TryReleaseThreshold =
        PageSize * SmallerBlockReleasePageDelta;
  } else {
    Region->ReleaseInfo.TryReleaseThreshold =
        getMinReleaseAttemptSize(BlockSize);
  }
}

template <typename Config> void SizeClassAllocator64<Config>::unmapTestOnly() {
  for (uptr I = 0; I < NumClasses; I++) {
    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
    do {
      {
        ScopedLock ML(RegionInfoIter->MMLock);
        MemMapT MemMap = RegionInfoIter->MemMapInfo.MemMap;
        if (MemMap.isAllocated())
          MemMap.unmap();
      }
      RegionInfo *OldRegion = RegionInfoIter.get();
      ++RegionInfoIter;
      *OldRegion = {};
    } while (!RegionInfoIter.end());
  }
}

template <typename Config> void SizeClassAllocator64<Config>::zeroFreeBlocks() {
  for (uptr ClassId = 0; ClassId < NumClasses; ++ClassId) {
    if (ClassId == SizeClassMap::BatchClassId)
      continue;

    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(ClassId);
    do {
      RegionInfo *Region = RegionInfoIter.get();
      ScopedLock ML(Region->MMLock);
      ScopedFLLock FL(Region->FLLock, Region);
      const uptr BlockSize = getSizeByClassId(ClassId);
      for (BatchGroupT &BG : Region->FreeListInfo.BlockList) {
        for (const auto &It : BG.Batches) {
          for (u16 I = 0; I < It.getCount(); ++I) {
            void *BlockBegin = decompactPtr(ClassId, It.get(I));
            memset(BlockBegin, 0, BlockSize);
          }
        }
      }
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
  }
}

template <typename Config>
void SizeClassAllocator64<Config>::verifyAllBlocksAreReleasedTestOnly() {
  uptr NumRegionInfo = 0;
  // TODO: Verify all pointers belong to the correct region.
  // `BatchGroup` and `Batch` also use the blocks from BatchClass.
  uptr BatchClassUsedInFreeLists = 0;
  for (uptr I = 0; I < NumClasses; I++) {
    // We have to count BatchClassUsedInFreeLists in other regions first.
    if (I == SizeClassMap::BatchClassId)
      continue;
    for (auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
         !RegionInfoIter.end(); ++RegionInfoIter) {
      ++NumRegionInfo;

      ScopedLock ML(RegionInfoIter->MMLock);
      ScopedFLLock FL(RegionInfoIter->FLLock, RegionInfoIter.get());
      const uptr BlockSize = getSizeByClassId(I);
      uptr TotalBlocks = 0;
      for (BatchGroupT &BG : RegionInfoIter->FreeListInfo.BlockList) {
        // `BG::Batches` are `Batches`. +1 for `BatchGroup`.
        BatchClassUsedInFreeLists += BG.Batches.size() + 1;
        for (const auto &It : BG.Batches)
          TotalBlocks += It.getCount();
      }

      DCHECK_EQ(TotalBlocks,
                RegionInfoIter->MemMapInfo.AllocatedUser / BlockSize);
      DCHECK_EQ(RegionInfoIter->FreeListInfo.PushedBlocks,
                RegionInfoIter->FreeListInfo.PoppedBlocks);
    }
  }

  // Verify batch class blocks are correct across all regions.
  uptr TotalBatchBlocks = 0;
  uptr AllocatedBatchBlocks = 0;
  uptr BatchBlocksInUse = 0;

  for (auto RegionInfoIter =
           RegionInfoManager.getRegionInfoIter(SizeClassMap::BatchClassId);
       !RegionInfoIter.end(); ++RegionInfoIter) {
    ++NumRegionInfo;

    ScopedLock ML(RegionInfoIter->MMLock);
    ScopedFLLock FL(RegionInfoIter->FLLock, RegionInfoIter.get());
    const uptr BlockSize = getSizeByClassId(SizeClassMap::BatchClassId);
    for (BatchGroupT &BG : RegionInfoIter->FreeListInfo.BlockList) {
      if (LIKELY(!BG.Batches.empty())) {
        for (const auto &It : BG.Batches)
          TotalBatchBlocks += It.getCount();
      } else {
        // `BatchGroup` with empty freelist doesn't have `Batch`
        // record itself.
        ++TotalBatchBlocks;
      }
    }
    DCHECK_GE(RegionInfoIter->FreeListInfo.PoppedBlocks,
              RegionInfoIter->FreeListInfo.PushedBlocks);

    AllocatedBatchBlocks +=
        RegionInfoIter->MemMapInfo.AllocatedUser / BlockSize;
    BatchBlocksInUse += RegionInfoIter->FreeListInfo.PoppedBlocks -
                        RegionInfoIter->FreeListInfo.PushedBlocks;
  }

  DCHECK_EQ(TotalBatchBlocks + BatchClassUsedInFreeLists, AllocatedBatchBlocks);
  DCHECK_EQ(BatchBlocksInUse, BatchClassUsedInFreeLists);

  RegionInfoAllocator.verifyRegionInfoTestOnly(NumRegionInfo);
}

template <typename Config>
u16 SizeClassAllocator64<Config>::popBlocks(
    SizeClassAllocatorT *SizeClassAllocator, uptr ClassId, CompactPtrT *ToArray,
    const u16 MaxBlockCount) {
  DCHECK_LT(ClassId, NumClasses);

  {
    // Scan through all of the regions looking for regions with free blocks.
    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(ClassId);
    do {
      {
        ScopedFLLock FL(RegionInfoIter->FLLock, RegionInfoIter.get());
        u16 PopCount =
            popBlocksImpl(SizeClassAllocator, ClassId, RegionInfoIter.get(),
                          ToArray, MaxBlockCount);
        if (PopCount != 0U)
          return PopCount;
      }
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
  }

  auto TryPopulateRegion = [&](RegionInfo *Region,
                               bool *RegionExhausted) -> u16 {
    if constexpr (conditionVariableEnabled()) {
      return popBlocksWithCV(SizeClassAllocator, ClassId, Region, ToArray,
                             MaxBlockCount, RegionExhausted);
    } else {
      // When two threads compete for `Region->MMLock`, we only want one of
      // them to call populateFreeListAndPopBlocks(). To avoid both of them
      // doing that, always check the freelist before mapping new pages.
      ScopedLock ML(Region->MMLock);
      {
        ScopedFLLock FL(Region->FLLock, Region);
        u16 PopCount = popBlocksImpl(SizeClassAllocator, ClassId, Region,
                                     ToArray, MaxBlockCount);
        if (PopCount != 0U)
          return PopCount;
      }

      if (!Region->Exhausted) {
        u16 PopCount = populateFreeListAndPopBlocks(
            SizeClassAllocator, ClassId, Region, ToArray, MaxBlockCount);
        if (PopCount != 0U)
          return PopCount;
        if (Region->Exhausted)
          reportRegionExhausted(ClassId);
      }
      *RegionExhausted = Region->Exhausted;
      return 0U;
    }
  };

  // Try the current region first (O(1) fast path when it still has unmapped
  // space).
  RegionInfo *CurRegion = RegionInfoManager.getCurRegionInfo(ClassId);
  bool RegionExhausted = false;
  u16 PopCount = TryPopulateRegion(CurRegion, &RegionExhausted);
  if constexpr (!Config::getEnableMultiRegions()) {
    // Single region, there is nothing left to try to populate.
    return PopCount;
  }

  // Either we populated extra entries or there was an error, so return.
  if (PopCount != 0U || !RegionExhausted)
    return PopCount;

  // Before creating a new region, check older regions in case a concurrent
  // `releaseToOSMaybe()` returned free blocks to one of them.
  auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(ClassId);
  do {
    if (RegionInfoIter.get() != CurRegion) {
      RegionExhausted = false;
      PopCount = TryPopulateRegion(RegionInfoIter.get(), &RegionExhausted);
      if (PopCount != 0U || !RegionExhausted)
        return PopCount;
    }
    ++RegionInfoIter;
  } while (!RegionInfoIter.end());

  // Use this to check if another thread has created a new region and
  // become the new current region.
  RegionInfo *PrevCur = CurRegion;
  while (true) {
    // No `Region->MMLock` is held here, preserving the global lock order
    // `RegionInfoLock[ClassId] -> Region->MMLock -> Region->FLLock`.
    RegionInfo *Region = nullptr;
    // The compiler cannot figure out that all of this code is only ever
    // used if multi region is enabled. So add this check right here to
    // avoid an error about a non-existant getLock in a non-multi region
    // config.
    if constexpr (Config::getEnableMultiRegions()) {
      ScopedLock RL(RegionInfoManager.getLock(ClassId));
      RegionInfo *Cur = RegionInfoManager.getCurRegionInfo(ClassId);
      if (Cur == PrevCur) {
        // Need to create a new region.
        Region = populateNewRegion(ClassId);
        if (Region == nullptr)
          return 0;
        // If enough threads are allocating, there is a chance that the region
        // is exhausted by the time we try to populate. Therefore, keep
        // in the loop until the `TryPopulateRegion` actually populates
        // new entries or hits an error.
        PrevCur = Region;
      } else {
        // Another thread created a newer region while we scanned or waited
        // on the lock, skip creating a new region.
        PrevCur = Cur;
        Region = Cur;
      }
    }

    RegionExhausted = false;
    PopCount = TryPopulateRegion(Region, &RegionExhausted);
    if (PopCount != 0U || !RegionExhausted)
      return PopCount;
  }
}

template <typename Config>
u16 SizeClassAllocator64<Config>::popBlocksWithCV(
    SizeClassAllocatorT *SizeClassAllocator, uptr ClassId, RegionInfo *Region,
    CompactPtrT *ToArray, const u16 MaxBlockCount, bool *RegionExhausted) {
  u16 PopCount = 0;

  while (true) {
    // We only expect one thread doing the freelist refillment and other
    // threads will be waiting for either the completion of the
    // `populateFreeListAndPopBlocks()` or `pushBlocks()` called by other
    // threads.
    bool PopulateFreeList = false;
    {
      ScopedFLLock FL(Region->FLLock, Region);
      PopCount = popBlocksImpl(SizeClassAllocator, ClassId, Region, ToArray,
                               MaxBlockCount);
      if (PopCount != 0U)
        break;

      if (!Region->IsPopulatingFreeList) {
        Region->IsPopulatingFreeList = true;
        PopulateFreeList = true;
      }
    }

    if (PopulateFreeList) {
      {
        ScopedLock ML(Region->MMLock);

        // While waiting for `MMLock`, another thread may have pushed blocks or
        // `releaseToOSMaybe()` may have finished merging `GroupsToRelease` back
        // into the freelist. Always re-check the freelist before mapping new
        // pages.
        {
          ScopedFLLock FL(Region->FLLock, Region);
          PopCount = popBlocksImpl(SizeClassAllocator, ClassId, Region, ToArray,
                                   MaxBlockCount);
          if (PopCount != 0U) {
            Region->IsPopulatingFreeList = false;
            break;
          }
        }

        if (!Region->Exhausted) {
          PopCount = populateFreeListAndPopBlocks(
              SizeClassAllocator, ClassId, Region, ToArray, MaxBlockCount);
          if (Region->Exhausted)
            reportRegionExhausted(ClassId);
        }
        *RegionExhausted = Region->Exhausted;
      }

      {
        // Before reacquiring the `FLLock`, the freelist may be used up again
        // and some threads are waiting for the freelist refillment by the
        // current thread. It's important to set
        // `Region->IsPopulatingFreeList` to false so the threads about to
        // sleep will notice the status change.
        ScopedFLLock FL(Region->FLLock, Region);
        Region->IsPopulatingFreeList = false;
      }
      break;
    }

    // At here, there are two preconditions to be met before waiting,
    //   1. The freelist is empty.
    //   2. Region->IsPopulatingFreeList == true, i.e, someone is still doing
    //   `populateFreeListAndPopBlocks()`.
    //
    // Note that it has the chance that freelist is empty but
    // Region->IsPopulatingFreeList == false because all the new populated
    // blocks were used up right after the refillment. Therefore, we have to
    // check if someone is still populating the freelist.
    ScopedFLLock FL(Region->FLLock, Region);
    PopCount = popBlocksImpl(SizeClassAllocator, ClassId, Region, ToArray,
                             MaxBlockCount);
    if (PopCount != 0U)
      break;

    if (!Region->IsPopulatingFreeList)
      continue;

    // Now the freelist is empty and someone's doing the refillment. We will
    // wait until anyone refills the freelist or someone finishes doing
    // `populateFreeListAndPopBlocks()`. The refillment can be done by
    // `populateFreeListAndPopBlocks()`, `pushBlocks()`,
    // `pushBatchClassBlocks()` and `mergeGroupsToReleaseBack()`.
    ++Region->NumWaiting;
    Region->FLLockCV.wait(Region->FLLock);
    --Region->NumWaiting;

    PopCount = popBlocksImpl(SizeClassAllocator, ClassId, Region, ToArray,
                             MaxBlockCount);
    if (PopCount != 0U)
      break;
  }

  return PopCount;
}

template <typename Config>
u16 SizeClassAllocator64<Config>::popBlocksImpl(
    SizeClassAllocatorT *SizeClassAllocator, uptr ClassId, RegionInfo *Region,
    CompactPtrT *ToArray, const u16 MaxBlockCount) REQUIRES(Region->FLLock) {
  if (Region->FreeListInfo.BlockList.empty())
    return 0U;

  SinglyLinkedList<BatchT> &Batches =
      Region->FreeListInfo.BlockList.front()->Batches;

  if (Batches.empty()) {
    DCHECK_EQ(ClassId, SizeClassMap::BatchClassId);
    BatchGroupT *BG = Region->FreeListInfo.BlockList.front();
    Region->FreeListInfo.BlockList.pop_front();

    // Block used by `BatchGroup` is from BatchClassId. Turn the block into
    // `Batch` with single block.
    BatchT *TB = reinterpret_cast<BatchT *>(BG);
    ToArray[0] =
        compactPtr(SizeClassMap::BatchClassId, reinterpret_cast<uptr>(TB));
    Region->FreeListInfo.PoppedBlocks += 1;
    return 1U;
  }

  // So far, instead of always filling blocks to `MaxBlockCount`, we only
  // examine single `Batch` to minimize the time spent in the primary
  // allocator. Besides, the sizes of `Batch` and
  // `SizeClassAllocatorT::getMaxCached()` may also impact the time spent on
  // accessing the primary allocator.
  // TODO(chiahungduan): Evaluate if we want to always prepare `MaxBlockCount`
  // blocks and/or adjust the size of `Batch` according to
  // `SizeClassAllocatorT::getMaxCached()`.
  BatchT *B = Batches.front();
  DCHECK_NE(B, nullptr);
  DCHECK_GT(B->getCount(), 0U);

  // BachClassId should always take all blocks in the Batch. Read the
  // comment in `pushBatchClassBlocks()` for more details.
  const u16 PopCount = ClassId == SizeClassMap::BatchClassId
                           ? B->getCount()
                           : Min(MaxBlockCount, B->getCount());
  B->moveNToArray(ToArray, PopCount);

  // TODO(chiahungduan): The deallocation of unused BatchClassId blocks can be
  // done without holding `FLLock`.
  if (B->empty()) {
    Batches.pop_front();
    // `Batch` of BatchClassId is self-contained, no need to
    // deallocate. Read the comment in `pushBatchClassBlocks()` for more
    // details.
    if (ClassId != SizeClassMap::BatchClassId)
      SizeClassAllocator->deallocate(SizeClassMap::BatchClassId, B);

    if (Batches.empty()) {
      BatchGroupT *BG = Region->FreeListInfo.BlockList.front();
      Region->FreeListInfo.BlockList.pop_front();

      // We don't keep BatchGroup with zero blocks to avoid empty-checking
      // while allocating. Note that block used for constructing BatchGroup is
      // recorded as free blocks in the last element of BatchGroup::Batches.
      // Which means, once we pop the last Batch, the block is
      // implicitly deallocated.
      if (ClassId != SizeClassMap::BatchClassId)
        SizeClassAllocator->deallocate(SizeClassMap::BatchClassId, BG);
    }
  }

  Region->FreeListInfo.PoppedBlocks += PopCount;

  return PopCount;
}

template <typename Config>
typename SizeClassAllocator64<Config>::RegionInfo *
SizeClassAllocator64<Config>::populateNewRegion(uptr ClassId) {
  ReservedMemoryT ReservedMemory = {};
  const char *PrimaryReserveName =
      SCUDO_FUCHSIA ? "scudo:primary" : "scudo:primary_reserve";
  bool Created;
  if constexpr (DisablePtrCompaction) {
    Created = ReservedMemory.createAligned(
        /*Addr=*/0U, RegionSize, /*Alignment*/ 1UL << GroupSizeLog,
        PrimaryReserveName, MAP_ALLOWNOMEM);
  } else {
    Created = ReservedMemory.create(/*Addr=*/0U, RegionSize, PrimaryReserveName,
                                    MAP_ALLOWNOMEM);
  }
  if (UNLIKELY(!Created)) {
    Printf("Failed to create new region for size class %zu.\n",
           getSizeByClassId(ClassId));
    return nullptr;
  }

  RegionInfo *NewRegion = RegionInfoAllocator.allocate();
  if (NewRegion == nullptr) {
    ReservedMemory.release();
    Printf("Failed to allocate new region for size class %zu.\n",
           getSizeByClassId(ClassId));
    return nullptr;
  }

  if constexpr (SCUDO_DEBUG && conditionVariableEnabled()) {
    ScopedFLLock FL(NewRegion->FLLock, NewRegion);
    NewRegion->FLLockCV.bindTestOnly(NewRegion->FLLock);
  }

  u32 Seed = getRandomSeedU32();

  ScopedLock ML(NewRegion->MMLock);
  NewRegion->RandState = getRandomU32(&Seed);
  initRegion</*EnableRandomOffset=*/false>(
      NewRegion, ClassId,
      ReservedMemory.dispatch(ReservedMemory.getBase(),
                              ReservedMemory.getCapacity()));

  RegionInfoManager.pushRegionInfo(NewRegion, ClassId);
  return NewRegion;
}

template <typename Config>
u16 SizeClassAllocator64<Config>::populateFreeListAndPopBlocks(
    SizeClassAllocatorT *SizeClassAllocator, uptr ClassId, RegionInfo *Region,
    CompactPtrT *ToArray, const u16 MaxBlockCount) REQUIRES(Region->MMLock)
    EXCLUDES(Region->FLLock) {
  if (!Config::getEnableContiguousRegions() &&
      !Region->MemMapInfo.MemMap.isAllocated()) {
    ReservedMemoryT ReservedMemory;
    const char *PrimaryReserveName =
        SCUDO_FUCHSIA ? "scudo:primary" : "scudo:primary_reserve";
    bool Created;
    if constexpr (DisablePtrCompaction) {
      Created = ReservedMemory.createAligned(
          /*Addr=*/0U, RegionSize, /*Alignment*/ 1UL << GroupSizeLog,
          PrimaryReserveName, MAP_ALLOWNOMEM);
    } else {
      Created = ReservedMemory.create(/*Addr=*/0U, RegionSize,
                                      PrimaryReserveName, MAP_ALLOWNOMEM);
    }
    if (UNLIKELY(!Created)) {
      Printf("Can't reserve pages for size class %zu.\n",
             getSizeByClassId(ClassId));
      return 0U;
    }
    initRegion</*EnableRandomOffset=*/false>(
        Region, ClassId,
        ReservedMemory.dispatch(ReservedMemory.getBase(),
                                ReservedMemory.getCapacity()));
  }

  DCHECK(Region->MemMapInfo.MemMap.isAllocated());
  const uptr Size = getSizeByClassId(ClassId);
  const u16 MaxCount = SizeClassAllocatorT::getMaxCached(Size);
  const uptr RegionBeg = Region->RegionBeg;
  const uptr MappedUser = Region->MemMapInfo.MappedUser;
  const uptr TotalUserBytes =
      Region->MemMapInfo.AllocatedUser + MaxCount * Size;
  // Map more space for blocks, if necessary.
  if (TotalUserBytes > MappedUser) {
    // Do the mmap for the user memory.
    const uptr MapSize = roundUp(TotalUserBytes - MappedUser, MapSizeIncrement);
    const uptr RegionBase = RegionBeg - getRegionBase(Region);
    if (UNLIKELY(RegionBase + MappedUser + MapSize > RegionSize)) {
      Region->Exhausted = true;
      return 0U;
    }

    if (UNLIKELY(!Region->MemMapInfo.MemMap.remap(
            RegionBeg + MappedUser, MapSize, "scudo:primary",
            MAP_ALLOWNOMEM | MAP_RESIZABLE |
                (useMemoryTagging<Config>(Options.load()) ? MAP_MEMTAG : 0)))) {
      return 0U;
    }
    Region->MemMapInfo.MappedUser += MapSize;
    SizeClassAllocator->getStats().add(StatMapped, MapSize);
  }

  const u32 NumberOfBlocks =
      Min(MaxNumBatches * MaxCount,
          static_cast<u32>((Region->MemMapInfo.MappedUser -
                            Region->MemMapInfo.AllocatedUser) /
                           Size));
  DCHECK_GT(NumberOfBlocks, 0);

  constexpr u32 ShuffleArraySize = MaxNumBatches * MaxNumBlocksInBatch;
  CompactPtrT ShuffleArray[ShuffleArraySize];
  DCHECK_LE(NumberOfBlocks, ShuffleArraySize);

  uptr P = RegionBeg + Region->MemMapInfo.AllocatedUser;
  for (u32 I = 0; I < NumberOfBlocks; I++, P += Size) {
    ShuffleArray[I] = DisablePtrCompaction ? static_cast<CompactPtrT>(P)
                                           : compactPtrInternal(RegionBeg, P);
  }

  ScopedFLLock FL(Region->FLLock, Region);
  if (ClassId != SizeClassMap::BatchClassId) {
    u32 N = 1;
    uptr CurGroup = compactPtrGroup(ShuffleArray[0]);
    for (u32 I = 1; I < NumberOfBlocks; I++) {
      if (UNLIKELY(compactPtrGroup(ShuffleArray[I]) != CurGroup)) {
        shuffle(ShuffleArray + I - N, N, &Region->RandState);
        pushBlocksImpl(SizeClassAllocator, ClassId, Region,
                       ShuffleArray + I - N, N,
                       /*SameGroup=*/true);
        N = 1;
        CurGroup = compactPtrGroup(ShuffleArray[I]);
      } else {
        ++N;
      }
    }

    shuffle(ShuffleArray + NumberOfBlocks - N, N, &Region->RandState);
    pushBlocksImpl(SizeClassAllocator, ClassId, Region,
                   &ShuffleArray[NumberOfBlocks - N], N,
                   /*SameGroup=*/true);
  } else {
    pushBatchClassBlocks(Region, ShuffleArray, NumberOfBlocks);
  }

  const u16 PopCount = popBlocksImpl(SizeClassAllocator, ClassId, Region,
                                     ToArray, MaxBlockCount);
  DCHECK_NE(PopCount, 0U);

  // Note that `PushedBlocks` and `PoppedBlocks` are supposed to only record
  // the requests from `PushBlocks` and `PopBatch` which are external
  // interfaces. `populateFreeListAndPopBlocks` is the internal interface so
  // we should set the values back to avoid incorrectly setting the stats.
  Region->FreeListInfo.PushedBlocks -= NumberOfBlocks;

  const uptr AllocatedUser = Size * NumberOfBlocks;
  SizeClassAllocator->getStats().add(StatFree, AllocatedUser);
  Region->MemMapInfo.AllocatedUser += AllocatedUser;

  return PopCount;
}

template <typename Config>
void SizeClassAllocator64<Config>::pushBlocks(
    SizeClassAllocatorT *SizeClassAllocator, uptr ClassId, CompactPtrT *Array,
    u32 Size) {
  DCHECK_LT(ClassId, NumClasses);
  DCHECK_GT(Size, 0);

  // When multi-region support is enabled, we need to sort the array to
  // dispatch the blocks to different regions efficiently. If we don't put
  // BatchClass into groups, sorting is still necessary and it'll be handled
  // later in the function.
  if constexpr (!Config::getEnableMultiRegions()) {
    if (ClassId == SizeClassMap::BatchClassId) {
      RegionInfo *Region = RegionInfoManager.getCurRegionInfo(ClassId);
      ScopedFLLock FL(Region->FLLock, Region);
      pushBatchClassBlocks(Region, Array, Size);
      return;
    }
  }

  // TODO(cferris): Consider not doing grouping if the group size is not
  // greater than the block size within a certain scale.
  bool SameGroup = true;
  if ((GroupSizeLog < RegionSizeLog || Config::getEnableMultiRegions()) &&
      Size > 1) {
    // Sort the blocks such that blocks belonging to the same group are
    // ordered together.
    uptr FirstPtrGroup = compactPtrGroup(Array[0]);
    for (u32 I = 1; I < Size; ++I) {
      CompactPtrT Cur = Array[I];
      uptr CurPtrGroup = compactPtrGroup(Cur);
      SameGroup = SameGroup && CurPtrGroup == FirstPtrGroup;
      if (!SameGroup) {
        // Sorting only necessary if there are different groups.
        u32 J = I;
        while (J > 0 && CurPtrGroup < compactPtrGroup(Array[J - 1])) {
          Array[J] = Array[J - 1];
          --J;
        }
        Array[J] = Cur;
      }
    }
  }

  if constexpr (!Config::getEnableMultiRegions()) {
    RegionInfo *Region = RegionInfoManager.getCurRegionInfo(ClassId);
    ScopedFLLock FL(Region->FLLock, Region);
    pushBlocksImpl(SizeClassAllocator, ClassId, Region, Array, Size, SameGroup);
  } else {
    // `RegionBeg` is set once in `initRegion()` (before publication for new
    // regions, and before any block can be allocated from the initial region),
    // and `EnableRandomOffset` is disabled in multi-region mode, so each
    // region's address range is `[RegionBeg, RegionBeg + RegionSize)` without
    // acquiring `MMLock`.
    auto IsPtrInRegion = [](RegionInfo *Region, uptr Ptr) {
      DCHECK_NE(Region->RegionBeg, 0U);
      return Ptr >= Region->RegionBeg && Ptr < Region->RegionBeg + RegionSize;
    };

    u32 Cur = 0;
    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(ClassId);
    while (Cur < Size) {
      u32 FirstInRegion = Cur;
      uptr CurPtr = reinterpret_cast<uptr>(decompactPtr(ClassId, Array[Cur]));
      if (IsPtrInRegion(RegionInfoIter.get(), CurPtr)) {
        ++Cur;
        while (Cur < Size && IsPtrInRegion(RegionInfoIter.get(),
                                           reinterpret_cast<uptr>(decompactPtr(
                                               ClassId, Array[Cur])))) {
          ++Cur;
        }
        const u32 NumInRegion = Cur - FirstInRegion;
        const bool SameGroupInRegion =
            SameGroup || compactPtrGroup(Array[FirstInRegion]) ==
                             compactPtrGroup(Array[Cur - 1]);
        ScopedFLLock FL(RegionInfoIter->FLLock, RegionInfoIter.get());
        if (ClassId == SizeClassMap::BatchClassId) {
          pushBatchClassBlocks(RegionInfoIter.get(), Array + FirstInRegion,
                               NumInRegion);
        } else {
          pushBlocksImpl(SizeClassAllocator, ClassId, RegionInfoIter.get(),
                         Array + FirstInRegion, NumInRegion, SameGroupInRegion);
        }
      }
      ++RegionInfoIter;
      if (RegionInfoIter.end())
        break;
    }
    DCHECK_EQ(Cur, Size);
  }
}

// Push the blocks to their batch group. The layout will be like,
//
// FreeListInfo.BlockList - > BG -> BG -> BG
//                            |     |     |
//                            v     v     v
//                            TB    TB    TB
//                            |
//                            v
//                            TB
//
// Each BlockGroup(BG) will associate with unique group id and the free blocks
// are managed by a list of Batch(TB). To reduce the time of inserting blocks,
// BGs are sorted and the input `Array` are supposed to be sorted so that we can
// get better performance of maintaining sorted property. Use `SameGroup=true`
// to indicate that all blocks in the array are from the same group then we will
// skip checking the group id of each block.
template <typename Config>
void SizeClassAllocator64<Config>::pushBlocksImpl(
    SizeClassAllocatorT *SizeClassAllocator, uptr ClassId, RegionInfo *Region,
    CompactPtrT *Array, u32 Size, bool SameGroup) REQUIRES(Region->FLLock) {
  DCHECK_NE(ClassId, SizeClassMap::BatchClassId);
  DCHECK_GT(Size, 0U);

  auto CreateGroup = [&](uptr CompactPtrGroupBase) {
    BatchGroupT *BG = reinterpret_cast<BatchGroupT *>(
        SizeClassAllocator->getBatchClassBlock());
    BG->Batches.clear();
    BatchT *TB =
        reinterpret_cast<BatchT *>(SizeClassAllocator->getBatchClassBlock());
    TB->clear();

    BG->CompactPtrGroupBase = CompactPtrGroupBase;
    BG->Batches.push_front(TB);
    BG->BytesInBGAtLastCheckpoint = 0;
    BG->MaxCachedPerBatch = MaxNumBlocksInBatch;

    return BG;
  };

  auto InsertBlocks = [&](BatchGroupT *BG, CompactPtrT *Array, u32 Size) {
    SinglyLinkedList<BatchT> &Batches = BG->Batches;
    BatchT *CurBatch = Batches.front();
    DCHECK_NE(CurBatch, nullptr);

    for (u32 I = 0; I < Size;) {
      DCHECK_GE(BG->MaxCachedPerBatch, CurBatch->getCount());
      u16 UnusedSlots =
          static_cast<u16>(BG->MaxCachedPerBatch - CurBatch->getCount());
      if (UnusedSlots == 0) {
        CurBatch = reinterpret_cast<BatchT *>(
            SizeClassAllocator->getBatchClassBlock());
        CurBatch->clear();
        Batches.push_front(CurBatch);
        UnusedSlots = BG->MaxCachedPerBatch;
      }
      // `UnusedSlots` is u16 so the result will be also fit in u16.
      u16 AppendSize = static_cast<u16>(Min<u32>(UnusedSlots, Size - I));
      CurBatch->appendFromArray(&Array[I], AppendSize);
      I += AppendSize;
    }
  };

  Region->FreeListInfo.PushedBlocks += Size;
  BatchGroupT *Cur = Region->FreeListInfo.BlockList.front();

  // In the following, `Cur` always points to the BatchGroup for blocks that
  // will be pushed next. `Prev` is the element right before `Cur`.
  BatchGroupT *Prev = nullptr;

  while (Cur != nullptr &&
         compactPtrGroup(Array[0]) > Cur->CompactPtrGroupBase) {
    Prev = Cur;
    Cur = Cur->Next;
  }

  if (Cur == nullptr || compactPtrGroup(Array[0]) != Cur->CompactPtrGroupBase) {
    Cur = CreateGroup(compactPtrGroup(Array[0]));
    if (Prev == nullptr)
      Region->FreeListInfo.BlockList.push_front(Cur);
    else
      Region->FreeListInfo.BlockList.insert(Prev, Cur);
  }

  // All the blocks are from the same group, just push without checking group
  // id.
  if (SameGroup) {
    for (u32 I = 0; I < Size; ++I)
      DCHECK_EQ(compactPtrGroup(Array[I]), Cur->CompactPtrGroupBase);

    InsertBlocks(Cur, Array, Size);
    return;
  }

  // The blocks are sorted by group id. Determine the segment of group and
  // push them to their group together.
  u32 Count = 1;
  for (u32 I = 1; I < Size; ++I) {
    if (compactPtrGroup(Array[I - 1]) != compactPtrGroup(Array[I])) {
      DCHECK_EQ(compactPtrGroup(Array[I - 1]), Cur->CompactPtrGroupBase);
      InsertBlocks(Cur, Array + I - Count, Count);

      while (Cur != nullptr &&
             compactPtrGroup(Array[I]) > Cur->CompactPtrGroupBase) {
        Prev = Cur;
        Cur = Cur->Next;
      }

      if (Cur == nullptr ||
          compactPtrGroup(Array[I]) != Cur->CompactPtrGroupBase) {
        Cur = CreateGroup(compactPtrGroup(Array[I]));
        DCHECK_NE(Prev, nullptr);
        Region->FreeListInfo.BlockList.insert(Prev, Cur);
      }

      Count = 1;
    } else {
      ++Count;
    }
  }

  InsertBlocks(Cur, Array + Size - Count, Count);
}

template <typename Config>
void SizeClassAllocator64<Config>::pushBatchClassBlocks(RegionInfo *Region,
                                                        CompactPtrT *Array,
                                                        u32 Size)
    REQUIRES(Region->FLLock) {
  if constexpr (SCUDO_DEBUG) {
    // Verify that the Region passed in is actually a batch class region.
    bool IsBatchClass = false;
    auto RegionInfoIter =
        RegionInfoManager.getRegionInfoIter(SizeClassMap::BatchClassId);
    do {
      if (RegionInfoIter.get() == Region)
        IsBatchClass = true;
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
    CHECK(IsBatchClass);
  }

  // Free blocks are recorded by Batch in freelist for all
  // size-classes. In addition, Batch is allocated from BatchClassId.
  // In order not to use additional block to record the free blocks in
  // BatchClassId, they are self-contained. I.e., A Batch records the
  // block address of itself. See the figure below:
  //
  // Batch at 0xABCD
  // +----------------------------+
  // | Free blocks' addr          |
  // | +------+------+------+     |
  // | |0xABCD|...   |...   |     |
  // | +------+------+------+     |
  // +----------------------------+
  //
  // When we allocate all the free blocks in the Batch, the block used
  // by Batch is also free for use. We don't need to recycle the
  // Batch. Note that the correctness is maintained by the invariant,
  //
  //   Each popBlocks() request returns the entire Batch. Returning
  //   part of the blocks in a Batch is invalid.
  //
  // This ensures that Batch won't leak the address itself while it's
  // still holding other valid data.
  //
  // Besides, BatchGroup is also allocated from BatchClassId and has its
  // address recorded in the Batch too. To maintain the correctness,
  //
  //   The address of BatchGroup is always recorded in the last Batch
  //   in the freelist (also imply that the freelist should only be
  //   updated with push_front). Once the last Batch is popped,
  //   the block used by BatchGroup is also free for use.
  //
  // With this approach, the blocks used by BatchGroup and Batch are
  // reusable and don't need additional space for them.

  Region->FreeListInfo.PushedBlocks += Size;
  BatchGroupT *BG = Region->FreeListInfo.BlockList.front();

  if (BG == nullptr) {
    // Construct `BatchGroup` on the last element.
    BG = reinterpret_cast<BatchGroupT *>(
        decompactPtr(SizeClassMap::BatchClassId, Array[Size - 1]));
    --Size;
    BG->Batches.clear();
    // BatchClass hasn't enabled memory group. Use `0` to indicate there's no
    // memory group here.
    BG->CompactPtrGroupBase = 0;
    BG->BytesInBGAtLastCheckpoint = 0;
    BG->MaxCachedPerBatch = SizeClassAllocatorT::getMaxCached(
        getSizeByClassId(SizeClassMap::BatchClassId));

    Region->FreeListInfo.BlockList.push_front(BG);
  }

  if (UNLIKELY(Size == 0))
    return;

  // This happens under 2 cases.
  //   1. just allocated a new `BatchGroup`.
  //   2. Only 1 block is pushed when the freelist is empty.
  if (BG->Batches.empty()) {
    // Construct the `Batch` on the last element.
    BatchT *TB = reinterpret_cast<BatchT *>(
        decompactPtr(SizeClassMap::BatchClassId, Array[Size - 1]));
    TB->clear();
    // As mentioned above, addresses of `Batch` and `BatchGroup` are
    // recorded in the Batch.
    TB->add(Array[Size - 1]);
    TB->add(compactPtr(SizeClassMap::BatchClassId, reinterpret_cast<uptr>(BG)));
    --Size;
    BG->Batches.push_front(TB);
  }

  BatchT *CurBatch = BG->Batches.front();
  DCHECK_NE(CurBatch, nullptr);

  for (u32 I = 0; I < Size;) {
    u16 UnusedSlots =
        static_cast<u16>(BG->MaxCachedPerBatch - CurBatch->getCount());
    if (UnusedSlots == 0) {
      CurBatch = reinterpret_cast<BatchT *>(
          decompactPtr(SizeClassMap::BatchClassId, Array[I]));
      CurBatch->clear();
      // Self-contained
      CurBatch->add(Array[I]);
      ++I;
      // TODO(chiahungduan): Avoid the use of push_back() in `Batches` of
      // BatchClassId.
      BG->Batches.push_front(CurBatch);
      UnusedSlots = static_cast<u16>(BG->MaxCachedPerBatch - 1);
    }
    // `UnusedSlots` is u16 so the result will be also fit in u16.
    const u16 AppendSize = static_cast<u16>(Min<u32>(UnusedSlots, Size - I));
    CurBatch->appendFromArray(&Array[I], AppendSize);
    I += AppendSize;
  }
}

template <typename Config>
void SizeClassAllocator64<Config>::disable() NO_THREAD_SAFETY_ANALYSIS {
  // The BatchClassId must be locked last since other classes can use it.
  // Lock `RegionInfoLock` per class first so no new regions can be inserted
  // while we lock every region in ascending address order.
  for (sptr I = static_cast<sptr>(NumClasses) - 1; I >= 0; I--) {
    const uptr ClassId = static_cast<uptr>(I);
    if (ClassId == SizeClassMap::BatchClassId)
      continue;
    RegionInfoManager.lock(ClassId);
    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(ClassId);
    do {
      RegionInfo *Region = RegionInfoIter.get();
      Region->MMLock.lock();
      Region->FLLock.lock();
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
  }

  RegionInfoManager.lock(SizeClassMap::BatchClassId);
  auto RegionInfoIter =
      RegionInfoManager.getRegionInfoIter(SizeClassMap::BatchClassId);
  do {
    RegionInfo *Region = RegionInfoIter.get();
    Region->MMLock.lock();
    Region->FLLock.lock();
    ++RegionInfoIter;
  } while (!RegionInfoIter.end());
}

template <typename Config>
void SizeClassAllocator64<Config>::enable(bool IsChild)
    NO_THREAD_SAFETY_ANALYSIS {

  auto BatchRegionInfoIter =
      RegionInfoManager.getRegionInfoIter(SizeClassMap::BatchClassId);
  do {
    RegionInfo *BatchRegion = BatchRegionInfoIter.get();
    if constexpr (conditionVariableEnabled()) {
      if (IsChild) {
        BatchRegion->NumWaiting = 0;
        BatchRegion->IsPopulatingFreeList = false;
      } else if (BatchRegion->NumWaiting > 0) {
        BatchRegion->FLLockCV.notifyAll(BatchRegion->FLLock);
      }
    }
    BatchRegion->FLLock.unlock();
    BatchRegion->MMLock.unlock();
    ++BatchRegionInfoIter;
  } while (!BatchRegionInfoIter.end());
  RegionInfoManager.unlock(SizeClassMap::BatchClassId);

  for (uptr I = 0; I < NumClasses; I++) {
    if (I == SizeClassMap::BatchClassId)
      continue;

    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
    do {
      RegionInfo *Region = RegionInfoIter.get();
      if constexpr (conditionVariableEnabled()) {
        if (IsChild) {
          Region->NumWaiting = 0;
          Region->IsPopulatingFreeList = false;
        } else if (Region->NumWaiting > 0) {
          Region->FLLockCV.notifyAll(Region->FLLock);
        }
      }
      Region->FLLock.unlock();
      Region->MMLock.unlock();
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
    RegionInfoManager.unlock(I);
  }
}

template <typename Config>
template <typename F>
void SizeClassAllocator64<Config>::iterateOverBlocks(F Callback) {
  for (uptr I = 0; I < NumClasses; I++) {
    if (I == SizeClassMap::BatchClassId)
      continue;
    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
    do {
      RegionInfo *Region = RegionInfoIter.get();
      // TODO: The call of `iterateOverBlocks` requires disabling
      // SizeClassAllocator64. We may consider locking each region on demand
      // only.
      Region->FLLock.assertHeld();
      Region->MMLock.assertHeld();
      const uptr BlockSize = getSizeByClassId(I);
      const uptr From = Region->RegionBeg;
      const uptr To = From + Region->MemMapInfo.AllocatedUser;
      for (uptr Block = From; Block < To; Block += BlockSize)
        Callback(Block);
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
  }
}

template <typename Config>
void SizeClassAllocator64<Config>::getStats(ScopedString *Str) {
  // TODO(kostyak): get the RSS per region.
  Str->append("\nConfig Stats Primary64: ");
  Config::getConfigValues(Str);
  uptr TotalMapped = 0;
  uptr PoppedBlocks = 0;
  uptr PushedBlocks = 0;
  for (uptr I = 0; I < NumClasses; I++) {
    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
    do {
      {
        ScopedLock ML(RegionInfoIter->MMLock);
        TotalMapped += RegionInfoIter->MemMapInfo.MappedUser;
      }
      {
        ScopedFLLock FL(RegionInfoIter->FLLock, RegionInfoIter.get());
        PoppedBlocks += RegionInfoIter->FreeListInfo.PoppedBlocks;
        PushedBlocks += RegionInfoIter->FreeListInfo.PushedBlocks;
      }
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
  }
  const s32 IntervalMs = atomic_load_relaxed(&ReleaseToOsIntervalMs);
  Str->append("Stats: SizeClassAllocator64: %zuM mapped (%uM rss) in %zu "
              "allocations; remains %zu; ReleaseToOsIntervalMs = %d\n",
              TotalMapped >> 20, 0U, PoppedBlocks, PoppedBlocks - PushedBlocks,
              IntervalMs >= 0 ? IntervalMs : -1);

  for (uptr I = 0; I < NumClasses; I++) {
    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
    do {
      ScopedLock ML(RegionInfoIter->MMLock);
      ScopedFLLock FL(RegionInfoIter->FLLock, RegionInfoIter.get());
      getStats(Str, I, RegionInfoIter.get());
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
  }
}

template <typename Config>
void SizeClassAllocator64<Config>::getStats(ScopedString *Str, uptr ClassId,
                                            RegionInfo *Region)
    REQUIRES(Region->MMLock, Region->FLLock) {
  if (Region->MemMapInfo.MappedUser == 0)
    return;
  const uptr BlockSize = getSizeByClassId(ClassId);
  const uptr InUseBlocks =
      Region->FreeListInfo.PoppedBlocks - Region->FreeListInfo.PushedBlocks;
  const uptr BytesInFreeList =
      Region->MemMapInfo.AllocatedUser - InUseBlocks * BlockSize;
  uptr RegionPushedBytesDelta = 0;
  if (BytesInFreeList >= Region->ReleaseInfo.BytesInFreeListAtLastCheckpoint) {
    RegionPushedBytesDelta =
        BytesInFreeList - Region->ReleaseInfo.BytesInFreeListAtLastCheckpoint;
  }
  const uptr TotalChunks = Region->MemMapInfo.AllocatedUser / BlockSize;
  Str->append(
      "%s %02zu (%6zu): mapped: %6zuK popped: %7zu pushed: %7zu "
      "inuse: %6zu total: %6zu releases attempted: %6zu last "
      "released: %6zuK latest pushed bytes: %6zuK region: 0x%zx "
      "(0x%zx)",
      Region->Exhausted ? "E" : " ", ClassId, getSizeByClassId(ClassId),
      Region->MemMapInfo.MappedUser >> 10, Region->FreeListInfo.PoppedBlocks,
      Region->FreeListInfo.PushedBlocks, InUseBlocks, TotalChunks,
      Region->ReleaseInfo.NumReleasesAttempted,
      Region->ReleaseInfo.LastReleasedBytes >> 10, RegionPushedBytesDelta >> 10,
      Region->RegionBeg, getRegionBase(Region));
  const u64 CurTimeNs = getMonotonicTimeFast();
  const u64 LastReleaseAtNs = Region->ReleaseInfo.LastReleaseAtNs;
  if (LastReleaseAtNs != 0 && CurTimeNs != LastReleaseAtNs) {
    const u64 DiffSinceLastReleaseNs =
        CurTimeNs - Region->ReleaseInfo.LastReleaseAtNs;
    const u64 LastReleaseSecAgo = DiffSinceLastReleaseNs / 1000000000;
    const u64 LastReleaseMsAgo =
        (DiffSinceLastReleaseNs % 1000000000) / 1000000;
    Str->append(" Latest release: %6" PRIu64 ":%03" PRIu64 " seconds ago",
                LastReleaseSecAgo, LastReleaseMsAgo);
  }
  const s64 ResidentPages = Region->MemMapInfo.MemMap.getResidentPages();
  if (ResidentPages >= 0) {
    Str->append(" Resident Pages: %6" PRIu64, ResidentPages);
  }
  Str->append("\n");
}

template <typename Config>
void SizeClassAllocator64<Config>::getFragmentationInfo(ScopedString *Str) {
  Str->append(
      "Fragmentation Stats: SizeClassAllocator64: page size = %zu bytes\n",
      getPageSizeCached());

  for (uptr I = 1; I < NumClasses; I++) {
    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
    do {
      ScopedLock ML(RegionInfoIter->MMLock);
      getRegionFragmentationInfo(RegionInfoIter.get(), I, Str);
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
  }
}

template <typename Config>
void SizeClassAllocator64<Config>::getRegionFragmentationInfo(
    RegionInfo *Region, uptr ClassId, ScopedString *Str)
    REQUIRES(Region->MMLock) {
  const uptr BlockSize = getSizeByClassId(ClassId);
  const uptr AllocatedUserEnd =
      Region->MemMapInfo.AllocatedUser + Region->RegionBeg;

  SinglyLinkedList<BatchGroupT> GroupsToRelease;
  {
    ScopedFLLock FL(Region->FLLock, Region);
    GroupsToRelease = Region->FreeListInfo.BlockList;
    Region->FreeListInfo.BlockList.clear();
  }

  FragmentationRecorder Recorder;
  if (!GroupsToRelease.empty()) {
    PageReleaseContext Context =
        markFreeBlocks(Region, BlockSize, AllocatedUserEnd, Region->RegionBeg,
                       GroupsToRelease);
    auto SkipRegion = [](UNUSED uptr RegionIndex) { return false; };
    releaseFreeMemoryToOS(Context, Recorder, SkipRegion);

    mergeGroupsToReleaseBack(Region, GroupsToRelease);
  }

  ScopedFLLock FL(Region->FLLock, Region);
  const uptr PageSize = getPageSizeCached();
  const uptr TotalBlocks = Region->MemMapInfo.AllocatedUser / BlockSize;
  const uptr InUseBlocks =
      Region->FreeListInfo.PoppedBlocks - Region->FreeListInfo.PushedBlocks;
  const uptr AllocatedPagesCount =
      roundUp(Region->MemMapInfo.AllocatedUser, PageSize) / PageSize;
  DCHECK_GE(AllocatedPagesCount, Recorder.getReleasedPagesCount());
  const uptr InUsePages =
      AllocatedPagesCount - Recorder.getReleasedPagesCount();
  const uptr InUseBytes = InUsePages * PageSize;

  uptr Integral;
  uptr Fractional;
  computePercentage(BlockSize * InUseBlocks, InUseBytes, &Integral,
                    &Fractional);
  Str->append("  %02zu (%6zu): inuse/total blocks: %6zu/%6zu inuse/total "
              "pages: %6zu/%6zu inuse bytes: %6zuK util: %3zu.%02zu%%\n",
              ClassId, BlockSize, InUseBlocks, TotalBlocks, InUsePages,
              AllocatedPagesCount, InUseBytes >> 10, Integral, Fractional);
}

template <typename Config>
void SizeClassAllocator64<Config>::getMemoryGroupFragmentationInfoInRegion(
    RegionInfo *Region, uptr ClassId, ScopedString *Str)
    REQUIRES(Region->MMLock) EXCLUDES(Region->FLLock) {
  const uptr BlockSize = getSizeByClassId(ClassId);
  const uptr AllocatedUserEnd =
      Region->MemMapInfo.AllocatedUser + Region->RegionBeg;

  SinglyLinkedList<BatchGroupT> GroupsToRelease;
  {
    ScopedFLLock FL(Region->FLLock, Region);
    GroupsToRelease = Region->FreeListInfo.BlockList;
    Region->FreeListInfo.BlockList.clear();
  }

  constexpr uptr GroupSize = (1UL << GroupSizeLog);
  constexpr uptr MaxNumGroups = RegionSize / GroupSize;

  MemoryGroupFragmentationRecorder<GroupSize, MaxNumGroups> Recorder;
  if (!GroupsToRelease.empty()) {
    PageReleaseContext Context =
        markFreeBlocks(Region, BlockSize, AllocatedUserEnd, Region->RegionBeg,
                       GroupsToRelease);
    auto SkipRegion = [](UNUSED uptr RegionIndex) { return false; };
    releaseFreeMemoryToOS(Context, Recorder, SkipRegion);

    mergeGroupsToReleaseBack(Region, GroupsToRelease);
  }

  Str->append("MemoryGroupFragmentationInfo in Region %zu (%zu)\n", ClassId,
              BlockSize);

  const uptr MaxNumGroupsInUse =
      roundUp(Region->MemMapInfo.AllocatedUser, GroupSize) / GroupSize;
  for (uptr I = 0; I < MaxNumGroupsInUse; ++I) {
    uptr Integral;
    uptr Fractional;
    computePercentage(Recorder.NumPagesInOneGroup - Recorder.getNumFreePages(I),
                      Recorder.NumPagesInOneGroup, &Integral, &Fractional);
    Str->append("MemoryGroup #%zu (0x%zx): util: %3zu.%02zu%%\n", I,
                Region->RegionBeg + I * GroupSize, Integral, Fractional);
  }
}

template <typename Config>
void SizeClassAllocator64<Config>::getMemoryGroupFragmentationInfo(
    ScopedString *Str) {
  Str->append(
      "Fragmentation Stats: SizeClassAllocator64: page size = %zu bytes\n",
      getPageSizeCached());

  for (uptr I = 1; I < NumClasses; I++) {
    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
    do {
      ScopedLock ML(RegionInfoIter->MMLock);
      getMemoryGroupFragmentationInfoInRegion(RegionInfoIter.get(), I, Str);
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
  }
}

template <typename Config>
bool SizeClassAllocator64<Config>::setOption(Option O, sptr Value) {
  if (O == Option::ReleaseInterval) {
    const s32 Interval =
        Max(Min(static_cast<s32>(Value), Config::getMaxReleaseToOsIntervalMs()),
            Config::getMinReleaseToOsIntervalMs());
    atomic_store_relaxed(&ReleaseToOsIntervalMs, Interval);
    return true;
  }
  // Not supported by the Primary, but not an error either.
  return true;
}

template <typename Config>
uptr SizeClassAllocator64<Config>::tryReleaseToOS(uptr ClassId,
                                                  ReleaseToOS ReleaseType) {
  uptr TotalBytesReleased = 0;
  auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(ClassId);
  do {
    // Note that the tryLock() can fail under certain circumstances. Since
    // this should be a rare occurrence, there is no need to do anything to
    // force at least one call to `releaseToOSMaybe()`.
    if (RegionInfoIter->MMLock.tryLock()) {
      uptr BytesReleased =
          releaseToOSMaybe(RegionInfoIter.get(), ClassId, ReleaseType);
      RegionInfoIter->MMLock.unlock();
      TotalBytesReleased += BytesReleased;
    }
    ++RegionInfoIter;
  } while (!RegionInfoIter.end());
  return TotalBytesReleased;
}

template <typename Config>
uptr SizeClassAllocator64<Config>::releaseToOS(ReleaseToOS ReleaseType) {
  SCUDO_SCOPED_TRACE(GetPrimaryReleaseToOSTraceName(ReleaseType));

  uptr TotalReleasedBytes = 0;
  for (uptr I = 0; I < NumClasses; I++) {
    if (I == SizeClassMap::BatchClassId)
      continue;

    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
    do {
      if (ReleaseType == ReleaseToOS::ForceFast) {
        // Never wait for the lock, always move on if there is already
        // a release operation in progress.
        if (RegionInfoIter->MMLock.tryLock()) {
          TotalReleasedBytes +=
              releaseToOSMaybe(RegionInfoIter.get(), I, ReleaseType);
          RegionInfoIter->MMLock.unlock();
        }
      } else {
        ScopedLock ML(RegionInfoIter->MMLock);
        TotalReleasedBytes +=
            releaseToOSMaybe(RegionInfoIter.get(), I, ReleaseType);
      }
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
  }
  return TotalReleasedBytes;
}

template <typename Config>
BlockInfo SizeClassAllocator64<Config>::findNearestBlock(uptr Ptr)
    NO_THREAD_SAFETY_ANALYSIS {
  uptr ClassId;
  uptr MinDistance = ~static_cast<uptr>(1);
  BlockInfo B = {};
  for (uptr I = 0; I != NumClasses; ++I) {
    if (I == SizeClassMap::BatchClassId)
      continue;

    auto RegionInfoIter = RegionInfoManager.getRegionInfoIter(I);
    do {
      ScopedLock ML(RegionInfoIter->MMLock);
      uptr Begin = RegionInfoIter->RegionBeg;
      uptr End = Begin + RegionInfoIter->MemMapInfo.AllocatedUser;
      if (Begin <= End && End - Begin >= SizeClassMap::getSizeByClassId(I)) {
        uptr RegionDistance;
        if (Begin <= Ptr) {
          if (Ptr < End)
            RegionDistance = 0;
          else
            RegionDistance = Ptr - End;
        } else {
          RegionDistance = Begin - Ptr;
        }

        if (RegionDistance < MinDistance) {
          MinDistance = RegionDistance;
          ClassId = I;
          B.RegionBegin = Begin;
          B.RegionEnd = End;
          if (MinDistance == 0)
            break;
        }
      }
      ++RegionInfoIter;
    } while (!RegionInfoIter.end());
    if (MinDistance == 0)
      break;
  }

  if (MinDistance > 8192) {
    return {};
  }

  B.BlockSize = SizeClassMap::getSizeByClassId(ClassId);
  B.BlockBegin = B.RegionBegin + uptr(sptr(Ptr - B.RegionBegin) /
                                      sptr(B.BlockSize) * sptr(B.BlockSize));
  while (B.BlockBegin < B.RegionBegin)
    B.BlockBegin += B.BlockSize;
  while (B.RegionEnd < B.BlockBegin + B.BlockSize)
    B.BlockBegin -= B.BlockSize;
  return B;
}

template <typename Config>
uptr SizeClassAllocator64<Config>::releaseToOSMaybe(RegionInfo *Region,
                                                    uptr ClassId,
                                                    ReleaseToOS ReleaseType)
    REQUIRES(Region->MMLock) EXCLUDES(Region->FLLock) {
  const uptr BlockSize = getSizeByClassId(ClassId);
  uptr BytesInFreeList;
  const uptr AllocatedUserEnd =
      Region->MemMapInfo.AllocatedUser + Region->RegionBeg;
  uptr RegionPushedBytesDelta = 0;
  SinglyLinkedList<BatchGroupT> GroupsToRelease;

  {
    ScopedFLLock FL(Region->FLLock, Region);

    BytesInFreeList =
        Region->MemMapInfo.AllocatedUser - (Region->FreeListInfo.PoppedBlocks -
                                            Region->FreeListInfo.PushedBlocks) *
                                               BlockSize;
    if (UNLIKELY(BytesInFreeList == 0))
      return 0;

    // ==================================================================== //
    // 1. Check if we have enough free blocks and if it's worth doing a page
    //    release.
    // ==================================================================== //
    if (ReleaseType != ReleaseToOS::ForceAll &&
        !hasChanceToReleasePages(Region, BlockSize, BytesInFreeList,
                                 ReleaseType)) {
      return 0;
    }

    // Given that we will unlock the freelist for block operations, cache the
    // value here so that when we are adapting the `TryReleaseThreshold`
    // later, we are using the right metric.
    RegionPushedBytesDelta =
        BytesInFreeList > Region->ReleaseInfo.BytesInFreeListAtLastCheckpoint
            ? BytesInFreeList -
                  Region->ReleaseInfo.BytesInFreeListAtLastCheckpoint
            : 0;

    // ==================================================================== //
    // 2. Determine which groups can release the pages. Use a heuristic to
    //    gather groups that are candidates for doing a release.
    // ==================================================================== //
    if (ReleaseType == ReleaseToOS::ForceAll) {
      GroupsToRelease = Region->FreeListInfo.BlockList;
      Region->FreeListInfo.BlockList.clear();
    } else {
      GroupsToRelease = collectGroupsToRelease(
          Region, BlockSize, AllocatedUserEnd, Region->RegionBeg);
    }
    if (GroupsToRelease.empty())
      return 0;
  }

  // The following steps contribute to the majority time spent in page
  // releasing thus we increment the counter here.
  ++Region->ReleaseInfo.NumReleasesAttempted;

  // Note that we have extracted the `GroupsToRelease` from region freelist.
  // It's safe to let pushBlocks()/popBlocks() access the remaining region
  // freelist. In the steps 3 and 4, we will temporarily release the FLLock
  // and lock it again before step 5.

  // ==================================================================== //
  // 3. Mark the free blocks in `GroupsToRelease` in the `PageReleaseContext`.
  //    Then we can tell which pages are in-use by querying
  //    `PageReleaseContext`.
  // ==================================================================== //

  // Only add trace point after the quick returns have occurred to avoid
  // incurring performance penalties. Most of the time in this function
  // will be the mark free blocks call and the actual release to OS call.
  SCUDO_SCOPED_TRACE(GetPrimaryReleaseToOSMaybeTraceName(ReleaseType));

  PageReleaseContext Context = markFreeBlocks(
      Region, BlockSize, AllocatedUserEnd, Region->RegionBeg, GroupsToRelease);
  if (UNLIKELY(!Context.hasBlockMarked())) {
    mergeGroupsToReleaseBack(Region, GroupsToRelease);
    return 0;
  }

  // ==================================================================== //
  // 4. Release the unused physical pages back to the OS.
  // ==================================================================== //
  RegionReleaseRecorder<MemMapT> Recorder(&Region->MemMapInfo.MemMap,
                                          Region->RegionBeg,
                                          Context.getReleaseOffset());
  auto SkipRegion = [](UNUSED uptr RegionIndex) { return false; };
  releaseFreeMemoryToOS(Context, Recorder, SkipRegion);
  if (Recorder.getReleasedBytes() > 0) {
    // This is the case that we didn't hit the release threshold but it has
    // been past a certain period of time. Thus we try to release some pages
    // and if it does release some additional pages, it's hint that we are
    // able to lower the threshold. Currently, this case happens when the
    // `RegionPushedBytesDelta` is over half of the `TryReleaseThreshold`. As
    // a result, we shrink the threshold to half accordingly.
    // TODO(chiahungduan): Apply the same adjustment strategy to small blocks.
    if (!isSmallBlock(BlockSize)) {
      if (RegionPushedBytesDelta < Region->ReleaseInfo.TryReleaseThreshold &&
          Recorder.getReleasedBytes() >
              Region->ReleaseInfo.LastReleasedBytes +
                  getMinReleaseAttemptSize(BlockSize)) {
        Region->ReleaseInfo.TryReleaseThreshold =
            Max(Region->ReleaseInfo.TryReleaseThreshold / 2,
                getMinReleaseAttemptSize(BlockSize));
      }
    }

    Region->ReleaseInfo.BytesInFreeListAtLastCheckpoint = BytesInFreeList;
    Region->ReleaseInfo.LastReleasedBytes = Recorder.getReleasedBytes();
  }
  Region->ReleaseInfo.LastReleaseAtNs = getMonotonicTimeFast();

  if (Region->ReleaseInfo.PendingPushedBytesDelta > 0) {
    // Instead of increasing the threshold by the amount of
    // `PendingPushedBytesDelta`, we only increase half of the amount so that
    // it won't be a leap (which may lead to higher memory pressure) because
    // of certain memory usage bursts which don't happen frequently.
    Region->ReleaseInfo.TryReleaseThreshold +=
        Region->ReleaseInfo.PendingPushedBytesDelta / 2;
    // This is another guard of avoiding the growth of threshold indefinitely.
    // Note that we may consider to make this configurable if we have a better
    // way to model this.
    Region->ReleaseInfo.TryReleaseThreshold = Min<uptr>(
        Region->ReleaseInfo.TryReleaseThreshold, (1UL << GroupSizeLog) / 2);
    Region->ReleaseInfo.PendingPushedBytesDelta = 0;
  }

  // ====================================================================== //
  // 5. Merge the `GroupsToRelease` back to the freelist.
  // ====================================================================== //
  mergeGroupsToReleaseBack(Region, GroupsToRelease);

  return Recorder.getReleasedBytes();
}

template <typename Config>
bool SizeClassAllocator64<Config>::hasChanceToReleasePages(
    RegionInfo *Region, uptr BlockSize, uptr BytesInFreeList,
    ReleaseToOS ReleaseType) REQUIRES(Region->MMLock, Region->FLLock) {
  DCHECK_GE(Region->FreeListInfo.PoppedBlocks,
            Region->FreeListInfo.PushedBlocks);
  // Always update `BytesInFreeListAtLastCheckpoint` with the smallest value
  // so that we won't underestimate the releasable pages. For example, the
  // following is the region usage,
  //
  //  BytesInFreeListAtLastCheckpoint   AllocatedUser
  //                v                         v
  //  |--------------------------------------->
  //         ^                   ^
  //  BytesInFreeList     ReleaseThreshold
  //
  // In general, if we have collected enough bytes and the amount of free
  // bytes meets the ReleaseThreshold, we will try to do page release. If we
  // don't update `BytesInFreeListAtLastCheckpoint` when the current
  // `BytesInFreeList` is smaller, we may take longer time to wait for enough
  // freed blocks because we miss the bytes between
  // (BytesInFreeListAtLastCheckpoint - BytesInFreeList).
  if (BytesInFreeList <= Region->ReleaseInfo.BytesInFreeListAtLastCheckpoint) {
    Region->ReleaseInfo.BytesInFreeListAtLastCheckpoint = BytesInFreeList;
  }

  const uptr RegionPushedBytesDelta =
      BytesInFreeList - Region->ReleaseInfo.BytesInFreeListAtLastCheckpoint;

  if (ReleaseType == ReleaseToOS::Normal) {
    if (RegionPushedBytesDelta < Region->ReleaseInfo.TryReleaseThreshold / 2)
      return false;

    const s64 IntervalMs = atomic_load_relaxed(&ReleaseToOsIntervalMs);
    if (IntervalMs < 0)
      return false;

    const u64 IntervalNs = static_cast<u64>(IntervalMs) * 1000000;
    const u64 CurTimeNs = getMonotonicTimeFast();
    const u64 DiffSinceLastReleaseNs =
        CurTimeNs - Region->ReleaseInfo.LastReleaseAtNs;

    // At here, `RegionPushedBytesDelta` is more than half of
    // `TryReleaseThreshold`. If the last release happened 2 release interval
    // before, we will still try to see if there's any chance to release some
    // memory even it doesn't exceed the threshold.
    if (RegionPushedBytesDelta < Region->ReleaseInfo.TryReleaseThreshold) {
      // We want the threshold to have a shorter response time to the variant
      // memory usage patterns. According to data collected during experiments
      // (which were done with 1, 2, 4, 8 intervals), `2` strikes the better
      // balance between the memory usage and number of page release attempts.
      if (DiffSinceLastReleaseNs < 2 * IntervalNs)
        return false;
    } else if (DiffSinceLastReleaseNs < IntervalNs) {
      // `TryReleaseThreshold` is capped by (1UL << GroupSizeLog) / 2). If
      // RegionPushedBytesDelta grows to twice the threshold, it implies some
      // huge deallocations have happened so we better try to release some
      // pages. Note this tends to happen for larger block sizes.
      if (RegionPushedBytesDelta > (1ULL << GroupSizeLog))
        return true;

      // In this case, we are over the threshold but we just did some page
      // release in the same release interval. This is a hint that we may want
      // a higher threshold so that we can release more memory at once.
      // `TryReleaseThreshold` will be adjusted according to how many bytes
      // are not released, i.e., the `PendingPushedBytesdelta` here.
      // TODO(chiahungduan): Apply the same adjustment strategy to small
      // blocks.
      if (!isSmallBlock(BlockSize))
        Region->ReleaseInfo.PendingPushedBytesDelta = RegionPushedBytesDelta;

      // Memory was returned recently.
      return false;
    }
  } // if (ReleaseType == ReleaseToOS::Normal)

  return true;
}

template <typename Config>
SinglyLinkedList<typename SizeClassAllocator64<Config>::BatchGroupT>
SizeClassAllocator64<Config>::collectGroupsToRelease(
    RegionInfo *Region, const uptr BlockSize, const uptr AllocatedUserEnd,
    const uptr CompactPtrBase) REQUIRES(Region->MMLock, Region->FLLock) {
  const uptr GroupSize = (1UL << GroupSizeLog);
  const uptr PageSize = getPageSizeCached();
  SinglyLinkedList<BatchGroupT> GroupsToRelease;

  // We are examining each group and will take the minimum distance to the
  // release threshold as the next `TryReleaseThreshold`. Note that if the
  // size of free blocks has reached the release threshold, the distance to
  // the next release will be PageSize * SmallerBlockReleasePageDelta. See the
  // comment on `SmallerBlockReleasePageDelta` for more details.
  uptr MinDistToThreshold = GroupSize;

  for (BatchGroupT *BG = Region->FreeListInfo.BlockList.front(),
                   *Prev = nullptr;
       BG != nullptr;) {
    // Group boundary is always GroupSize-aligned from CompactPtr base. The
    // layout of memory groups is like,
    //
    //     (CompactPtrBase)
    // #1 CompactPtrGroupBase   #2 CompactPtrGroupBase            ...
    //           |                       |                       |
    //           v                       v                       v
    //           +-----------------------+-----------------------+
    //            \                     / \                     /
    //             ---   GroupSize   ---   ---   GroupSize   ---
    //
    // After decompacting the CompactPtrGroupBase, we expect the alignment
    // property is held as well.
    const uptr BatchGroupBase =
        decompactGroupBase(CompactPtrBase, BG->CompactPtrGroupBase);
    DCHECK_LE(Region->RegionBeg, BatchGroupBase);
    DCHECK_GE(AllocatedUserEnd, BatchGroupBase);
    DCHECK_EQ((BatchGroupBase - Region->RegionBeg) % GroupSize, 0U);
    // Batches are pushed in front of BG.Batches. The first one may
    // not have all caches used.
    const uptr NumBlocks = (BG->Batches.size() - 1) * BG->MaxCachedPerBatch +
                           BG->Batches.front()->getCount();
    const uptr BytesInBG = NumBlocks * BlockSize;

    if (BytesInBG <= BG->BytesInBGAtLastCheckpoint) {
      BG->BytesInBGAtLastCheckpoint = BytesInBG;
      Prev = BG;
      BG = BG->Next;
      continue;
    }

    const uptr PushedBytesDelta = BytesInBG - BG->BytesInBGAtLastCheckpoint;
    if (PushedBytesDelta < getMinReleaseAttemptSize(BlockSize)) {
      Prev = BG;
      BG = BG->Next;
      continue;
    }

    // Given the randomness property, we try to release the pages only if the
    // bytes used by free blocks exceed certain proportion of group size. Note
    // that this heuristic only applies when all the spaces in a BatchGroup
    // are allocated.
    if (isSmallBlock(BlockSize)) {
      const uptr BatchGroupEnd = BatchGroupBase + GroupSize;
      const uptr AllocatedGroupSize = AllocatedUserEnd >= BatchGroupEnd
                                          ? GroupSize
                                          : AllocatedUserEnd - BatchGroupBase;
      const uptr ReleaseThreshold =
          (AllocatedGroupSize * (100 - 1U - BlockSize / 16U)) / 100U;
      const bool HighDensity = BytesInBG >= ReleaseThreshold;
      const bool MayHaveReleasedAll = NumBlocks >= (GroupSize / BlockSize);
      // If all blocks in the group are released, we will do range marking
      // which is fast. Otherwise, we will wait until we have accumulated
      // a certain amount of free memory.
      const bool ReachReleaseDelta =
          MayHaveReleasedAll
              ? true
              : PushedBytesDelta >= PageSize * SmallerBlockReleasePageDelta;

      if (!HighDensity) {
        DCHECK_LE(BytesInBG, ReleaseThreshold);
        // The following is the usage of a memory group,
        //
        //     BytesInBG             ReleaseThreshold
        //  /             \                 v
        //  +---+---------------------------+-----+
        //  |   |         |                 |     |
        //  +---+---------------------------+-----+
        //       \        /                       ^
        //    PushedBytesDelta                 GroupEnd
        MinDistToThreshold =
            Min(MinDistToThreshold,
                ReleaseThreshold - BytesInBG + PushedBytesDelta);
      } else {
        // If it reaches high density at this round, the next time we will try
        // to release is based on SmallerBlockReleasePageDelta
        MinDistToThreshold =
            Min(MinDistToThreshold, PageSize * SmallerBlockReleasePageDelta);
      }

      if (!HighDensity || !ReachReleaseDelta) {
        Prev = BG;
        BG = BG->Next;
        continue;
      }
    }

    // If `BG` is the first BatchGroupT in the list, we only need to advance
    // `BG` and call FreeListInfo.BlockList::pop_front(). No update is needed
    // for `Prev`.
    //
    //         (BG)   (BG->Next)
    // Prev     Cur      BG
    //   |       |       |
    //   v       v       v
    //  nil     +--+    +--+
    //          |X | -> |  | -> ...
    //          +--+    +--+
    //
    // Otherwise, `Prev` will be used to extract the `Cur` from the
    // `FreeListInfo.BlockList`.
    //
    //         (BG)   (BG->Next)
    // Prev     Cur      BG
    //   |       |       |
    //   v       v       v
    //  +--+    +--+    +--+
    //  |  | -> |X | -> |  | -> ...
    //  +--+    +--+    +--+
    //
    // After FreeListInfo.BlockList::extract(),
    //
    // Prev     Cur       BG
    //   |       |        |
    //   v       v        v
    //  +--+    +--+     +--+
    //  |  |-+  |X |  +->|  | -> ...
    //  +--+ |  +--+  |  +--+
    //       +--------+
    //
    // Note that we need to advance before pushing this BatchGroup to
    // GroupsToRelease because it's a destructive operation.

    BatchGroupT *Cur = BG;
    BG = BG->Next;

    // Ideally, we may want to update this only after successful release.
    // However, for smaller blocks, each block marking is a costly operation.
    // Therefore, we update it earlier.
    // TODO: Consider updating this after releasing pages if `ReleaseRecorder`
    // can tell the released bytes in each group.
    Cur->BytesInBGAtLastCheckpoint = BytesInBG;

    if (Prev != nullptr)
      Region->FreeListInfo.BlockList.extract(Prev, Cur);
    else
      Region->FreeListInfo.BlockList.pop_front();
    GroupsToRelease.push_back(Cur);
  }

  // Only small blocks have the adaptive `TryReleaseThreshold`.
  if (isSmallBlock(BlockSize)) {
    // If the MinDistToThreshold is not updated, that means each memory group
    // may have only pushed less than a page size. In that case, just set it
    // back to normal.
    if (MinDistToThreshold == GroupSize)
      MinDistToThreshold = PageSize * SmallerBlockReleasePageDelta;
    Region->ReleaseInfo.TryReleaseThreshold = MinDistToThreshold;
  }

  return GroupsToRelease;
}

template <typename Config>
PageReleaseContext SizeClassAllocator64<Config>::markFreeBlocks(
    RegionInfo *Region, const uptr BlockSize, const uptr AllocatedUserEnd,
    const uptr CompactPtrBase, SinglyLinkedList<BatchGroupT> &GroupsToRelease)
    REQUIRES(Region->MMLock) EXCLUDES(Region->FLLock) {
  const uptr GroupSize = (1UL << GroupSizeLog);
  auto DecompactPtr = [CompactPtrBase, this](CompactPtrT CompactPtr) {
    if constexpr (DisablePtrCompaction)
      return static_cast<uptr>(CompactPtr);
    return decompactPtrInternal(CompactPtrBase, CompactPtr);
  };

  const uptr ReleaseBase = decompactGroupBase(
      CompactPtrBase, GroupsToRelease.front()->CompactPtrGroupBase);
  const uptr LastGroupEnd =
      Min(decompactGroupBase(CompactPtrBase,
                             GroupsToRelease.back()->CompactPtrGroupBase) +
              GroupSize,
          AllocatedUserEnd);
  // The last block may straddle the group boundary. Rounding up to BlockSize
  // to get the exact range.
  const uptr ReleaseEnd =
      roundUpSlow(LastGroupEnd - Region->RegionBeg, BlockSize) +
      Region->RegionBeg;
  const uptr ReleaseRangeSize = ReleaseEnd - ReleaseBase;
  const uptr ReleaseOffset = ReleaseBase - Region->RegionBeg;

  PageReleaseContext Context(BlockSize, /*NumberOfRegions=*/1U,
                             ReleaseRangeSize, ReleaseOffset);
  // We may not be able to do the page release in a rare case that we may
  // fail on PageMap allocation.
  if (UNLIKELY(!Context.ensurePageMapAllocated()))
    return Context;

  for (BatchGroupT &BG : GroupsToRelease) {
    const uptr BatchGroupBase =
        decompactGroupBase(CompactPtrBase, BG.CompactPtrGroupBase);
    const uptr BatchGroupEnd = BatchGroupBase + GroupSize;
    const uptr AllocatedGroupSize = AllocatedUserEnd >= BatchGroupEnd
                                        ? GroupSize
                                        : AllocatedUserEnd - BatchGroupBase;
    const uptr BatchGroupUsedEnd = BatchGroupBase + AllocatedGroupSize;
    const bool MayContainLastBlockInRegion =
        BatchGroupUsedEnd == AllocatedUserEnd;
    const bool BlockAlignedWithUsedEnd =
        (BatchGroupUsedEnd - Region->RegionBeg) % BlockSize == 0;

    uptr MaxContainedBlocks = AllocatedGroupSize / BlockSize;
    if (!BlockAlignedWithUsedEnd)
      ++MaxContainedBlocks;

    const uptr NumBlocks = (BG.Batches.size() - 1) * BG.MaxCachedPerBatch +
                           BG.Batches.front()->getCount();

    if (NumBlocks == MaxContainedBlocks) {
      for (const auto &It : BG.Batches) {
        if (&It != BG.Batches.front())
          DCHECK_EQ(It.getCount(), BG.MaxCachedPerBatch);
        for (u16 I = 0; I < It.getCount(); ++I)
          DCHECK_EQ(compactPtrGroup(It.get(I)), BG.CompactPtrGroupBase);
      }

      Context.markRangeAsAllCounted(BatchGroupBase, BatchGroupUsedEnd,
                                    Region->RegionBeg, /*RegionIndex=*/0,
                                    Region->MemMapInfo.AllocatedUser);
    } else {
      DCHECK_LT(NumBlocks, MaxContainedBlocks);
      // Note that we don't always visit blocks in each BatchGroup so that we
      // may miss the chance of releasing certain pages that cross
      // BatchGroups.
      Context.markFreeBlocksInRegion(
          BG.Batches, DecompactPtr, Region->RegionBeg, /*RegionIndex=*/0,
          Region->MemMapInfo.AllocatedUser, MayContainLastBlockInRegion);
    }
  }

  DCHECK(Context.hasBlockMarked());

  return Context;
}

template <typename Config>
void SizeClassAllocator64<Config>::mergeGroupsToReleaseBack(
    RegionInfo *Region, SinglyLinkedList<BatchGroupT> &GroupsToRelease)
    REQUIRES(Region->MMLock) EXCLUDES(Region->FLLock) {
  ScopedFLLock FL(Region->FLLock, Region);

  // After merging two freelists, we may have redundant `BatchGroup`s that
  // need to be recycled. The number of unused `BatchGroup`s is expected to be
  // small. Pick a constant which is inferred from real programs.
  constexpr uptr MaxUnusedSize = 8;
  CompactPtrT Blocks[MaxUnusedSize];
  u32 Idx = 0;
  // We can't call pushBatchClassBlocks() to recycle the unused `BatchGroup`s
  // when we are manipulating the freelist of a `BatchClass` region. Instead,
  // we should just push it back to the freelist when we merge two
  // `BatchGroup`s. This logic hasn't been implemented because we haven't
  // supported releasing pages in `BatchClass` regions.
  if constexpr (SCUDO_DEBUG) {
    for (auto It =
             RegionInfoManager.getRegionInfoIter(SizeClassMap::BatchClassId);
         !It.end(); ++It) {
      DCHECK_NE(It.get(), Region);
    }
  }

  // Merge GroupsToRelease back to the Region::FreeListInfo.BlockList. Note
  // that both `Region->FreeListInfo.BlockList` and `GroupsToRelease` are
  // sorted.
  for (BatchGroupT *BG = Region->FreeListInfo.BlockList.front(),
                   *Prev = nullptr;
       ;) {
    if (BG == nullptr || GroupsToRelease.empty()) {
      if (!GroupsToRelease.empty())
        Region->FreeListInfo.BlockList.append_back(&GroupsToRelease);
      break;
    }

    DCHECK(!BG->Batches.empty());

    if (BG->CompactPtrGroupBase <
        GroupsToRelease.front()->CompactPtrGroupBase) {
      Prev = BG;
      BG = BG->Next;
      continue;
    }

    BatchGroupT *Cur = GroupsToRelease.front();
    BatchT *UnusedBatch = nullptr;
    GroupsToRelease.pop_front();

    if (BG->CompactPtrGroupBase == Cur->CompactPtrGroupBase) {
      // We have updated `BatchGroup::BytesInBGAtLastCheckpoint` while
      // collecting the `GroupsToRelease`.
      BG->BytesInBGAtLastCheckpoint = Cur->BytesInBGAtLastCheckpoint;
      const uptr MaxCachedPerBatch = BG->MaxCachedPerBatch;

      // Note that the first Batches in both `Batches` may not be
      // full and only the first Batch can have non-full blocks. Thus
      // we have to merge them before appending one to another.
      if (Cur->Batches.front()->getCount() == MaxCachedPerBatch) {
        BG->Batches.append_back(&Cur->Batches);
      } else {
        BatchT *NonFullBatch = Cur->Batches.front();
        Cur->Batches.pop_front();
        const u16 NonFullBatchCount = NonFullBatch->getCount();
        // The remaining Batches in `Cur` are full.
        BG->Batches.append_back(&Cur->Batches);

        if (BG->Batches.front()->getCount() == MaxCachedPerBatch) {
          // Only 1 non-full Batch, push it to the front.
          BG->Batches.push_front(NonFullBatch);
        } else {
          const u16 NumBlocksToMove = static_cast<u16>(
              Min(static_cast<u16>(MaxCachedPerBatch -
                                   BG->Batches.front()->getCount()),
                  NonFullBatchCount));
          BG->Batches.front()->appendFromBatch(NonFullBatch, NumBlocksToMove);
          if (NonFullBatch->isEmpty())
            UnusedBatch = NonFullBatch;
          else
            BG->Batches.push_front(NonFullBatch);
        }
      }

      const u32 NeededSlots = UnusedBatch == nullptr ? 1U : 2U;
      if (UNLIKELY(Idx + NeededSlots > MaxUnusedSize)) {
        pushBlocks(/*SizeClassAllocator=*/nullptr, SizeClassMap::BatchClassId,
                   Blocks, Idx);
        Idx = 0;
      }
      Blocks[Idx++] =
          compactPtr(SizeClassMap::BatchClassId, reinterpret_cast<uptr>(Cur));
      if (UnusedBatch) {
        Blocks[Idx++] = compactPtr(SizeClassMap::BatchClassId,
                                   reinterpret_cast<uptr>(UnusedBatch));
      }
      Prev = BG;
      BG = BG->Next;
      continue;
    }

    // At here, the `BG` is the first BatchGroup with CompactPtrGroupBase
    // larger than the first element in `GroupsToRelease`. We need to insert
    // `GroupsToRelease::front()` (which is `Cur` below)  before `BG`.
    //
    //   1. If `Prev` is nullptr, we simply push `Cur` to the front of
    //      FreeListInfo.BlockList.
    //   2. Otherwise, use `insert()` which inserts an element next to `Prev`.
    //
    // Afterwards, we don't need to advance `BG` because the order between
    // `BG` and the new `GroupsToRelease::front()` hasn't been checked.
    if (Prev == nullptr)
      Region->FreeListInfo.BlockList.push_front(Cur);
    else
      Region->FreeListInfo.BlockList.insert(Prev, Cur);
    DCHECK_EQ(Cur->Next, BG);
    Prev = Cur;
  }

  if (Idx != 0) {
    pushBlocks(/*SizeClassAllocator=*/nullptr, SizeClassMap::BatchClassId,
               Blocks, Idx);
  }

  if (SCUDO_DEBUG) {
    BatchGroupT *Prev = Region->FreeListInfo.BlockList.front();
    for (BatchGroupT *Cur = Prev->Next; Cur != nullptr;
         Prev = Cur, Cur = Cur->Next) {
      CHECK_LT(Prev->CompactPtrGroupBase, Cur->CompactPtrGroupBase);
    }
  }
}

} // namespace scudo

#endif // SCUDO_PRIMARY64_H_
