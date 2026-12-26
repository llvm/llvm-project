//===-- secondary.h ---------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef SCUDO_SECONDARY_H_
#define SCUDO_SECONDARY_H_

#ifndef __STDC_FORMAT_MACROS
// Ensure PRId64 macro is available
#define __STDC_FORMAT_MACROS 1
#endif
#include <inttypes.h>

#include "chunk.h"
#include "common.h"
#include "list.h"
#include "mem_map.h"
#include "memtag.h"
#include "mutex.h"
#include "options.h"
#include "stats.h"
#include "string_utils.h"
#include "thread_annotations.h"
#include "tracing.h"
#include "vector.h"

namespace scudo {

// This allocator wraps the platform allocation primitives, and as such is on
// the slower side and should preferably be used for larger sized allocations.
// Blocks allocated will be preceded and followed by a guard page, and hold
// their own header. That header lives in the same mapping as the user data, so
// the fields that decide what gets cached, unmapped or reported as the end of
// the block are checksummed with a per-allocator cookie, like the Combined
// header is.

namespace LargeBlock {

struct alignas(Max<uptr>(archSupportsMemoryTagging()
                             ? archMemoryTagGranuleSize()
                             : 1,
                         1U << SCUDO_MIN_ALIGNMENT_LOG)) Header {
  LargeBlock::Header *Prev;
  LargeBlock::Header *Next;
  uptr CommitBase;
  uptr CommitSize;
  MemMapT MemMap;
  // Covers the address of the header, CommitBase, CommitSize and the range of
  // MemMap. Prev and Next are not covered: they change when neighboring blocks
  // are added or removed, and the list validates them on removal.
  u16 Checksum;
};

static_assert(sizeof(Header) % (1U << SCUDO_MIN_ALIGNMENT_LOG) == 0, "");
static_assert(!archSupportsMemoryTagging() ||
                  sizeof(Header) % archMemoryTagGranuleSize() == 0,
              "");

constexpr uptr getHeaderSize() { return sizeof(Header); }

template <typename Config> uptr addHeaderTag(uptr Ptr) {
  if (allocatorSupportsMemoryTagging<Config>())
    return addFixedTag(Ptr, 1);
  return Ptr;
}

template <typename Config> Header *getHeader(uptr Ptr) {
  return reinterpret_cast<Header *>(addHeaderTag<Config>(Ptr)) - 1;
}

template <typename Config> Header *getHeader(const void *Ptr) {
  return getHeader<Config>(reinterpret_cast<uptr>(Ptr));
}

inline u16 computeHeaderChecksum(u32 Cookie, uptr Address, Header *H) {
  uptr Fields[] = {H->CommitBase, H->CommitSize, H->MemMap.getBase(),
                   H->MemMap.getCapacity()};
  return computeChecksum(Cookie, Address, Fields, ARRAY_SIZE(Fields));
}

inline void storeHeaderChecksum(u32 Cookie, Header *H) {
  H->Checksum = computeHeaderChecksum(Cookie, reinterpret_cast<uptr>(H), H);
}

// Copies the header of the block at Ptr into NewHeader and verifies the
// checksum of that copy, so that only verified values are used afterwards.
// Returns the address of the header.
template <typename Config>
Header *loadHeader(u32 Cookie, const void *Ptr, Header *NewHeader) {
  Header *H = getHeader<Config>(Ptr);
  *NewHeader = *H;
  const u16 Checksum =
      computeHeaderChecksum(Cookie, reinterpret_cast<uptr>(H), NewHeader);
  if (UNLIKELY(NewHeader->Checksum != Checksum))
    reportSecondaryHeaderCorruption(H);
  return H;
}

} // namespace LargeBlock

static inline void unmap(MemMapT &MemMap) { MemMap.unmap(); }

namespace {

struct CachedBlock {
  static constexpr u16 CacheIndexMax = UINT16_MAX;
  static constexpr u16 EndOfListVal = CacheIndexMax;

  // We allow a certain amount of fragmentation and part of the fragmented bytes
  // will be released by `releaseAndZeroPagesToOS()`. This increases the chance
  // of cache hit rate and reduces the overhead to the RSS at the same time. See
  // more details in the `MapAllocatorCache::retrieve()` section.
  //
  // We arrived at this default value after noticing that mapping in larger
  // memory regions performs better than releasing memory and forcing a cache
  // hit. According to the data, it suggests that beyond 4 pages, the release
  // execution time is longer than the map execution time. In this way,
  // the default is dependent on the platform.
  static constexpr uptr MaxReleasedCachePages = 4U;

  uptr CommitBase = 0;
  uptr CommitSize = 0;
  uptr BlockBegin = 0;
  MemMapT MemMap = {};
  u64 Time = 0;
  u16 Next = 0;
  u16 Prev = 0;

  enum CacheFlags : u16 {
    None = 0,
    NoAccess = 0x1,
    Zeroed = 0x2,
  };
  u16 Flags = CachedBlock::None;

  bool isZero() { return (Flags & CacheFlags::Zeroed) != 0; }

  bool isValid() { return CommitBase != 0; }

  void invalidate() { CommitBase = 0; }
};
} // namespace

template <typename Config> class MapAllocatorNoCache {
public:
  void init(UNUSED s32 ReleaseToOsInterval) {}
  CachedBlock retrieve(UNUSED uptr MaxAllowedFragmentedBytes, UNUSED uptr Size,
                       UNUSED uptr Alignment, UNUSED uptr HeadersSize,
                       UNUSED uptr &EntryHeaderPos) {
    return {};
  }
  void store(UNUSED Options Options, UNUSED uptr CommitBase,
             UNUSED uptr CommitSize, UNUSED uptr BlockBegin,
             UNUSED MemMapT MemMap, UNUSED bool Zero) {
    // This should never be called since canCache always returns false.
    UNREACHABLE(
        "It is not valid to call store on MapAllocatorNoCache objects.");
  }

  bool canCache(UNUSED uptr Size) { return false; }
  void disable() {}
  void enable() {}
  void releaseToOS(ReleaseToOS) {}
  void disableMemoryTagging() {}
  void unmapTestOnly() {}
  bool setOption(Option O, UNUSED sptr Value) {
    if (O == Option::ReleaseInterval || O == Option::MaxCacheEntriesCount ||
        O == Option::MaxCacheEntrySize || O == Option::MaxCacheResidentBytes)
      return false;
    // Not supported by the Secondary Cache, but not an error either.
    return true;
  }

  uptr getMaxResidentBytesTestOnly() const { return 0; }
  uptr getCurrentResidentBytesTestOnly() const { return 0; }

  void getStats(UNUSED ScopedString *Str) {
    Str->append("Secondary Cache Disabled\n");
  }
};

static const uptr MaxUnreleasedCachePages = 4U;

template <typename Config>
bool mapSecondary(const Options &Options, uptr CommitBase, uptr CommitSize,
                  uptr AllocPos, uptr Flags, MemMapT &MemMap) {
  Flags |= MAP_RESIZABLE;
  Flags |= MAP_ALLOWNOMEM;

  const uptr PageSize = getPageSizeCached();
  if (SCUDO_TRUSTY) {
    /*
     * On Trusty we need AllocPos to be usable for shared memory, which cannot
     * cross multiple mappings. This means we need to split around AllocPos
     * and not over it. We can only do this if the address is page-aligned.
     */
    const uptr TaggedSize = AllocPos - CommitBase;
    if (useMemoryTagging<Config>(Options) && isAligned(TaggedSize, PageSize)) {
      DCHECK_GT(TaggedSize, 0);
      return MemMap.remap(CommitBase, TaggedSize, "scudo:secondary",
                          MAP_MEMTAG | Flags) &&
             MemMap.remap(AllocPos, CommitSize - TaggedSize, "scudo:secondary",
                          Flags);
    } else {
      const uptr RemapFlags =
          (useMemoryTagging<Config>(Options) ? MAP_MEMTAG : 0) | Flags;
      return MemMap.remap(CommitBase, CommitSize, "scudo:secondary",
                          RemapFlags);
    }
  }

  // AllocPos is assumed to be page-aligned when memory tagging is enabled.
  // Therefore the page right before AllocPos is MTE-tagged and the header
  // resides in this MTE-tagged page.
  if (useMemoryTagging<Config>(Options)) {
    const uptr PageSize = getPageSizeCached();
    const uptr MteStart = AllocPos - PageSize;

    DCHECK(AllocPos % PageSize == 0U);
    DCHECK(MteStart % PageSize == 0U);

    DCHECK_GE(MteStart, CommitBase);
    DCHECK_LE(AllocPos, CommitBase + CommitSize);
    return MemMap.remap(MteStart, PageSize, "scudo:secondary",
                        MAP_MEMTAG | Flags) &&
           MemMap.remap(AllocPos, CommitBase + CommitSize - AllocPos,
                        "scudo:secondary", Flags);
  } else {
    const uptr RemapFlags =
        (useMemoryTagging<Config>(Options) ? MAP_MEMTAG : 0) | Flags;
    return MemMap.remap(CommitBase, CommitSize, "scudo:secondary", RemapFlags);
  }
}

// Template specialization to avoid producing zero-length array
template <typename T, size_t Size> class NonZeroLengthArray {
public:
  T &operator[](uptr Idx) { return values[Idx]; }

private:
  T values[Size];
};
template <typename T> class NonZeroLengthArray<T, 0> {
public:
  T &operator[](uptr UNUSED Idx) { UNREACHABLE("Unsupported!"); }
};

// The default unmap callback is simply scudo::unmap.
// In testing, a different unmap callback is used to
// record information about unmaps in the cache
template <typename Config, void (*unmapCallBack)(MemMapT &) = unmap>
class MapAllocatorCache {
public:
  void getStats(ScopedString *Str) {
    ScopedLock L(Mutex);
    Str->append("Config Stats Secondary: ");
    Config::getConfigValues(Str);
    uptr Integral;
    uptr Fractional;
    computePercentage(SuccessfulRetrieves, CallsToRetrieve, &Integral,
                      &Fractional);
    const s32 Interval = atomic_load_relaxed(&ReleaseToOsIntervalMs);
    Str->append(
        "Stats: MapAllocatorCache: EntriesCount: %zu, "
        "MaxEntriesCount: %u, MaxEntrySize: %zu, ReleaseToOsSkips: "
        "%zu, ReleaseToOsIntervalMs = %d, Unmapped due to eviction: %u, "
        "MaxResidentBytes: %zu, CurrentResidentBytes: %zu\n",
        LRUEntries.size(), atomic_load_relaxed(&MaxEntriesCount),
        atomic_load_relaxed(&MaxEntrySize),
        atomic_load_relaxed(&ReleaseToOsSkips), Interval >= 0 ? Interval : -1,
        EvictedCount, MaxResidentBytes, CurrentResidentBytes);
    Str->append("Stats: CacheRetrievalStats: SuccessRate: %u/%u "
                "(%zu.%02zu%%)\n",
                SuccessfulRetrieves, CallsToRetrieve, Integral, Fractional);
    Str->append("Cache Entry Info (Most Recent -> Least Recent):\n");

    for (CachedBlock &Entry : LRUEntries) {
      Str->append("  StartBlockAddress: 0x%zx, EndBlockAddress: 0x%zx, "
                  "BlockSize: %zu%s, Flags: %s",
                  Entry.CommitBase, Entry.CommitBase + Entry.CommitSize,
                  Entry.CommitSize, Entry.Time == 0 ? " [R]" : "",
                  Entry.Flags & CachedBlock::NoAccess ? "NoAccess" : "None");
      const s64 ResidentPages =
          Entry.MemMap.getResidentPages(Entry.CommitBase, Entry.CommitSize);

      if (ResidentPages >= 0) {
        Str->append(", Resident Pages: %" PRId64 "/%zu", ResidentPages,
                    Entry.CommitSize / getPageSizeCached());
      }
      Str->append("\n");
    }
  }

  // Ensure the default maximum specified fits the array.
  static_assert(Config::getDefaultMaxEntriesCount() <=
                    Config::getEntriesArraySize(),
                "");
  // Ensure the cache entry array size fits in the LRU list Next and Prev
  // index fields
  static_assert(Config::getEntriesArraySize() <= CachedBlock::CacheIndexMax,
                "Cache entry array is too large to be indexed.");

  void init(s32 ReleaseToOsInterval) NO_THREAD_SAFETY_ANALYSIS {
    DCHECK_EQ(LRUEntries.size(), 0U);

    // Initialize list state before setOption(), which may call
    // trimResidentBytes().
    LRUEntries.clear();
    LRUEntries.init(Entries, sizeof(Entries));
    OldestPresentEntry = nullptr;

    AvailEntries.clear();
    AvailEntries.init(Entries, sizeof(Entries));
    AllocatedEntries = 0;

    setOption(Option::MaxCacheEntriesCount,
              static_cast<sptr>(Config::getDefaultMaxEntriesCount()));
    setOption(Option::MaxCacheEntrySize,
              static_cast<sptr>(Config::getDefaultMaxEntrySize()));
    setOption(Option::MaxCacheResidentBytes,
              static_cast<sptr>(Config::getDefaultMaxCacheResidentBytes()));
    // The default value in the cache config has the higher priority.
    if (Config::getDefaultReleaseToOsIntervalMs() != INT32_MIN)
      ReleaseToOsInterval = Config::getDefaultReleaseToOsIntervalMs();
    setOption(Option::ReleaseInterval, static_cast<sptr>(ReleaseToOsInterval));
  }

  void store(const Options &Options, uptr CommitBase, uptr CommitSize,
             uptr BlockBegin, MemMapT MemMap, bool Zero) EXCLUDES(Mutex) {
    DCHECK(canCache(CommitSize));

    const s32 Interval = atomic_load_relaxed(&ReleaseToOsIntervalMs);
    u64 Time;
    CachedBlock Entry;

    Entry.CommitBase = CommitBase;
    Entry.CommitSize = CommitSize;
    Entry.BlockBegin = BlockBegin;
    Entry.MemMap = MemMap;
    Entry.Time = UINT64_MAX;
    Entry.Flags = CachedBlock::None;

    bool MemoryTaggingEnabled = useMemoryTagging<Config>(Options);
    if (MemoryTaggingEnabled) {
      if ((Interval == 0 || Zero) && !SCUDO_FUCHSIA) {
        Entry.MemMap.releaseAndZeroPagesToOS(Entry.CommitBase,
                                             Entry.CommitSize);
        Entry.Time = 0;
        Entry.Flags |= CachedBlock::Zeroed;
      }
      // MAP_NOACCESS or PROT_NONE does not strip PROT_MTE.
      Entry.MemMap.setMemoryPermission(Entry.CommitBase, Entry.CommitSize,
                                       MAP_NOACCESS);
      Entry.Flags |= CachedBlock::NoAccess;
    } else if (Zero) {
      // The memset could take time, so zero the entry outside of the lock.
      // Only zero from the header to the end of the entry. The rest of the
      // memory should already be zero or may not have been paged in.
      uptr HeaderBegin = Entry.BlockBegin - LargeBlock::getHeaderSize();
      if (allocatorSupportsMemoryTagging<Config>())
        HeaderBegin = untagPointer(HeaderBegin);
      memset(reinterpret_cast<void *>(HeaderBegin), 0,
             Entry.CommitSize - (HeaderBegin - Entry.CommitBase));
      Entry.Flags |= CachedBlock::Zeroed;
    }

    // Usually only one entry will be evicted from the cache.
    // Only in the rare event that the cache shrinks in real-time
    // due to a decrease in the configurable value MaxEntriesCount
    // will more than one cache entry be evicted.
    // The vector is used to save the MemMaps of evicted entries so
    // that the unmap call can be performed outside the lock
    Vector<MemMapT, 1U> EvictionMemMaps;

    do {
      ScopedLock L(Mutex);

      // Time must be computed under the lock to ensure
      // that the LRU cache remains sorted with respect to
      // time in a multithreaded environment
      Time = getMonotonicTimeFast();
      if (Entry.Time != 0)
        Entry.Time = Time;

      if (MemoryTaggingEnabled && !useMemoryTagging<Config>(Options)) {
        // If we get here then memory tagging was disabled in between when we
        // read Options and when we locked Mutex. We can't insert our entry into
        // the quarantine or the cache because the permissions would be wrong so
        // just unmap it.
        unmapCallBack(Entry.MemMap);
        break;
      }

      if (!Config::getQuarantineDisabled() && Config::getQuarantineSize()) {
        QuarantinePos =
            (QuarantinePos + 1) % Max(Config::getQuarantineSize(), 1u);
        if (!Quarantine[QuarantinePos].isValid()) {
          Quarantine[QuarantinePos] = Entry;
          return;
        }
        CachedBlock PrevEntry = Quarantine[QuarantinePos];
        Quarantine[QuarantinePos] = Entry;
        Entry = PrevEntry;
      }

      // All excess entries are evicted from the cache. Note that when
      // `MaxEntriesCount` is zero, cache storing shouldn't happen and it's
      // guarded by the `DCHECK(canCache(CommitSize))` above. As a result, we
      // won't try to pop `LRUEntries` when it's empty.
      while (LRUEntries.size() >= atomic_load_relaxed(&MaxEntriesCount)) {
        // Save MemMaps of evicted entries to perform unmap outside of lock
        CachedBlock *Entry = LRUEntries.back();
        EvictedCount++;
        EvictionMemMaps.push_back(Entry->MemMap);
        remove(Entry);
      }

      insert(Entry);
      trimResidentBytes(atomic_load_relaxed(&MaxCacheResidentBytes));
    } while (0);

    for (MemMapT &EvictMemMap : EvictionMemMaps)
      unmapCallBack(EvictMemMap);

    if (Interval >= 0) {
      // It is very likely that multiple threads trying to do a release at the
      // same time will not actually release any extra elements. Therefore,
      // let any other thread continue, skipping the release.
      const u64 IntervalTime = static_cast<u64>(Interval) * 1000000;
      if (LIKELY(Time > IntervalTime) && Mutex.tryLock()) {
        SCUDO_SCOPED_TRACE(
            GetSecondaryReleaseToOSTraceName(ReleaseToOS::Normal));

        releaseOlderThan(Time - IntervalTime);
        Mutex.unlock();
      } else
        atomic_fetch_add(&ReleaseToOsSkips, 1U, memory_order_relaxed);
    }
  }

  CachedBlock retrieve(uptr MaxAllowedFragmentedPages, uptr Size,
                       uptr Alignment, uptr HeadersSize, uptr &EntryHeaderPos)
      EXCLUDES(Mutex) {
    const uptr PageSize = getPageSizeCached();
    // 10% of the requested size proved to be the optimal choice for
    // retrieving cached blocks after testing several options.
    constexpr u32 FragmentedBytesDivisor = 10;
    CachedBlock Entry;
    EntryHeaderPos = 0;
    {
      ScopedLock L(Mutex);
      CallsToRetrieve++;
      if (LRUEntries.size() == 0)
        return {};
      CachedBlock *RetrievedEntry = nullptr;
      uptr MinDiff = UINTPTR_MAX;

      //  Since allocation sizes don't always match cached memory chunk sizes
      //  we allow some memory to be unused (called fragmented bytes). The
      //  amount of unused bytes is exactly EntryHeaderPos - CommitBase.
      //
      //        CommitBase                CommitBase + CommitSize
      //          V                              V
      //      +---+------------+-----------------+---+
      //      |   |            |                 |   |
      //      +---+------------+-----------------+---+
      //      ^                ^                     ^
      //    Guard         EntryHeaderPos          Guard-page-end
      //    page-begin
      //
      //  [EntryHeaderPos, CommitBase + CommitSize) contains the user data as
      //  well as the header metadata. If EntryHeaderPos - CommitBase exceeds
      //  MaxAllowedFragmentedPages * PageSize, the cached memory chunk is
      //  not considered valid for retrieval.
      for (CachedBlock &Entry : LRUEntries) {
        const uptr CommitBase = Entry.CommitBase;
        const uptr CommitSize = Entry.CommitSize;
        const uptr AllocPos =
            roundDown(CommitBase + CommitSize - Size, Alignment);
        const uptr HeaderPos = AllocPos - HeadersSize;
        const uptr MaxAllowedFragmentedBytes =
            MaxAllowedFragmentedPages * PageSize;
        if (HeaderPos > CommitBase + CommitSize)
          continue;
        // TODO: Remove AllocPos > CommitBase + MaxAllowedFragmentedBytes
        // and replace with Diff > MaxAllowedFragmentedBytes
        if (HeaderPos < CommitBase ||
            AllocPos > CommitBase + MaxAllowedFragmentedBytes) {
          continue;
        }

        const uptr Diff = roundDown(HeaderPos, PageSize) - CommitBase;

        // Keep track of the smallest cached block
        // that is greater than (AllocSize + HeaderSize)
        if (Diff >= MinDiff)
          continue;

        MinDiff = Diff;
        RetrievedEntry = &Entry;
        EntryHeaderPos = HeaderPos;

        // Immediately use a cached block if its size is close enough to the
        // requested size
        const uptr OptimalFitThesholdBytes =
            (CommitBase + CommitSize - HeaderPos) / FragmentedBytesDivisor;
        if (Diff <= OptimalFitThesholdBytes)
          break;
      }

      if (RetrievedEntry != nullptr) {
        Entry = *RetrievedEntry;
        remove(RetrievedEntry);
        SuccessfulRetrieves++;
      }
    }

    //  The difference between the retrieved memory chunk and the request
    //  size is at most MaxAllowedFragmentedPages
    //
    // +- MaxAllowedFragmentedPages * PageSize -+
    // +--------------------------+-------------+
    // |                          |             |
    // +--------------------------+-------------+
    //  \ Bytes to be released   /        ^
    //                                    |
    //                           (may or may not be committed)
    //
    //   The maximum number of bytes released to the OS is capped by
    //   MaxReleasedCachePages
    //
    //   TODO : Consider making MaxReleasedCachePages configurable since
    //   the release to OS API can vary across systems.
    if (Entry.Time != 0) {
      const uptr FragmentedBytes =
          roundDown(EntryHeaderPos, PageSize) - Entry.CommitBase;
      const uptr MaxUnreleasedCacheBytes = MaxUnreleasedCachePages * PageSize;
      if (FragmentedBytes > MaxUnreleasedCacheBytes) {
        const uptr MaxReleasedCacheBytes =
            CachedBlock::MaxReleasedCachePages * PageSize;
        uptr BytesToRelease =
            roundUp(Min<uptr>(MaxReleasedCacheBytes,
                              FragmentedBytes - MaxUnreleasedCacheBytes),
                    PageSize);
        Entry.MemMap.releaseAndZeroPagesToOS(Entry.CommitBase, BytesToRelease);
      }
    }

    return Entry;
  }

  bool canCache(uptr Size) {
    return atomic_load_relaxed(&MaxEntriesCount) != 0U &&
           Size <= atomic_load_relaxed(&MaxEntrySize);
  }

  bool setOption(Option O, sptr Value) {
    if (O == Option::ReleaseInterval) {
      const s32 Interval = Max(
          Min(static_cast<s32>(Value), Config::getMaxReleaseToOsIntervalMs()),
          Config::getMinReleaseToOsIntervalMs());
      atomic_store_relaxed(&ReleaseToOsIntervalMs, Interval);
      if (Interval >= 0) {
        // Always trigger a trim if the interval is not being disabled.
        ScopedLock L(Mutex);
        trimResidentBytes(atomic_load_relaxed(&MaxCacheResidentBytes));
      }
      return true;
    }
    if (O == Option::MaxCacheEntriesCount) {
      if (Value < 0)
        return false;
      atomic_store_relaxed(
          &MaxEntriesCount,
          static_cast<u32>(Min<uptr>(static_cast<uptr>(Value),
                                     Config::getEntriesArraySize())));
      return true;
    }
    if (O == Option::MaxCacheEntrySize) {
      atomic_store_relaxed(&MaxEntrySize, static_cast<uptr>(Value));
      return true;
    }
    if (O == Option::MaxCacheResidentBytes) {
      if (Value < 0)
        return false;
      const uptr NewMaxResidentBytes = static_cast<uptr>(Value);
      atomic_store_relaxed(&MaxCacheResidentBytes, NewMaxResidentBytes);
      if (NewMaxResidentBytes != 0) {
        ScopedLock L(Mutex);
        trimResidentBytes(NewMaxResidentBytes);
      }
      return true;
    }
    // Not supported by the Secondary Cache, but not an error either.
    return true;
  }

  void releaseToOS([[maybe_unused]] ReleaseToOS ReleaseType) EXCLUDES(Mutex) {
    SCUDO_SCOPED_TRACE(GetSecondaryReleaseToOSTraceName(ReleaseType));

    if (ReleaseType == ReleaseToOS::ForceFast) {
      // Never wait for the lock, always move on if there is already
      // a release operation in progress.
      if (Mutex.tryLock()) {
        releaseOlderThan(UINT64_MAX);
        Mutex.unlock();
      }
    } else {
      // Since this is a request to release everything, always wait for the
      // lock so that we guarantee all entries are released after this call.
      ScopedLock L(Mutex);
      releaseOlderThan(UINT64_MAX);
    }
  }

  void disableMemoryTagging() EXCLUDES(Mutex) {
    if (Config::getQuarantineDisabled())
      return;

    ScopedLock L(Mutex);
    for (u32 I = 0; I != Config::getQuarantineSize(); ++I) {
      if (Quarantine[I].isValid()) {
        MemMapT &MemMap = Quarantine[I].MemMap;
        unmapCallBack(MemMap);
        Quarantine[I].invalidate();
      }
    }
    // Reset to 0 (matching initial state) rather than UINT32_MAX so that
    // (QuarantinePos + 1) in store() does not overflow u32.
    QuarantinePos = 0;
  }

  void disable() NO_THREAD_SAFETY_ANALYSIS { Mutex.lock(); }

  void enable() NO_THREAD_SAFETY_ANALYSIS { Mutex.unlock(); }

  uptr getMaxResidentBytesTestOnly() {
    ScopedLock L(Mutex);
    return MaxResidentBytes;
  }

  uptr getCurrentResidentBytesTestOnly() {
    ScopedLock L(Mutex);
    return CurrentResidentBytes;
  }

  u32 getAllocatedEntriesCountTestOnly() {
    ScopedLock L(Mutex);
    return AllocatedEntries;
  }

  void unmapTestOnly() { empty(); }

  void releaseOlderThanTestOnly(u64 ReleaseTime) {
    ScopedLock L(Mutex);
    releaseOlderThan(ReleaseTime);
  }

private:
  void insert(const CachedBlock &Entry) REQUIRES(Mutex) {
    CachedBlock *AvailEntry;
    if (LIKELY(!AvailEntries.empty())) {
      AvailEntry = AvailEntries.front();
      AvailEntries.pop_front();
    } else {
      DCHECK_LT(AllocatedEntries, Config::getEntriesArraySize());
      AvailEntry = &Entries[AllocatedEntries++];
    }

    *AvailEntry = Entry;
    LRUEntries.push_front(AvailEntry);
    if (OldestPresentEntry == nullptr && AvailEntry->Time != 0)
      OldestPresentEntry = AvailEntry;
    if (AvailEntry->Time != 0) {
      CurrentResidentBytes += Entry.CommitSize;
      if (CurrentResidentBytes > MaxResidentBytes)
        MaxResidentBytes = CurrentResidentBytes;
    }
  }

  void remove(CachedBlock *Entry) REQUIRES(Mutex) {
    DCHECK(Entry->isValid());
    if (OldestPresentEntry == Entry) {
      OldestPresentEntry = LRUEntries.getPrev(Entry);
      DCHECK(OldestPresentEntry == nullptr || OldestPresentEntry->Time != 0);
    }
    LRUEntries.remove(Entry);
    if (Entry->Time != 0)
      CurrentResidentBytes -= Entry->CommitSize;
    Entry->invalidate();
    AvailEntries.push_front(Entry);
  }

  ALWAYS_INLINE void trimResidentBytes(uptr MaxResidentBytesLimit)
      REQUIRES(Mutex) {
    if (MaxResidentBytesLimit == 0 ||
        atomic_load_relaxed(&ReleaseToOsIntervalMs) < 0)
      return;
    while (CurrentResidentBytes > MaxResidentBytesLimit &&
           OldestPresentEntry != nullptr) {
      CachedBlock *Entry = OldestPresentEntry;
      OldestPresentEntry = LRUEntries.getPrev(Entry);
      Entry->MemMap.releaseAndZeroPagesToOS(Entry->CommitBase,
                                            Entry->CommitSize);
      CurrentResidentBytes -= Entry->CommitSize;
      Entry->Time = 0;
      Entry->Flags |= CachedBlock::Zeroed;
    }
  }

  void empty() {
    MemMapT MapInfo[Config::getEntriesArraySize()];
    uptr N = 0;
    {
      ScopedLock L(Mutex);

      for (CachedBlock &Entry : LRUEntries)
        MapInfo[N++] = Entry.MemMap;
      LRUEntries.clear();
      AvailEntries.clear();
      AllocatedEntries = 0;
      OldestPresentEntry = nullptr;
      CurrentResidentBytes = 0;
    }
    for (uptr I = 0; I < N; I++) {
      MemMapT &MemMap = MapInfo[I];
      unmapCallBack(MemMap);
    }
  }

  void releaseOlderThan(u64 ReleaseTime) REQUIRES(Mutex) {
    SCUDO_SCOPED_TRACE(GetSecondaryReleaseOlderThanTraceName());

    if (!Config::getQuarantineDisabled()) {
      for (uptr I = 0; I < Config::getQuarantineSize(); I++) {
        auto &Entry = Quarantine[I];
        if (!Entry.isValid() || Entry.Time == 0 || Entry.Time > ReleaseTime)
          continue;
        Entry.MemMap.releaseAndZeroPagesToOS(Entry.CommitBase,
                                             Entry.CommitSize);
        Entry.Time = 0;
        Entry.Flags |= CachedBlock::Zeroed;
      }
    }

    for (CachedBlock *Entry = OldestPresentEntry; Entry != nullptr;
         Entry = LRUEntries.getPrev(Entry)) {
      DCHECK(Entry->isValid());
      DCHECK(Entry->Time != 0);

      if (Entry->Time > ReleaseTime) {
        // All entries are newer than this, so no need to keep scanning.
        OldestPresentEntry = Entry;
        return;
      }

      Entry->MemMap.releaseAndZeroPagesToOS(Entry->CommitBase,
                                            Entry->CommitSize);
      CurrentResidentBytes -= Entry->CommitSize;
      Entry->Time = 0;
      Entry->Flags |= CachedBlock::Zeroed;
    }
    OldestPresentEntry = nullptr;
  }

  HybridMutex Mutex;
  u32 QuarantinePos GUARDED_BY(Mutex) = 0;
  atomic_u32 MaxEntriesCount = {};
  u32 AllocatedEntries GUARDED_BY(Mutex) = 0;
  atomic_uptr MaxEntrySize = {};
  atomic_uptr MaxCacheResidentBytes = {};
  atomic_s32 ReleaseToOsIntervalMs = {};
  u32 CallsToRetrieve GUARDED_BY(Mutex) = 0;
  u32 SuccessfulRetrieves GUARDED_BY(Mutex) = 0;
  u32 EvictedCount GUARDED_BY(Mutex) = 0;
  uptr CurrentResidentBytes GUARDED_BY(Mutex) = 0;
  uptr MaxResidentBytes GUARDED_BY(Mutex) = 0;
  atomic_uptr ReleaseToOsSkips = {};

  CachedBlock Entries[Config::getEntriesArraySize()] GUARDED_BY(Mutex) = {};
  NonZeroLengthArray<CachedBlock, Config::getQuarantineSize()>
      Quarantine GUARDED_BY(Mutex) = {};

  // The oldest entry in the LRUEntries that has Time non-zero.
  CachedBlock *OldestPresentEntry GUARDED_BY(Mutex) = nullptr;
  // Cached blocks stored in LRU order
  DoublyLinkedList<CachedBlock> LRUEntries GUARDED_BY(Mutex);
  // The unused Entries
  SinglyLinkedList<CachedBlock> AvailEntries GUARDED_BY(Mutex);
};

template <typename Config> class MapAllocator {
public:
  void init(GlobalStats *S,
            s32 ReleaseToOsInterval = -1) NO_THREAD_SAFETY_ANALYSIS {
    DCHECK_EQ(AllocatedBytes, 0U);
    DCHECK_EQ(FreedBytes, 0U);
    if (UNLIKELY(!getRandom(&Cookie, sizeof(Cookie))))
      Cookie = static_cast<u32>(getMonotonicTime() ^
                                (reinterpret_cast<uptr>(this) >> 4));
    Cache.init(ReleaseToOsInterval);
    Stats.init();
    if (LIKELY(S))
      S->link(&Stats);
  }

  void *allocate(const Options &Options, uptr Size, uptr AlignmentHint = 0,
                 uptr *BlockEnd = nullptr,
                 FillContentsMode FillContents = NoFill);

  void deallocate(const Options &Options, void *Ptr, bool Zero);

  void *tryAllocateFromCache(const Options &Options, uptr Size, uptr Alignment,
                             uptr *BlockEndPtr, FillContentsMode FillContents);

  uptr getBlockEnd(void *Ptr) const {
    LargeBlock::Header Header;
    LargeBlock::loadHeader<Config>(Cookie, Ptr, &Header);
    return Header.CommitBase + Header.CommitSize;
  }

  uptr getBlockSize(void *Ptr) const {
    return getBlockEnd(Ptr) - reinterpret_cast<uptr>(Ptr);
  }

  static uptr getGuardPageSize() {
    if (Config::getEnableGuardPages())
      return getPageSizeCached();
    return 0U;
  }

  static constexpr uptr getHeadersSize() {
    return Chunk::getHeaderSize() + LargeBlock::getHeaderSize();
  }

  void disable() NO_THREAD_SAFETY_ANALYSIS {
    Mutex.lock();
    Cache.disable();
  }

  void enable() NO_THREAD_SAFETY_ANALYSIS {
    Cache.enable();
    Mutex.unlock();
  }

  template <typename F> void iterateOverBlocks(F Callback) const {
    Mutex.assertHeld();

    for (const auto &H : InUseBlocks) {
      uptr Ptr = reinterpret_cast<uptr>(&H) + LargeBlock::getHeaderSize();
      if (allocatorSupportsMemoryTagging<Config>())
        Ptr = untagPointer(Ptr);
      Callback(Ptr);
    }
  }

  bool canCache(uptr Size) { return Cache.canCache(Size); }

  bool setOption(Option O, sptr Value) { return Cache.setOption(O, Value); }

  void releaseToOS(ReleaseToOS ReleaseType) { Cache.releaseToOS(ReleaseType); }

  void disableMemoryTagging() { Cache.disableMemoryTagging(); }

  void unmapTestOnly() { Cache.unmapTestOnly(); }

  uptr getMaxResidentBytesTestOnly() {
    return Cache.getMaxResidentBytesTestOnly();
  }

  uptr getCurrentResidentBytesTestOnly() {
    return Cache.getCurrentResidentBytesTestOnly();
  }

  void getStats(ScopedString *Str);

private:
  typename Config::template CacheT<typename Config::CacheConfig> Cache;

  u32 Cookie = 0;
  mutable HybridMutex Mutex;
  DoublyLinkedList<LargeBlock::Header> InUseBlocks GUARDED_BY(Mutex);
  uptr AllocatedBytes GUARDED_BY(Mutex) = 0;
  uptr FreedBytes GUARDED_BY(Mutex) = 0;
  uptr FragmentedBytes GUARDED_BY(Mutex) = 0;
  uptr LargestSize GUARDED_BY(Mutex) = 0;
  u32 UncacheableUnmaps GUARDED_BY(Mutex) = 0;
  u32 NumberOfAllocs GUARDED_BY(Mutex) = 0;
  u32 NumberOfFrees GUARDED_BY(Mutex) = 0;
  LocalStats Stats GUARDED_BY(Mutex);
};

template <typename Config>
void *
MapAllocator<Config>::tryAllocateFromCache(const Options &Options, uptr Size,
                                           uptr Alignment, uptr *BlockEndPtr,
                                           FillContentsMode FillContents) {
  CachedBlock Entry;
  uptr EntryHeaderPos;
  uptr MaxAllowedFragmentedPages = MaxUnreleasedCachePages;

  if (LIKELY(!useMemoryTagging<Config>(Options))) {
    MaxAllowedFragmentedPages += CachedBlock::MaxReleasedCachePages;
  } else {
    // TODO: Enable MaxReleasedCachePages may result in pages for an entry being
    // partially released and it erases the tag of those pages as well. To
    // support this feature for MTE, we need to tag those pages again.
    DCHECK_EQ(MaxAllowedFragmentedPages, MaxUnreleasedCachePages);
  }

  Entry = Cache.retrieve(MaxAllowedFragmentedPages, Size, Alignment,
                         getHeadersSize(), EntryHeaderPos);
  if (!Entry.isValid())
    return nullptr;

  LargeBlock::Header *H = reinterpret_cast<LargeBlock::Header *>(
      LargeBlock::addHeaderTag<Config>(EntryHeaderPos));

  if (UNLIKELY(Entry.Flags & CachedBlock::NoAccess)) {
    // NOTE: Flags set to 0 actually restores read-write.
    Entry.MemMap.setMemoryPermission(Entry.CommitBase, Entry.CommitSize,
                                     /*Flags=*/0);
  }

  if (useMemoryTagging<Config>(Options)) {
    const uptr PageSize = getPageSizeCached();
    const uptr OldAllocPos =
        untagPointer(Entry.BlockBegin) + Chunk::getHeaderSize();
    const uptr NewAllocPos = untagPointer(roundUp(EntryHeaderPos, Alignment));
    DCHECK_GE(Alignment, PageSize);

    const uptr OldHeaderPage = OldAllocPos - PageSize;
    const uptr NewHeaderPage = NewAllocPos - PageSize;

    // Enabling or disabling memory tagging at runtime is unsupported.
    // If MTE is enabled now, the cached entry was also allocated with MTE
    // enabled, guaranteeing that both OldAllocPos and NewAllocPos are
    // page-aligned.
    CHECK(OldAllocPos % PageSize == 0U);
    DCHECK(NewAllocPos % PageSize == 0U);

    if (NewAllocPos != OldAllocPos) {
      // The shift distance must be a multiple of PageSize
      DCHECK_EQ((NewAllocPos > OldAllocPos ? NewAllocPos - OldAllocPos
                                           : OldAllocPos - NewAllocPos) %
                    PageSize,
                0U);

      const uptr MappingFlags = MAP_RESIZABLE | MAP_ALLOWNOMEM;

      if (!Entry.MemMap.remap(NewHeaderPage, PageSize, "scudo:secondary",
                              MAP_MEMTAG | MappingFlags)) {
        unmap(Entry.MemMap);
        return nullptr;
      }
      // Since PROT_MTE is sticky, setting memory permissions to MAP_NOACCESS
      // (PROT_NONE) when caching the block does not clear the PROT_MTE flag
      // from the kernel VMA. When we make the block RW again, the old header
      // page still has MTE enabled. If the allocation shifted, we must
      // explicitly remap the old header page without MAP_MEMTAG to disable MTE,
      // as this page may now be part of the user payload or padding.
      if (!Entry.MemMap.remap(OldHeaderPage, PageSize, "scudo:secondary",
                              MappingFlags)) {
        unmap(Entry.MemMap);
        return nullptr;
      }
    }

    uptr NewBlockBegin = reinterpret_cast<uptr>(H + 1);
    storeTags(reinterpret_cast<uptr>(H), NewBlockBegin);
  }

  H->CommitBase = Entry.CommitBase;
  H->CommitSize = Entry.CommitSize;
  H->MemMap = Entry.MemMap;
  LargeBlock::storeHeaderChecksum(Cookie, H);

  const uptr BlockEnd = H->CommitBase + H->CommitSize;
  if (BlockEndPtr)
    *BlockEndPtr = BlockEnd;
  uptr HInt = reinterpret_cast<uptr>(H);
  if (allocatorSupportsMemoryTagging<Config>())
    HInt = untagPointer(HInt);
  const uptr PtrInt = HInt + LargeBlock::getHeaderSize();
  void *Ptr = reinterpret_cast<void *>(PtrInt);
  if (FillContents != NoFill && !Entry.isZero()) {
    memset(Ptr, FillContents == ZeroFill ? 0 : PatternFillByte,
           BlockEnd - PtrInt);
  }

  {
    ScopedLock L(Mutex);
    InUseBlocks.push_back(H);
    AllocatedBytes += H->CommitSize;
    FragmentedBytes += H->MemMap.getCapacity() - H->CommitSize;
    NumberOfAllocs++;
    Stats.add(StatAllocated, H->CommitSize);
    Stats.add(StatMapped, H->MemMap.getCapacity());
  }
  return Ptr;
}
// As with the Primary, the size passed to this function includes any desired
// alignment, so that the frontend can align the user allocation. The hint
// parameter allows us to unmap spurious memory when dealing with larger
// (greater than a page) alignments on 32-bit platforms.
// Due to the sparsity of address space available on those platforms, requesting
// an allocation from the Secondary with a large alignment would end up wasting
// VA space (even though we are not committing the whole thing), hence the need
// to trim off some of the reserved space.
// For allocations requested with an alignment greater than or equal to a page,
// the committed memory will amount to something close to Size - AlignmentHint
// (pending rounding and headers).
template <typename Config>
void *MapAllocator<Config>::allocate(const Options &Options, uptr Size,
                                     uptr Alignment, uptr *BlockEndPtr,
                                     FillContentsMode FillContents) {
  if (Options.get(OptionBit::AddLargeAllocationSlack))
    Size += 1UL << SCUDO_MIN_ALIGNMENT_LOG;
  Alignment = Max(Alignment, uptr(1U) << SCUDO_MIN_ALIGNMENT_LOG);
  const uptr PageSize = getPageSizeCached();

  if (useMemoryTagging<Config>(Options))
    Alignment = Max(Alignment, PageSize);

  // Note that cached blocks may have aligned address already. Thus we simply
  // pass the required size (`Size` + `getHeadersSize()`) to do cache look up.
  const uptr MinNeededSizeForCache = roundUp(Size + getHeadersSize(), PageSize);

  if (Alignment <= PageSize && Cache.canCache(MinNeededSizeForCache)) {
    void *Ptr = tryAllocateFromCache(Options, Size, Alignment, BlockEndPtr,
                                     FillContents);
    if (Ptr != nullptr)
      return Ptr;
  }

  uptr RoundedSize =
      roundUp(roundUp(Size, Alignment) + getHeadersSize(), PageSize);
  if (UNLIKELY(Alignment > PageSize))
    RoundedSize += Alignment - PageSize;

  ReservedMemoryT ReservedMemory;
  const uptr MapSize = RoundedSize + 2 * getGuardPageSize();
  if (UNLIKELY(!ReservedMemory.create(
          /*Addr=*/0U, MapSize, SCUDO_FUCHSIA ? "scudo:secondary" : nullptr,
          MAP_ALLOWNOMEM))) {
    return nullptr;
  }

  // Take the entire ownership of reserved region.
  MemMapT MemMap = ReservedMemory.dispatch(ReservedMemory.getBase(),
                                           ReservedMemory.getCapacity());
  uptr MapBase = MemMap.getBase();
  uptr CommitBase = MapBase + getGuardPageSize();
  uptr MapEnd = MapBase + MapSize;

  // In the unlikely event of alignments larger than a page, adjust the amount
  // of memory we want to commit, and trim the extra memory.
  if (UNLIKELY(Alignment >= PageSize)) {
    // For alignments greater than or equal to a page, the user pointer (eg:
    // the pointer that is returned by the C or C++ allocation APIs) ends up
    // on a page boundary , and our headers will live in the preceding page.
    CommitBase =
        roundUp(MapBase + getGuardPageSize() + 1, Alignment) - PageSize;
    // We only trim the extra memory on 32-bit platforms: 64-bit platforms
    // are less constrained memory wise, and that saves us two syscalls.
    if (SCUDO_WORDSIZE == 32U) {
      const uptr NewMapBase = CommitBase - getGuardPageSize();
      DCHECK_GE(NewMapBase, MapBase);
      if (NewMapBase != MapBase) {
        MemMap.unmap(MapBase, NewMapBase - MapBase);
        MapBase = NewMapBase;
      }
      // CommitBase is past the first guard page, but this computation needs
      // to include a page where the header lives.
      const uptr NewMapEnd =
          CommitBase + PageSize + roundUp(Size, PageSize) + getGuardPageSize();
      DCHECK_LE(NewMapEnd, MapEnd);
      if (NewMapEnd != MapEnd) {
        MemMap.unmap(NewMapEnd, MapEnd - NewMapEnd);
        MapEnd = NewMapEnd;
      }
    }
  }

  const uptr CommitSize = MapEnd - getGuardPageSize() - CommitBase;
  const uptr AllocPos = roundDown(CommitBase + CommitSize - Size, Alignment);
  if (!mapSecondary<Config>(Options, CommitBase, CommitSize, AllocPos, 0,
                            MemMap)) {
    MemMap.unmap();
    return nullptr;
  }
  const uptr HeaderPos = AllocPos - getHeadersSize();
  // Make sure that the header is not in the guard page or before the base.
  DCHECK_GE(HeaderPos, MapBase + getGuardPageSize());
  LargeBlock::Header *H = reinterpret_cast<LargeBlock::Header *>(
      LargeBlock::addHeaderTag<Config>(HeaderPos));
  if (useMemoryTagging<Config>(Options))
    storeTags(reinterpret_cast<uptr>(H), reinterpret_cast<uptr>(H + 1));
  H->CommitBase = CommitBase;
  H->CommitSize = CommitSize;
  H->MemMap = MemMap;
  LargeBlock::storeHeaderChecksum(Cookie, H);
  if (BlockEndPtr)
    *BlockEndPtr = CommitBase + CommitSize;
  {
    ScopedLock L(Mutex);
    InUseBlocks.push_back(H);
    AllocatedBytes += CommitSize;
    FragmentedBytes += H->MemMap.getCapacity() - CommitSize;
    if (LargestSize < CommitSize)
      LargestSize = CommitSize;
    NumberOfAllocs++;
    Stats.add(StatAllocated, CommitSize);
    Stats.add(StatMapped, H->MemMap.getCapacity());
  }
  return reinterpret_cast<void *>(HeaderPos + LargeBlock::getHeaderSize());
}

template <typename Config>
void MapAllocator<Config>::deallocate(const Options &Options, void *Ptr,
                                      bool Zero) EXCLUDES(Mutex) {
  // Only the verified copy of the header is used from here on: the header
  // itself is in memory the user can write to.
  LargeBlock::Header Header;
  LargeBlock::Header *H = LargeBlock::loadHeader<Config>(Cookie, Ptr, &Header);
  const uptr CommitSize = Header.CommitSize;
  {
    ScopedLock L(Mutex);
    InUseBlocks.remove(H);
    FreedBytes += CommitSize;
    FragmentedBytes -= Header.MemMap.getCapacity() - CommitSize;
    NumberOfFrees++;
    Stats.sub(StatAllocated, CommitSize);
    Stats.sub(StatMapped, Header.MemMap.getCapacity());
  }

  if (Cache.canCache(CommitSize)) {
    // A cached block can be reused with its header at another position, which
    // leaves this one in the user data of the new block: clear its checksum.
    H->Checksum = 0;
    Cache.store(Options, Header.CommitBase, CommitSize,
                reinterpret_cast<uptr>(H + 1), Header.MemMap, Zero);
  } else {
    // Note that the `Header.MemMap` is a copy of the one stored on the pages
    // managed by itself, so that any operation along with unmap() won't touch
    // inaccessible pages.
    unmap(Header.MemMap);
    ScopedLock L(Mutex);
    UncacheableUnmaps++;
  }
}

template <typename Config>
void MapAllocator<Config>::getStats(ScopedString *Str) EXCLUDES(Mutex) {
  ScopedLock L(Mutex);
  Str->append(
      "Stats: MapAllocator: allocated %u times (%zuK), freed %u times (%zuK), "
      "remains %u (%zuK) max %zuM, Fragmented %zuK, Uncacheable unmaps: %u\n",
      NumberOfAllocs, AllocatedBytes >> 10, NumberOfFrees, FreedBytes >> 10,
      NumberOfAllocs - NumberOfFrees, (AllocatedBytes - FreedBytes) >> 10,
      LargestSize >> 20, FragmentedBytes >> 10, UncacheableUnmaps);
  Cache.getStats(Str);
}

} // namespace scudo

#endif // SCUDO_SECONDARY_H_
