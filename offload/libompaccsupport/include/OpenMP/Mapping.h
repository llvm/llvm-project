//===-- OpenMP/Mapping.h - OpenMP/OpenACC pointer mapping -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declarations for managing host-to-device pointer mappings.
//
//===----------------------------------------------------------------------===//

#ifndef OMPTARGET_OPENMP_MAPPING_H
#define OMPTARGET_OPENMP_MAPPING_H

#include "Requirements.h"
#include "Shared/EnvironmentVar.h"
#include "Shared/ExclusiveAccess.h"
#include "omptarget.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"

struct DeviceTy;
class AsyncInfoTy;

using map_var_info_t = void *;

class MappingConfig {

  MappingConfig() {
    BoolEnvar ForceAtomic = BoolEnvar("LIBOMPTARGET_MAP_FORCE_ATOMIC", true);
    UseEventsForAtomicTransfers = ForceAtomic;

    BoolEnvar TreatAttachAutoAsAlwaysEnvar(
        "LIBOMPTARGET_TREAT_ATTACH_AUTO_AS_ALWAYS", false);
    TreatAttachAutoAsAlways = TreatAttachAutoAsAlwaysEnvar;

    BoolEnvar UntrackedSharedMapsEnvar("LIBOMPTARGET_USM_UNTRACKED_MAPS",
                                       false);
    UntrackedSharedMaps = UntrackedSharedMapsEnvar;
  }

public:
  static const MappingConfig &get() {
    static MappingConfig MP;
    return MP;
  };

  /// Flag to indicate if we use events to ensure the atomicity of
  /// map clauses or not. Can be modified with an environment variable.
  bool UseEventsForAtomicTransfers = true;

  /// Flag to indicate if attach(auto) should be treated as attach(always).
  /// This forces pointer attachments to occur between a pointer an a pointee,
  /// for something like `map(p[:])` even when both were already present on the
  /// device before encountering the construct. Can be modified with
  /// an environment variable.
  bool TreatAttachAutoAsAlways = false;

  /// Flag to use the original storage for every map that can share it
  /// (unified shared memory, auto zero-copy), without a mapping-table entry:
  ///
  ///   ---------------------------------+----------------+-----------------
  ///   under USM                        | default        | flag set
  ///   ---------------------------------+----------------+-----------------
  ///   map(tofrom: x)                   | entry, shared  | no entry, shared
  ///   map(close, tofrom: x)            | entry, device  | no entry, shared
  ///   omp_target_is_present(x) inside  | true           | false
  ///   a data region mapping x          |                |
  ///
  /// Can be modified with an environment variable. A program selects the same
  /// with `requires ompx_untracked_self_maps`; see sharedMapsAreUntracked().
  bool UntrackedSharedMaps = false;
};

/// Whether maps that use the original storage get no mapping-table entry:
/// requested by `requires ompx_untracked_self_maps`, or by
/// MappingConfig::UntrackedSharedMaps.
inline bool sharedMapsAreUntracked(int64_t Requirements) {
  return (Requirements & OMPX_REQ_UNTRACKED_SELF_MAPS) ||
         MappingConfig::get().UntrackedSharedMaps;
}

/// Information about shadow pointers.
struct ShadowPtrInfoTy {
  void **HstPtrAddr = nullptr;
  void **TgtPtrAddr = nullptr;
  int64_t PtrSize = sizeof(void *); // Size of the pointer/descriptor

  // Store the complete contents for both host and target pointers/descriptors.
  // 96 bytes is chosen as the "Small" size to cover simple Fortran
  // descriptors of up to 3 dimensions.
  llvm::SmallVector<char, 96> HstPtrContent;
  llvm::SmallVector<char, 96> TgtPtrContent;

  ShadowPtrInfoTy(void **HstPtrAddr, void **TgtPtrAddr, void *TgtPteeBase,
                  int64_t PtrSize)
      : HstPtrAddr(HstPtrAddr), TgtPtrAddr(TgtPtrAddr), PtrSize(PtrSize),
        HstPtrContent(PtrSize), TgtPtrContent(PtrSize) {
    constexpr int64_t VoidPtrSize = sizeof(void *);
    assert(HstPtrAddr != nullptr && "HstPtrAddr is nullptr");
    assert(TgtPtrAddr != nullptr && "TgtPtrAddr is nullptr");
    assert(PtrSize >= VoidPtrSize && "PtrSize is less than sizeof(void *)");

    void *HstPteeBase = *HstPtrAddr;
    // The first VoidPtrSize bytes for HstPtrContent/TgtPtrContent are from
    // HstPteeBase/TgtPteeBase.
    std::memcpy(HstPtrContent.data(), &HstPteeBase, VoidPtrSize);
    std::memcpy(TgtPtrContent.data(), &TgtPteeBase, VoidPtrSize);

    // If we are not dealing with Fortran descriptors (pointers larger than
    // VoidPtrSize), then that's that.
    if (PtrSize <= VoidPtrSize)
      return;

    // For larger pointers, i.e. Fortran descriptors, the remaining contents of
    // the descriptor come from the host descriptor, i.e. HstPtrAddr.
    std::memcpy(HstPtrContent.data() + VoidPtrSize,
                reinterpret_cast<char *>(HstPtrAddr) + VoidPtrSize,
                PtrSize - VoidPtrSize);
    std::memcpy(TgtPtrContent.data() + VoidPtrSize,
                reinterpret_cast<char *>(HstPtrAddr) + VoidPtrSize,
                PtrSize - VoidPtrSize);
  }

  ShadowPtrInfoTy() = delete;

  bool operator==(const ShadowPtrInfoTy &Other) const {
    return HstPtrAddr == Other.HstPtrAddr;
  }
};

inline bool operator<(const ShadowPtrInfoTy &lhs, const ShadowPtrInfoTy &rhs) {
  return lhs.HstPtrAddr < rhs.HstPtrAddr;
}

/// Map between host data and target data.
struct HostDataToTargetTy {
  const uintptr_t HstPtrBase; // host info.
  const uintptr_t HstPtrBegin;
  const uintptr_t HstPtrEnd;       // non-inclusive.
  const map_var_info_t HstPtrName; // Optional source name of mapped variable.

  // Not const: an entry created for this construct can be returned to sharing
  // storage with the original, see shareStorageWithOriginal().
  uintptr_t TgtAllocBegin; // allocated target memory
  uintptr_t TgtPtrBegin;   // mapped target memory = TgtAllocBegin + padding

  /// Whether this entry's storage is the host storage itself, i.e. it owns no
  /// device allocation. That is the case for the entries recorded on the
  /// unified-shared-memory host path.
  bool isHostBound() const { return TgtPtrBegin == HstPtrBegin; }

  /// Give this entry a device allocation, so that its storage stops being
  /// shared with the original. The caller performs the allocation; see
  /// MappingInfoTy::giveEntryDeviceStorage(), which is the only intended caller
  /// and documents when this is legal.
  void takeDeviceStorage(uintptr_t NewTgtAllocBegin, uintptr_t NewTgtPtrBegin) {
    assert(isHostBound() && "Entry already owns a device allocation");
    TgtAllocBegin = NewTgtAllocBegin;
    TgtPtrBegin = NewTgtPtrBegin;
  }

  /// Return this entry's storage to being shared with the original. The caller
  /// releases the device allocation; see
  /// MappingInfoTy::shareEntryStorageWithOriginal(), which is the only intended
  /// caller and documents when this is legal.
  void shareStorageWithOriginal() {
    assert(!isHostBound() && "Entry is already shared with the original");
    TgtAllocBegin = HstPtrBegin;
    TgtPtrBegin = HstPtrBegin;
  }

private:
  static const uint64_t INFRefCount = ~(uint64_t)0;
  static std::string refCountToStr(uint64_t RefCount) {
    return RefCount == INFRefCount ? "INF" : std::to_string(RefCount);
  }

  struct StatesTy {
    StatesTy(uint64_t DRC, uint64_t HRC)
        : DynRefCount(DRC), HoldRefCount(HRC) {}
    /// The dynamic reference count is the standard reference count as of OpenMP
    /// 4.5.  The hold reference count is an OpenMP extension for the sake of
    /// OpenACC support.
    ///
    /// The 'ompx_hold' map type modifier is permitted only on "omp target" and
    /// "omp target data", and "delete" is permitted only on "omp target exit
    /// data" and associated runtime library routines.  As a result, we really
    /// need to implement "reset" functionality only for the dynamic reference
    /// counter.  Likewise, only the dynamic reference count can be infinite
    /// because, for example, omp_target_associate_ptr and "omp declare target
    /// link" operate only on it.  Nevertheless, it's actually easier to follow
    /// the code (and requires less assertions for special cases) when we just
    /// implement these features generally across both reference counters here.
    /// Thus, it's the users of this class that impose those restrictions.
    ///
    uint64_t DynRefCount;
    uint64_t HoldRefCount;

    /// A map of shadow pointers associated with this entry, the keys are host
    /// pointer addresses to identify stale entries.
    llvm::SmallSet<ShadowPtrInfoTy, 2> ShadowPtrInfos;

    /// Pointer to the event corresponding to the data update of this map.
    /// Note: At present this event is created when the first data transfer from
    /// host to device is issued, and only being used for H2D. It is not used
    /// for data transfer in another direction (device to host). It is still
    /// unclear whether we need it for D2H. If in the future we need similar
    /// mechanism for D2H, and if the event cannot be shared between them, Event
    /// should be written as <tt>void *Event[2]</tt>.
    void *Event = nullptr;

    /// Successful mapping notification, retained across storage changes.
    bool OwnsMapNotification = false;

    /// Number of threads currently holding a reference to the entry at a
    /// targetDataEnd. This is used to ensure that only the last thread that
    /// references this entry will actually delete it.
    int32_t DataEndThreadCount = 0;
  };
  // When HostDataToTargetTy is used by std::set, std::set::iterator is const
  // use unique_ptr to make States mutable.
  const std::unique_ptr<StatesTy> States;

public:
  HostDataToTargetTy(uintptr_t BP, uintptr_t B, uintptr_t E,
                     uintptr_t TgtAllocBegin, uintptr_t TgtPtrBegin,
                     bool UseHoldRefCount, map_var_info_t Name = nullptr,
                     bool IsINF = false)
      : HstPtrBase(BP), HstPtrBegin(B), HstPtrEnd(E), HstPtrName(Name),
        TgtAllocBegin(TgtAllocBegin), TgtPtrBegin(TgtPtrBegin),
        States(std::make_unique<StatesTy>(UseHoldRefCount ? 0
                                          : IsINF         ? INFRefCount
                                                          : 1,
                                          !UseHoldRefCount ? 0
                                          : IsINF          ? INFRefCount
                                                           : 1)) {}

  /// Get the total reference count.  This is smarter than just getDynRefCount()
  /// + getHoldRefCount() because it handles the case where at least one is
  /// infinity and the other is non-zero.
  uint64_t getTotalRefCount() const {
    if (States->DynRefCount == INFRefCount ||
        States->HoldRefCount == INFRefCount)
      return INFRefCount;
    return States->DynRefCount + States->HoldRefCount;
  }

  /// Get the dynamic reference count.
  uint64_t getDynRefCount() const { return States->DynRefCount; }

  /// Get the hold reference count.
  uint64_t getHoldRefCount() const { return States->HoldRefCount; }

  bool ownsMapNotification() const { return States->OwnsMapNotification; }
  void setOwnsMapNotification(bool Owns) const {
    States->OwnsMapNotification = Owns;
  }

  /// Get the event bound to this data map.
  void *getEvent() const { return States->Event; }

  /// Add a new event, if necessary.
  /// Returns OFFLOAD_FAIL if something went wrong, OFFLOAD_SUCCESS otherwise.
  int addEventIfNecessary(DeviceTy &Device, AsyncInfoTy &AsyncInfo) const;

  /// Functions that manages the number of threads referencing the entry in a
  /// targetDataEnd.
  void incDataEndThreadCount() { ++States->DataEndThreadCount; }

  [[nodiscard]] int32_t decDataEndThreadCount() {
    return --States->DataEndThreadCount;
  }

  [[nodiscard]] int32_t getDataEndThreadCount() const {
    return States->DataEndThreadCount;
  }

  /// Set the event bound to this data map.
  void setEvent(void *Event) const { States->Event = Event; }

  /// Reset the specified reference count unless it's infinity.  Reset to 1
  /// (even if currently 0) so it can be followed by a decrement.
  void resetRefCount(bool UseHoldRefCount) const {
    uint64_t &ThisRefCount =
        UseHoldRefCount ? States->HoldRefCount : States->DynRefCount;
    if (ThisRefCount != INFRefCount)
      ThisRefCount = 1;
  }

  /// Increment the specified reference count unless it's infinity.
  void incRefCount(bool UseHoldRefCount) const {
    uint64_t &ThisRefCount =
        UseHoldRefCount ? States->HoldRefCount : States->DynRefCount;
    if (ThisRefCount != INFRefCount) {
      ++ThisRefCount;
      assert(ThisRefCount < INFRefCount && "refcount overflow");
    }
  }

  /// Decrement the specified reference count unless it's infinity or zero, and
  /// return the total reference count.
  uint64_t decRefCount(bool UseHoldRefCount) const {
    uint64_t &ThisRefCount =
        UseHoldRefCount ? States->HoldRefCount : States->DynRefCount;
    if (ThisRefCount != INFRefCount) {
      if (ThisRefCount > 0)
        --ThisRefCount;
    }
    return getTotalRefCount();
  }

  /// Is the dynamic (and thus the total) reference count infinite?
  bool isDynRefCountInf() const { return States->DynRefCount == INFRefCount; }

  /// Convert the dynamic reference count to a debug string.
  std::string dynRefCountToStr() const {
    return refCountToStr(States->DynRefCount);
  }

  /// Convert the hold reference count to a debug string.
  std::string holdRefCountToStr() const {
    return refCountToStr(States->HoldRefCount);
  }

  /// Should one decrement of the specified reference count (after resetting it
  /// if \c AfterReset) remove this mapping?
  bool decShouldRemove(bool UseHoldRefCount, bool AfterReset = false) const {
    uint64_t ThisRefCount =
        UseHoldRefCount ? States->HoldRefCount : States->DynRefCount;
    uint64_t OtherRefCount =
        UseHoldRefCount ? States->DynRefCount : States->HoldRefCount;
    if (OtherRefCount > 0)
      return false;
    if (AfterReset)
      return ThisRefCount != INFRefCount;
    return ThisRefCount == 1;
  }

  /// Add the shadow pointer info \p ShadowPtrInfo to this entry but only if the
  /// the target ptr value was not already present in the existing set of shadow
  /// pointers. Return true if something was added.
  bool addShadowPointer(const ShadowPtrInfoTy &ShadowPtrInfo) const {
    auto Pair = States->ShadowPtrInfos.insert(ShadowPtrInfo);
    if (Pair.second)
      return true;

    // Check for a stale entry, if found, replace the old one.

    // For Fortran descriptors, we need to compare their full contents,
    // as the starting address may be the same while other fields have
    // been updated. e.g.
    //
    //   !$omp target enter data map(x(1:100)) !             (1)
    //   p => x(10: 19)
    //   !$omp target enter data map(p, p(:)) !              (2)
    //   p => x(5: 9)
    //   !$omp target enter data map(attach(always): p(:)) ! (3)
    //
    // While &desc_p and &p(1) (TgtPtrAddr and first "sizeof(void*)" bytes of
    // TgtPtrContent) are same for (2) and (3), the pointer attachment for (3)
    // needs to update the bounds information in the descriptor of p on device.
    if ((*Pair.first).TgtPtrContent == ShadowPtrInfo.TgtPtrContent)
      return false;

    States->ShadowPtrInfos.erase(ShadowPtrInfo);
    return addShadowPointer(ShadowPtrInfo);
  }

  /// Apply \p CB to all shadow pointers of this entry. Returns OFFLOAD_FAIL if
  /// \p CB returned OFFLOAD_FAIL for any of them, otherwise this returns
  /// OFFLOAD_SUCCESS. The entry is locked for this operation.
  template <typename CBTy> int foreachShadowPointerInfo(CBTy CB) const {
    for (auto &It : States->ShadowPtrInfos)
      if (CB(const_cast<ShadowPtrInfoTy &>(It)) == OFFLOAD_FAIL)
        return OFFLOAD_FAIL;
    return OFFLOAD_SUCCESS;
  }

  /// Lock this entry for exclusive access. Ensure to get exclusive access to
  /// HDTTMap first!
  void lock() const { Mtx.lock(); }

  /// Unlock this entry to allow other threads inspecting it.
  void unlock() const { Mtx.unlock(); }

private:
  // Mutex that needs to be held before the entry is inspected or modified. The
  // HDTTMap mutex needs to be held before trying to lock any HDTT Entry.
  mutable std::mutex Mtx;
};

/// Wrapper around the HostDataToTargetTy to be used in the HDTT map. In
/// addition to the HDTT pointer we store the key value explicitly. This
/// allows the set to inspect (sort/search/...) this entry without an additional
/// load of HDTT. HDTT is a pointer to allow the modification of the set without
/// invalidating HDTT entries which can now be inspected at the same time.
struct HostDataToTargetMapKeyTy {
  uintptr_t KeyValue;

  HostDataToTargetMapKeyTy(void *Key) : KeyValue(uintptr_t(Key)) {}
  HostDataToTargetMapKeyTy(uintptr_t Key) : KeyValue(Key) {}
  HostDataToTargetMapKeyTy(HostDataToTargetTy *HDTT)
      : KeyValue(HDTT->HstPtrBegin), HDTT(HDTT) {}
  HostDataToTargetTy *HDTT = nullptr;
};
inline bool operator<(const HostDataToTargetMapKeyTy &LHS,
                      const uintptr_t &RHS) {
  return LHS.KeyValue < RHS;
}
inline bool operator<(const uintptr_t &LHS,
                      const HostDataToTargetMapKeyTy &RHS) {
  return LHS < RHS.KeyValue;
}
inline bool operator<(const HostDataToTargetMapKeyTy &LHS,
                      const HostDataToTargetMapKeyTy &RHS) {
  return LHS.KeyValue < RHS.KeyValue;
}

/// This struct will be returned by \p DeviceTy::getTargetPointer which provides
/// more data than just a target pointer. A TargetPointerResultTy that has a non
/// null Entry owns the entry. As long as the TargetPointerResultTy (TPR) exists
/// the entry is locked. To give up ownership without destroying the TPR use the
/// reset() function.
struct TargetPointerResultTy {
  struct FlagTy {
    /// If the map table entry is just created
    unsigned IsNewEntry : 1;
    /// If the pointer is actually a host pointer (when unified memory enabled)
    unsigned IsHostPointer : 1;
    /// If the pointer is present in the mapping table.
    unsigned IsPresent : 1;
    /// Flag indicating that this was the last user of the entry and the ref
    /// count is now 0.
    unsigned IsLast : 1;
    /// If the pointer is contained.
    unsigned IsContained : 1;
  } Flags = {0, 0, 0, 0, 0};

  TargetPointerResultTy(const TargetPointerResultTy &) = delete;
  TargetPointerResultTy &operator=(const TargetPointerResultTy &TPR) = delete;
  TargetPointerResultTy() {}

  TargetPointerResultTy(FlagTy Flags, HostDataToTargetTy *Entry,
                        void *TargetPointer)
      : Flags(Flags), TargetPointer(TargetPointer), Entry(Entry) {
    if (Entry)
      Entry->lock();
  }

  TargetPointerResultTy(TargetPointerResultTy &&TPR)
      : Flags(TPR.Flags), TargetPointer(TPR.TargetPointer), Entry(TPR.Entry) {
    TPR.Entry = nullptr;
  }

  TargetPointerResultTy &operator=(TargetPointerResultTy &&TPR) {
    if (&TPR != this) {
      std::swap(Flags, TPR.Flags);
      std::swap(Entry, TPR.Entry);
      std::swap(TargetPointer, TPR.TargetPointer);
    }
    return *this;
  }

  ~TargetPointerResultTy() {
    if (Entry)
      Entry->unlock();
  }

  bool isPresent() const { return Flags.IsPresent; }

  bool isHostPointer() const { return Flags.IsHostPointer; }

  bool isContained() const { return Flags.IsContained; }

  /// The corresponding target pointer
  void *TargetPointer = nullptr;

  HostDataToTargetTy *getEntry() const { return Entry; }
  void setEntry(HostDataToTargetTy *HDTTT,
                HostDataToTargetTy *OwnedTPR = nullptr) {
    if (Entry)
      Entry->unlock();
    Entry = HDTTT;
    if (Entry && Entry != OwnedTPR)
      Entry->lock();
  }

  void reset() { *this = TargetPointerResultTy(); }

private:
  /// The corresponding map table entry which is stable.
  HostDataToTargetTy *Entry = nullptr;
};

struct LookupResult {
  struct {
    unsigned IsContained : 1;
    unsigned ExtendsBefore : 1;
    unsigned ExtendsAfter : 1;
  } Flags;

  LookupResult() : Flags({0, 0, 0}), TPR() {}

  TargetPointerResultTy TPR;
};

// This structure stores information of a mapped memory region.
struct MapComponentInfoTy {
  void *Base;
  void *Begin;
  int64_t Size;
  int64_t Type;
  void *Name;
  MapComponentInfoTy() = default;
  MapComponentInfoTy(void *Base, void *Begin, int64_t Size, int64_t Type,
                     void *Name)
      : Base(Base), Begin(Begin), Size(Size), Type(Type), Name(Name) {}
};

// This structure stores all components of a user-defined mapper. The number of
// components are dynamically decided, so we utilize C++ STL vector
// implementation here.
struct MapperComponentsTy {
  llvm::SmallVector<MapComponentInfoTy> Components;
  int32_t size() { return Components.size(); }
};

// The mapper function pointer type. It follows the signature below:
// void .omp_mapper.<type_name>.<mapper_id>.(void *rt_mapper_handle,
//                                           void *base, void *begin,
//                                           size_t size, int64_t type,
//                                           void * name);
typedef void (*MapperFuncPtrTy)(void *, void *, void *, int64_t, int64_t,
                                void *);

/// Deferred ATTACH or shared-storage PTR_AND_OBJ link.
struct AttachMapInfo {
  void *PointerBase;
  void *PointeeBegin;
  int64_t PointerSize;
  int64_t MapType;
  map_var_info_t Pointername;
  void *PointeeBase;

  AttachMapInfo(void *PointerBase, void *PointeeBegin, int64_t Size,
                int64_t Type, map_var_info_t Name, void *PointeeBase = nullptr)
      : PointerBase(PointerBase), PointeeBegin(PointeeBegin), PointerSize(Size),
        MapType(Type), Pointername(Name), PointeeBase(PointeeBase) {}

  bool isLegacy() const { return MapType & OMP_TGT_MAPTYPE_PTR_AND_OBJ; }
};

struct ReturnMapInfo {
  void **ReturnSlot;
  void *HstPtrBegin;
  void *HstPtrBase;
  int64_t Size;
  int64_t MapType;
};

/// Host contents of attached pointers/descriptors, in the order they were
/// saved.
struct SavedHostPtrsTy {
  /// Host address and size of each saved pointer/descriptor.
  llvm::SmallVector<std::pair<void *, int64_t>> Ptrs;
  /// Their contents, concatenated in the same order.
  llvm::SmallVector<char> Contents;
  /// Host ranges of the FROM transfers that saved something. A
  /// pointer/descriptor overlapping one of them is already saved.
  llvm::SmallVector<std::pair<uintptr_t, uintptr_t>, 2> TransferRanges;
};

/// Structure to track new allocations, ATTACH entries, DELETE entries and
/// skipped FROM data transfer information for a given construct, across
/// recursive calls (for handling mappers) to targetDataBegin/targetDataEnd/
/// targetDataUpdate.
struct StateInfoTy {
  /// ATTACH and shared-storage PTR_AND_OBJ links, processed after mapping.
  llvm::SmallVector<AttachMapInfo> AttachEntries;

  /// Caller-owned slots; mapper-local argument arrays cannot outlive mapping.
  llvm::SmallVector<ReturnMapInfo> ReturnEntries;

  /// Host pointers for which new device memory was allocated.
  /// Key: host pointer, Value: allocation size.
  /// Consulted by the 'present' map-type validation.
  llvm::DenseMap<void *, int64_t> NewAllocations;

  /// Host pointers whose mapping was newly created in this construct
  /// (reference count 0 -> 1) but for which no device memory was allocated,
  /// i.e. the unified-shared-memory host path. Kept apart from NewAllocations,
  /// which is about device allocation.
  /// Key: host pointer, Value: mapped size.
  llvm::DenseMap<void *, int64_t> NewMappings;

  /// 0: no links; 1: links, no identity yet; >1: table-issued identity.
  /// Opaque mappers may also emit attachment.
  uint64_t NewMappingOwner = 0;

  /// Host pointers that had a FROM entry, but for which a data transfer was
  /// skipped due to the ref-count not being zero.
  /// Key: host pointer, Value: data size.
  llvm::DenseMap<void *, int64_t> SkippedFromEntries;

  /// Host pointers for which we have triggered a FROM transfer at some point
  /// during targetDataEnd. It's used to avoid duplicate transfers.
  /// Key: host pointer, Value: transferred size.
  llvm::DenseMap<void *, int64_t> TransferredFromEntries;

  /// Starting host address and size of entries whose ref-count went to zero.
  /// This includes entries released through explicit DELETE, or normal
  /// ref-count decrements. It's used to ensure transfers are performed for FROM
  /// entries whose ref-count is already zero when the entry is encountered.
  /// Key: host pointer, Value: size.
  llvm::DenseMap<void *, int64_t> ReleasedEntries;

  /// Host contents of attached pointers/descriptors, saved before the first
  /// FROM transfer of the construct that overwrites them, to be written back
  /// once the construct is synchronized. Heap-owned because that happens in a
  /// post-processing function, which can run after this StateInfo is gone.
  std::shared_ptr<SavedHostPtrsTy> SavedHostPtrs;

  StateInfoTy() = default;

  // Delete copy constructor and copy assignment operator to prevent copying
  StateInfoTy(const StateInfoTy &) = delete;
  StateInfoTy &operator=(const StateInfoTy &) = delete;

private:
  /// Helper to find an entry in \p EntryMap that contains the pointer.
  /// Returns the matching entry if found, otherwise std::nullopt.
  std::optional<std::pair<void *, int64_t>>
  findEntryForPtr(void *Ptr,
                  const llvm::DenseMap<void *, int64_t> &EntryMap) const {
    if (EntryMap.empty())
      return std::nullopt;
    auto It = EntryMap.find(Ptr);
    if (It != EntryMap.end() && It->second > 0)
      return *It;
    for (const auto &Entry : EntryMap) {
      void *EntryBegin = Entry.first;
      int64_t EntrySize = Entry.second;
      if (Ptr >= EntryBegin &&
          Ptr < static_cast<void *>(static_cast<char *>(EntryBegin) +
                                    EntrySize)) {
        return Entry;
      }
    }
    return std::nullopt;
  }

public:
  /// Check if a pointer falls within any of the newly allocated ranges.
  /// Returns the matching entry if found, otherwise std::nullopt.
  std::optional<std::pair<void *, int64_t>> wasNewlyAllocated(void *Ptr) const {
    return findEntryForPtr(Ptr, NewAllocations);
  }

  /// Check if a pointer's mapping was newly created in this construct, whether
  /// or not device memory was allocated for it. Used by pointer attachment.
  std::optional<std::pair<void *, int64_t>> wasNewlyMapped(void *Ptr) const {
    if (auto Alloc = findEntryForPtr(Ptr, NewAllocations))
      return Alloc;
    return findEntryForPtr(Ptr, NewMappings);
  }

  /// Check if a pointer range [Ptr, Ptr+Size) is fully contained within any
  /// previously completed FROM transfer.
  /// Returns the matching entry if found, otherwise std::nullopt.
  std::optional<std::pair<void *, int64_t>>
  wasTransferredFrom(void *Ptr, int64_t Size) const {
    uintptr_t CheckBegin = reinterpret_cast<uintptr_t>(Ptr);
    uintptr_t CheckEnd = CheckBegin + Size;

    for (const auto &Entry : TransferredFromEntries) {
      void *RangePtr = Entry.first;
      int64_t RangeSize = Entry.second;
      uintptr_t RangeBegin = reinterpret_cast<uintptr_t>(RangePtr);
      uintptr_t RangeEnd = RangeBegin + RangeSize;

      if (CheckBegin >= RangeBegin && CheckEnd <= RangeEnd) {
        return Entry;
      }
    }
    return std::nullopt;
  }

  /// Check if a pointer falls within any released entry's range.
  /// Returns the matching entry if found, otherwise std::nullopt.
  std::optional<std::pair<void *, int64_t>>
  wasPreviouslyReleased(void *Ptr) const {
    return findEntryForPtr(Ptr, ReleasedEntries);
  }

  /// Add a skipped FROM entry. Only updates the entry if this is a new pointer
  /// or if the new size is larger than the existing entry.
  void addSkippedFromEntry(void *Ptr, int64_t Size) {
    auto It = SkippedFromEntries.find(Ptr);
    if (It == SkippedFromEntries.end() || Size > It->second) {
      SkippedFromEntries[Ptr] = Size;
    }
  }

  /// Add a transferred FROM entry. Only updates the entry if this is a new
  /// pointer or if the new size is larger than the existing entry.
  void addTransferredFromEntry(void *Ptr, int64_t Size) {
    auto It = TransferredFromEntries.find(Ptr);
    if (It == TransferredFromEntries.end() || Size > It->second) {
      TransferredFromEntries[Ptr] = Size;
    }
  }
};

// Function pointer type for targetData* functions (targetDataBegin,
// targetDataEnd and targetDataUpdate).
typedef int (*TargetDataFuncPtrTy)(ident_t *, DeviceTy &, int32_t, void **,
                                   void **, int64_t *, int64_t *,
                                   map_var_info_t *, void **, AsyncInfoTy &,
                                   StateInfoTy *, bool);

void dumpTargetPointerMappings(const ident_t *Loc, DeviceTy &Device,
                               bool toStdOut = false);

int targetDataBegin(ident_t *Loc, DeviceTy &Device, int32_t ArgNum,
                    void **ArgsBase, void **Args, int64_t *ArgSizes,
                    int64_t *ArgTypes, map_var_info_t *ArgNames,
                    void **ArgMappers, AsyncInfoTy &AsyncInfo,
                    StateInfoTy *StateInfo = nullptr, bool FromMapper = false);

int targetDataEnd(ident_t *Loc, DeviceTy &Device, int32_t ArgNum,
                  void **ArgBases, void **Args, int64_t *ArgSizes,
                  int64_t *ArgTypes, map_var_info_t *ArgNames,
                  void **ArgMappers, AsyncInfoTy &AsyncInfo,
                  StateInfoTy *StateInfo = nullptr, bool FromMapper = false);

int targetDataUpdate(ident_t *Loc, DeviceTy &Device, int32_t ArgNum,
                     void **ArgsBase, void **Args, int64_t *ArgSizes,
                     int64_t *ArgTypes, map_var_info_t *ArgNames,
                     void **ArgMappers, AsyncInfoTy &AsyncInfo,
                     StateInfoTy *StateInfo = nullptr, bool FromMapper = false);

// Process deferred ATTACH map entries collected during targetDataBegin.
int processAttachEntries(DeviceTy &Device, StateInfoTy &StateInfo,
                         AsyncInfoTy &AsyncInfo);

// Translate caller-owned RETURN_PARAM slots after storage settlement.
void processReturnEntries(DeviceTy &Device, StateInfoTy &StateInfo);

struct MappingInfoTy {
  MappingInfoTy(DeviceTy &Device) : Device(Device) {}

  /// Host data to device map type with a wrapper key indirection that allows
  /// concurrent modification of the entries without invalidating the underlying
  /// entries.
  using HostDataToTargetListTy =
      std::set<HostDataToTargetMapKeyTy, std::less<>>;

  /// The HDTTMap is a protected object that can only be accessed by one thread
  /// at a time.
  ProtectedObj<HostDataToTargetListTy> HostDataToTargetMap;

  /// The type used to access the HDTT map.
  using HDTTMapAccessorTy = decltype(HostDataToTargetMap)::AccessorTy;

private:
  /// Guarded by HostDataToTargetMap, including storage rebinding.
  size_t NumDeviceBoundEntries = 0;

  /// Table-guarded permission to change an entry's storage, present only for
  /// fresh USM entries, host- or device-bound, created by a construct with
  /// links or opaque mappers. Foreign observation erases permission;
  /// identities never repeat.
  llvm::DenseMap<HostDataToTargetTy *, uint64_t> UnobservedMappings;
  uint64_t NextMappingOwner = 1;

public:
  bool hasDeviceBoundEntries(HDTTMapAccessorTy &) const {
    return NumDeviceBoundEntries != 0;
  }

  /// Call with the table locked, before removal or after insertion.
  void adjustDeviceBoundEntries(HDTTMapAccessorTy &, HostDataToTargetTy *Entry,
                                int Delta) {
    if (Delta < 0 && NextMappingOwner != 1 && !UnobservedMappings.empty())
      UnobservedMappings.erase(Entry);
    if (Entry->isHostBound())
      return;
    assert((Delta == 1 || (Delta == -1 && NumDeviceBoundEntries)) &&
           "Unbalanced device-bound entry count");
    if (Delta > 0)
      ++NumDeviceBoundEntries;
    else
      --NumDeviceBoundEntries;
  }

  /// Caller holds the table lock. Owner lookups preserve permission;
  /// other constructs and API queries revoke it before exposing the binding.
  /// Returns whether \p Entry's storage is shared with the original.
  LLVM_ATTRIBUTE_ALWAYS_INLINE bool
  observeMapping(HDTTMapAccessorTy &, HostDataToTargetTy *Entry,
                 const StateInfoTy *StateInfo = nullptr) {
    // Identity 1 -> no candidate has ever been registered on this device.
    if (NextMappingOwner != 1 && !UnobservedMappings.empty()) {
      auto It = UnobservedMappings.find(Entry);
      if (It != UnobservedMappings.end() &&
          (!StateInfo || It->second != StateInfo->NewMappingOwner))
        UnobservedMappings.erase(It);
    }
    return Entry->isHostBound();
  }

  /// Whether the construct of \p StateInfo created \p Entry and nothing else
  /// has looked it up since, so that its storage may still change.
  bool canChangeMapping(HDTTMapAccessorTy &, HostDataToTargetTy *Entry,
                        const StateInfoTy &StateInfo) const {
    auto It = UnobservedMappings.find(Entry);
    return It != UnobservedMappings.end() &&
           It->second == StateInfo.NewMappingOwner;
  }

  /// Give \p Entry, just created by the construct of \p StateInfo, permission
  /// to change its storage until something else looks it up.
  void grantChangePermission(HDTTMapAccessorTy &, HostDataToTargetTy *Entry,
                             StateInfoTy &StateInfo);

  /// Which pointers are attached to a given pointee, keyed by the pointee's
  /// original address.
  ///
  /// Attachment records a shadow pointer on the entry holding the pointer,
  /// which gives a pointer's pointee but not the reverse. This index provides
  /// the reverse direction, which is needed to tell whether giving an entry a
  /// device allocation is permissible: a pointer that is attached to storage
  /// within that entry designates its current address, so the entry cannot move
  /// unless that pointer can be attached again.
  ///
  /// Only pointers that are actually attached are recorded, so this stays empty
  /// for mappings that never involve pointer attachment.
  ///
  /// Guarded by its own mutex rather than by the HDTT map accessor: it is
  /// recorded from performPointerAttachment, which holds a lock on the
  /// pointer's entry, so taking the map accessor there could deadlock against a
  /// holder of the map that is waiting for that entry.
  std::mutex AttachedPointersMtx;
  llvm::DenseMap<void *, llvm::SmallVector<void **, 2>> AttachedPointers;

  /// Record that \p HstPtrAddr is attached to the pointee at \p HstPteeBegin.
  /// See AttachedPointers.
  void recordAttachedPointer(void *HstPteeBegin, void **HstPtrAddr);

  /// Lookup the mapping of \p HstPtrBegin in \p HDTTMap. The accessor ensures
  /// exclusive access to the HDTT map.
  LookupResult lookupMapping(HDTTMapAccessorTy &HDTTMap, void *HstPtrBegin,
                             int64_t Size,
                             HostDataToTargetTy *OwnedTPR = nullptr);

  /// Get the target pointer based on host pointer begin and base. If the
  /// mapping already exists, the target pointer will be returned directly. In
  /// addition, if required, the memory region pointed by \p HstPtrBegin of size
  /// \p Size will also be transferred to the device. If the mapping doesn't
  /// exist, and if unified shared memory is not enabled, a new mapping will be
  /// created and the data will also be transferred accordingly. nullptr will be
  /// returned because of any of following reasons:
  /// - Data allocation failed;
  /// - The user tried to do an illegal mapping;
  /// - Data transfer issue fails.
  TargetPointerResultTy getTargetPointer(
      HDTTMapAccessorTy &HDTTMap, void *HstPtrBegin, void *HstPtrBase,
      int64_t TgtPadding, int64_t Size, map_var_info_t HstPtrName,
      bool HasFlagTo, bool HasFlagAlways, bool IsImplicit, bool UpdateRefCount,
      bool HasCloseModifier, bool HasPresentModifier, bool HasHoldModifier,
      AsyncInfoTy &AsyncInfo, HostDataToTargetTy *OwnedTPR = nullptr,
      bool ReleaseHDTTMap = true, StateInfoTy *StateInfo = nullptr,
      const ident_t *Loc = nullptr);

  /// Return the target pointer for \p HstPtrBegin in \p HDTTMap. The accessor
  /// ensures exclusive access to the HDTT map.
  void *getTgtPtrBegin(HDTTMapAccessorTy &HDTTMap, void *HstPtrBegin,
                       int64_t Size);

  /// Return the target pointer begin (where the data will be moved).
  /// Used by targetDataBegin, targetDataEnd, targetDataUpdate and target.
  /// - \p UpdateRefCount and \p UseHoldRefCount controls which and if the entry
  /// reference counters will be decremented.
  /// - \p MustContain enforces that the query must not extend beyond an already
  /// mapped entry to be valid.
  /// - \p ForceDelete deletes the entry regardless of its reference counting
  /// (unless it is infinite).
  /// - \p FromDataEnd tracks the number of threads referencing the entry at
  /// targetDataEnd for delayed deletion purpose.
  [[nodiscard]] TargetPointerResultTy
  getTgtPtrBegin(void *HstPtrBegin, int64_t Size, bool UpdateRefCount,
                 bool UseHoldRefCount, bool MustContain = false,
                 bool ForceDelete = false, bool FromDataEnd = false);

  /// Remove the \p Entry from the data map. Expect the entry's total reference
  /// count to be zero and the caller thread to be the last one using it. \p
  /// HDTTMap ensure the caller holds exclusive access and can modify the map.
  /// Return \c OFFLOAD_SUCCESS if the map entry existed, and return \c
  /// OFFLOAD_FAIL if not. It is the caller's responsibility to skip calling
  /// this function if the map entry is not expected to exist because \p
  /// HstPtrBegin uses shared memory.
  [[nodiscard]] int eraseMapEntry(HDTTMapAccessorTy &HDTTMap,
                                  HostDataToTargetTy *Entry, int64_t Size);

  /// Give \p Entry, whose storage is shared with the original, a device
  /// allocation and copy the current contents of its storage into it.
  ///
  /// The creating construct must still own its unobserved host binding:
  /// every foreign construct lookup or API query revokes the permission under
  /// the table lock (canChangeMapping()). The caller holds \p HDTTMap through
  /// validation, whole-entry copy and completion-event recording.
  [[nodiscard]] int giveEntryDeviceStorage(HDTTMapAccessorTy &HDTTMap,
                                           HostDataToTargetTy *Entry,
                                           AsyncInfoTy &AsyncInfo,
                                           const StateInfoTy &StateInfo);

  /// Return the storage of \p Entry to being shared with the original,
  /// releasing the device allocation it was created with.
  ///
  /// The creating construct must still own its unobserved device binding
  /// (canChangeMapping()): changing the device address of an entry that
  /// anything else has looked up would invalidate what it obtained, from
  /// omp_get_mapped_ptr, a reusing construct, or otherwise.
  ///
  /// Used when a pointer is to be attached to \p Entry but the pointer's own
  /// storage is shared with the original: the attachment would then write a
  /// device address into the original pointer, so the pointee keeps host
  /// storage instead and the attached address is the original one.
  ///
  /// Any transfer already queued into the allocation being released has to
  /// complete before it is freed, so \p AsyncInfo is synchronized first.
  ///
  /// \p HDTTMap must be held by the caller.
  [[nodiscard]] int shareEntryStorageWithOriginal(HDTTMapAccessorTy &HDTTMap,
                                                  HostDataToTargetTy *Entry,
                                                  AsyncInfoTy &AsyncInfo,
                                                  const StateInfoTy &StateInfo);

  /// Deallocate the \p Entry from the device memory and delete it. Return \c
  /// OFFLOAD_SUCCESS if the deallocation operations executed successfully, and
  /// return \c OFFLOAD_FAIL otherwise.
  [[nodiscard]] int deallocTgtPtrAndEntry(HostDataToTargetTy *Entry,
                                          int64_t Size);

  int associatePtr(void *HstPtrBegin, void *TgtPtrBegin, int64_t Size);
  int disassociatePtr(void *HstPtrBegin);

  /// Print information about the transfer from \p HstPtr to \p TgtPtr (or vice
  /// versa if \p H2D is false). If there is an existing mapping, or if \p Entry
  /// is set, the associated metadata will be printed as well.
  void printCopyInfo(void *TgtPtr, void *HstPtr, int64_t Size, bool H2D,
                     HostDataToTargetTy *Entry,
                     MappingInfoTy::HDTTMapAccessorTy *HDTTMapPtr,
                     const ident_t *Loc = nullptr, const char *Name = nullptr);

private:
  DeviceTy &Device;
};

#endif // OMPTARGET_OPENMP_MAPPING_H
