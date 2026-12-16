//===-- OpenMP/Mapping.cpp - OpenMP/OpenACC pointer mapping impl. ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//===----------------------------------------------------------------------===//

#include "OpenMP/Mapping.h"

#include "PluginManager.h"
#include "Requirements.h"
#include "Shared/Debug.h"
#include "device.h"

using namespace llvm::omp::target::debug;

/// Dump a table of all the host-target pointer pairs on failure
void dumpTargetPointerMappings(const ident_t *Loc, DeviceTy &Device,
                               bool toStdOut) {
  MappingInfoTy::HDTTMapAccessorTy HDTTMap =
      Device.getMappingInfo().HostDataToTargetMap.getExclusiveAccessor();
  auto Dump = [&](llvm::raw_ostream &OS) {
    if (HDTTMap->empty()) {
      OS << "OpenMP Host-Device pointer mappings table empty\n";
      return;
    }

    SourceInfo Kernel(Loc);
    OS << "OpenMP Host-Device pointer mappings after block at "
       << Kernel.getFilename() << ":" << Kernel.getLine() << ":"
       << Kernel.getColumn() << ":\n";
    OS << llvm::format("%-18s %-18s %s %s %s %s\n", "Host Ptr", "Target Ptr",
                       "Size (B)", "DynRefCount", "HoldRefCount",
                       "Declaration");
    for (const auto &It : *HDTTMap) {
      HostDataToTargetTy &HDTT = *It.HDTT;
      SourceInfo Info(HDTT.HstPtrName);
      OS << llvm::format(DPxMOD " " DPxMOD " %-8" PRIuPTR " %-11s %-12s ",
                         DPxPTR(HDTT.HstPtrBegin), DPxPTR(HDTT.TgtPtrBegin),
                         HDTT.HstPtrEnd - HDTT.HstPtrBegin,
                         HDTT.dynRefCountToStr().c_str(),
                         HDTT.holdRefCountToStr().c_str())
         << Info.getName() << " at " << Info.getFilename() << ":"
         << Info.getLine() << ":" << Info.getColumn() << "\n";
    }
  };
  DUMP_INFO_OS(toStdOut, OMP_INFOTYPE_DUMP_TABLE, Device.DeviceID, Dump);
}

int MappingInfoTy::associatePtr(void *HstPtrBegin, void *TgtPtrBegin,
                                int64_t Size) {
  HDTTMapAccessorTy HDTTMap = HostDataToTargetMap.getExclusiveAccessor();

  // Check if entry exists
  auto It = HDTTMap->find(HstPtrBegin);
  if (It != HDTTMap->end()) {
    HostDataToTargetTy &HDTT = *It->HDTT;
    std::lock_guard<HostDataToTargetTy> LG(HDTT);
    if (mayShareStorageWithOriginal(Device.PM->getRequirements()))
      observeMapping(HDTTMap, &HDTT);
    // Mapping already exists
    bool IsValid = HDTT.HstPtrEnd == (uintptr_t)HstPtrBegin + Size &&
                   HDTT.TgtPtrBegin == (uintptr_t)TgtPtrBegin;
    if (IsValid) {
      ODBG(ODT_Mapping) << "Attempt to re-associate the same device "
                        << "ptr+offset with the same "
                        << "host ptr, nothing to do";
      return OFFLOAD_SUCCESS;
    }
    REPORT() << "Not allowed to re-associate a different device ptr+offset "
             << "with the same host ptr";
    return OFFLOAD_FAIL;
  }

  // Mapping does not exist, allocate it with refCount=INF
  HostDataToTargetTy &NewEntry =
      *HDTTMap
           ->emplace(new HostDataToTargetTy(
               /*HstPtrBase=*/(uintptr_t)HstPtrBegin,
               /*HstPtrBegin=*/(uintptr_t)HstPtrBegin,
               /*HstPtrEnd=*/(uintptr_t)HstPtrBegin + Size,
               /*TgtAllocBegin=*/(uintptr_t)TgtPtrBegin,
               /*TgtPtrBegin=*/(uintptr_t)TgtPtrBegin,
               /*UseHoldRefCount=*/false, /*Name=*/nullptr,
               /*IsRefCountINF=*/true))
           .first->HDTT;
  ODBG(ODT_Mapping) << "Creating new map entry: HstBase="
                    << reinterpret_cast<void *>(NewEntry.HstPtrBase)
                    << ", HstBegin="
                    << reinterpret_cast<void *>(NewEntry.HstPtrBegin)
                    << ", HstEnd="
                    << reinterpret_cast<void *>(NewEntry.HstPtrEnd)
                    << ", TgtBegin="
                    << reinterpret_cast<void *>(NewEntry.TgtPtrBegin)
                    << ", DynRefCount=" << NewEntry.dynRefCountToStr()
                    << ", HoldRefCount=" << NewEntry.holdRefCountToStr();
  adjustDeviceBoundEntries(HDTTMap, &NewEntry, 1);

  // Notify the plugin about the new mapping.
  int Ret = Device.notifyDataMapped(HstPtrBegin, Size);
  if (Ret == OFFLOAD_SUCCESS)
    NewEntry.setOwnsMapNotification(true);
  else {
    adjustDeviceBoundEntries(HDTTMap, &NewEntry, -1);
    HDTTMap->erase(&NewEntry);
    delete &NewEntry;
  }
  return Ret;
}

int MappingInfoTy::disassociatePtr(void *HstPtrBegin) {
  HDTTMapAccessorTy HDTTMap = HostDataToTargetMap.getExclusiveAccessor();

  auto It = HDTTMap->find(HstPtrBegin);
  if (It == HDTTMap->end()) {
    REPORT() << "Association not found";
    return OFFLOAD_FAIL;
  }
  // Mapping exists
  HostDataToTargetTy &HDTT = *It->HDTT;
  std::lock_guard<HostDataToTargetTy> LG(HDTT);
  if (mayShareStorageWithOriginal(Device.PM->getRequirements()))
    observeMapping(HDTTMap, &HDTT);

  if (HDTT.getHoldRefCount()) {
    // This is based on OpenACC 3.1, sec 3.2.33 "acc_unmap_data", L3656-3657:
    // "It is an error to call acc_unmap_data if the structured reference
    // count for the pointer is not zero."
    REPORT() << "Trying to disassociate a pointer with a non-zero "
             << "hold reference count";
    return OFFLOAD_FAIL;
  }

  if (HDTT.isDynRefCountInf()) {
    ODBG(ODT_Mapping) << "Association found, removing it";
    void *Event = HDTT.getEvent();
    bool OwnsNotification = HDTT.ownsMapNotification();
    adjustDeviceBoundEntries(HDTTMap, &HDTT, -1);
    delete &HDTT;
    if (Event)
      Device.destroyEvent(Event);
    HDTTMap->erase(It);
    return OwnsNotification ? Device.notifyDataUnmapped(HstPtrBegin)
                            : OFFLOAD_SUCCESS;
  }

  REPORT() << "Trying to disassociate a pointer which was not mapped via "
           << "omp_target_associate_ptr";
  return OFFLOAD_FAIL;
}

LookupResult MappingInfoTy::lookupMapping(HDTTMapAccessorTy &HDTTMap,
                                          void *HstPtrBegin, int64_t Size,
                                          HostDataToTargetTy *OwnedTPR) {

  uintptr_t HP = (uintptr_t)HstPtrBegin;
  LookupResult LR;

  ODBG(ODT_Mapping) << "Looking up mapping(HstPtrBegin=" << HstPtrBegin
                    << ", Size=" << Size << ")...";

  if (HDTTMap->empty())
    return LR;

  // HDTTMap is std::set, ordered by HstPtrBegin.
  // Upper is the first element whose HstPtrBegin > HP.
  auto Upper = HDTTMap->upper_bound(HP);

  if (Size == 0) {
    // HP satisfies
    //   std::prev(Upper)->HDTT.HstPtrBegin <= HP < Upper->HDTT.HstPtrBegin
    if (Upper != HDTTMap->begin()) {
      LR.TPR.setEntry(std::prev(Upper)->HDTT, OwnedTPR);
      // We know that HP >= LR.TPR.getEntry()->HstPtrBegin
      LR.Flags.IsContained = HP < LR.TPR.getEntry()->HstPtrEnd;
    }

    if (!LR.Flags.IsContained && Upper != HDTTMap->end()) {
      LR.TPR.setEntry(Upper->HDTT, OwnedTPR);
      // This is a special case: HP is not really contained in the mapped
      // address range, but it's contained in the extended address range,
      // which suffices to get the mapping of the base pointer.
      // We know that HP < LR.TPR.getEntry()->HstPtrBegin
      LR.Flags.IsContained = HP >= LR.TPR.getEntry()->HstPtrBase;
    }
  } else {
    if (Upper != HDTTMap->begin()) {
      LR.TPR.setEntry(std::prev(Upper)->HDTT, OwnedTPR);
      // We know that HP >= LR.TPR.getEntry()->HstPtrBegin
      LR.Flags.IsContained = HP < LR.TPR.getEntry()->HstPtrEnd &&
                             (HP + Size) <= LR.TPR.getEntry()->HstPtrEnd;
      // Does it extend beyond the mapped address range?
      LR.Flags.ExtendsAfter = HP < LR.TPR.getEntry()->HstPtrEnd &&
                              (HP + Size) > LR.TPR.getEntry()->HstPtrEnd;
    }

    if (!(LR.Flags.IsContained || LR.Flags.ExtendsAfter) &&
        Upper != HDTTMap->end()) {
      LR.TPR.setEntry(Upper->HDTT, OwnedTPR);
      // Does it extend into an already mapped address range?
      // We know that HP < LR.TPR.getEntry()->HstPtrBegin
      LR.Flags.ExtendsBefore = (HP + Size) > LR.TPR.getEntry()->HstPtrBegin;
      // Does it extend beyond the mapped address range?
      LR.Flags.ExtendsAfter = HP < LR.TPR.getEntry()->HstPtrEnd &&
                              (HP + Size) > LR.TPR.getEntry()->HstPtrEnd;
    }

    if (LR.Flags.ExtendsBefore) {
      ODBG(ODT_Mapping) << "WARNING: Pointer is not mapped but section extends "
                        << "into already mapped data";
    }
    if (LR.Flags.ExtendsAfter) {
      ODBG(ODT_Mapping) << "WARNING: Pointer is already mapped but section "
                        << "extends beyond mapped region";
    }
  }

  return LR;
}

TargetPointerResultTy MappingInfoTy::getTargetPointer(
    HDTTMapAccessorTy &HDTTMap, void *HstPtrBegin, void *HstPtrBase,
    int64_t TgtPadding, int64_t Size, map_var_info_t HstPtrName, bool HasFlagTo,
    bool HasFlagAlways, bool IsImplicit, bool UpdateRefCount,
    bool HasCloseModifier, bool HasPresentModifier, bool HasHoldModifier,
    AsyncInfoTy &AsyncInfo, HostDataToTargetTy *OwnedTPR, bool ReleaseHDTTMap,
    StateInfoTy *StateInfo, const ident_t *Loc) {

  LookupResult LR = lookupMapping(HDTTMap, HstPtrBegin, Size, OwnedTPR);
  LR.TPR.Flags.IsPresent = true;

  // Release the mapping table lock only after the entry is locked by
  // attaching it to TPR. Once TPR is destroyed it will release the lock
  // on entry. If it is returned the lock will move to the returned object.
  // If LR.Entry is already owned/locked we avoid trying to lock it again.

  // Check if the pointer is contained.
  // If a variable is mapped to the device manually by the user - which would
  // lead to the IsContained flag to be true - then we must ensure that the
  // device address is returned even under unified memory conditions.
  if (LR.Flags.IsContained ||
      ((LR.Flags.ExtendsBefore || LR.Flags.ExtendsAfter) && IsImplicit)) {
    // TODO: Under self_maps, an entry whose storage is not the original one
    // (from omp_target_associate_ptr) requires runtime error termination.
    const char *RefCountAction;
    if (UpdateRefCount) {
      // After this, reference count >= 1. If the reference count was 0 but the
      // entry was still there we can reuse the data on the device and avoid a
      // new submission.
      LR.TPR.getEntry()->incRefCount(HasHoldModifier);
      RefCountAction = " (incremented)";
    } else {
      // It might have been allocated with the parent, but it's still new.
      LR.TPR.Flags.IsNewEntry = LR.TPR.getEntry()->getTotalRefCount() == 1;
      RefCountAction = " (update suppressed)";
    }
    const char *DynRefCountAction = HasHoldModifier ? "" : RefCountAction;
    const char *HoldRefCountAction = HasHoldModifier ? RefCountAction : "";
    uintptr_t Ptr = LR.TPR.getEntry()->TgtPtrBegin +
                    ((uintptr_t)HstPtrBegin - LR.TPR.getEntry()->HstPtrBegin);
    INFO(OMP_INFOTYPE_MAPPING_EXISTS, Device.DeviceID)
        << "Mapping exists" << (IsImplicit ? " (implicit)" : "")
        << " with HstPtrBegin=" << HstPtrBegin
        << ", TgtPtrBegin=" << (void *)Ptr << ", Size=" << Size
        << ", DynRefCount=" << LR.TPR.getEntry()->dynRefCountToStr()
        << DynRefCountAction
        << ", HoldRefCount=" << LR.TPR.getEntry()->holdRefCountToStr()
        << HoldRefCountAction << ", Name="
        << (HstPtrName ? getNameFromMapping(HstPtrName) : "unknown");
    LR.TPR.TargetPointer = (void *)Ptr;
    LR.TPR.Flags.IsHostPointer =
        mayShareStorageWithOriginal(Device.PM->getRequirements()) &&
        observeMapping(HDTTMap, LR.TPR.getEntry(), StateInfo);
  } else if ((LR.Flags.ExtendsBefore || LR.Flags.ExtendsAfter) && !IsImplicit) {
    // Explicit extension of mapped data - not allowed.
    MESSAGE("explicit extension not allowed: host address specified is " DPxMOD
            " (%" PRId64
            " bytes), but device allocation maps to host at " DPxMOD
            " (%" PRId64 " bytes)",
            DPxPTR(HstPtrBegin), Size, DPxPTR(LR.TPR.getEntry()->HstPtrBegin),
            LR.TPR.getEntry()->HstPtrEnd - LR.TPR.getEntry()->HstPtrBegin);
    if (HasPresentModifier)
      MESSAGE("device mapping required by 'present' map type modifier does not "
              "exist for host address " DPxMOD " (%" PRId64 " bytes)",
              DPxPTR(HstPtrBegin), Size);
  } else if ((Device.PM->getRequirements() & OMP_REQ_UNIFIED_SHARED_MEMORY &&
              (!HasCloseModifier ||
               mapsAreSelfMaps(Device.PM->getRequirements()) ||
               sharedMapsAreUntracked(Device.PM->getRequirements()))) ||
             (Device.PM->getRequirements() & OMPX_REQ_AUTO_ZERO_COPY)) {
    // Under self_maps every mapping is a self map, so close is ignored.

    // If unified shared memory is active, implicitly mapped variables that are
    // not privatized use host address. Any explicitly mapped variables also use
    // host address where correctness is not impeded. In all other cases maps
    // are respected.
    // In addition to the mapping rules above, the close map modifier forces the
    // mapping of the variable to the device.
    if (Size) {
      INFO(OMP_INFOTYPE_MAPPING_CHANGED, Device.DeviceID)
          << "Return HstPtrBegin " << HstPtrBegin << " Size=" << Size
          << " for unified shared memory";
      ODBG(ODT_Mapping) << "Return HstPtrBegin " << HstPtrBegin
                        << " Size=" << Size << " for unified shared memory";
      LR.TPR.Flags.IsPresent = false;
      LR.TPR.Flags.IsHostPointer = true;
      LR.TPR.TargetPointer = HstPtrBegin;
    }
    if (Size && !sharedMapsAreUntracked(Device.PM->getRequirements())) {
      // Create a mapping for a case when map(close, alloc:...) is applied to a
      // subsection of previously mapped allocation. The mapping would prevent
      // map(close, alloc:...) from creating a new allocation as it would reuse
      // the mapped allocation instead.
      auto Emplaced = HDTTMap->emplace(new HostDataToTargetTy(
          (uintptr_t)HstPtrBase, (uintptr_t)HstPtrBegin,
          (uintptr_t)HstPtrBegin + Size, (uintptr_t)HstPtrBegin,
          (uintptr_t)HstPtrBegin, HasHoldModifier, HstPtrName));
      LR.TPR.setEntry(Emplaced.first->HDTT);

      // No links / mappers -> no settlement range record               (1)
      // Links / opaque mappers -> retain freshness for settlement      (2)
      // Self maps -> freshness only; their storage never changes       (3)
      if (Emplaced.second && StateInfo && StateInfo->NewMappingOwner) {
        if (!mapsAreSelfMaps(Device.PM->getRequirements())) //          (3)
          grantChangePermission(HDTTMap, LR.TPR.getEntry(), *StateInfo);
        StateInfo->NewMappings[HstPtrBegin] = Size; //                  (2)
      }
    }
  } else if (HasPresentModifier) {
    ODBG(ODT_Mapping) << "Mapping required by 'present' map type modifier does "
                      << "not exist for HstPtrBegin=" << HstPtrBegin
                      << ", Size=" << Size;
    MESSAGE("device mapping required by 'present' map type modifier does not "
            "exist for host address " DPxMOD " (%" PRId64 " bytes)",
            DPxPTR(HstPtrBegin), Size);
  } else if (Size) {
    // If it is not contained and Size > 0, we should create a new entry for it.
    LR.TPR.Flags.IsNewEntry = true;
    uintptr_t TgtAllocBegin =
        (uintptr_t)Device.allocData(TgtPadding + Size, HstPtrBegin);
    uintptr_t TgtPtrBegin = TgtAllocBegin + TgtPadding;
    // Release the mapping table lock only after the entry is locked by
    // attaching it to TPR.
    LR.TPR.setEntry(HDTTMap
                        ->emplace(new HostDataToTargetTy(
                            (uintptr_t)HstPtrBase, (uintptr_t)HstPtrBegin,
                            (uintptr_t)HstPtrBegin + Size, TgtAllocBegin,
                            TgtPtrBegin, HasHoldModifier, HstPtrName))
                        .first->HDTT);
    adjustDeviceBoundEntries(HDTTMap, LR.TPR.getEntry(), 1);
    if (StateInfo && StateInfo->NewMappingOwner)
      grantChangePermission(HDTTMap, LR.TPR.getEntry(), *StateInfo);
    INFO(OMP_INFOTYPE_MAPPING_CHANGED, Device.DeviceID)
        << "Creating new map entry with HstPtrBase=" << HstPtrBase
        << ", HstPtrBegin=" << HstPtrBegin
        << ", TgtAllocBegin=" << (void *)TgtAllocBegin
        << ", TgtPtrBegin=" << (void *)TgtPtrBegin << ", Size=" << Size
        << ", DynRefCount=" << LR.TPR.getEntry()->dynRefCountToStr()
        << ", HoldRefCount=" << LR.TPR.getEntry()->holdRefCountToStr()
        << ", Name="
        << (HstPtrName ? getNameFromMapping(HstPtrName) : "unknown");
    LR.TPR.TargetPointer = (void *)TgtPtrBegin;

    // Notify the plugin about the new mapping.
    if (Device.notifyDataMapped(HstPtrBegin, Size))
      return TargetPointerResultTy{};
    LR.TPR.getEntry()->setOwnsMapNotification(true);
  } else {
    // This entry is not present and we did not create a new entry for it.
    LR.TPR.Flags.IsPresent = false;
  }

  // All mapping table modifications have been made. If the user requested it we
  // give up the lock.
  if (ReleaseHDTTMap)
    HDTTMap.destroy();

  // Lambda to check if this pointer was newly allocated on the current region.
  // This is needed to handle cases when the TO entry is encountered after an
  // alloc entry for the same pointer. In such cases, the ref-count is already
  // non-zero when TO is encountered, but we still need to do a transfer. e.g.
  //
  // struct S {
  //   int *p;
  // };
  // #pragma omp declare mapper(id : S s) map(to: s.p, s.p[0 : 10])
  //
  // S s1;
  // ...
  // #pragma omp target map(alloc : s1.p[0 : 10]) map(mapper(id), to : s1)
  auto WasNewlyAllocatedForCurrentRegion = [&]() {
    if (!StateInfo)
      return false;
    bool WasNewlyAllocated =
        StateInfo->wasNewlyAllocated(HstPtrBegin).has_value();
    if (WasNewlyAllocated)
      ODBG(ODT_Mapping) << "HstPtrBegin " << HstPtrBegin
                        << " was newly allocated for the current region";
    return WasNewlyAllocated;
  };

  // Even if this isn't a new entry, we still need to do a data-transfer if
  // the pointer was newly allocated on the current target region.
  if (LR.TPR.TargetPointer && !LR.TPR.Flags.IsHostPointer && HasFlagTo &&
      (LR.TPR.Flags.IsNewEntry || HasFlagAlways ||
       WasNewlyAllocatedForCurrentRegion()) &&
      Size != 0) {

    // If we have something like:
    //   #pragma omp target map(to: s.myarr[0:10]) map(to: s.myarr[0:10])
    // then we see two "new" mappings of the struct member s.myarr here --
    // and both have the "IsNewEntry" flag set, so trigger the copy to device
    // below.  But, the shadow pointer is only initialised on the target for
    // the first copy, and the second copy clobbers it.  So, this condition
    // avoids the (second) copy here if we have already set shadow pointer info.
    auto FailOnPtrFound = [HstPtrBegin, Size](ShadowPtrInfoTy &SP) {
      if (SP.HstPtrAddr >= HstPtrBegin &&
          SP.HstPtrAddr < (void *)((char *)HstPtrBegin + Size))
        return OFFLOAD_FAIL;
      return OFFLOAD_SUCCESS;
    };
    if (LR.TPR.getEntry()->foreachShadowPointerInfo(FailOnPtrFound) ==
        OFFLOAD_FAIL) {
      ODBG(ODT_Mapping) << "Multiple new mappings of " << Size
                        << " bytes detected (hst:" << HstPtrBegin
                        << ") -> (tgt:" << LR.TPR.TargetPointer << ")";
      return std::move(LR.TPR);
    }

    ODBG(ODT_Mapping) << "Moving " << Size << " bytes (hst:" << HstPtrBegin
                      << ") -> (tgt:" << LR.TPR.TargetPointer << ")";

    int Ret = Device.submitData(LR.TPR.TargetPointer, HstPtrBegin, Size,
                                AsyncInfo, LR.TPR.getEntry(),
                                /*HDTTMapPtr=*/nullptr, Loc);
    if (Ret != OFFLOAD_SUCCESS) {
      REPORT() << "Copying data to device failed.";
      // We will also return nullptr if the data movement fails because that
      // pointer points to a corrupted memory region so it doesn't make any
      // sense to continue to use it.
      LR.TPR.TargetPointer = nullptr;
    } else if (LR.TPR.getEntry()->addEventIfNecessary(Device, AsyncInfo) !=
               OFFLOAD_SUCCESS)
      return TargetPointerResultTy{};
  } else {
    // If not a host pointer and no present modifier, we need to wait for the
    // event if it exists.
    // Note: Entry might be nullptr because of zero length array section.
    if (LR.TPR.getEntry() && !LR.TPR.Flags.IsHostPointer &&
        !HasPresentModifier) {
      void *Event = LR.TPR.getEntry()->getEvent();
      if (Event) {
        int Ret = Device.waitEvent(Event, AsyncInfo);
        if (Ret != OFFLOAD_SUCCESS) {
          // If it fails to wait for the event, we need to return nullptr in
          // case of any data race.
          REPORT() << "Failed to wait for event " << Event << ".";
          return TargetPointerResultTy{};
        }
      }
    }
  }

  return std::move(LR.TPR);
}

TargetPointerResultTy MappingInfoTy::getTgtPtrBegin(
    void *HstPtrBegin, int64_t Size, bool UpdateRefCount, bool UseHoldRefCount,
    bool MustContain, bool ForceDelete, bool FromDataEnd) {
  HDTTMapAccessorTy HDTTMap = HostDataToTargetMap.getExclusiveAccessor();

  LookupResult LR = lookupMapping(HDTTMap, HstPtrBegin, Size);

  LR.TPR.Flags.IsPresent = true;

  if (LR.Flags.IsContained ||
      (!MustContain && (LR.Flags.ExtendsBefore || LR.Flags.ExtendsAfter))) {
    LR.TPR.Flags.IsLast =
        LR.TPR.getEntry()->decShouldRemove(UseHoldRefCount, ForceDelete);

    if (ForceDelete) {
      LR.TPR.getEntry()->resetRefCount(UseHoldRefCount);
      assert(LR.TPR.Flags.IsLast ==
                 LR.TPR.getEntry()->decShouldRemove(UseHoldRefCount) &&
             "expected correct IsLast prediction for reset");
    }

    // Increment the number of threads that is using the entry on a
    // targetDataEnd, tracking the number of possible "deleters". A thread may
    // come to own the entry deletion even if it was not the last one querying
    // for it. Thus, we must track every query on targetDataEnds to ensure only
    // the last thread that holds a reference to an entry actually deletes it.
    if (FromDataEnd)
      LR.TPR.getEntry()->incDataEndThreadCount();

    const char *RefCountAction;
    if (!UpdateRefCount) {
      RefCountAction = " (update suppressed)";
    } else if (LR.TPR.Flags.IsLast) {
      LR.TPR.getEntry()->decRefCount(UseHoldRefCount);
      assert(LR.TPR.getEntry()->getTotalRefCount() == 0 &&
             "Expected zero reference count when deletion is scheduled");
      if (ForceDelete)
        RefCountAction = " (reset, delayed deletion)";
      else
        RefCountAction = " (decremented, delayed deletion)";
    } else {
      LR.TPR.getEntry()->decRefCount(UseHoldRefCount);
      RefCountAction = " (decremented)";
    }
    const char *DynRefCountAction = UseHoldRefCount ? "" : RefCountAction;
    const char *HoldRefCountAction = UseHoldRefCount ? RefCountAction : "";
    uintptr_t TP = LR.TPR.getEntry()->TgtPtrBegin +
                   ((uintptr_t)HstPtrBegin - LR.TPR.getEntry()->HstPtrBegin);
    INFO(OMP_INFOTYPE_MAPPING_EXISTS, Device.DeviceID)
        << "Mapping exists with HstPtrBegin=" << HstPtrBegin
        << ", TgtPtrBegin=" << (void *)TP << ", Size=" << Size
        << ", DynRefCount=" << LR.TPR.getEntry()->dynRefCountToStr()
        << DynRefCountAction
        << ", HoldRefCount=" << LR.TPR.getEntry()->holdRefCountToStr()
        << HoldRefCountAction;
    LR.TPR.TargetPointer = (void *)TP;
    LR.TPR.Flags.IsHostPointer =
        mayShareStorageWithOriginal(Device.PM->getRequirements()) &&
        observeMapping(HDTTMap, LR.TPR.getEntry());
  } else if (Device.PM->getRequirements() & OMP_REQ_UNIFIED_SHARED_MEMORY ||
             Device.PM->getRequirements() & OMPX_REQ_AUTO_ZERO_COPY) {
    // If the value isn't found in the mapping and unified shared memory
    // is on then it means we have stumbled upon a value which we need to
    // use directly from the host.
    ODBG(ODT_Mapping) << "Get HstPtrBegin " << HstPtrBegin << " Size=" << Size
                      << " for unified shared memory";
    LR.TPR.Flags.IsPresent = false;
    LR.TPR.Flags.IsHostPointer = true;
    LR.TPR.TargetPointer = HstPtrBegin;
  } else {
    // OpenMP Specification v5.2: if a matching list item is not found, the
    // pointer retains its original value as per firstprivate semantics.
    LR.TPR.Flags.IsPresent = false;
    LR.TPR.Flags.IsHostPointer = false;
    LR.TPR.TargetPointer = HstPtrBegin;
  }

  return std::move(LR.TPR);
}

// Return the target pointer begin (where the data will be moved).
void *MappingInfoTy::getTgtPtrBegin(HDTTMapAccessorTy &HDTTMap,
                                    void *HstPtrBegin, int64_t Size) {
  uintptr_t HP = (uintptr_t)HstPtrBegin;
  LookupResult LR = lookupMapping(HDTTMap, HstPtrBegin, Size);
  if (LR.Flags.IsContained || LR.Flags.ExtendsBefore || LR.Flags.ExtendsAfter) {
    if (mayShareStorageWithOriginal(Device.PM->getRequirements()))
      observeMapping(HDTTMap, LR.TPR.getEntry());
    uintptr_t TP =
        LR.TPR.getEntry()->TgtPtrBegin + (HP - LR.TPR.getEntry()->HstPtrBegin);
    return (void *)TP;
  }

  return NULL;
}

int MappingInfoTy::eraseMapEntry(HDTTMapAccessorTy &HDTTMap,
                                 HostDataToTargetTy *Entry, int64_t Size) {
  assert(Entry && "Trying to delete a null entry from the HDTT map.");
  assert(Entry->getTotalRefCount() == 0 &&
         Entry->getDataEndThreadCount() == 0 &&
         "Trying to delete entry that is in use or owned by another thread.");

  INFO(OMP_INFOTYPE_MAPPING_CHANGED, Device.DeviceID)
      << "Removing map entry with HstPtrBegin=" << (void *)Entry->HstPtrBegin
      << ", TgtPtrBegin=" << (void *)Entry->TgtPtrBegin << ", Size=" << Size
      << ", Name="
      << (Entry->HstPtrName ? getNameFromMapping(Entry->HstPtrName)
                            : "unknown");

  if (HDTTMap->erase(Entry) == 0) {
    REPORT() << "Trying to remove a non-existent map entry";
    return OFFLOAD_FAIL;
  }

  adjustDeviceBoundEntries(HDTTMap, Entry, -1);

  // The storage is no longer mapped, so nothing can be attached to it, and the
  // host addresses it covers may be reused by an unrelated allocation. Drop the
  // records that fall within it, both as a pointee and as a pointer.
  auto IsInEntry = [&](const void *HstAddr) {
    uintptr_t Addr = reinterpret_cast<uintptr_t>(HstAddr);
    return Addr >= Entry->HstPtrBegin && Addr < Entry->HstPtrEnd;
  };

  std::lock_guard<std::mutex> Guard(AttachedPointersMtx);
  if (AttachedPointers.empty())
    return OFFLOAD_SUCCESS;
  llvm::SmallVector<void *> EmptiedPointees;
  for (auto &[HstPteeBegin, AttachedPtrs] : AttachedPointers) {
    if (IsInEntry(HstPteeBegin)) {
      EmptiedPointees.push_back(HstPteeBegin);
      continue;
    }
    llvm::erase_if(AttachedPtrs, IsInEntry);
    if (AttachedPtrs.empty())
      EmptiedPointees.push_back(HstPteeBegin);
  }
  for (void *HstPteeBegin : EmptiedPointees)
    AttachedPointers.erase(HstPteeBegin);

  return OFFLOAD_SUCCESS;
}

void MappingInfoTy::recordAttachedPointer(void *HstPteeBegin,
                                          void **HstPtrAddr) {
  std::lock_guard<std::mutex> Guard(AttachedPointersMtx);
  auto &Attached = AttachedPointers[HstPteeBegin];
  if (!llvm::is_contained(Attached, HstPtrAddr))
    Attached.push_back(HstPtrAddr);
}

void MappingInfoTy::grantChangePermission(HDTTMapAccessorTy &,
                                          HostDataToTargetTy *Entry,
                                          StateInfoTy &StateInfo) {
  if (StateInfo.NewMappingOwner == 1) {
    if (NextMappingOwner == UINT64_MAX)
      FATAL_MESSAGE(Device.DeviceID, "%s", "mapping identity exhausted");
    StateInfo.NewMappingOwner = ++NextMappingOwner;
  }
  UnobservedMappings[Entry] = StateInfo.NewMappingOwner;
}

int MappingInfoTy::giveEntryDeviceStorage(HDTTMapAccessorTy &HDTTMap,
                                          HostDataToTargetTy *Entry,
                                          AsyncInfoTy &AsyncInfo,
                                          const StateInfoTy &StateInfo) {
  assert(Entry && "Trying to allocate for a null entry.");
  assert(canChangeMapping(HDTTMap, Entry, StateInfo) &&
         "Host binding was observed outside its creating construct");
  assert(Entry->isHostBound() && "Entry already owns a device allocation");

  void *HstPtrBegin = reinterpret_cast<void *>(Entry->HstPtrBegin);
  int64_t Size = Entry->HstPtrEnd - Entry->HstPtrBegin;

  uintptr_t TgtAllocBegin =
      reinterpret_cast<uintptr_t>(Device.allocData(Size, HstPtrBegin));
  if (!TgtAllocBegin) {
    REPORT() << "Failed to allocate device memory for " << HstPtrBegin << ".";
    return OFFLOAD_FAIL;
  }

  // Host reuse -> register -> device storage -> copy                   (1)
  // Released entry -> retained registration -> device storage -> copy  (2)
  bool AcquiredNotification = !Entry->ownsMapNotification();
  if (AcquiredNotification) { //                                        (1)
    if (Device.notifyDataMapped(HstPtrBegin, Size) != OFFLOAD_SUCCESS) {
      Device.deleteData(reinterpret_cast<void *>(TgtAllocBegin));
      return OFFLOAD_FAIL;
    }
    Entry->setOwnsMapNotification(true);
  }
  UnobservedMappings.erase(Entry);
  Entry->takeDeviceStorage(TgtAllocBegin, TgtAllocBegin); //       (1), (2)
  adjustDeviceBoundEntries(HDTTMap, Entry, 1);

  INFO(OMP_INFOTYPE_MAPPING_CHANGED, Device.DeviceID)
      << "Allocating device memory for map entry with HstPtrBegin="
      << HstPtrBegin << ", TgtPtrBegin=" << (void *)TgtAllocBegin
      << ", Size=" << Size
      << ", so that its storage is not shared with the original";
  ODBG(ODT_Mapping) << "Allocating device memory for map entry (hst:"
                    << HstPtrBegin
                    << ") -> (tgt:" << reinterpret_cast<void *>(TgtAllocBegin)
                    << "), so that its storage is not shared with the original";

  // The storage was shared with the host until now, so bring its current
  // contents over: it may hold data besides the pointer being attached.
  if (Device.submitData(reinterpret_cast<void *>(TgtAllocBegin), HstPtrBegin,
                        Size, AsyncInfo, Entry) != OFFLOAD_SUCCESS) {
    REPORT() << "Copying data to device failed.";
    if (Device.synchronize(AsyncInfo) != OFFLOAD_SUCCESS ||
        Device.deleteData(reinterpret_cast<void *>(TgtAllocBegin)) !=
            OFFLOAD_SUCCESS)
      return OFFLOAD_FAIL;
    adjustDeviceBoundEntries(HDTTMap, Entry, -1);
    Entry->shareStorageWithOriginal();
    if (AcquiredNotification &&
        Device.notifyDataUnmapped(HstPtrBegin) == OFFLOAD_SUCCESS)
      Entry->setOwnsMapNotification(false);
    return OFFLOAD_FAIL;
  }
  if (Entry->addEventIfNecessary(Device, AsyncInfo) != OFFLOAD_SUCCESS)
    return OFFLOAD_FAIL;

  return OFFLOAD_SUCCESS;
}

int MappingInfoTy::shareEntryStorageWithOriginal(HDTTMapAccessorTy &HDTTMap,
                                                 HostDataToTargetTy *Entry,
                                                 AsyncInfoTy &AsyncInfo,
                                                 const StateInfoTy &StateInfo) {
  assert(Entry && "Trying to share storage of a null entry.");
  assert(!Entry->isHostBound() &&
         "Entry storage is already shared with the original");
  assert(canChangeMapping(HDTTMap, Entry, StateInfo) &&
         "Releasing an entry another construct or query has observed");
  (void)StateInfo;

  void *HstPtrBegin = reinterpret_cast<void *>(Entry->HstPtrBegin);
  int64_t Size = Entry->HstPtrEnd - Entry->HstPtrBegin;
  void *TgtAllocBegin = reinterpret_cast<void *>(Entry->TgtAllocBegin);

  INFO(OMP_INFOTYPE_MAPPING_CHANGED, Device.DeviceID)
      << "Releasing the device allocation of map entry with HstPtrBegin="
      << HstPtrBegin << ", TgtPtrBegin=" << (void *)Entry->TgtPtrBegin
      << ", Size=" << Size
      << ", so that its storage is shared with the original";
  ODBG(ODT_Mapping) << "Releasing the device allocation of map entry (hst:"
                    << HstPtrBegin << ") -> (tgt:" << TgtAllocBegin
                    << "), so that its storage is shared with the original";
  ODBG(ODT_Mapping) << "Mapping of " << HstPtrBegin
                    << " reuses the original storage, despite a close modifier "
                       "if one was given, because a pointer whose own storage "
                       "is the original is attached to it";

  // A transfer into this allocation may already be in flight, and the free
  // below is not ordered against it, so wait for it to complete first.
  if (Device.synchronize(AsyncInfo) != OFFLOAD_SUCCESS) {
    REPORT() << "Failed to synchronize before releasing a device allocation.";
    return OFFLOAD_FAIL;
  }

  if (Device.deleteData(TgtAllocBegin) != OFFLOAD_SUCCESS)
    return OFFLOAD_FAIL;
  adjustDeviceBoundEntries(HDTTMap, Entry, -1);
  Entry->shareStorageWithOriginal();
  return OFFLOAD_SUCCESS;
}

int MappingInfoTy::deallocTgtPtrAndEntry(HostDataToTargetTy *Entry,
                                         int64_t Size) {
  assert(Entry && "Trying to deallocate a null entry.");

  ODBG(ODT_Mapping) << "Deleting tgt data "
                    << reinterpret_cast<void *>(Entry->TgtPtrBegin)
                    << " of size " << Size << " by freeing allocation "
                    << "starting at "
                    << reinterpret_cast<void *>(Entry->TgtAllocBegin);

  void *Event = Entry->getEvent();
  if (Event && Device.destroyEvent(Event) != OFFLOAD_SUCCESS) {
    REPORT() << "Failed to destroy event " << Event;
    return OFFLOAD_FAIL;
  }

  // The reuse entry recorded on the unified-shared-memory host path owns no
  // device allocation: its allocation maps to the host address itself, so it
  // must not be handed to deleteData().
  int Ret = OFFLOAD_SUCCESS;
  if (Entry->TgtAllocBegin != Entry->HstPtrBegin)
    Ret = Device.deleteData((void *)Entry->TgtAllocBegin);

  // Notification ownership survives device -> host storage changes.
  if (Entry->ownsMapNotification())
    Ret |= Device.notifyDataUnmapped((void *)Entry->HstPtrBegin);

  delete Entry;

  return Ret;
}

static void printCopyInfoImpl(int DeviceId, bool H2D, void *SrcPtrBegin,
                              void *DstPtrBegin, int64_t Size,
                              HostDataToTargetTy *HT, const ident_t *Loc,
                              const char *Name) {
  SourceInfo Info(Loc);
  std::string LocStr;
  if (Info.isAvailable())
    LocStr = ", at " + std::string(Info.getFilename()) + ":" +
             std::to_string(Info.getLine()) + ":" +
             std::to_string(Info.getColumn());

  INFO(OMP_INFOTYPE_DATA_TRANSFER, DeviceId)
      << "Copying data from "
      << (H2D ? "host to device, HstPtr=" : "device to host, TgtPtr=")
      << (H2D ? SrcPtrBegin : DstPtrBegin) << (H2D ? ", TgtPtr=" : ", HstPtr=")
      << (H2D ? DstPtrBegin : SrcPtrBegin) << ", Size=" << Size << ", Name="
      << ((HT && HT->HstPtrName) ? getNameFromMapping(HT->HstPtrName)
                                 : std::string(Name ? Name : "unknown"))
      << LocStr;
}

void MappingInfoTy::printCopyInfo(void *TgtPtrBegin, void *HstPtrBegin,
                                  int64_t Size, bool H2D,
                                  HostDataToTargetTy *Entry,
                                  MappingInfoTy::HDTTMapAccessorTy *HDTTMapPtr,
                                  const ident_t *Loc, const char *Name) {
  auto HDTTMap =
      HostDataToTargetMap.getExclusiveAccessor(!!Entry || !!HDTTMapPtr);
  LookupResult LR;
  if (!Entry) {
    LR = lookupMapping(HDTTMapPtr ? *HDTTMapPtr : HDTTMap, HstPtrBegin, Size);
    Entry = LR.TPR.getEntry();
  }
  printCopyInfoImpl(Device.DeviceID, H2D, HstPtrBegin, TgtPtrBegin, Size, Entry,
                    Loc, Name);
}
