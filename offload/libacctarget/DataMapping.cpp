//===- DataMapping.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DataMapping.h"
#include "DeviceManager.h"

#include "OpenMP/Mapping.h"
#include "Shared/Debug.h"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace acct = llvm::acc::target;
using namespace acct;

DataSectionTy acct::getDataSection(const CFI_cdesc_t *Desc) {
  size_t Bytes = Desc->elem_len;
  bool Contiguous = true;
  bool AssumedSize = false;
  for (int I = 0; I < Desc->rank; ++I) {
    const CFI_dim_t &Dim = Desc->dim[I];
    if (Dim.extent != 1 && Dim.sm != static_cast<CFI_index_t>(Bytes))
      Contiguous = false;
    // The extent of the last dimension of an assumed-size array is -1.
    if (Dim.extent == -1)
      AssumedSize = true;
    else
      Bytes *= Dim.extent;
  }
  // An empty data section is contiguous.
  if (!Contiguous && Bytes != 0)
    return NonContigDataSectionTy{};
  if (AssumedSize)
    return AssumedSizeDataSectionTy{Desc->base_addr};
  return ContigDataSectionTy{Desc->base_addr, Bytes};
}

bool acct::isPresent(DeviceTy &Device, void *HostPtr, size_t Bytes) {
  if (!HostPtr || sharesMemory(Device))
    return true;
  TargetPointerResultTy TPR = Device.getMappingInfo().getTgtPtrBegin(
      HostPtr, std::max<size_t>(Bytes, 1), /*UpdateRefCount=*/false,
      /*UseHoldRefCount=*/false, /*MustContain=*/true);
  return TPR.isPresent();
}

void *acct::getDevicePtr(DeviceTy &Device, void *HostPtr, size_t Bytes) {
  if (sharesMemory(Device))
    return HostPtr;
  MappingInfoTy &MappingInfo = Device.getMappingInfo();
  MappingInfoTy::HDTTMapAccessorTy HDTTMap =
      MappingInfo.HostDataToTargetMap.getExclusiveAccessor();
  LookupResult LR =
      MappingInfo.lookupMapping(HDTTMap, HostPtr, std::max<size_t>(Bytes, 1));
  if (LR.Flags.IsContained) {
    const HostDataToTargetTy &Entry = *LR.TPR.getEntry();
    return reinterpret_cast<void *>(
        Entry.TgtPtrBegin +
        (reinterpret_cast<uintptr_t>(HostPtr) - Entry.HstPtrBegin));
  }
  if (LR.Flags.ExtendsBefore || LR.Flags.ExtendsAfter)
    REPORT_FATAL() << "The host data at " << HostPtr << " (" << Bytes
                   << " bytes) is partly present";
  return nullptr;
}

void *acct::getHostPtr(DeviceTy &Device, void *DevicePtr) {
  if (sharesMemory(Device))
    return DevicePtr;
  MappingInfoTy::HDTTMapAccessorTy HDTTMap =
      Device.getMappingInfo().HostDataToTargetMap.getExclusiveAccessor();
  auto Ptr = reinterpret_cast<uintptr_t>(DevicePtr);
  // NOTE: The map is keyed by host address, so an O(n) walk is necessary to
  // find the host counterpart of a device address. This can be improved by
  // maintaining a map in the opposite direction. However, that would negatively
  // impact the performance of all map and unmap operations. getHostPtr is a
  // rarer operation so we expect this is better overall.
  for (const HostDataToTargetMapKeyTy &Key : *HDTTMap) {
    const HostDataToTargetTy &Entry = *Key.HDTT;
    if (Ptr >= Entry.TgtPtrBegin &&
        Ptr - Entry.TgtPtrBegin < Entry.HstPtrEnd - Entry.HstPtrBegin)
      return reinterpret_cast<void *>(Entry.HstPtrBegin +
                                      (Ptr - Entry.TgtPtrBegin));
  }
  return nullptr;
}

void acct::mapData(DeviceTy &Device, void *HostPtr, void *DevicePtr,
                   size_t Bytes) {
  // OpenACC 3.4, sec. 3.2.21: If the data section is in shared memory, the
  // behavior is undefined.
  if (sharesMemory(Device))
    return;
  MappingInfoTy &MappingInfo = Device.getMappingInfo();
  if (MappingInfo.associateNonOverlappingPtr(HostPtr, DevicePtr, Bytes) !=
      OFFLOAD_SUCCESS)
    REPORT_FATAL() << "The host data at " << HostPtr << " could not be mapped";
}

void acct::unmapData(DeviceTy &Device, void *HostPtr) {
  if (sharesMemory(Device))
    return;
  if (Device.getMappingInfo().disassociatePtr(HostPtr) != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "The host data at " << HostPtr
                   << " could not be unmapped";
}

void acct::enterData(DeviceTy &Device, void *HostPtr, size_t Bytes, bool CopyIn,
                     AsyncInfoTy &AsyncInfo) {
  if (Bytes == 0 || sharesMemory(Device))
    return;
  MappingInfoTy &MappingInfo = Device.getMappingInfo();
  MappingInfoTy::HDTTMapAccessorTy HDTTMap =
      MappingInfo.HostDataToTargetMap.getExclusiveAccessor();
  // Present data gets its dynamic reference counter incremented. Otherwise the
  // memory is allocated, the data is copied in if requested, and the counter
  // starts at one.
  TargetPointerResultTy TPR = MappingInfo.getTargetPointer(
      HDTTMap, HostPtr, HostPtr, /*TgtPadding=*/0, Bytes,
      /*HstPtrName=*/nullptr,
      /*HasFlagTo=*/CopyIn, /*HasFlagAlways=*/false, /*IsImplicit=*/false,
      /*UpdateRefCount=*/true, /*HasCloseModifier=*/false,
      /*HasPresentModifier=*/false, /*HasHoldModifier=*/false, AsyncInfo);
  if (!TPR.TargetPointer)
    REPORT_FATAL() << "Failed to make the host data at " << HostPtr << " ("
                   << Bytes << " bytes) present";
}

/// Look up the present host data [\p HostPtr, \p HostPtr + \p Bytes) in
/// \p HDTTMap. Unknown \p Bytes are set to extend to the end of the present
/// data that \p HostPtr is in. It is an error if the data is not present.
static LookupResult lookupPresentData(MappingInfoTy &MappingInfo,
                                      MappingInfoTy::HDTTMapAccessorTy &HDTTMap,
                                      void *HostPtr,
                                      std::optional<size_t> &Bytes) {
  LookupResult LR =
      MappingInfo.lookupMapping(HDTTMap, HostPtr, Bytes.value_or(1));
  if (!LR.Flags.IsContained) {
    if (Bytes)
      REPORT_FATAL() << "The host data at " << HostPtr << " (" << *Bytes
                     << " bytes) is not present";
    REPORT_FATAL() << "The host data at " << HostPtr << " is not present";
  }
  if (!Bytes)
    Bytes = LR.TPR.getEntry()->HstPtrEnd - reinterpret_cast<uintptr_t>(HostPtr);
  return LR;
}

/// The device address of \p HostPtr in the present data of \p Entry.
static void *getTgtPtr(const HostDataToTargetTy &Entry, void *HostPtr) {
  return reinterpret_cast<void *>(
      Entry.TgtPtrBegin +
      (reinterpret_cast<uintptr_t>(HostPtr) - Entry.HstPtrBegin));
}

void acct::exitData(DeviceTy &Device, void *HostPtr,
                    std::optional<size_t> Bytes, bool CopyOut, bool Finalize,
                    AsyncInfoTy &AsyncInfo) {
  if (Bytes == 0 || sharesMemory(Device))
    return;
  MappingInfoTy &MappingInfo = Device.getMappingInfo();
  MappingInfoTy::HDTTMapAccessorTy HDTTMap =
      MappingInfo.HostDataToTargetMap.getExclusiveAccessor();
  LookupResult LR = lookupPresentData(MappingInfo, HDTTMap, HostPtr, Bytes);
  assert(Bytes && "Bytes must be present on exit from lookupPresentData");
  HostDataToTargetTy *Entry = LR.TPR.getEntry();
  // OpenACC 3.4, sec. 3.2.19: If the dynamic reference counter for the data
  // section is zero, no action is taken.
  if (Entry->getDynRefCount() == 0)
    return;
  if (Finalize)
    Entry->resetRefCount(/*UseHoldRefCount=*/false);
  Entry->decRefCount(/*UseHoldRefCount=*/false);
  if (Entry->getTotalRefCount() != 0)
    return;

  // The data lifetime ends. The data is not present from now on (OpenACC 3.4,
  // sec. 3.2.19), so the entry leaves the map right away: a later copyin or
  // create of the same or overlapping data must start a new data lifetime,
  // with a copy in, instead of reviving the entry or failing as partly
  // present. The device memory can only be freed once the work on the queue,
  // including the copy out, is done. Deferring the free until the queue is
  // waited for could accumulate device memory until it runs out, so the queue
  // is synchronized here instead.
  void *TgtPtr = getTgtPtr(*Entry, HostPtr);
  // Unlock the entry before it is deleted.
  LR.TPR.setEntry(nullptr);
  if (MappingInfo.eraseMapEntry(HDTTMap, Entry, *Bytes) != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "Failed to remove the host data at " << HostPtr;
  HDTTMap.destroy();
  if (CopyOut && Device.retrieveData(HostPtr, TgtPtr, *Bytes, AsyncInfo) !=
                     OFFLOAD_SUCCESS)
    REPORT_FATAL() << "Failed to copy out the host data at " << HostPtr;
  if (AsyncInfo.synchronize() != OFFLOAD_SUCCESS ||
      MappingInfo.deallocTgtPtrAndEntry(Entry, *Bytes) != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "Failed to deallocate the host data at " << HostPtr;
}

void acct::updateData(DeviceTy &Device, void *HostPtr,
                      std::optional<size_t> Bytes, bool ToDevice,
                      AsyncInfoTy &AsyncInfo) {
  if (Bytes == 0 || sharesMemory(Device))
    return;
  MappingInfoTy &MappingInfo = Device.getMappingInfo();
  MappingInfoTy::HDTTMapAccessorTy HDTTMap =
      MappingInfo.HostDataToTargetMap.getExclusiveAccessor();
  LookupResult LR = lookupPresentData(MappingInfo, HDTTMap, HostPtr, Bytes);
  assert(Bytes && "Bytes must be present on exit from lookupPresentData");
  // The locked entry stays present during the copy.
  HDTTMap.destroy();
  HostDataToTargetTy *Entry = LR.TPR.getEntry();
  void *TgtPtr = getTgtPtr(*Entry, HostPtr);
  int Ret =
      ToDevice ? Device.submitData(TgtPtr, HostPtr, *Bytes, AsyncInfo, Entry)
               : Device.retrieveData(HostPtr, TgtPtr, *Bytes, AsyncInfo, Entry);
  if (Ret != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "Failed to update the host data at " << HostPtr;
}
