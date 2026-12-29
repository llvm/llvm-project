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

namespace acct = llvm::acc::target;
using namespace acct;

std::optional<ContigDataSectionTy>
acct::getContigDataSection(const CFI_cdesc_t *Desc) {
  size_t Bytes = Desc->elem_len;
  bool Contiguous = true;
  for (int I = 0; I < Desc->rank; ++I) {
    const CFI_dim_t &Dim = Desc->dim[I];
    if (Dim.extent != 1 && Dim.sm != static_cast<CFI_index_t>(Bytes))
      Contiguous = false;
    Bytes *= Dim.extent;
  }
  // An empty data section is contiguous.
  if (Contiguous || Bytes == 0)
    return ContigDataSectionTy{Desc->base_addr, Bytes};
  return std::nullopt;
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
  {
    MappingInfoTy::HDTTMapAccessorTy HDTTMap =
        MappingInfo.HostDataToTargetMap.getExclusiveAccessor();
    LookupResult LR = MappingInfo.lookupMapping(HDTTMap, HostPtr, Bytes);
    if (LR.Flags.IsContained || LR.Flags.ExtendsBefore || LR.Flags.ExtendsAfter)
      REPORT_FATAL() << "The host data at " << HostPtr << " (" << Bytes
                     << " bytes) is already present";
  }
  // The dynamic reference counter of the mapping is infinite: only unmapData
  // ends its lifetime.
  if (MappingInfo.associatePtr(HostPtr, DevicePtr, Bytes) != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "The host data at " << HostPtr << " could not be mapped";
}

void acct::unmapData(DeviceTy &Device, void *HostPtr) {
  if (sharesMemory(Device))
    return;
  if (Device.getMappingInfo().disassociatePtr(HostPtr) != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "The host data at " << HostPtr
                   << " could not be unmapped";
}
