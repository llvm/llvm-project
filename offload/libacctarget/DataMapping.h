//===- DataMapping.h --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The data lifetimes of host data in the memory of a device (OpenACC 3.4, sec.
// 2.6). Data in shared memory is always present at its host address.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_ACC_OFFLOAD_DATA_MAPPING_H_
#define LLVM_ACC_OFFLOAD_DATA_MAPPING_H_

#include "DeviceManager.h"
#include "ISO_Fortran_binding.h"
#include "QueueManager.h"
#include "device.h"
#include "omptarget.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>

namespace llvm::acc::target {

/// A contiguous data section.
struct ContigDataSectionTy {
  void *Ptr;
  size_t Bytes;
};

/// A contiguous data section of unknown size (assumed-size array).
struct AssumedSizeDataSectionTy {
  void *Ptr;
};

/// A data section that is not contiguous.
struct NonContigDataSectionTy {};

using DataSectionTy =
    std::variant<ContigDataSectionTy, AssumedSizeDataSectionTy,
                 NonContigDataSectionTy>;

/// The data section described by the Fortran descriptor \p Desc.
DataSectionTy getDataSection(const CFI_cdesc_t *Desc);

/// Whether the host data [\p HostPtr, \p HostPtr + \p Bytes) is present on
/// \p Device.
bool isPresent(DeviceTy &Device, void *HostPtr, size_t Bytes);

/// The device address of the host data [\p HostPtr, \p HostPtr + \p Bytes) on
/// \p Device, or null if it is not present. It is an error if only part of it
/// is present.
void *getDevicePtr(DeviceTy &Device, void *HostPtr, size_t Bytes = 1);

/// The host address whose data is at the device address \p DevicePtr of
/// \p Device, or null if there is none.
void *getHostPtr(DeviceTy &Device, void *DevicePtr);

/// Start a data lifetime of [\p HostPtr, \p HostPtr + \p Bytes) on \p Device
/// in the device memory at \p DevicePtr, which the program owns.
void mapData(DeviceTy &Device, void *HostPtr, void *DevicePtr, size_t Bytes);

/// End the data lifetime that mapData started for \p HostPtr.
void unmapData(DeviceTy &Device, void *HostPtr);

/// Run \p Callback with the queue of \p Async on \p Device, and return its
/// result. A blocking queue is synchronized first, and an error from that is
/// returned.
template <typename CallbackTy>
int withQueue(DeviceTy &Device, int64_t Async, CallbackTy &&Callback) {
  QueueManagerTy::QueueWrapperTy Queue = getQM().getQueue(Device, Async);
  AsyncInfoTy &AsyncInfo = Queue.getAsyncInfo();
  int Rc = Callback(AsyncInfo);
  if (Rc == OFFLOAD_SUCCESS &&
      AsyncInfo.SyncType == AsyncInfoTy::SyncTy::BLOCKING)
    Rc = AsyncInfo.synchronize();
  return Rc;
}

/// Run \p Callback on the current device of type \p DeviceType, with the queue
/// of \p Async on it, and return its result.
template <typename CallbackTy>
int withDeviceAndQueue(acc_device_t DeviceType, int64_t Async,
                       CallbackTy &&Callback) {
  DeviceTy &Device = getDM().getDeviceOrAbort(DeviceType);
  return withQueue(Device, Async, [&](AsyncInfoTy &AsyncInfo) {
    return Callback(Device, AsyncInfo);
  });
}

/// acc_copyin and acc_create: start a data lifetime of [\p HostPtr,
/// \p HostPtr + \p Bytes) on \p Device, copying the data in if \p CopyIn, or
/// increment its dynamic reference counter if it is present.
void enterData(DeviceTy &Device, void *HostPtr, size_t Bytes, bool CopyIn,
               AsyncInfoTy &AsyncInfo);

/// acc_copyout and acc_delete: decrement the dynamic reference counter of the
/// present host data [\p HostPtr, \p HostPtr + \p Bytes) on \p Device, or
/// reset it if \p Finalize. The data lifetime ends when no counter is left,
/// copying the data out first if \p CopyOut. Data of unknown \p Bytes extends
/// to the end of the present data it starts in.
void exitData(DeviceTy &Device, void *HostPtr, std::optional<size_t> Bytes,
              bool CopyOut, bool Finalize, AsyncInfoTy &AsyncInfo);

/// acc_update_device and acc_update_self: copy the present host data
/// [\p HostPtr, \p HostPtr + \p Bytes) to \p Device if \p ToDevice, and
/// from it otherwise. Data of unknown \p Bytes extends to the end of the
/// present data it starts in.
void updateData(DeviceTy &Device, void *HostPtr, std::optional<size_t> Bytes,
                bool ToDevice, AsyncInfoTy &AsyncInfo);

} // namespace llvm::acc::target

#endif // LLVM_ACC_OFFLOAD_DATA_MAPPING_H_
