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

#include "ISO_Fortran_binding.h"
#include "device.h"

#include <cstddef>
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

} // namespace llvm::acc::target

#endif // LLVM_ACC_OFFLOAD_DATA_MAPPING_H_
