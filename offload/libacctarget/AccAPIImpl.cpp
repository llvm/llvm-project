//===- AccAPIImpl.cpp - OpenACC runtime API implementation -------- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implementation of the OpenACC runtime routines.
//
//===----------------------------------------------------------------------===//

#include "AccPrint.h"
#include "DataMapping.h"
#include "Debug.h"
#include "DeviceManager.h"
#include "QueueManager.h"

#include "ISO_Fortran_binding.h"
#include "device.h"
#include "openacc.h"

#include "llvm/ADT/STLExtras.h"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <variant>

namespace llvm::acc::impl::f {
#include "AccFImplDecls.inc"
} // namespace llvm::acc::impl::f

using namespace llvm::acc::target;
using namespace llvm::acc::target::debug;

/// Report that this runtime API routine is not yet implemented.
#define ACC_API_NYI() ACC_NYI() << __FUNCTION__

/// acc_wait_any and acc_wait_any_device: the index (1-based, as in Fortran) of
/// a completed queue, or -1 if all are acc_async_sync.
static int fortranWaitAny(DeviceTy &Device, int Count, const int64_t *WaitArg) {
  if (Count < 0)
    REPORT_FATAL() << "acc_wait_any with negative count " << Count;
  ODBG(ADT_APITrace) << "wait_arg = "
                     << llvm::acc::print::AsyncArray{WaitArg, Count};
  int Index = getQM().waitAny(Device, llvm::ArrayRef(WaitArg, Count));
  if (Index < 0)
    return Index;
  // Adjust indexing for fortran
  return Index + 1;
}

/// Check the arguments of the routine \p Routine: false if \p Bytes is zero
/// and there is nothing to do. Unknown \p Bytes are those of present data,
/// which are not zero. It is an error if one of \p Ptrs is a null pointer.
static bool checkDataArgs(const char *Routine, std::optional<size_t> Bytes,
                          std::initializer_list<const void *> Ptrs) {
  if (Bytes == 0)
    return false;
  if (!llvm::is_contained(Ptrs, nullptr))
    return true;
  if (Bytes)
    REPORT_FATAL() << Routine << ": null pointer with " << *Bytes << " bytes";
  REPORT_FATAL() << Routine << ": null pointer";
}

/// It is an error if the operations of the routine \p Routine failed with
/// \p Rc.
static void checkResult(const char *Routine, int Rc) {
  if (Rc != OFFLOAD_SUCCESS)
    REPORT_FATAL() << Routine << " failed";
}

/// The data section described by the Fortran descriptor \p Desc of
/// \p Routine, which must be contiguous and of known size.
static ContigDataSectionTy getContigDataSectionToMap(const char *Routine,
                                                     const CFI_cdesc_t *Desc) {
  DataSectionTy Section = getDataSection(Desc);
  // OpenACC 3.4, sec. 3.2: An acc_error_invalid_data_section error is issued
  // if the data section is not contiguous.
  if (std::holds_alternative<NonContigDataSectionTy>(Section))
    REPORT_FATAL() << Routine << ": the data section is not contiguous";
  if (std::holds_alternative<AssumedSizeDataSectionTy>(Section))
    REPORT_FATAL() << Routine
                   << ": the size of an assumed-size array is unknown";
  return std::get<ContigDataSectionTy>(Section);
}

/// A data section that must be present. It can potentially be of unknown size
/// for an assumed-size array.
struct MappedDataSectionTy {
  void *Ptr;
  std::optional<size_t> Bytes;
};

/// The data section described by the Fortran descriptor \p Desc of
/// \p Routine, which must be contiguous and present.
static MappedDataSectionTy getMappedContigDataSection(const char *Routine,
                                                      const CFI_cdesc_t *Desc) {
  DataSectionTy Section = getDataSection(Desc);
  if (auto *AssumedSize = std::get_if<AssumedSizeDataSectionTy>(&Section))
    return {AssumedSize->Ptr, std::nullopt};
  auto [Ptr, Bytes] = getContigDataSectionToMap(Routine, Desc);
  return {Ptr, Bytes};
}

/// acc_copyin and acc_create.
static void runEnterData(const char *Routine, void *Ptr, size_t Bytes,
                         bool CopyIn, int64_t Async) {
  if (!checkDataArgs(Routine, Bytes, {Ptr}))
    return;
  int Rc = withDeviceAndQueue(
      acc_device_current, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        enterData(Device, Ptr, Bytes, CopyIn, AsyncInfo);
        return OFFLOAD_SUCCESS;
      });
  checkResult(Routine, Rc);
}

/// acc_copyout and acc_delete, and their finalize forms.
static void runExitData(const char *Routine, void *Ptr,
                        std::optional<size_t> Bytes, bool CopyOut,
                        bool Finalize, int64_t Async) {
  if (!checkDataArgs(Routine, Bytes, {Ptr}))
    return;
  int Rc = withDeviceAndQueue(
      acc_device_current, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        exitData(Device, Ptr, Bytes, CopyOut, Finalize, AsyncInfo);
        return OFFLOAD_SUCCESS;
      });
  checkResult(Routine, Rc);
}

/// acc_update_device and acc_update_self.
static void runUpdateData(const char *Routine, void *Ptr,
                          std::optional<size_t> Bytes, bool ToDevice,
                          int64_t Async) {
  if (!checkDataArgs(Routine, Bytes, {Ptr}))
    return;
  int Rc = withDeviceAndQueue(
      acc_device_current, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        updateData(Device, Ptr, Bytes, ToDevice, AsyncInfo);
        return OFFLOAD_SUCCESS;
      });
  checkResult(Routine, Rc);
}

namespace llvm::acc::impl::f {

int acc_async_test(int64_t wait_arg) {
  return getQM().test(getDM().getDeviceOrAbort(), wait_arg);
}

int acc_async_test_all(void) {
  return getQM().testAll(getDM().getDeviceOrAbort());
}

int acc_async_test_all_device(int dev_num) {
  return getQM().testAll(getDM().getDeviceOrAbort(dev_num));
}

int acc_async_test_device(int64_t wait_arg, int dev_num) {
  return getQM().test(getDM().getDeviceOrAbort(dev_num), wait_arg);
}

void acc_copyin(void *data_arg, size_t bytes) {
  runEnterData("acc_copyin", data_arg, bytes, /*CopyIn=*/true, acc_async_sync);
}

void acc_copyin_async(void *data_arg, size_t bytes, int64_t async_arg) {
  runEnterData("acc_copyin", data_arg, bytes, /*CopyIn=*/true, async_arg);
}

void acc_copyout(void *data_arg, size_t bytes) {
  runExitData("acc_copyout", data_arg, bytes, /*CopyOut=*/true,
              /*Finalize=*/false, acc_async_sync);
}

void acc_copyout_async(void *data_arg, size_t bytes, int64_t async_arg) {
  runExitData("acc_copyout", data_arg, bytes, /*CopyOut=*/true,
              /*Finalize=*/false, async_arg);
}

void acc_copyout_finalize(void *data_arg, size_t bytes) {
  runExitData("acc_copyout_finalize", data_arg, bytes, /*CopyOut=*/true,
              /*Finalize=*/true, acc_async_sync);
}

void acc_copyout_finalize_async(void *data_arg, size_t bytes,
                                int64_t async_arg) {
  runExitData("acc_copyout_finalize", data_arg, bytes, /*CopyOut=*/true,
              /*Finalize=*/true, async_arg);
}

void acc_create(void *data_arg, size_t bytes) {
  runEnterData("acc_create", data_arg, bytes, /*CopyIn=*/false, acc_async_sync);
}

void acc_create_async(void *data_arg, size_t bytes, int64_t async_arg) {
  runEnterData("acc_create", data_arg, bytes, /*CopyIn=*/false, async_arg);
}

void acc_delete(void *data_arg, size_t bytes) {
  runExitData("acc_delete", data_arg, bytes, /*CopyOut=*/false,
              /*Finalize=*/false, acc_async_sync);
}

void acc_delete_async(void *data_arg, size_t bytes, int64_t async_arg) {
  runExitData("acc_delete", data_arg, bytes, /*CopyOut=*/false,
              /*Finalize=*/false, async_arg);
}

void acc_delete_finalize(void *data_arg, size_t bytes) {
  runExitData("acc_delete_finalize", data_arg, bytes, /*CopyOut=*/false,
              /*Finalize=*/true, acc_async_sync);
}

void acc_delete_finalize_async(void *data_arg, size_t bytes,
                               int64_t async_arg) {
  runExitData("acc_delete_finalize", data_arg, bytes, /*CopyOut=*/false,
              /*Finalize=*/true, async_arg);
}

void *acc_deviceptr(void *data_arg) {
  // OpenACC 3.4, sec. 3.2.23: A null pointer is returned as it is.
  if (!data_arg)
    return nullptr;
  return getDevicePtr(getDM().getDeviceOrAbort(), data_arg);
}

void acc_free(void *data_dev) {
  if (!data_dev)
    return;
  if (getDM().getDeviceOrAbort().deleteData(data_dev) != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "acc_free: " << data_dev << " could not be freed";
}

int64_t acc_get_default_async(void) { return getQM().getDefaultAsync(); }

int acc_get_device_num(acc_device_t dev_type) {
  return getDM().getDeviceNum(dev_type);
}

acc_device_t acc_get_device_type(void) { return getDM().getDeviceType(); }

int acc_get_num_devices(acc_device_t dev_type) {
  return getDM().getNumDevices(dev_type);
}

size_t acc_get_property(int dev_num, acc_device_t dev_type,
                        acc_device_property_t property) {
  ACC_API_NYI();
}

void acc_get_property_string(int dev_num, acc_device_t dev_type,
                             acc_device_property_t property,
                             CFI_cdesc_t *string) {
  ACC_API_NYI();
}

void *acc_hostptr(void *data_dev) {
  // OpenACC 3.4, sec. 3.2.24: A null pointer is returned as it is.
  if (!data_dev)
    return nullptr;
  return getHostPtr(getDM().getDeviceOrAbort(), data_dev);
}

void acc_init(acc_device_t dev_type) { ACC_API_NYI(); }

void acc_init_device(int dev_num, acc_device_t dev_type) { ACC_API_NYI(); }

int acc_is_present(void *data_arg, size_t bytes) {
  return isPresent(getDM().getDeviceOrAbort(), data_arg, bytes);
}

void *acc_malloc(size_t bytes) {
  // OpenACC 3.4, sec. 3.2.16: acc_malloc returns a null pointer if bytes is
  // zero.
  if (bytes == 0)
    return nullptr;
  return getDM().getDeviceOrAbort().allocData(bytes);
}

void acc_map_data(void *data_arg, void *data_dev, size_t bytes) {
  if (!data_arg || !data_dev)
    REPORT_FATAL() << "acc_map_data: null pointer";
  if (bytes == 0)
    REPORT_FATAL() << "acc_map_data: zero bytes";
  mapData(getDM().getDeviceOrAbort(), data_arg, data_dev, bytes);
}

void acc_memcpy_d2d(void *data_arg_dest, void *data_arg_src, size_t bytes,
                    int dev_num_dest, int dev_num_src) {
  acc_memcpy_d2d_async(data_arg_dest, data_arg_src, bytes, dev_num_dest,
                       dev_num_src, acc_async_sync);
}

void acc_memcpy_d2d_async(void *data_arg_dest, void *data_arg_src, size_t bytes,
                          int dev_num_dest, int dev_num_src,
                          int64_t async_arg_src) {
  if (!checkDataArgs("acc_memcpy_d2d", bytes, {data_arg_dest, data_arg_src}))
    return;
  // OpenACC 3.4, sec. 3.2.30: The device numbers are of the current device
  // type.
  DeviceTy &Dest = getDM().getDeviceOrAbort(dev_num_dest);
  DeviceTy &Src = getDM().getDeviceOrAbort(dev_num_src);
  auto GetDevicePtr = [&](DeviceTy &Device, void *HostPtr, int DevNum) {
    void *DevicePtr = getDevicePtr(Device, HostPtr, bytes);
    if (!DevicePtr)
      REPORT_FATAL() << "acc_memcpy_d2d: the host data at " << HostPtr
                     << " is not present on device " << DevNum;
    return DevicePtr;
  };
  void *DestPtr = GetDevicePtr(Dest, data_arg_dest, dev_num_dest);
  void *SrcPtr = GetDevicePtr(Src, data_arg_src, dev_num_src);
  if (&Dest == &Src && DestPtr == SrcPtr)
    return;
  int Rc = withQueue(Src, async_arg_src, [&](AsyncInfoTy &AsyncInfo) {
    return Src.dataExchange(SrcPtr, Dest, DestPtr, bytes, AsyncInfo);
  });
  checkResult("acc_memcpy_d2d", Rc);
}

void acc_memcpy_device(void *data_dev_dest, void *data_dev_src, size_t bytes) {
  acc_memcpy_device_async(data_dev_dest, data_dev_src, bytes, acc_async_sync);
}

void acc_memcpy_device_async(void *data_dev_dest, void *data_dev_src,
                             size_t bytes, int64_t async_arg) {
  if (!checkDataArgs("acc_memcpy_device", bytes,
                     {data_dev_dest, data_dev_src}) ||
      data_dev_dest == data_dev_src)
    return;
  int Rc = withDeviceAndQueue(acc_device_current, async_arg,
                              [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
                                return Device.dataExchange(data_dev_src, Device,
                                                           data_dev_dest, bytes,
                                                           AsyncInfo);
                              });
  checkResult("acc_memcpy_device", Rc);
}

void acc_memcpy_from_device(void *data_host_dest, void *data_dev_src,
                            size_t bytes) {
  acc_memcpy_from_device_async(data_host_dest, data_dev_src, bytes,
                               acc_async_sync);
}

void acc_memcpy_from_device_async(void *data_host_dest, void *data_dev_src,
                                  size_t bytes, int64_t async_arg) {
  if (!checkDataArgs("acc_memcpy_from_device", bytes,
                     {data_host_dest, data_dev_src}))
    return;
  int Rc = withDeviceAndQueue(
      acc_device_current, async_arg,
      [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        // OpenACC 3.4, sec. 3.2.27: The same address in shared memory is not
        // copied.
        if (sharesMemory(Device) && data_host_dest == data_dev_src)
          return OFFLOAD_SUCCESS;
        return Device.retrieveData(data_host_dest, data_dev_src, bytes,
                                   AsyncInfo);
      });
  checkResult("acc_memcpy_from_device", Rc);
}

void acc_memcpy_to_device(void *data_dev_dest, void *data_host_src,
                          size_t bytes) {
  acc_memcpy_to_device_async(data_dev_dest, data_host_src, bytes,
                             acc_async_sync);
}

void acc_memcpy_to_device_async(void *data_dev_dest, void *data_host_src,
                                size_t bytes, int64_t async_arg) {
  if (!checkDataArgs("acc_memcpy_to_device", bytes,
                     {data_dev_dest, data_host_src}))
    return;
  int Rc = withDeviceAndQueue(
      acc_device_current, async_arg,
      [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        // OpenACC 3.4, sec. 3.2.26: The same address in shared memory is not
        // copied.
        if (sharesMemory(Device) && data_dev_dest == data_host_src)
          return OFFLOAD_SUCCESS;
        return Device.submitData(data_dev_dest, data_host_src, bytes,
                                 AsyncInfo);
      });
  checkResult("acc_memcpy_to_device", Rc);
}

int acc_on_device(acc_device_t dev_type) { ACC_API_NYI(); }

void acc_set_default_async(int64_t async_arg) {
  getQM().setDefaultAsync(async_arg);
}

void acc_set_device_num(int dev_num, acc_device_t dev_type) {
  getDM().setDeviceNum(dev_type, dev_num);
}

void acc_set_device_type(acc_device_t dev_type) {
  getDM().setDeviceType(dev_type);
}

void acc_shutdown(acc_device_t dev_type) { ACC_API_NYI(); }

void acc_shutdown_device(int dev_num, acc_device_t dev_type) { ACC_API_NYI(); }

void acc_unmap_data(void *data_arg) {
  if (!data_arg)
    REPORT_FATAL() << "acc_unmap_data: null pointer";
  unmapData(getDM().getDeviceOrAbort(), data_arg);
}

void acc_update_device(void *data_arg, size_t bytes) {
  runUpdateData("acc_update_device", data_arg, bytes, /*ToDevice=*/true,
                acc_async_sync);
}

void acc_update_device_async(void *data_arg, size_t bytes, int64_t async_arg) {
  runUpdateData("acc_update_device", data_arg, bytes, /*ToDevice=*/true,
                async_arg);
}

void acc_update_self(void *data_arg, size_t bytes) {
  runUpdateData("acc_update_self", data_arg, bytes, /*ToDevice=*/false,
                acc_async_sync);
}

void acc_update_self_async(void *data_arg, size_t bytes, int64_t async_arg) {
  runUpdateData("acc_update_self", data_arg, bytes, /*ToDevice=*/false,
                async_arg);
}

void acc_wait(int64_t wait_arg) {
  getQM().wait(getDM().getDeviceOrAbort(), wait_arg);
}

void acc_wait_all(void) { getQM().waitAll(getDM().getDeviceOrAbort()); }

void acc_wait_all_async(int64_t async_arg) {
  getQM().waitAllAsync(getDM().getDeviceOrAbort(), async_arg);
}

void acc_wait_all_device(int dev_num) {
  getQM().waitAll(getDM().getDeviceOrAbort(dev_num));
}

void acc_wait_all_device_async(int64_t async_arg, int dev_num) {
  getQM().waitAllAsync(getDM().getDeviceOrAbort(dev_num), async_arg);
}

int acc_wait_any(int count, int64_t *wait_arg) {
  return fortranWaitAny(getDM().getDeviceOrAbort(), count, wait_arg);
}

int acc_wait_any_device(int count, int64_t *wait_arg, int dev_num) {
  return fortranWaitAny(getDM().getDeviceOrAbort(dev_num), count, wait_arg);
}

void acc_wait_async(int64_t wait_arg, int64_t async_arg) {
  getQM().waitAsync(getDM().getDeviceOrAbort(), wait_arg, async_arg);
}

void acc_wait_device(int64_t wait_arg, int dev_num) {
  getQM().wait(getDM().getDeviceOrAbort(dev_num), wait_arg);
}

void acc_wait_device_async(int64_t wait_arg, int64_t async_arg, int dev_num) {
  getQM().waitAsync(getDM().getDeviceOrAbort(dev_num), wait_arg, async_arg);
}

void cfi_acc_attach(const CFI_cdesc_t *ptr_addr) { ACC_API_NYI(); }

void cfi_acc_attach_async(const CFI_cdesc_t *ptr_addr, int64_t async_arg) {
  ACC_API_NYI();
}

void cfi_acc_copyin(const CFI_cdesc_t *data_arg) {
  auto [Ptr, Bytes] = getContigDataSectionToMap("acc_copyin", data_arg);
  acc_copyin(Ptr, Bytes);
}

void cfi_acc_copyin_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  auto [Ptr, Bytes] = getContigDataSectionToMap("acc_copyin", data_arg);
  acc_copyin_async(Ptr, Bytes, async_arg);
}

void cfi_acc_copyout(const CFI_cdesc_t *data_arg) {
  auto [Ptr, Bytes] = getMappedContigDataSection("acc_copyout", data_arg);
  runExitData("acc_copyout", Ptr, Bytes, /*CopyOut=*/true, /*Finalize=*/false,
              acc_async_sync);
}

void cfi_acc_copyout_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  auto [Ptr, Bytes] = getMappedContigDataSection("acc_copyout", data_arg);
  runExitData("acc_copyout", Ptr, Bytes, /*CopyOut=*/true, /*Finalize=*/false,
              async_arg);
}

void cfi_acc_copyout_finalize(const CFI_cdesc_t *data_arg) {
  auto [Ptr, Bytes] =
      getMappedContigDataSection("acc_copyout_finalize", data_arg);
  runExitData("acc_copyout_finalize", Ptr, Bytes, /*CopyOut=*/true,
              /*Finalize=*/true, acc_async_sync);
}

void cfi_acc_copyout_finalize_async(const CFI_cdesc_t *data_arg,
                                    int64_t async_arg) {
  auto [Ptr, Bytes] =
      getMappedContigDataSection("acc_copyout_finalize", data_arg);
  runExitData("acc_copyout_finalize", Ptr, Bytes, /*CopyOut=*/true,
              /*Finalize=*/true, async_arg);
}

void cfi_acc_create(const CFI_cdesc_t *data_arg) {
  auto [Ptr, Bytes] = getContigDataSectionToMap("acc_create", data_arg);
  acc_create(Ptr, Bytes);
}

void cfi_acc_create_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  auto [Ptr, Bytes] = getContigDataSectionToMap("acc_create", data_arg);
  acc_create_async(Ptr, Bytes, async_arg);
}

void cfi_acc_delete(const CFI_cdesc_t *data_arg) {
  auto [Ptr, Bytes] = getMappedContigDataSection("acc_delete", data_arg);
  runExitData("acc_delete", Ptr, Bytes, /*CopyOut=*/false, /*Finalize=*/false,
              acc_async_sync);
}

void cfi_acc_delete_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  auto [Ptr, Bytes] = getMappedContigDataSection("acc_delete", data_arg);
  runExitData("acc_delete", Ptr, Bytes, /*CopyOut=*/false, /*Finalize=*/false,
              async_arg);
}

void cfi_acc_delete_finalize(const CFI_cdesc_t *data_arg) {
  auto [Ptr, Bytes] =
      getMappedContigDataSection("acc_delete_finalize", data_arg);
  runExitData("acc_delete_finalize", Ptr, Bytes, /*CopyOut=*/false,
              /*Finalize=*/true, acc_async_sync);
}

void cfi_acc_delete_finalize_async(const CFI_cdesc_t *data_arg,
                                   int64_t async_arg) {
  auto [Ptr, Bytes] =
      getMappedContigDataSection("acc_delete_finalize", data_arg);
  runExitData("acc_delete_finalize", Ptr, Bytes, /*CopyOut=*/false,
              /*Finalize=*/true, async_arg);
}

void cfi_acc_detach(const CFI_cdesc_t *ptr_addr) { ACC_API_NYI(); }

void cfi_acc_detach_async(const CFI_cdesc_t *ptr_addr, int64_t async_arg) {
  ACC_API_NYI();
}

void cfi_acc_detach_finalize(const CFI_cdesc_t *ptr_addr) { ACC_API_NYI(); }

void cfi_acc_detach_finalize_async(const CFI_cdesc_t *ptr_addr,
                                   int64_t async_arg) {
  ACC_API_NYI();
}

int cfi_acc_is_present(const CFI_cdesc_t *data_arg) {
  DataSectionTy Section = getDataSection(data_arg);
  // OpenACC 3.4, sec. 3.2.25: An acc_error_invalid_data_section error is issued
  // if data_arg is an array section that is not contiguous.
  if (std::holds_alternative<NonContigDataSectionTy>(Section))
    REPORT_FATAL() << "acc_is_present: the data section is not contiguous";
  // We do not know the size of an assumed-size array, so just check if the ptr
  // is present.
  if (auto *AssumedSize = std::get_if<AssumedSizeDataSectionTy>(&Section))
    return acc_is_present(AssumedSize->Ptr, 0);
  auto [Ptr, Bytes] = std::get<ContigDataSectionTy>(Section);
  return acc_is_present(Ptr, Bytes);
}

void cfi_acc_update_device(const CFI_cdesc_t *data_arg) {
  auto [Ptr, Bytes] = getMappedContigDataSection("acc_update_device", data_arg);
  runUpdateData("acc_update_device", Ptr, Bytes, /*ToDevice=*/true,
                acc_async_sync);
}

void cfi_acc_update_device_async(const CFI_cdesc_t *data_arg,
                                 int64_t async_arg) {
  auto [Ptr, Bytes] = getMappedContigDataSection("acc_update_device", data_arg);
  runUpdateData("acc_update_device", Ptr, Bytes, /*ToDevice=*/true, async_arg);
}

void cfi_acc_update_self(const CFI_cdesc_t *data_arg) {
  auto [Ptr, Bytes] = getMappedContigDataSection("acc_update_self", data_arg);
  runUpdateData("acc_update_self", Ptr, Bytes, /*ToDevice=*/false,
                acc_async_sync);
}

void cfi_acc_update_self_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  auto [Ptr, Bytes] = getMappedContigDataSection("acc_update_self", data_arg);
  runUpdateData("acc_update_self", Ptr, Bytes, /*ToDevice=*/false, async_arg);
}

} // namespace llvm::acc::impl::f
