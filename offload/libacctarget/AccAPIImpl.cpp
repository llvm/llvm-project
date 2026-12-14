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

// DataMapping.h includes the flang-rt descriptor, which has to come before
// AccPrint.h, see there.
#include "DataMapping.h"

#include "AccPrint.h"
#include "Debug.h"
#include "DeviceManager.h"
#include "QueueManager.h"
#include "RuntimeState.h"
#include "Shared/Debug.h"

#include "ISO_Fortran_binding.h"
#include "openacc.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace llvm::acc::impl::f {
#include "AccFImplDecls.inc"
} // namespace llvm::acc::impl::f

using namespace llvm::acc::target;
using namespace llvm::acc::target::debug;

/// Report that the runtime API routine is not yet implemented.
#define ACC_API_NYI() ACC_NYI() << __FUNCTION__

/// acc_wait_any and acc_wait_any_device: the index (1-based, as in Fortran) of
/// a completed queue, or -1 if all are acc_async_sync.
static int fWaitAny(DeviceTy &Device, int Count, const int64_t *WaitArg) {
  if (Count < 0)
    REPORT_FATAL() << "acc_wait_any with negative count " << Count;
  ODBG_OS(ADT_APITrace, [&](llvm::raw_ostream &OS) {
    OS << "wait_arg = ";
    llvm::acc::print::printAsyncArray(OS, Count, WaitArg);
  });
  int Index = getQM().waitAny(Device, llvm::ArrayRef(WaitArg, Count));
  if (Index < 0)
    return Index;
  // Adjust indexing for fortran
  return Index + 1;
}

/// Run the data directive \p Directive on a single entry. \p Desc is the
/// Fortran descriptor of the entry, if it is an array.
static void runDataDirective(decltype(&dataEnter) Directive, int64_t MapType,
                             void *Ptr, int64_t Bytes, AccDataDescF18 *Desc,
                             int64_t Async) {
  AccDataDescF18 *AccDataDescs[] = {Desc};
  void *ArgPtrs[] = {Ptr};
  void *ArgBasePtrs[] = {nullptr};
  int64_t ArgSizes[] = {Bytes};
  int64_t ArgTypes[] = {MapType};
  auto **ArgDescs = reinterpret_cast<AccDataDesc **>(AccDataDescs);
  Directive(nullptr, acc_device_current, 1, ArgBasePtrs, ArgPtrs, ArgSizes,
            ArgTypes, nullptr, nullptr, ArgDescs, Async);
}

/// Run \p Directive with \p MapType on a host range.
static void dataRange(decltype(&dataEnter) Directive, int64_t MapType,
                      void *Ptr, size_t Bytes, int64_t Async = acc_async_sync) {
  runDataDirective(Directive, MapType, Ptr, Bytes, nullptr, Async);
}

/// Run \p Directive with \p MapType on a Fortran array, given by its CFI
/// descriptor.
static void dataArray(decltype(&dataEnter) Directive, int64_t MapType,
                      const CFI_cdesc_t *CfiDesc,
                      int64_t Async = acc_async_sync) {
  auto *Desc = const_cast<CFI_cdesc_t *>(CfiDesc);
  AccDataDescF18 AccDesc{{TGT_ACC_DESC_F18}, Desc};
  runDataDirective(Directive, MapType, Desc, /*Bytes=*/0, &AccDesc, Async);
}

static bool checkZeroBytes(size_t Bytes) {
  if (Bytes == 0) {
    ODBG(ADT_Runtime) << "Zero bytes, nothing to do";
    return true;
  }
  return false;
}

static void checkCopyResult(const char *Routine, int Rc) {
  ODBG(ADT_Runtime) << "Result " << Rc;
  if (Rc != OFFLOAD_SUCCESS)
    REPORT_FATAL() << Routine << ": the copy failed";
}

static void memcpyToDevice(void *Dst, void *Src, size_t Bytes,
                           int64_t Async = acc_async_sync) {
  if (checkZeroBytes(Bytes))
    return;
  withDeviceAndQueue(acc_device_current, Async,
                     [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
                       int Rc = Device.submitData(Dst, Src, Bytes, AsyncInfo);
                       if (Rc == OFFLOAD_SUCCESS)
                         Rc = AsyncInfo.synchronize();
                       checkCopyResult("acc_memcpy_to_device", Rc);
                     });
}

static void memcpyFromDevice(void *Dst, void *Src, size_t Bytes,
                             int64_t Async = acc_async_sync) {
  if (checkZeroBytes(Bytes))
    return;
  withDeviceAndQueue(acc_device_current, Async,
                     [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
                       int Rc = Device.retrieveData(Dst, Src, Bytes, AsyncInfo);
                       if (Rc == OFFLOAD_SUCCESS)
                         Rc = AsyncInfo.synchronize();
                       checkCopyResult("acc_memcpy_from_device", Rc);
                     });
}

static void memcpyD2D(void *Dst, void *Src, size_t Bytes, int DstDevice,
                      int SrcDevice, int64_t Async = acc_async_sync) {
  if (checkZeroBytes(Bytes))
    return;
  // The device numbers are relative to the current device type.
  DeviceTy &Dest = getDM().getDeviceOrAbort(DstDevice);
  DeviceTy &Source = getDM().getDeviceOrAbort(SrcDevice);

  // The arguments are host addresses, whose copies on the devices are copied.
  auto GetDeviceAddress = [&](DeviceTy &Device, void *Host, const char *What) {
    TargetPointerResultTy TPR = Device.getMappingInfo().getTgtPtrBegin(
        Host, Bytes, /*UpdateRefCount=*/false, /*UseHoldRefCount=*/false,
        /*MustContain=*/true);
    if (!TPR.isPresent())
      REPORT_FATAL() << "acc_memcpy_d2d: the " << What << " " << Host
                     << " is not present on device " << Device.DeviceID;
    return TPR.TargetPointer;
  };
  void *DstDevPtr = GetDeviceAddress(Dest, Dst, "destination");
  void *SrcDevPtr = GetDeviceAddress(Source, Src, "source");
  if (DstDevPtr == SrcDevPtr && &Dest == &Source) {
    ODBG(ADT_Runtime) << "Same data, nothing to do";
    return;
  }

  QueueManagerTy::QueueWrapperTy Queue = getQM().getQueue(Source, Async);
  AsyncInfoTy &AsyncInfo = Queue.getAsyncInfo();
  int Rc = Source.dataExchange(SrcDevPtr, Dest, DstDevPtr, Bytes, AsyncInfo);
  if (Rc == OFFLOAD_SUCCESS)
    Rc = AsyncInfo.synchronize();
  checkCopyResult("acc_memcpy_d2d", Rc);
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
  dataRange(dataEnter, TGT_ACC_MAPTYPE_TO, data_arg, bytes);
}

void acc_copyin_async(void *data_arg, size_t bytes, int64_t async_arg) {
  dataRange(dataEnter, TGT_ACC_MAPTYPE_TO, data_arg, bytes, async_arg);
}

void acc_copyout(void *data_arg, size_t bytes) {
  dataRange(dataExit, TGT_ACC_MAPTYPE_FROM, data_arg, bytes);
}

void acc_copyout_async(void *data_arg, size_t bytes, int64_t async_arg) {
  dataRange(dataExit, TGT_ACC_MAPTYPE_FROM, data_arg, bytes, async_arg);
}

void acc_copyout_finalize(void *data_arg, size_t bytes) {
  dataRange(dataExit, TGT_ACC_MAPTYPE_FROM | TGT_ACC_MAPTYPE_FINALIZE, data_arg,
            bytes);
}

void acc_copyout_finalize_async(void *data_arg, size_t bytes,
                                int64_t async_arg) {
  dataRange(dataExit, TGT_ACC_MAPTYPE_FROM | TGT_ACC_MAPTYPE_FINALIZE, data_arg,
            bytes, async_arg);
}

void acc_create(void *data_arg, size_t bytes) {
  dataRange(dataEnter, TGT_ACC_MAPTYPE_NONE, data_arg, bytes);
}

void acc_create_async(void *data_arg, size_t bytes, int64_t async_arg) {
  dataRange(dataEnter, TGT_ACC_MAPTYPE_NONE, data_arg, bytes, async_arg);
}

void acc_delete(void *data_arg, size_t bytes) {
  dataRange(dataExit, TGT_ACC_MAPTYPE_NONE, data_arg, bytes);
}

void acc_delete_async(void *data_arg, size_t bytes, int64_t async_arg) {
  dataRange(dataExit, TGT_ACC_MAPTYPE_NONE, data_arg, bytes, async_arg);
}

void acc_delete_finalize(void *data_arg, size_t bytes) {
  dataRange(dataExit, TGT_ACC_MAPTYPE_FINALIZE, data_arg, bytes);
}

void acc_delete_finalize_async(void *data_arg, size_t bytes,
                               int64_t async_arg) {
  dataRange(dataExit, TGT_ACC_MAPTYPE_FINALIZE, data_arg, bytes, async_arg);
}

void *acc_deviceptr(void *data_arg) {
  return getDevicePtr(getDM().getDeviceOrAbort(), data_arg);
}

void acc_free(void *data_dev) {
  freeDeviceMemory(getDM().getDeviceOrAbort(), data_dev);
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
  return DM->getDeviceProperty(dev_num, dev_type, property);
}

void acc_get_property_string(int dev_num, acc_device_t dev_type,
                             acc_device_property_t property,
                             CFI_cdesc_t *string) {
  const char *Value = DM->getDevicePropertyString(dev_num, dev_type, property);
  size_t Length = Value ? std::strlen(Value) : 0;
  char *Dest = static_cast<char *>(string->base_addr);
  size_t Capacity = string->elem_len;
  size_t Copied = std::min(Length, Capacity);
  if (Copied)
    std::memcpy(Dest, Value, Copied);
  // Fortran character variables are blank padded.
  std::memset(Dest + Copied, ' ', Capacity - Copied);
  // The trace of the entry point cannot show the intent(out) string.
  ODBG(ADT_APITrace) << "string = \"" << StringRef(Value ? Value : "", Copied)
                     << "\"";
}

void *acc_hostptr(void *data_dev) { ACC_API_NYI(); }

void acc_init(acc_device_t dev_type) { getDM().initDevices(dev_type, -1); }

void acc_init_device(int dev_num, acc_device_t dev_type) {
  getDM().initDevices(dev_type, dev_num);
}

int acc_is_present(void *data_arg, size_t bytes) {
  if (!data_arg)
    return false;
  return isPresent(getDM().getDeviceOrAbort(), data_arg, bytes);
}

void *acc_malloc(size_t bytes) {
  return allocDeviceMemory(getDM().getDeviceOrAbort(), bytes);
}

void acc_map_data(void *data_arg, void *data_dev, size_t bytes) {
  if (!data_arg || !data_dev || bytes == 0)
    REPORT_FATAL() << "acc_map_data: invalid arguments";
  DeviceTy &Device = getDM().getDeviceOrAbort();
  int Rc = Device.getMappingInfo().associatePtr(data_arg, data_dev, bytes);
  ODBG(ADT_Runtime) << "Result " << Rc;
  if (Rc != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "acc_map_data: the host data could not be mapped";
  dumpTargetPointerMappings(nullptr, Device);
}

void acc_memcpy_d2d(void *data_arg_dest, void *data_arg_src, size_t bytes,
                    int dev_num_dest, int dev_num_src) {
  memcpyD2D(data_arg_dest, data_arg_src, bytes, dev_num_dest, dev_num_src);
}

void acc_memcpy_d2d_async(void *data_arg_dest, void *data_arg_src, size_t bytes,
                          int dev_num_dest, int dev_num_src,
                          int64_t async_arg_src) {
  memcpyD2D(data_arg_dest, data_arg_src, bytes, dev_num_dest, dev_num_src,
            async_arg_src);
}

void acc_memcpy_device(void *data_dev_dest, void *data_dev_src, size_t bytes) {
  ACC_API_NYI();
}

void acc_memcpy_device_async(void *data_dev_dest, void *data_dev_src,
                             size_t bytes, int64_t async_arg) {
  acc_memcpy_device(data_dev_dest, data_dev_src, bytes);
}

void acc_memcpy_from_device(void *data_host_dest, void *data_dev_src,
                            size_t bytes) {
  memcpyFromDevice(data_host_dest, data_dev_src, bytes);
}

void acc_memcpy_from_device_async(void *data_host_dest, void *data_dev_src,
                                  size_t bytes, int64_t async_arg) {
  memcpyFromDevice(data_host_dest, data_dev_src, bytes, async_arg);
}

void acc_memcpy_to_device(void *data_dev_dest, void *data_host_src,
                          size_t bytes) {
  memcpyToDevice(data_dev_dest, data_host_src, bytes);
}

void acc_memcpy_to_device_async(void *data_dev_dest, void *data_host_src,
                                size_t bytes, int64_t async_arg) {
  memcpyToDevice(data_dev_dest, data_host_src, bytes, async_arg);
}

int acc_on_device(acc_device_t dev_type) { return dev_type == acc_device_host; }

void acc_set_default_async(int64_t async_arg) {
  getQM().setDefaultAsync(async_arg);
}

void acc_set_device_num(int dev_num, acc_device_t dev_type) {
  getDM().setDeviceNum(dev_type, dev_num);
}

void acc_set_device_type(acc_device_t dev_type) {
  getDM().setDeviceType(dev_type);
}

void acc_shutdown(acc_device_t dev_type) {
  getDM().shutdownDevices(dev_type, -1);
}

void acc_shutdown_device(int dev_num, acc_device_t dev_type) {
  getDM().shutdownDevices(dev_type, dev_num);
}

void acc_unmap_data(void *data_arg) {
  if (!data_arg)
    REPORT_FATAL() << "acc_unmap_data: null pointer";
  DeviceTy &Device = getDM().getDeviceOrAbort();
  int Rc = Device.getMappingInfo().disassociatePtr(data_arg);
  ODBG(ADT_Runtime) << "Result " << Rc;
  if (Rc != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "acc_unmap_data: the host data was not mapped by "
                      "acc_map_data";
  dumpTargetPointerMappings(nullptr, Device);
}

void acc_update_device(void *data_arg, size_t bytes) {
  dataRange(dataUpdate, TGT_ACC_MAPTYPE_TO, data_arg, bytes);
}

void acc_update_device_async(void *data_arg, size_t bytes, int64_t async_arg) {
  dataRange(dataUpdate, TGT_ACC_MAPTYPE_TO, data_arg, bytes, async_arg);
}

void acc_update_self(void *data_arg, size_t bytes) {
  dataRange(dataUpdate, TGT_ACC_MAPTYPE_FROM, data_arg, bytes);
}

void acc_update_self_async(void *data_arg, size_t bytes, int64_t async_arg) {
  dataRange(dataUpdate, TGT_ACC_MAPTYPE_FROM, data_arg, bytes, async_arg);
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
  return fWaitAny(getDM().getDeviceOrAbort(), count, wait_arg);
}

int acc_wait_any_device(int count, int64_t *wait_arg, int dev_num) {
  return fWaitAny(getDM().getDeviceOrAbort(dev_num), count, wait_arg);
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
  dataArray(dataEnter, TGT_ACC_MAPTYPE_TO, data_arg);
}

void cfi_acc_copyin_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  dataArray(dataEnter, TGT_ACC_MAPTYPE_TO, data_arg, async_arg);
}

void cfi_acc_copyout(const CFI_cdesc_t *data_arg) {
  dataArray(dataExit, TGT_ACC_MAPTYPE_FROM, data_arg);
}

void cfi_acc_copyout_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  dataArray(dataExit, TGT_ACC_MAPTYPE_FROM, data_arg, async_arg);
}

void cfi_acc_copyout_finalize(const CFI_cdesc_t *data_arg) {
  dataArray(dataExit, TGT_ACC_MAPTYPE_FROM | TGT_ACC_MAPTYPE_FINALIZE,
            data_arg);
}

void cfi_acc_copyout_finalize_async(const CFI_cdesc_t *data_arg,
                                    int64_t async_arg) {
  dataArray(dataExit, TGT_ACC_MAPTYPE_FROM | TGT_ACC_MAPTYPE_FINALIZE, data_arg,
            async_arg);
}

void cfi_acc_create(const CFI_cdesc_t *data_arg) {
  dataArray(dataEnter, TGT_ACC_MAPTYPE_NONE, data_arg);
}

void cfi_acc_create_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  dataArray(dataEnter, TGT_ACC_MAPTYPE_NONE, data_arg, async_arg);
}

void cfi_acc_delete(const CFI_cdesc_t *data_arg) {
  dataArray(dataExit, TGT_ACC_MAPTYPE_NONE, data_arg);
}

void cfi_acc_delete_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  dataArray(dataExit, TGT_ACC_MAPTYPE_NONE, data_arg, async_arg);
}

void cfi_acc_delete_finalize(const CFI_cdesc_t *data_arg) {
  dataArray(dataExit, TGT_ACC_MAPTYPE_FINALIZE, data_arg);
}

void cfi_acc_delete_finalize_async(const CFI_cdesc_t *data_arg,
                                   int64_t async_arg) {
  dataArray(dataExit, TGT_ACC_MAPTYPE_FINALIZE, data_arg, async_arg);
}

void cfi_acc_detach(const CFI_cdesc_t *ptr_addr) { ACC_API_NYI(); }

void cfi_acc_detach_async(const CFI_cdesc_t *ptr_addr, int64_t async_arg) {
  cfi_acc_detach(ptr_addr);
}

void cfi_acc_detach_finalize(const CFI_cdesc_t *ptr_addr) { ACC_API_NYI(); }

void cfi_acc_detach_finalize_async(const CFI_cdesc_t *ptr_addr,
                                   int64_t async_arg) {
  cfi_acc_detach_finalize(ptr_addr);
}

int cfi_acc_is_present(const CFI_cdesc_t *data_arg) {
  const auto *Desc =
      reinterpret_cast<const Fortran::runtime::Descriptor *>(data_arg);
  return acc_is_present(Desc->OffsetElement(),
                        Desc->Elements() * Desc->ElementBytes());
}

void cfi_acc_update_device(const CFI_cdesc_t *data_arg) {
  dataArray(dataUpdate, TGT_ACC_MAPTYPE_TO, data_arg);
}

void cfi_acc_update_device_async(const CFI_cdesc_t *data_arg,
                                 int64_t async_arg) {
  dataArray(dataUpdate, TGT_ACC_MAPTYPE_TO, data_arg, async_arg);
}

void cfi_acc_update_self(const CFI_cdesc_t *data_arg) {
  dataArray(dataUpdate, TGT_ACC_MAPTYPE_FROM, data_arg);
}

void cfi_acc_update_self_async(const CFI_cdesc_t *data_arg, int64_t async_arg) {
  dataArray(dataUpdate, TGT_ACC_MAPTYPE_FROM, data_arg, async_arg);
}

} // namespace llvm::acc::impl::f

// Plain C symbols the compiler emits direct calls to.
extern "C" {
int acc_on_device(acc_device_t dev_type) {
  return llvm::acc::impl::f::acc_on_device(dev_type);
}

void acc_memcpy_from_device(void *data_host_dest, void *data_dev_src,
                            size_t bytes) {
  llvm::acc::impl::f::acc_memcpy_from_device(data_host_dest, data_dev_src,
                                             bytes);
}
}
