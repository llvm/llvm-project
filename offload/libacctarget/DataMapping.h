//===- DataMapping.h --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The data mapping engine that both the compiler entry points (Interface.cpp)
// and the runtime API routines (AccAPIImpl.cpp) use. Its interface has the
// shape of the compiler ABI.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_ACC_OFFLOAD_DATA_MAPPING_H_
#define LLVM_ACC_OFFLOAD_DATA_MAPPING_H_

// Interface.h includes the flang-rt descriptor, which has to come before
// AccPrint.h, see there.
#include "Interface.h"

#include "AccPrint.h"
#include "Debug.h"
#include "DeviceManager.h"
#include "OpenMP/Mapping.h"
#include "QueueManager.h"
#include "RuntimeState.h"
#include "Shared/Debug.h"
#include "device.h"
#include "omptarget.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace llvm::acc::target {
enum class RefCountingType { Dynamic, Structured };

/// The arguments of a kernel launch, as collected while mapping its data.
struct KernelArgsMappingInfoTy {
  AccKernelArgsTy &KernelArgs;

  // Memory needed for launch
  void addLaunchAlloc(void *Alloc) { LaunchAllocs.push_back(Alloc); }
  SmallVector<void *> LaunchAllocs;

  // Arguments
  void addArg(void *Arg) { Args.push_back(Arg); }
  SmallVector<void *> Args;
  SmallVector<void *> Ptrs;

  KernelLaunchParamsTy getLaunchArgs() {
    assert(Ptrs.size() == 0);

    if (Args.size() == 0)
      return KernelLaunchParamsTy{};

    unsigned NumArgs = Args.size();
    Ptrs.resize(NumArgs);
    for (uint32_t I = 0; I < NumArgs; ++I)
      Ptrs[I] = &Args[I];
    return KernelLaunchParamsTy{NumArgs, &Ptrs[0]};
  }
};

/// Whether the host range [\p Ptr, \p Ptr + \p Bytes) is present on \p Device.
/// A size of zero is treated as one. This locks the mapping table of \p Device,
/// so it must not be called while holding the lock.
bool isPresent(DeviceTy &Device, void *Ptr, size_t Bytes);

/// The device address of \p HostPtr on \p Device, or null if it is not
/// present.
void *getDevicePtr(DeviceTy &Device, void *HostPtr);
/// Device memory, as acc_malloc and acc_free.
void *allocDeviceMemory(DeviceTy &Device, size_t Bytes);
void freeDeviceMemory(DeviceTy &Device, void *DevicePtr);

/// Map, unmap or update a single argument. The mapping table of \p Device is
/// locked by \p HDTTMap while mapping (see dataEnter).
void mapArg(ident_t *Loc, void *ArgBasePtr, void *ArgPtr, int64_t ArgSize,
            int64_t ArgType, char *ArgName, AccDataDesc *ArgDesc,
            RefCountingType MapType, AsyncInfoTy &AsyncInfo, DeviceTy &Device,
            MappingInfoTy::HDTTMapAccessorTy &HDTTMap,
            KernelArgsMappingInfoTy *KI = nullptr);
void unmapArg(ident_t *Loc, void *ArgBasePtr, void *ArgPtr, int64_t ArgSize,
              int64_t ArgType, char *ArgName, AccDataDesc *ArgDesc,
              RefCountingType MapType, AsyncInfoTy &AsyncInfo,
              DeviceTy &Device);

/// Run \p Callback on the device of type \p DeviceType, with the queue of
/// \p Async on it.
template <typename T>
void withDeviceAndQueue(int64_t DeviceType, int64_t Async, T Callback) {
  DeviceTy &Device =
      DM->getDeviceOrAbort(static_cast<acc_device_t>(DeviceType));

  ODBG(debug::ADT_Mapping) << "with device type "
                           << static_cast<acc_device_t>(DeviceType)
                           << " and async " << llvm::acc::print::async(Async);

  QueueManagerTy::QueueWrapperTy Queue = getQM().getQueue(Device, Async);
  Callback(Device, Queue.getAsyncInfo());
}

template <typename FuncTy, typename... ArgsTy>
void forEachArg(FuncTy Func, bool Increasing, ident_t *Loc, uint32_t ArgNum,
                void **ArgBasePtrs, void **ArgPtrs, int64_t *ArgSizes,
                int64_t *ArgTypes, char **ArgNames, void **ArgMappers,
                AccDataDesc **ArgDescs, ArgsTy &&...Args) {
  assert(!ArgMappers && "we currently do not generate mappers");
  ODBG(debug::ADT_Mapping) << "Got " << ArgNum << " args at " << Loc;
  int32_t Start = Increasing ? 0 : ArgNum - 1;
  int32_t End = Increasing ? ArgNum : -1;
  int32_t Increment = Increasing ? 1 : -1;
  for (int32_t I = Start; I != End; I += Increment) {
    ODBG(debug::ADT_Mapping) << "Handling arg #" << I;
    char *Name = ArgNames ? ArgNames[I] : nullptr;
    Func(Loc, ArgBasePtrs[I], ArgPtrs[I], ArgSizes[I], ArgTypes[I], Name,
         ArgDescs[I], Args...);
  }
}

/// The data directives. These are the bodies of __tgt_acc_data_enter/exit/
/// update, which take the same arguments.
void dataEnter(ident_t *Loc, int64_t DeviceType, uint32_t ArgNum,
               void **ArgBasePtrs, void **ArgPtrs, int64_t *ArgSizes,
               int64_t *ArgTypes, char **ArgNames, void **ArgMappers,
               AccDataDesc **ArgDescs, int64_t Async);
void dataExit(ident_t *Loc, int64_t DeviceType, uint32_t ArgNum,
              void **ArgBasePtrs, void **ArgPtrs, int64_t *ArgSizes,
              int64_t *ArgTypes, char **ArgNames, void **ArgMappers,
              AccDataDesc **ArgDescs, int64_t Async);
void dataUpdate(ident_t *Loc, int64_t DeviceType, uint32_t ArgNum,
                void **ArgBasePtrs, void **ArgPtrs, int64_t *ArgSizes,
                int64_t *ArgTypes, char **ArgNames, void **ArgMappers,
                AccDataDesc **ArgDescs, int64_t Async);

/// Copy the device data of the arguments that are present to the buffers in
/// \p ArgBufs; the entries of absent arguments are set to null.
void copyPresentToHost(ident_t *Loc, int64_t DeviceType, uint32_t ArgNum,
                       void **ArgBasePtrs, void **ArgPtrs, int64_t *ArgSizes,
                       int64_t *ArgTypes, char **ArgNames, void **ArgMappers,
                       AccDataDesc **ArgDescs, void **ArgBufs, int64_t Async);
} // namespace llvm::acc::target

#endif // LLVM_ACC_OFFLOAD_DATA_MAPPING_H_
