//===- Interface.cpp --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// DataMapping.h includes the flang-rt descriptor, which has to come before
// AccPrint.h, see there.
#include "DataMapping.h"

#include "APITypes.h"
#include "AccPrint.h"
#include "Debug.h"
#include "DeviceManager.h"
#include "Logger.h"
#include "OpenMP/Mapping.h"
#include "PluginManager.h"
#include "QueueManager.h"
#include "RuntimeState.h"
#include "Shared/Debug.h"
#include "device.h"
#include "omptarget.h"
#include "openacc.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Format.h"

#include <cassert>
#include <cstddef>
#include <mutex>

using namespace llvm::acc::target;
using namespace llvm::acc::target::debug;

using llvm::SmallVector;

EXTERN void __tgt_acc_declare(ident_t *Loc, int64_t Flags, int64_t DeviceType,
                              uint32_t ArgNum, void **ArgBasePtrs,
                              void **ArgPtrs, int64_t *ArgSizes,
                              int64_t *ArgTypes, char **ArgNames,
                              void **ArgMappers, AccDataDesc **ArgDescs,
                              int64_t Async, __tgt_bin_desc *Desc) {
  FUNC_LOGGER(Loc);
  assert(!Desc);

  withDeviceAndQueue(
      DeviceType, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        {
          MappingInfoTy::HDTTMapAccessorTy HDTTMap =
              Device.getMappingInfo()
                  .HostDataToTargetMap.getExclusiveAccessor();
          forEachArg(mapArg, /*Increasing=*/true, Loc, ArgNum, ArgBasePtrs,
                     ArgPtrs, ArgSizes, ArgTypes, ArgNames, ArgMappers,
                     ArgDescs, RefCountingType::Structured, AsyncInfo, Device,
                     HDTTMap, /*KI=*/nullptr);
        }
        dumpTargetPointerMappings(Loc, Device);
      });
}

EXTERN void __tgt_acc_mirror_alloc(ident_t *Loc, int64_t Flags,
                                   int64_t DeviceType, uint32_t ArgNum,
                                   void **ArgBasePtrs, void **ArgPtrs,
                                   int64_t *ArgSizes, int64_t *ArgTypes,
                                   char **ArgNames, void **ArgMappers,
                                   AccDataDesc **ArgDescs) {
  FUNC_LOGGER(Loc);

  // Declare action recipes run as part of the host allocation, so there is no
  // queue to join and the mirrored payload must exist before control returns.
  withDeviceAndQueue(DeviceType, acc_async_sync,
                     [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
                       {
                         MappingInfoTy::HDTTMapAccessorTy HDTTMap =
                             Device.getMappingInfo()
                                 .HostDataToTargetMap.getExclusiveAccessor();
                         forEachArg(mapArg, /*Increasing=*/true, Loc, ArgNum,
                                    ArgBasePtrs, ArgPtrs, ArgSizes, ArgTypes,
                                    ArgNames, ArgMappers, ArgDescs,
                                    RefCountingType::Structured, AsyncInfo,
                                    Device, HDTTMap, /*KI=*/nullptr);
                       }
                       dumpTargetPointerMappings(Loc, Device);
                     });
}

EXTERN void __tgt_acc_mirror_dealloc(ident_t *Loc, int64_t Flags,
                                     int64_t DeviceType, uint32_t ArgNum,
                                     void **ArgBasePtrs, void **ArgPtrs,
                                     int64_t *ArgSizes, int64_t *ArgTypes,
                                     char **ArgNames, void **ArgMappers,
                                     AccDataDesc **ArgDescs) {
  FUNC_LOGGER(Loc);

  // Runs before the host frees the payload, so the release has to complete
  // while the host addresses are still valid.
  withDeviceAndQueue(
      DeviceType, acc_async_sync,
      [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        forEachArg(unmapArg, /*Increasing=*/false, Loc, ArgNum, ArgBasePtrs,
                   ArgPtrs, ArgSizes, ArgTypes, ArgNames, ArgMappers, ArgDescs,
                   RefCountingType::Structured, AsyncInfo, Device);
        dumpTargetPointerMappings(Loc, Device);
      });
}

EXTERN void __tgt_acc_data_update(ident_t *Loc, int64_t Flags,
                                  int64_t DeviceType, uint32_t ArgNum,
                                  void **ArgBasePtrs, void **ArgPtrs,
                                  int64_t *ArgSizes, int64_t *ArgTypes,
                                  char **ArgNames, void **ArgMappers,
                                  AccDataDesc **ArgDescs, int64_t Async) {
  FUNC_LOGGER(Loc);
  dataUpdate(Loc, DeviceType, ArgNum, ArgBasePtrs, ArgPtrs, ArgSizes, ArgTypes,
             ArgNames, ArgMappers, ArgDescs, Async);
}

EXTERN void __tgt_acc_copy_present_d2h(ident_t *Loc, int64_t Flags,
                                       int64_t DeviceType, uint32_t ArgNum,
                                       void **ArgBasePtrs, void **ArgPtrs,
                                       int64_t *ArgSizes, int64_t *ArgTypes,
                                       char **ArgNames, void **ArgMappers,
                                       AccDataDesc **ArgDescs, void **ArgBufs,
                                       int64_t Async) {
  FUNC_LOGGER(Loc);
  copyPresentToHost(Loc, DeviceType, ArgNum, ArgBasePtrs, ArgPtrs, ArgSizes,
                    ArgTypes, ArgNames, ArgMappers, ArgDescs, ArgBufs, Async);
}

EXTERN void __tgt_acc_data_enter(ident_t *Loc, int64_t Flags,
                                 int64_t DeviceType, uint32_t ArgNum,
                                 void **ArgBasePtrs, void **ArgPtrs,
                                 int64_t *ArgSizes, int64_t *ArgTypes,
                                 char **ArgNames, void **ArgMappers,
                                 AccDataDesc **ArgDescs, int64_t Async) {
  FUNC_LOGGER(Loc);
  dataEnter(Loc, DeviceType, ArgNum, ArgBasePtrs, ArgPtrs, ArgSizes, ArgTypes,
            ArgNames, ArgMappers, ArgDescs, Async);
}

EXTERN void __tgt_acc_data_exit(ident_t *Loc, int64_t Flags, int64_t DeviceType,
                                uint32_t ArgNum, void **ArgBasePtrs,
                                void **ArgPtrs, int64_t *ArgSizes,
                                int64_t *ArgTypes, char **ArgNames,
                                void **ArgMappers, AccDataDesc **ArgDescs,
                                int64_t Async) {
  FUNC_LOGGER(Loc);
  dataExit(Loc, DeviceType, ArgNum, ArgBasePtrs, ArgPtrs, ArgSizes, ArgTypes,
           ArgNames, ArgMappers, ArgDescs, Async);
}

EXTERN void __tgt_acc_data_begin(ident_t *Loc, int64_t Flags,
                                 int64_t DeviceType, uint32_t ArgNum,
                                 void **ArgBasePtrs, void **ArgPtrs,
                                 int64_t *ArgSizes, int64_t *ArgTypes,
                                 char **ArgNames, void **ArgMappers,
                                 AccDataDesc **ArgDescs, int64_t Async) {
  FUNC_LOGGER(Loc);
  withDeviceAndQueue(
      DeviceType, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        {
          MappingInfoTy::HDTTMapAccessorTy HDTTMap =
              Device.getMappingInfo()
                  .HostDataToTargetMap.getExclusiveAccessor();
          assert(!ArgMappers && "we currently do not generate mappers");
          ODBG(ADT_Mapping) << "Got " << ArgNum << " args at " << Loc;
          for (uint32_t I = 0; I < ArgNum; ++I) {
            ODBG(ADT_Mapping) << "Handling arg #" << I;
            char *Name = ArgNames ? ArgNames[I] : nullptr;
            if (!(ArgTypes[I] & TGT_ACC_MAPTYPE_RETURN_PARAM)) {
              mapArg(Loc, ArgBasePtrs[I], ArgPtrs[I], ArgSizes[I], ArgTypes[I],
                     Name, ArgDescs[I], RefCountingType::Structured, AsyncInfo,
                     Device, HDTTMap, /*KI=*/nullptr);
              continue;
            }

            // Hand the device address a kernel launch would receive back to
            // the caller through ArgBasePtrs. The input is the parent object
            // for PTR_AND_OBJ and null otherwise.
            AccKernelArgsTy KA = {};
            KernelArgsMappingInfoTy KI{KA, {}, {}, {}};
            mapArg(Loc, ArgBasePtrs[I], ArgPtrs[I], ArgSizes[I], ArgTypes[I],
                   Name, ArgDescs[I], RefCountingType::Structured, AsyncInfo,
                   Device, HDTTMap, &KI);
            assert(KI.Args.size() == 1);
            // A no_create argument that is not mapped is returned as the
            // address it was given, which may already be a device address.
            void *DevPtr = KI.Args[0];
            ODBG(ADT_Mapping) << "Returning device pointer " << DevPtr;
            ArgBasePtrs[I] = DevPtr;
          }
        }
        dumpTargetPointerMappings(Loc, Device);
      });
}

EXTERN void __tgt_acc_data_end(ident_t *Loc, int64_t Flags, int64_t DeviceType,
                               uint32_t ArgNum, void **ArgBasePtrs,
                               void **ArgPtrs, int64_t *ArgSizes,
                               int64_t *ArgTypes, char **ArgNames,
                               void **ArgMappers, AccDataDesc **ArgDescs,
                               int64_t Async) {
  FUNC_LOGGER(Loc);
  withDeviceAndQueue(
      DeviceType, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        forEachArg(unmapArg, /*Increasing=*/false, Loc, ArgNum, ArgBasePtrs,
                   ArgPtrs, ArgSizes, ArgTypes, ArgNames, ArgMappers, ArgDescs,
                   RefCountingType::Structured, AsyncInfo, Device);
        dumpTargetPointerMappings(Loc, Device);
      });
}

void *getDeviceEntryPtr(void *HostPtr, DeviceTy &Device) {
  int32_t DeviceId = Device.DeviceID;
  TableMap *TM = PM->getTableMap(HostPtr);
  __tgt_target_table *TargetTable = nullptr;
  {
    std::lock_guard<std::mutex> TrlTblLock(PM->TrlTblMtx);
    assert(TM->Table->TargetsTable.size() > (size_t)DeviceId &&
           "Not expecting a device ID outside the table's bounds!");
    TargetTable = TM->Table->TargetsTable[DeviceId];
  }
  assert(TargetTable && "Global data has not been mapped\n");

  void *TgtEntryPtr = TargetTable->EntriesBegin[TM->Index].Address;
  ODBG(ADT_Kernel) << "Launching target execution "
                   << TargetTable->EntriesBegin[TM->Index].SymbolName
                   << " with pointer " << TgtEntryPtr << " (index=" << TM->Index
                   << ").";
  return TgtEntryPtr;
}

// TODO remove Desc type
// TODO also remove Mappers argument from everything
EXTERN int __tgt_acc_kernel(ident_t *Loc, void *Kernel, int64_t Flags,
                            int64_t DeviceType, AccKernelArgsTy *Args,
                            int64_t Async, const char *KernelName,
                            __tgt_bin_desc *Desc) {
  FUNC_LOGGER(Loc);
  assert(!Desc);

  // The compiler leaves the gang count unset to let the runtime choose the
  // grid size. Use a constant for now.
  constexpr int64_t DefaultNumGangs = 1024;
  if (Args->NumGangs[0] <= 0 && Args->NumGangs[1] <= 1 &&
      Args->NumGangs[2] <= 1)
    Args->NumGangs[0] = DefaultNumGangs;
  for (auto &NumGangs : Args->NumGangs)
    if (NumGangs <= 0)
      NumGangs = 1;

  withDeviceAndQueue(
      DeviceType, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        MappingInfoTy::HDTTMapAccessorTy HDTTMap =
            Device.getMappingInfo().HostDataToTargetMap.getExclusiveAccessor();

        SmallVector<void *> TgtArgs;
        SmallVector<ptrdiff_t> TgtOffsets;
        KernelArgsMappingInfoTy KI{*Args, {}, {}, {}};
        forEachArg(mapArg, /*Increasing=*/true, Loc, Args->ArgNum,
                   Args->ArgBasePtrs, Args->ArgPtrs, Args->ArgSizes,
                   Args->ArgTypes, Args->ArgNames, Args->ArgMappers,
                   Args->ArgDescs, RefCountingType::Structured, AsyncInfo,
                   Device, HDTTMap, &KI);
        HDTTMap.destroy();

        KernelLaunchParamsTy LaunchParams = KI.getLaunchArgs();
        KernelArgsTy DeviceArgs = {0};
        DeviceArgs.Version = 4;
        DeviceArgs.ArgPtrs = reinterpret_cast<void **>(&LaunchParams);
        DeviceArgs.Flags.IsCUDA = true;
        DeviceArgs.Flags.IsPtrArgs = true;
        DeviceArgs.Flags.StrictBlocks = true;
        DeviceArgs.Flags.StrictThreads = true;
        DeviceArgs.DynCGroupMem = Args->SmemSize;

        DeviceArgs.UserNumBlocks[0] = Args->NumGangs[0];
        DeviceArgs.UserNumBlocks[1] = Args->NumGangs[1];
        DeviceArgs.UserNumBlocks[2] = Args->NumGangs[2];
        DeviceArgs.UserThreadLimit[0] = Args->VectorLength;
        DeviceArgs.UserThreadLimit[1] = Args->NumWorkers;
        DeviceArgs.UserThreadLimit[2] = 1;

        void *TgtEntryPtr = getDeviceEntryPtr(Kernel, Device);
        ODBG(ADT_Kernel) << "Launching device kernel " << KernelName
                         << " with entry hst: " << Kernel
                         << " tgt: " << TgtEntryPtr << " with "
                         << KI.Args.size() << " (" << Args->ArgNum << ") args";
        ODBG(ADT_Kernel) << "NumGangs " << Args->NumGangs[0] << ", "
                         << Args->NumGangs[1] << ", " << Args->NumGangs[2];
        ODBG(ADT_Kernel) << "VectorLength " << Args->VectorLength;
        ODBG(ADT_Kernel) << "NumWorkers " << Args->NumWorkers;
        ODBG(ADT_Kernel) << "SmemSize " << Args->SmemSize;

        assert(KI.Args.size() == LaunchParams.NumArgs);
        for (unsigned I = 0; I < KI.Args.size(); I++)
          ODBG(ADT_Kernel) << "Arg #" << I << ": " << KI.Args[I];

        if (Device.launchKernel(TgtEntryPtr, TgtArgs.data(), TgtOffsets.data(),
                                DeviceArgs, nullptr,
                                AsyncInfo) != OFFLOAD_SUCCESS)
          REPORT_FATAL() << "Kernel launch failed";

        forEachArg(unmapArg, /*Increasing=*/false, Loc, Args->ArgNum,
                   Args->ArgBasePtrs, Args->ArgPtrs, Args->ArgSizes,
                   Args->ArgTypes, Args->ArgNames, Args->ArgMappers,
                   Args->ArgDescs, RefCountingType::Structured, AsyncInfo,
                   Device);

        dumpTargetPointerMappings(Loc, Device);

        auto LaunchAllocDeleter = [Device = &Device,
                                   LaunchAllocs = KI.LaunchAllocs]() {
          for (void *LaunchAlloc : LaunchAllocs)
            if (int32_t Ret = Device->deleteData(LaunchAlloc);
                Ret != OFFLOAD_SUCCESS)
              return Ret;
          return OFFLOAD_SUCCESS;
        };
        AsyncInfo.addPostProcessingFunction(LaunchAllocDeleter);
      });
  return OFFLOAD_SUCCESS;
}

EXTERN void *__tgt_acc_get_deviceptr(ident_t *Loc, void *BasePtr, int64_t Flags,
                                     void *HostPtr) {
  FUNC_LOGGER(Loc);
  ODBG(ADT_CompilerTrace) << Loc << ": BasePtr: " << BasePtr << ", "
                          << "Flags: " << llvm::format_hex(Flags, 0) << ", "
                          << "HostPtr: " << HostPtr;
  return getDevicePtr(DM->getDeviceOrAbort(), HostPtr);
}

EXTERN void __tgt_acc_set_default_async(ident_t *Loc, int64_t Async) {
  FUNC_LOGGER(Loc);
  ODBG(ADT_CompilerTrace) << Loc
                          << ": Set async=" << llvm::acc::print::async(Async);
  getQM().setDefaultAsync(Async);
}

EXTERN void __tgt_acc_set_device_num(ident_t *Loc, int64_t Flags,
                                     int64_t DeviceType, int64_t DeviceNum) {
  FUNC_LOGGER(Loc);
  ODBG(ADT_CompilerTrace) << Loc << ": DeviceType: "
                          << static_cast<acc_device_t>(DeviceType)
                          << ", DeviceNum: " << DeviceNum;
  DM->setDeviceNum(static_cast<acc_device_t>(DeviceType), DeviceNum);
}

EXTERN void __tgt_acc_set_device_type(ident_t *Loc, int64_t Flags,
                                      int64_t DeviceType) {
  FUNC_LOGGER(Loc);
  ODBG(ADT_CompilerTrace) << Loc << ": DeviceType: "
                          << static_cast<acc_device_t>(DeviceType);
  DM->setDeviceType(static_cast<acc_device_t>(DeviceType));
}

EXTERN int __tgt_acc_wait(ident_t *Loc, int64_t Flags, int64_t DeviceType,
                          int32_t DeviceNum, uint32_t WaitNum,
                          int64_t *WaitList, int64_t Async) {
  FUNC_LOGGER(Loc);
  ODBG(ADT_CompilerTrace) << Loc << "\n"
                          << "DeviceNum: " << DeviceNum << ", "
                          << "DeviceType: "
                          << static_cast<acc_device_t>(DeviceType) << ", "
                          << "WaitNum: " << WaitNum;
  for (size_t I = 0; I < WaitNum; I++)
    ODBG(ADT_CompilerTrace)
        << "WaitList[" << I << "]: " << llvm::acc::print::async(WaitList[I]);

  auto Type = static_cast<acc_device_t>(DeviceType);
  DeviceTy &Device = DeviceNum < 0 ? DM->getDeviceOrAbort(Type)
                                   : DM->getDeviceOrAbort(Type, DeviceNum);
  QueueManagerTy &QM = getQM();
  if (WaitNum == 0) {
    if (Async == acc_async_sync)
      QM.waitAll(Device);
    else
      QM.waitAllAsync(Device, Async);
  }
  for (int64_t WaitArg : llvm::ArrayRef(WaitList, WaitNum)) {
    if (Async == acc_async_sync)
      QM.wait(Device, WaitArg);
    else
      QM.waitAsync(Device, WaitArg, Async);
  }
  return 0;
}

EXTERN void __tgt_acc_rtl_init() { initAccRuntime(); }

EXTERN void __tgt_acc_rtl_deinit() { deinitAccRuntime(); }

EXTERN void __tgt_acc_register_rpc_callback(unsigned (*Callback)(void *,
                                                                 unsigned)) {
  llvm::omp::target::helpers::registerRPCCallback(Callback);
}

/// Sentinel referenced by objects compiled with OpenACC. Defining it here makes
/// linking succeed only when the OpenACC runtime is part of the link.
EXTERN void __acc_compiled() {}

EXTERN void __tgt_acc_init(ident_t *Loc, int64_t Flags, int64_t DeviceType,
                           int64_t DeviceNum) {
  FUNC_LOGGER(Loc);
  ODBG(ADT_CompilerTrace) << Loc << ": DeviceType: "
                          << static_cast<acc_device_t>(DeviceType)
                          << ", DeviceNum: " << DeviceNum;
  DM->initDevices(static_cast<acc_device_t>(DeviceType), DeviceNum);
}

EXTERN void __tgt_acc_shutdown(ident_t *Loc, int64_t Flags, int64_t DeviceType,
                               int64_t DeviceNum) {
  FUNC_LOGGER(Loc);
  ODBG(ADT_CompilerTrace) << Loc << ": DeviceType: "
                          << static_cast<acc_device_t>(DeviceType)
                          << ", DeviceNum: " << DeviceNum;
  DM->shutdownDevices(static_cast<acc_device_t>(DeviceType), DeviceNum);
}

EXTERN void __tgt_acc_register_lib(__tgt_bin_desc *Desc) {
  std::scoped_lock<std::mutex> Lock(getAccInitMutex());
  FUNC_LOGGER();
  initAccRuntime();
  if (PM->delayRegisterLib(__tgt_acc_register_lib, Desc))
    return;

  PM->registerLib(Desc);
  llvm::acc::target::DM->refreshDeviceMapping(/*UpdateDeviceType=*/true);
}

EXTERN void __tgt_acc_unregister_lib(__tgt_bin_desc *Desc) {
  std::scoped_lock<std::mutex> Lock(getAccInitMutex());
  FUNC_LOGGER();
  PM->unregisterLib(Desc);

  deinitAccRuntime();
}

EXTERN void *__tgt_acc_alloc(ident_t *Loc, int64_t DeviceType, int64_t Size,
                             int64_t Async) {
  FUNC_LOGGER(Loc);
  return allocDeviceMemory(
      DM->getDeviceOrAbort(static_cast<acc_device_t>(DeviceType)), Size);
}

EXTERN void __tgt_acc_free(ident_t *Loc, int64_t DeviceType, void *Ptr,
                           int64_t Async) {
  FUNC_LOGGER(Loc);
  freeDeviceMemory(DM->getDeviceOrAbort(static_cast<acc_device_t>(DeviceType)),
                   Ptr);
}
