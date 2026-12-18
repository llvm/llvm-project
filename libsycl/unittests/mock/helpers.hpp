//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains declarations and utilities for liboffload mocking in
/// libsycl unit tests.
///
//===----------------------------------------------------------------------===//

#ifndef _LIBSYCL_UNITTESTS_MOCK_HELPERS_HPP
#define _LIBSYCL_UNITTESTS_MOCK_HELPERS_HPP

#include <OffloadAPI.h>

#include <gmock/gmock.h>

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace mock {

struct ol_dummy_handle_t {
  explicit ol_dummy_handle_t(size_t DataSize = 0) : MStorage(DataSize) {}
  ol_dummy_handle_t(unsigned char *Data, size_t Size) : MStorage(Size) {
    std::memcpy(MStorage.data(), Data, Size);
  }

  std::vector<unsigned char> MStorage;

  template <typename T> T getDataAs() const {
    assert(MStorage.size() >= sizeof(T));
    return *reinterpret_cast<const T *>(MStorage.data());
  }

  template <typename T> T setDataAs(T Val) {
    assert(MStorage.size() >= sizeof(T));
    return *reinterpret_cast<T *>(MStorage.data()) = Val;
  }
};

using dummy_handle_t = ol_dummy_handle_t *;

template <class T> T createDummyHandle(size_t Size = 0) {
  dummy_handle_t DummyHandlePtr = new ol_dummy_handle_t(Size);
  return reinterpret_cast<T>(DummyHandlePtr);
}

template <class T>
T createDummyHandleWithData(unsigned char *Data, size_t Size) {
  auto DummyHandlePtr = new ol_dummy_handle_t(Data, Size);
  return reinterpret_cast<T>(DummyHandlePtr);
}

template <class T> void releaseDummyHandle(T Handle) {
  auto DummyHandlePtr = reinterpret_cast<dummy_handle_t>(Handle);
  delete DummyHandlePtr;
}

template <typename... HandleT> void releaseDummyHandles(HandleT... Handles) {
  (releaseDummyHandle(Handles), ...);
}

class MockLiboffload {
public:
  MockLiboffload() { initDefault(); }

  MOCK_METHOD(ol_result_t, olInit, (const ol_init_args_t *));
  MOCK_METHOD(ol_result_t, olShutDown, ());
  MOCK_METHOD(ol_result_t, olGetPlatformInfoSize,
              (ol_platform_handle_t, ol_platform_info_t, size_t *));
  MOCK_METHOD(ol_result_t, olGetPlatformInfo,
              (ol_platform_handle_t Platform, ol_platform_info_t PropName,
               size_t PropSize, void *PropValue));
  MOCK_METHOD(ol_result_t, olGetDeviceInfo,
              (ol_device_handle_t Device, ol_device_info_t PropName,
               size_t PropSize, void *PropValue));
  MOCK_METHOD(ol_result_t, olGetDeviceInfoSize,
              (ol_device_handle_t Device, ol_device_info_t PropName,
               size_t *PropSizeRet));
  MOCK_METHOD(ol_result_t, olIterateDevices,
              (ol_device_iterate_cb_t Callback, void *UserData));
  MOCK_METHOD(ol_result_t, olDestroyProgram, (ol_program_handle_t Program));
  MOCK_METHOD(ol_result_t, olCreateContext,
              (size_t NumDevices, const ol_device_handle_t *Devices,
               ol_context_handle_t *Context));
  MOCK_METHOD(ol_result_t, olDestroyContext, (ol_context_handle_t Context));
  MOCK_METHOD(ol_result_t, olCreateQueue,
              (ol_context_handle_t Context, ol_device_handle_t Device,
               ol_queue_handle_t *Queue));
  MOCK_METHOD(ol_result_t, olDestroyQueue, (ol_queue_handle_t Queue));
  MOCK_METHOD(ol_result_t, olSyncQueue, (ol_queue_handle_t Queue));
  MOCK_METHOD(ol_result_t, olDestroyEvent, (ol_event_handle_t Event));
  MOCK_METHOD(ol_result_t, olCreateProgram,
              (ol_context_handle_t Context, ol_device_handle_t Device,
               const void *ProgData, size_t ProgDataSize,
               ol_program_handle_t *Program));

  MOCK_METHOD(ol_result_t, olGetSymbol,
              (ol_program_handle_t Program, const char *Name,
               ol_symbol_kind_t Kind, ol_symbol_handle_t *Symbol));
  MOCK_METHOD(ol_result_t, olIsValidBinary,
              (ol_device_handle_t Device, const void *ProgData,
               size_t ProgDataSize, bool *Valid));
  MOCK_METHOD(ol_result_t, olWaitEvents,
              (ol_queue_handle_t Queue, const ol_event_handle_t *Events,
               size_t NumEvents));
  MOCK_METHOD(ol_result_t, olSyncEvent, (ol_event_handle_t Event));
  MOCK_METHOD(ol_result_t, olCreateEvent,
              (ol_queue_handle_t Queue, ol_event_flags_t Flags,
               ol_event_handle_t *Event));
  MOCK_METHOD(ol_result_t, olLaunchKernel,
              (ol_queue_handle_t Queue, ol_device_handle_t Device,
               ol_symbol_handle_t Kernel,
               const ol_kernel_launch_size_args_t *LaunchSizeArgs,
               const ol_kernel_launch_prop_t *Properties, size_t NumArgs,
               void **ArgPtrs, const size_t *ArgSizes));
  MOCK_METHOD(ol_result_t, olMemcpy,
              (ol_queue_handle_t Queue, void *DstPtr,
               ol_device_handle_t DstDevice, const void *SrcPtr,
               ol_device_handle_t SrcDevice, size_t Size));
  MOCK_METHOD(ol_result_t, olMemFill,
              (ol_queue_handle_t Queue, void *Ptr, size_t PatternSize,
               const void *PatternPtr, size_t FillSize));
  MOCK_METHOD(ol_result_t, olMemPrefetch,
              (ol_queue_handle_t Queue, size_t Count, const void **Mems,
               const size_t *Sizes, ol_mem_migration_flags_t Flags));
  MOCK_METHOD(ol_result_t, olGetMemInfo,
              (ol_context_handle_t Context, const void *Ptr,
               ol_mem_info_t PropName, size_t PropSize, void *PropValue));
  MOCK_METHOD(ol_result_t, olMemAlloc,
              (ol_context_handle_t Context, ol_device_handle_t Device,
               ol_alloc_type_t Type, size_t Size, void **AllocationOut));
  MOCK_METHOD(ol_result_t, olMemAllocHost,
              (ol_context_handle_t Context, ol_device_handle_t Device,
               size_t Size, void **AllocationOut));
  MOCK_METHOD(ol_result_t, olMemFree,
              (ol_context_handle_t Context, void *Address));
  MOCK_METHOD(ol_result_t, olMemAllocAligned,
              (ol_context_handle_t Context, ol_device_handle_t Device,
               ol_alloc_type_t AllocType, size_t Size, size_t Alignment,
               void **AllocationOut));
  MOCK_METHOD(ol_result_t, olMemAllocAlignedHost,
              (ol_context_handle_t Context, ol_device_handle_t Device,
               size_t Size, size_t Alignment, void **AllocationOut));

  ol_result_t makeEmptyStrError(ol_errc_t Code) {
    auto [Iterator, Flag] =
        Errors.emplace(std::make_pair(Code, ol_error_struct_t{Code, ""}));
    return &Iterator->second;
  }
  ol_device_handle_t getHostOLDevice() { return HostDevice; }

private:
  /// Installs the default single gpu-device configuration.
  void initDefault();

  friend class MockWrapper;

  std::unordered_map<ol_errc_t, ol_error_struct_t> Errors;
  ol_platform_handle_t DefaultPlatform{};
  ol_device_handle_t DefaultDevice{};
  ol_platform_handle_t HostPlatform{};
  ol_device_handle_t HostDevice{};
};

#ifndef _LIB_EXPORT
#  ifdef _WIN32
#    define _LIB_EXPORT __declspec(dllexport)
#  else // _WIN32
#    define _LIB_EXPORT __attribute__((visibility("default")))
#  endif // _WIN32
#endif   // _LIB_EXPORT

_LIB_EXPORT MockLiboffload &getMockLiboffload();

class MockWrapper {
public:
  MockWrapper() : Mock(getMockLiboffload()) {}

  // VerifyAndClear verifies all expectations and drops the default actions.
  ~MockWrapper() {
    EXPECT_TRUE(::testing::Mock::VerifyAndClear(&Mock));
    Mock.initDefault();
  }

  MockLiboffload &get() { return Mock; }

private:
  MockLiboffload &Mock;
};

} // namespace mock

#endif // _LIBSYCL_UNITTESTS_MOCK_HELPERS_HPP
