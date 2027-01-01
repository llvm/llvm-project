//===------- Offload API tests - olIterateCompatibleDevices -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../common/Fixtures.hpp"
#include <OffloadAPI.h>
#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <vector>

using olIterateCompatibleDevicesTest = OffloadDeviceTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olIterateCompatibleDevicesTest);

TEST_P(olIterateCompatibleDevicesTest, Success) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  struct CallbackDataTy {
    ol_device_handle_t ExpectedDevice;
    bool Found = false;
  } CallbackData{Device};

  ASSERT_SUCCESS(olIterateCompatibleDevices(
      DeviceBin->getBufferStart(), DeviceBin->getBufferSize(),
      [](ol_device_handle_t D, void *UserData) {
        auto *Data = static_cast<CallbackDataTy *>(UserData);
        if (D == Data->ExpectedDevice)
          Data->Found = true;
        return true;
      },
      &CallbackData));

  ASSERT_TRUE(CallbackData.Found);
}

TEST_P(olIterateCompatibleDevicesTest, SuccessStopIteration) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  uint32_t CallCount = 0;
  ASSERT_SUCCESS(olIterateCompatibleDevices(
      DeviceBin->getBufferStart(), DeviceBin->getBufferSize(),
      [](ol_device_handle_t, void *UserData) {
        auto *Count = static_cast<uint32_t *>(UserData);
        *Count += 1;
        return false;
      },
      &CallCount));

  ASSERT_EQ(CallCount, 1u);
}

TEST_P(olIterateCompatibleDevicesTest, EmptyBinary) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  uint32_t CallCount = 0;
  ASSERT_SUCCESS(olIterateCompatibleDevices(
      DeviceBin->getBufferStart(), 0,
      [](ol_device_handle_t, void *UserData) {
        auto *Count = static_cast<uint32_t *>(UserData);
        *Count += 1;
        return true;
      },
      &CallCount));

  ASSERT_EQ(CallCount, 0u);
}

namespace {
bool countAndContinue(ol_device_handle_t, void *UserData) {
  ++*static_cast<uint32_t *>(UserData);
  return true;
}

// The callback in NullUserData receives NULL, so its state lives at file scope.
struct NullUserDataState {
  uint32_t CallCount = 0;
  bool AllNull = true;
};
NullUserDataState NullUserDataResult;
} // namespace

// `ProgData` must not be NULL.
TEST_P(olIterateCompatibleDevicesTest, NullProgData) {
  uint32_t CallCount = 0;
  ASSERT_ERROR(
      OL_ERRC_INVALID_NULL_POINTER,
      olIterateCompatibleDevices(nullptr, 42, countAndContinue, &CallCount));
  ASSERT_EQ(CallCount, 0u);
}

// `Callback` must not be NULL.
TEST_P(olIterateCompatibleDevicesTest, NullCallback) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));

  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olIterateCompatibleDevices(DeviceBin->getBufferStart(),
                                          DeviceBin->getBufferSize(), nullptr,
                                          nullptr));
}

// `UserData` may be NULL, and is then passed to `Callback` as NULL.
TEST_P(olIterateCompatibleDevicesTest, NullUserData) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));

  NullUserDataResult = {};
  ASSERT_SUCCESS(olIterateCompatibleDevices(
      DeviceBin->getBufferStart(), DeviceBin->getBufferSize(),
      [](ol_device_handle_t, void *UserData) {
        ++NullUserDataResult.CallCount;
        NullUserDataResult.AllNull &= UserData == nullptr;
        return true;
      },
      nullptr));
  ASSERT_GT(NullUserDataResult.CallCount, 0u);
  ASSERT_TRUE(NullUserDataResult.AllNull);
}

// `UserData` is passed to every call of `Callback` unchanged.
TEST_P(olIterateCompatibleDevicesTest, UserDataPassedThrough) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));

  struct CallbackDataTy {
    void *Self;
    uint32_t Calls = 0;
    uint32_t Mismatches = 0;
  } Data;
  Data.Self = &Data;

  ASSERT_SUCCESS(olIterateCompatibleDevices(
      DeviceBin->getBufferStart(), DeviceBin->getBufferSize(),
      [](ol_device_handle_t, void *UserData) {
        auto *D = static_cast<CallbackDataTy *>(UserData);
        ++D->Calls;
        if (D->Self != D)
          ++D->Mismatches;
        return true;
      },
      &Data));
  ASSERT_GT(Data.Calls, 0u);
  ASSERT_EQ(Data.Mismatches, 0u);
}

// Concurrent iterations all report the device the image was built for.
TEST_P(olIterateCompatibleDevicesTest, SuccessConcurrent) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));

  threadify([&](size_t) {
    struct CallbackDataTy {
      ol_device_handle_t ExpectedDevice;
      bool Found = false;
    } CallbackData{Device};

    ASSERT_SUCCESS(olIterateCompatibleDevices(
        DeviceBin->getBufferStart(), DeviceBin->getBufferSize(),
        [](ol_device_handle_t D, void *UserData) {
          auto *Data = static_cast<CallbackDataTy *>(UserData);
          if (D == Data->ExpectedDevice)
            Data->Found = true;
          return true;
        },
        &CallbackData));
    ASSERT_TRUE(CallbackData.Found);
  });
}

// `Callback` is called for each compatible device, and only for those.
TEST_P(olIterateCompatibleDevicesTest, OnlyCompatibleDevices) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));

  std::vector<ol_device_handle_t> Reported;
  ASSERT_SUCCESS(olIterateCompatibleDevices(
      DeviceBin->getBufferStart(), DeviceBin->getBufferSize(),
      [](ol_device_handle_t D, void *UserData) {
        static_cast<std::vector<ol_device_handle_t> *>(UserData)->push_back(D);
        return true;
      },
      &Reported));

  std::vector<ol_device_handle_t> All;
  ASSERT_SUCCESS(olIterateDevices(
      [](ol_device_handle_t D, void *UserData) {
        static_cast<std::vector<ol_device_handle_t> *>(UserData)->push_back(D);
        return true;
      },
      &All));

  for (ol_device_handle_t D : All) {
    bool IsValid = false;
    ASSERT_SUCCESS(olIsValidBinary(D, DeviceBin->getBufferStart(),
                                   DeviceBin->getBufferSize(), &IsValid));
    size_t Count = std::count(Reported.begin(), Reported.end(), D);
    ASSERT_EQ(Count, IsValid ? 1u : 0u);
  }
}
