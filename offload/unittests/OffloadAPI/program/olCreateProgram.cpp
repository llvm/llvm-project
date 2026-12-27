//===------- Offload API tests - olCreateProgram --------------------------===//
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

using olCreateProgramTest = OffloadDeviceTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olCreateProgramTest);

TEST_P(olCreateProgramTest, Success) {

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  ol_program_handle_t Program;
  ASSERT_SUCCESS(olCreateProgram(Context, Device, DeviceBin->getBufferStart(),
                                 DeviceBin->getBufferSize(), &Program));
  ASSERT_NE(Program, nullptr);

  ASSERT_SUCCESS(olDestroyProgram(Program));
}

TEST_P(olCreateProgramTest, JITSuccess) {

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo_jit", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  ol_program_handle_t Program;
  ASSERT_SUCCESS(olCreateProgram(Context, Device, DeviceBin->getBufferStart(),
                                 DeviceBin->getBufferSize(), &Program));
  ASSERT_NE(Program, nullptr);

  ol_symbol_handle_t Symbol;
  ASSERT_SUCCESS(olGetSymbol(Program, "foo", OL_SYMBOL_KIND_KERNEL, &Symbol));

  ASSERT_NE(Symbol, nullptr);

  ASSERT_SUCCESS(olDestroyProgram(Program));
}

TEST_P(olCreateProgramTest, NullContextHandle) {

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  ol_program_handle_t Program;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olCreateProgram(nullptr, Device, DeviceBin->getBufferStart(),
                               DeviceBin->getBufferSize(), &Program));
}

TEST_P(olCreateProgramTest, NullDeviceHandle) {

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  ol_program_handle_t Program;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olCreateProgram(Context, nullptr, DeviceBin->getBufferStart(),
                               DeviceBin->getBufferSize(), &Program));
}

TEST_P(olCreateProgramTest, NullProgData) {

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  ol_program_handle_t Program;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olCreateProgram(Context, Device, nullptr,
                               DeviceBin->getBufferSize(), &Program));
}

TEST_P(olCreateProgramTest, NullOutputProgram) {

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olCreateProgram(Context, Device, DeviceBin->getBufferStart(),
                               DeviceBin->getBufferSize(), nullptr));
}

TEST_P(olCreateProgramTest, ZeroSizeBinary) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GT(DeviceBin->getBufferSize(), 0lu);

  ol_program_handle_t Program = nullptr;

  ASSERT_ERROR(OL_ERRC_INVALID_BINARY,
               olCreateProgram(Context, Device, DeviceBin->getBufferStart(), 0,
                               &Program));
  ASSERT_EQ(Program, nullptr);
}

TEST_P(olCreateProgramTest, InvalidBinary) {
  const char InvalidBinary[] = "not an offload binary";

  ol_program_handle_t Program = nullptr;
  ASSERT_ERROR(OL_ERRC_INVALID_BINARY,
               olCreateProgram(Context, Device, InvalidBinary,
                               sizeof(InvalidBinary) - 1, &Program));
  ASSERT_EQ(Program, nullptr);
}

TEST_P(olCreateProgramTest, WrongArchitecture) {
  // Pick a backend different from the device's own, so the loaded binary is
  // valid but built for the wrong architecture.
  ol_platform_backend_t Backend = getPlatformBackend();
  ol_platform_backend_t ForeignBackend = Backend == OL_PLATFORM_BACKEND_CUDA
                                             ? OL_PLATFORM_BACKEND_AMDGPU
                                             : OL_PLATFORM_BACKEND_CUDA;

  std::unique_ptr<llvm::MemoryBuffer> ForeignBin;
  if (!TestEnvironment::loadDeviceBinary("foo", Device, ForeignBin,
                                         ForeignBackend))
    GTEST_SKIP() << "No foreign-architecture binary available for this build.";
  ASSERT_GT(ForeignBin->getBufferSize(), 0lu);

  ol_program_handle_t Program = nullptr;
  ASSERT_ERROR(OL_ERRC_INVALID_BINARY,
               olCreateProgram(Context, Device, ForeignBin->getBufferStart(),
                               ForeignBin->getBufferSize(), &Program));
  ASSERT_EQ(Program, nullptr);
}

TEST_P(olCreateProgramTest, InvalidDeviceNotInContext) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  ol_program_handle_t Program = nullptr;
  ASSERT_ERROR(OL_ERRC_INVALID_DEVICE,
               olCreateProgram(Context, Host, DeviceBin->getBufferStart(),
                               DeviceBin->getBufferSize(), &Program));
  ASSERT_EQ(Program, nullptr);
}

// `ProgData` is copied, so it may be overwritten after the call returns.
TEST_P(olCreateProgramTest, SuccessProgDataNotRetained) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GT(DeviceBin->getBufferSize(), 0lu);

  std::vector<char> Copy(DeviceBin->getBufferStart(),
                         DeviceBin->getBufferEnd());
  ol_program_handle_t Program = nullptr;
  ASSERT_SUCCESS(
      olCreateProgram(Context, Device, Copy.data(), Copy.size(), &Program));

  std::fill(Copy.begin(), Copy.end(), '\xFF');
  Copy.clear();
  Copy.shrink_to_fit();

  ol_symbol_handle_t Symbol = nullptr;
  ASSERT_SUCCESS(olGetSymbol(Program, "foo", OL_SYMBOL_KIND_KERNEL, &Symbol));
  ASSERT_NE(Symbol, nullptr);
  ASSERT_SUCCESS(olDestroyProgram(Program));
}

// Programs can be created and destroyed repeatedly.
TEST_P(olCreateProgramTest, SuccessCreateDestroyLoop) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GT(DeviceBin->getBufferSize(), 0lu);

  for (int I = 0; I < 16; ++I) {
    ol_program_handle_t Program = nullptr;
    ASSERT_SUCCESS(olCreateProgram(Context, Device, DeviceBin->getBufferStart(),
                                   DeviceBin->getBufferSize(), &Program));
    ASSERT_NE(Program, nullptr);
    ASSERT_SUCCESS(olDestroyProgram(Program));
  }
}

// Programs can be created and destroyed on the same device concurrently.
TEST_P(olCreateProgramTest, SuccessConcurrent) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GT(DeviceBin->getBufferSize(), 0lu);

  threadify([&](size_t) {
    for (int I = 0; I < 4; ++I) {
      ol_program_handle_t Program = nullptr;
      ASSERT_SUCCESS(olCreateProgram(Context, Device,
                                     DeviceBin->getBufferStart(),
                                     DeviceBin->getBufferSize(), &Program));
      ASSERT_NE(Program, nullptr);
      ol_symbol_handle_t Symbol = nullptr;
      ASSERT_SUCCESS(
          olGetSymbol(Program, "foo", OL_SYMBOL_KIND_KERNEL, &Symbol));
      ASSERT_NE(Symbol, nullptr);
      ASSERT_SUCCESS(olDestroyProgram(Program));
    }
  });
}

// The same binary image can be used to create several programs. Each program
// is independent of the others.
TEST_P(olCreateProgramTest, SuccessSameBinaryTwice) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GT(DeviceBin->getBufferSize(), 0lu);

  ol_program_handle_t First = nullptr;
  ol_program_handle_t Second = nullptr;
  ASSERT_SUCCESS(olCreateProgram(Context, Device, DeviceBin->getBufferStart(),
                                 DeviceBin->getBufferSize(), &First));
  ASSERT_SUCCESS(olCreateProgram(Context, Device, DeviceBin->getBufferStart(),
                                 DeviceBin->getBufferSize(), &Second));
  ASSERT_NE(First, nullptr);
  ASSERT_NE(Second, nullptr);
  ASSERT_NE(First, Second);

  ASSERT_SUCCESS(olDestroyProgram(First));

  ol_symbol_handle_t Symbol = nullptr;
  ASSERT_SUCCESS(olGetSymbol(Second, "foo", OL_SYMBOL_KIND_KERNEL, &Symbol));
  ASSERT_SUCCESS(olDestroyProgram(Second));
}

// Programs created from different binary images can exist at the same time.
TEST_P(olCreateProgramTest, SuccessMultiplePrograms) {
  std::unique_ptr<llvm::MemoryBuffer> FooBin;
  std::unique_ptr<llvm::MemoryBuffer> GlobalBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, FooBin));
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("global", Device, GlobalBin));

  ol_program_handle_t Foo = nullptr;
  ol_program_handle_t Global = nullptr;
  ASSERT_SUCCESS(olCreateProgram(Context, Device, FooBin->getBufferStart(),
                                 FooBin->getBufferSize(), &Foo));
  ASSERT_SUCCESS(olCreateProgram(Context, Device, GlobalBin->getBufferStart(),
                                 GlobalBin->getBufferSize(), &Global));
  ASSERT_NE(Foo, Global);

  ol_symbol_handle_t Symbol = nullptr;
  ASSERT_SUCCESS(olGetSymbol(Foo, "foo", OL_SYMBOL_KIND_KERNEL, &Symbol));
  ASSERT_SUCCESS(
      olGetSymbol(Global, "global", OL_SYMBOL_KIND_GLOBAL_VARIABLE, &Symbol));

  ASSERT_SUCCESS(olDestroyProgram(Global));
  ASSERT_SUCCESS(olDestroyProgram(Foo));
}

// If `olCreateProgram` fails, `Program` is not written.
TEST_P(olCreateProgramTest, OutputUntouchedOnFailure) {
  const char InvalidBinary[] = "not an offload binary";
  auto *Sentinel = reinterpret_cast<ol_program_handle_t>(uintptr_t(0x1234));

  ol_program_handle_t Program = Sentinel;
  ASSERT_ERROR(OL_ERRC_INVALID_BINARY,
               olCreateProgram(Context, Device, InvalidBinary,
                               sizeof(InvalidBinary) - 1, &Program));
  ASSERT_EQ(Program, Sentinel);

  Program = Sentinel;
  ASSERT_ERROR(OL_ERRC_INVALID_BINARY,
               olCreateProgram(Context, Device, InvalidBinary, 0, &Program));
  ASSERT_EQ(Program, Sentinel);

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  Program = Sentinel;
  ASSERT_ERROR(OL_ERRC_INVALID_DEVICE,
               olCreateProgram(Context, Host, DeviceBin->getBufferStart(),
                               DeviceBin->getBufferSize(), &Program));
  ASSERT_EQ(Program, Sentinel);
}
