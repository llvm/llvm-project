//===---------------- SimpleExecutorMemoryManagerTest.cpp -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/TargetProcess/SimpleExecutorMemoryManager.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <limits>

using namespace llvm;
using namespace llvm::orc;
using namespace llvm::orc::shared;
using namespace llvm::orc::rt_bootstrap;

namespace {

CWrapperFunctionBuffer incrementWrapper(const char *ArgData, size_t ArgSize) {
  return WrapperFunction<SPSError(SPSExecutorAddr)>::handle(
             ArgData, ArgSize,
             [](ExecutorAddr A) -> Error {
               *A.toPtr<int *>() += 1;
               return Error::success();
             })
      .release();
}

TEST(SimpleExecutorMemoryManagerTest, AllocFinalizeFree) {
  SimpleExecutorMemoryManager MemMgr;

  constexpr unsigned AllocSize = 16384;
  auto Mem = MemMgr.reserve(AllocSize);
  EXPECT_THAT_ERROR(Mem.takeError(), Succeeded());

  std::string HW = "Hello, world!";

  int InitializeCounter = 0;
  int DeallocateCounter = 0;

  tpctypes::FinalizeRequest FR;
  FR.Segments.push_back(
      tpctypes::SegFinalizeRequest{MemProt::Read | MemProt::Write,
                                   *Mem,
                                   AllocSize,
                                   {HW.data(), HW.size() + 1}});
  FR.Actions.push_back(
      {/* Finalize: */
       cantFail(WrapperFunctionCall::Create<SPSArgList<SPSExecutorAddr>>(
           ExecutorAddr::fromPtr(incrementWrapper),
           ExecutorAddr::fromPtr(&InitializeCounter))),
       /*  Deallocate: */
       cantFail(WrapperFunctionCall::Create<SPSArgList<SPSExecutorAddr>>(
           ExecutorAddr::fromPtr(incrementWrapper),
           ExecutorAddr::fromPtr(&DeallocateCounter)))});

  EXPECT_EQ(InitializeCounter, 0);
  EXPECT_EQ(DeallocateCounter, 0);

  auto InitializeErr = MemMgr.initialize(FR);
  EXPECT_THAT_EXPECTED(std::move(InitializeErr), Succeeded());

  EXPECT_EQ(InitializeCounter, 1);
  EXPECT_EQ(DeallocateCounter, 0);

  EXPECT_EQ(HW, std::string(Mem->toPtr<const char *>()));

  auto ReleaseErr = MemMgr.release({*Mem});
  EXPECT_THAT_ERROR(std::move(ReleaseErr), Succeeded());

  EXPECT_EQ(InitializeCounter, 1);
  EXPECT_EQ(DeallocateCounter, 1);
}

TEST(SimpleExecutorMemoryManagerTest, InitializeEmptyRegionFails) {
  // Check that initializing an empty region fails, and in particular that an
  // empty region at the start of an existing region doesn't replace it.
  SimpleExecutorMemoryManager MemMgr;

  constexpr unsigned AllocSize = 16384;
  auto Mem = MemMgr.reserve(AllocSize);
  EXPECT_THAT_ERROR(Mem.takeError(), Succeeded());

  int DeallocateCounter = 0;

  tpctypes::FinalizeRequest FR1;
  FR1.Segments.push_back(tpctypes::SegFinalizeRequest{
      MemProt::Read | MemProt::Write, *Mem, AllocSize / 2, {}});
  FR1.Actions.push_back(
      {/* Finalize: */
       {},
       /*  Deallocate: */
       cantFail(WrapperFunctionCall::Create<SPSArgList<SPSExecutorAddr>>(
           ExecutorAddr::fromPtr(incrementWrapper),
           ExecutorAddr::fromPtr(&DeallocateCounter)))});
  EXPECT_THAT_EXPECTED(MemMgr.initialize(FR1), Succeeded());

  tpctypes::FinalizeRequest FR2;
  FR2.Segments.push_back(tpctypes::SegFinalizeRequest{
      MemProt::Read | MemProt::Write, *Mem, 0, {}});
  EXPECT_THAT_EXPECTED(MemMgr.initialize(FR2), Failed());

  // FR1's deallocation action should still run on release.
  EXPECT_THAT_ERROR(MemMgr.release({*Mem}), Succeeded());
  EXPECT_EQ(DeallocateCounter, 1);
}

} // namespace
