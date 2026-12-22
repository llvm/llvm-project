//===---------------- SimpleExecutorMemoryManagerTest.cpp -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/TargetProcess/SimpleExecutorMemoryManager.h"
#include "llvm/Config/llvm-config.h" // for LLVM_ENABLE_THREADS
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <limits>

#if LLVM_ENABLE_THREADS
#include <chrono>
#include <future>
#include <optional>
#include <thread>
#endif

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

CWrapperFunctionBuffer failWrapper(const char *ArgData, size_t ArgSize) {
  return WrapperFunction<SPSError()>::handle(
             ArgData, ArgSize,
             []() -> Error {
               return make_error<StringError>("finalize action failed",
                                              inconvertibleErrorCode());
             })
      .release();
}

#if LLVM_ENABLE_THREADS
// Context for blockingWrapper.
struct BlockingActionContext {
  std::promise<void> Running;
  std::future<void> Continue;
};

// Signals that the action is running, then waits for the test to allow it to
// continue. Fails (rather than hanging) if the test doesn't do so in time.
CWrapperFunctionBuffer blockingWrapper(const char *ArgData, size_t ArgSize) {
  return WrapperFunction<SPSError(SPSExecutorAddr)>::handle(
             ArgData, ArgSize,
             [](ExecutorAddr A) -> Error {
               auto &Ctx = *A.toPtr<BlockingActionContext *>();
               Ctx.Running.set_value();
               if (Ctx.Continue.wait_for(std::chrono::seconds(10)) !=
                   std::future_status::ready)
                 return make_error<StringError>(
                     "timed out waiting for test to continue",
                     inconvertibleErrorCode());
               return Error::success();
             })
      .release();
}
#endif // LLVM_ENABLE_THREADS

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

TEST(SimpleExecutorMemoryManagerTest, InitializeOverlappingRegionFails) {
  // Check that initializing a region that overlaps an existing region fails
  // before writing to memory or running finalize actions.
  SimpleExecutorMemoryManager MemMgr;

  constexpr unsigned AllocSize = 16384;
  auto Mem = MemMgr.reserve(AllocSize);
  EXPECT_THAT_ERROR(Mem.takeError(), Succeeded());

  std::string Content(AllocSize / 2, 'x');

  tpctypes::FinalizeRequest FR1;
  FR1.Segments.push_back(
      tpctypes::SegFinalizeRequest{MemProt::Read | MemProt::Write,
                                   *Mem,
                                   AllocSize / 2,
                                   {Content.data(), Content.size()}});
  EXPECT_THAT_EXPECTED(MemMgr.initialize(FR1), Succeeded());

  // FR2 overlaps the second half of FR1, and would zero-fill it.
  int InitializeCounter = 0;
  tpctypes::FinalizeRequest FR2;
  FR2.Segments.push_back(
      tpctypes::SegFinalizeRequest{MemProt::Read | MemProt::Write,
                                   *Mem + ExecutorAddrDiff(AllocSize / 4),
                                   AllocSize / 2,
                                   {}});
  FR2.Actions.push_back(
      {/* Finalize: */
       cantFail(WrapperFunctionCall::Create<SPSArgList<SPSExecutorAddr>>(
           ExecutorAddr::fromPtr(incrementWrapper),
           ExecutorAddr::fromPtr(&InitializeCounter))),
       /*  Deallocate: */
       {}});
  EXPECT_THAT_EXPECTED(MemMgr.initialize(FR2), Failed());

  EXPECT_EQ(InitializeCounter, 0);
  EXPECT_EQ(memcmp(Mem->toPtr<const char *>(), Content.data(), Content.size()),
            0)
      << "FR1's memory was modified";

  EXPECT_THAT_ERROR(MemMgr.release({*Mem}), Succeeded());
}

#if LLVM_ENABLE_THREADS
TEST(SimpleExecutorMemoryManagerTest, InitializeClaimsRegion) {
  // Check that a region is claimed for the duration of an initialize call:
  // while one thread's initialize call is running finalize actions, another
  // thread can't initialize an overlapping region.
  SimpleExecutorMemoryManager MemMgr;

  constexpr unsigned AllocSize = 16384;
  auto Mem = MemMgr.reserve(AllocSize);
  EXPECT_THAT_ERROR(Mem.takeError(), Succeeded());

  std::promise<void> ContinueP;
  BlockingActionContext Ctx{{}, ContinueP.get_future()};
  auto Running = Ctx.Running.get_future();

  tpctypes::FinalizeRequest FR1;
  FR1.Segments.push_back(tpctypes::SegFinalizeRequest{
      MemProt::Read | MemProt::Write, *Mem, AllocSize / 2, {}});
  FR1.Actions.push_back(
      {/* Finalize: */
       cantFail(WrapperFunctionCall::Create<SPSArgList<SPSExecutorAddr>>(
           ExecutorAddr::fromPtr(blockingWrapper),
           ExecutorAddr::fromPtr(&Ctx))),
       /*  Deallocate: */
       {}});

  std::optional<Expected<ExecutorAddr>> FR1Result;
  std::thread InitThread([&]() { FR1Result.emplace(MemMgr.initialize(FR1)); });

  if (Running.wait_for(std::chrono::seconds(10)) ==
      std::future_status::ready) {
    tpctypes::FinalizeRequest FR2;
    FR2.Segments.push_back(tpctypes::SegFinalizeRequest{
        MemProt::Read | MemProt::Write,
        *Mem + ExecutorAddrDiff(AllocSize / 4),
        AllocSize / 2,
        {}});
    EXPECT_THAT_EXPECTED(MemMgr.initialize(FR2), Failed());
  } else
    ADD_FAILURE() << "finalize action did not start";

  ContinueP.set_value();
  InitThread.join();

  EXPECT_THAT_EXPECTED(std::move(*FR1Result), Succeeded());
  EXPECT_THAT_ERROR(MemMgr.release({*Mem}), Succeeded());
}
#endif // LLVM_ENABLE_THREADS

TEST(SimpleExecutorMemoryManagerTest, FailedInitializeReleasesClaim) {
  // Check that if initialize fails after claiming a region, the claim is
  // released and the region's range can be initialized again.
  SimpleExecutorMemoryManager MemMgr;

  constexpr unsigned AllocSize = 16384;
  auto Mem = MemMgr.reserve(AllocSize);
  EXPECT_THAT_ERROR(Mem.takeError(), Succeeded());

  tpctypes::FinalizeRequest FR1;
  FR1.Segments.push_back(tpctypes::SegFinalizeRequest{
      MemProt::Read | MemProt::Write, *Mem, AllocSize / 2, {}});
  FR1.Actions.push_back(
      {/* Finalize: */
       cantFail(WrapperFunctionCall::Create<SPSArgList<>>(
           ExecutorAddr::fromPtr(failWrapper))),
       /*  Deallocate: */
       {}});
  EXPECT_THAT_EXPECTED(MemMgr.initialize(FR1), Failed());

  tpctypes::FinalizeRequest FR2;
  FR2.Segments.push_back(tpctypes::SegFinalizeRequest{
      MemProt::Read | MemProt::Write, *Mem, AllocSize / 2, {}});
  EXPECT_THAT_EXPECTED(MemMgr.initialize(FR2), Succeeded());

  EXPECT_THAT_ERROR(MemMgr.release({*Mem}), Succeeded());
}

} // namespace
