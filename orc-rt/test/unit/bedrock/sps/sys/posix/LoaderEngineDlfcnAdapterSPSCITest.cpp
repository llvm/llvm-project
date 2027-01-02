//===- LoaderEngineDlfcnAdapterSPSCITest.cpp ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for LoaderEngineDlfcnAdapter's SPS Controller Interface.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/sps/sys/posix/LoaderEngineDlfcnAdapterSPSCI.h"
#include "orc-rt-c/bedrock/sys/posix/DlfcnLoaderAdapter.h"
#include "orc-rt/bedrock/Session.h"
#include "orc-rt/bedrock/sps/LoaderEngineSPSCI.h"
#include "orc-rt/support/Mangling.h"
#include "orc-rt/support/sps/SPSWrapperFunction.h"

#include "BedrockTestUtils.h"
#include "CommonTestUtils.h"
#include "DirectCaller.h"
#include "ErrorMatchers.h"
#include "gtest/gtest.h"

using namespace orc_rt;
using namespace orc_rt::test;

using ::testing::Eq;
using ::testing::Ne;
using ::testing::Optional;

static Expected<Expected<void *>> spsCreateLoaderEngine(Session &S) {
  std::future<Expected<Expected<void *>>> Result;
  SPSWrapperFunction<SPSExpected<SPSExecutorAddr>()>::call(
      DirectCaller(wrap(&S), orc_rt_ci_sps_LoaderEngine_create),
      waitFor(Result));
  return Result.get();
}

static Expected<Error> spsEnable(Session &S, void *LE) {
  std::future<Expected<Error>> Result;
  SPSWrapperFunction<SPSError(SPSExecutorAddr)>::call(
      DirectCaller(wrap(&S),
                   orc_rt_ci_sps_sys_posix_LoaderEngineDlfcnAdapter_enable),
      waitFor(Result), LE);
  return Result.get();
}

static std::optional<const void *> lookupAdapterInstance(Session &S) {
  auto Addrs = S.lookupInstanceSymbols(
      {{mangledCopy(SymbolNameSpec::c("orc_rt_DlfcnLoaderAdapter_Instance")),
        SymbolLookupFlags::RequiredSymbol}});
  return Addrs[0];
}

TEST(LoaderEngineDlfcnAdapterSPSCIRegistrationTest, Registration) {
  SimpleSymbolTable CI;
  ASSERT_THAT_ERROR(sps::ci::addLoaderEngineDlfcnAdapter(CI), Succeeded());

  EXPECT_TRUE(CI.count(SymbolNameSpec::c(
      "orc_rt_ci_sps_sys_posix_LoaderEngineDlfcnAdapter_enable")));
}

TEST(LoaderEngineDlfcnAdapterSPSCIEnableTest, EnablePublishesInstanceSymbol) {
  // Check that enable publishes a usable adapter as the session's
  // DlfcnLoaderAdapter instance symbol: JIT'd code passes that address
  // through the C API, so calls through it must reach the adapter.
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);

  auto LE = spsCreateLoaderEngine(S);
  ASSERT_THAT_EXPECTED(LE, Succeeded());
  ASSERT_THAT_EXPECTED(*LE, HasValue(Ne(nullptr)));

  auto EnableResult = spsEnable(S, **LE);
  ASSERT_THAT_EXPECTED(EnableResult, Succeeded());
  ASSERT_THAT_ERROR(std::move(*EnableResult), Succeeded());

  auto Instance = lookupAdapterInstance(S);
  ASSERT_THAT(Instance, Optional(Ne(nullptr)));

  // No LoaderEngine image has this path, so dlopen should fail, and report
  // the failure through dlerror.
  auto *Ref = reinterpret_cast<orc_rt_DlfcnLoaderAdapterRef>(
      const_cast<void *>(*Instance));
  EXPECT_EQ(orc_rt_DlfcnLoaderAdapter_dlopen(Ref, "lib-doesn't-exist.so", 0),
            nullptr);
  EXPECT_NE(orc_rt_DlfcnLoaderAdapter_dlerror(Ref), nullptr);
}

TEST(LoaderEngineDlfcnAdapterSPSCIEnableTest, SecondEnableFails) {
  // The instance symbol name is fixed, so only one dlfcn adapter may be
  // enabled per Session. A second enable should fail, leaving the first
  // adapter published.
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);

  auto LE = spsCreateLoaderEngine(S);
  ASSERT_THAT_EXPECTED(LE, Succeeded());
  ASSERT_THAT_EXPECTED(*LE, Succeeded());

  auto First = spsEnable(S, **LE);
  ASSERT_THAT_EXPECTED(First, Succeeded());
  ASSERT_THAT_ERROR(std::move(*First), Succeeded());
  auto FirstInstance = lookupAdapterInstance(S);
  ASSERT_THAT(FirstInstance, Optional(Ne(nullptr)));

  auto Second = spsEnable(S, **LE);
  ASSERT_THAT_EXPECTED(Second, Succeeded());
  EXPECT_THAT_ERROR(std::move(*Second), Failed());

  EXPECT_THAT(lookupAdapterInstance(S), Optional(Eq(*FirstInstance)));
}
