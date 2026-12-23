//===- LoaderEngineSPSCITest.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for LoaderEngine's SPS Controller Interface.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/sps/LoaderEngineSPSCI.h"
#include "orc-rt/bedrock/Session.h"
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

static Expected<Expected<void *>> spsCreate(Session &S) {
  std::future<Expected<Expected<void *>>> Result;
  SPSWrapperFunction<SPSExpected<SPSExecutorAddr>()>::call(
      DirectCaller(wrap(&S), orc_rt_ci_sps_LoaderEngine_create),
      waitFor(Result));
  return Result.get();
}

static std::optional<const void *> lookupInstance(Session &S) {
  auto Addrs = S.lookupInstanceSymbols(
      {{mangledCopy(SymbolNameSpec::c("orc_rt_LoaderEngine_Instance")),
        SymbolLookupFlags::RequiredSymbol}});
  return Addrs[0];
}

TEST(LoaderEngineSPSCIRegistrationTest, Registration) {
  SimpleSymbolTable CI;
  ASSERT_THAT_ERROR(sps::ci::addLoaderEngine(CI), Succeeded());

  EXPECT_TRUE(CI.count(SymbolNameSpec::c("orc_rt_ci_sps_LoaderEngine_create")));
}

TEST(LoaderEngineSPSCICreateTest, CreatePublishesInstanceSymbol) {
  // Check that create returns a non-null instance, and publishes that same
  // address as the instance symbol.
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);

  auto Instance = spsCreate(S);
  ASSERT_THAT_EXPECTED(Instance, Succeeded());
  ASSERT_THAT_EXPECTED(*Instance, HasValue(Ne(nullptr)));

  EXPECT_THAT(lookupInstance(S), Optional(Eq(**Instance)));
}

TEST(LoaderEngineSPSCICreateTest, SecondCreateFails) {
  // The instance symbol name is fixed, so only one LoaderEngine may be created
  // per Session. A second create should fail, leaving the first instance
  // published.
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);

  auto First = spsCreate(S);
  ASSERT_THAT_EXPECTED(First, Succeeded());
  ASSERT_THAT_EXPECTED(*First, Succeeded());

  auto Second = spsCreate(S);
  ASSERT_THAT_EXPECTED(Second, Succeeded());
  EXPECT_THAT_EXPECTED(*Second, Failed());

  EXPECT_THAT(lookupInstance(S), Optional(Eq(**First)));
}
