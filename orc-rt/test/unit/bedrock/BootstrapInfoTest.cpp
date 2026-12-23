//===- BootstrapInfoTest.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for orc-rt's BootstrapInfo.h APIs.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/BootstrapInfo.h"
#include "orc-rt/bedrock/Session.h"
#include "orc-rt/support/move_only_function.h"
#include "gtest/gtest.h"

#include "BedrockTestUtils.h"
#include "CommonTestUtils.h"
#include "ErrorMatchers.h"

using namespace orc_rt;
using namespace orc_rt::test;

using ::testing::HasSubstr;

TEST(BootstrapInfoTest, ExplicitConstruction) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  BootstrapInfo BI(S);
  EXPECT_EQ(&BI.session(), &S);
  EXPECT_TRUE(BI.symbols().empty());
  EXPECT_TRUE(BI.values().empty());
}

TEST(BootstrapInfoTest, ExplicitConstructionWithSymbolsAndValues) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  int X = 0;
  SimpleSymbolTable Symbols;
  std::pair<SymbolNameSpec, void *> Syms[] = {
      {SymbolNameSpec::linker("orc_rt_X"), &X}};
  EXPECT_THAT_ERROR(Symbols.addUnique(Syms), Succeeded());

  BootstrapInfo::ValueMap Values;
  Values["key"] = "value";

  BootstrapInfo BI(S, std::move(Symbols), std::move(Values));
  EXPECT_EQ(BI.symbols().size(), 1U);
  EXPECT_TRUE(BI.symbols().count(SymbolNameSpec::linker("orc_rt_X")));
  EXPECT_EQ(BI.symbols().at(SymbolNameSpec::linker("orc_rt_X")), &X);
  EXPECT_EQ(BI.values().size(), 1U);
  EXPECT_EQ(BI.values().at("key"), "value");
}

TEST(BootstrapInfoTest, ProcessInfoDelegates) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  BootstrapInfo BI(S);
  EXPECT_EQ(&BI.processInfo(), &S.processInfo());
}

TEST(BootstrapInfoTest, CreateDefaultSucceeds) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  auto BI = BootstrapInfo::CreateDefault(S);
  ASSERT_THAT_EXPECTED(BI, Succeeded());
  EXPECT_EQ(&BI->session(), &S);
}

TEST(BootstrapInfoTest, CreateDefaultContainsSessionSymbol) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  auto BI = BootstrapInfo::CreateDefault(S);
  ASSERT_THAT_EXPECTED(BI, Succeeded());
  auto SessionName = SymbolNameSpec::c("orc_rt_Session_Instance");
  ASSERT_TRUE(BI->symbols().count(SessionName));
  EXPECT_EQ(BI->symbols().at(SessionName), static_cast<const void *>(&S));
}

TEST(BootstrapInfoTest, CreateDefaultContainsSPSCISymbols) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  auto BI = BootstrapInfo::CreateDefault(S);
  ASSERT_THAT_EXPECTED(BI, Succeeded());
  // The default addAll should have registered SPS CI symbols.
  EXPECT_TRUE(BI->symbols().count(
      SymbolNameSpec::c("orc_rt_ci_sps_SimpleNativeMemoryMap_reserve")));
}

TEST(BootstrapInfoTest, CreateDefaultContainsSessionSPSCISymbols) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  auto BI = BootstrapInfo::CreateDefault(S);
  ASSERT_THAT_EXPECTED(BI, Succeeded());
  EXPECT_TRUE(BI->symbols().count(
      SymbolNameSpec::c("orc_rt_ci_sps_Session_lookupInstanceSymbols")));
}

TEST(BootstrapInfoTest, CreateDefaultWithNoSymbolsBuilder) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  auto BI = BootstrapInfo::CreateDefault(S, /*AddInitialSymbols=*/{},
                                         /*AddInitialValues=*/{});
  ASSERT_THAT_EXPECTED(BI, Succeeded());
  // Should still contain the session symbol (added unconditionally).
  ASSERT_TRUE(
      BI->symbols().count(SymbolNameSpec::c("orc_rt_Session_Instance")));
  // But no SPS CI symbols.
  EXPECT_FALSE(BI->symbols().count(
      SymbolNameSpec::c("orc_rt_ci_sps_SimpleNativeMemoryMap_reserve")));
}

TEST(BootstrapInfoTest, CreateDefaultWithCustomValuesBuilder) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  auto BI = BootstrapInfo::CreateDefault(
      S, sps::ci::addAll, [](BootstrapInfo::ValueMap &Values) -> Error {
        Values["test_key"] = "test_value";
        return Error::success();
      });
  ASSERT_THAT_EXPECTED(BI, Succeeded());
  EXPECT_EQ(BI->values().at("test_key"), "test_value");
}

TEST(BootstrapInfoTest, CreateDefaultSymbolsBuilderError) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  auto BI = BootstrapInfo::CreateDefault(S, [](SimpleSymbolTable &) -> Error {
    return make_error<StringError>("symbols builder failed");
  });
  EXPECT_THAT_EXPECTED(BI,
                       FailedWithMessage(HasSubstr("symbols builder failed")));
}

TEST(BootstrapInfoTest, CreateDefaultValuesBuilderError) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  auto BI = BootstrapInfo::CreateDefault(
      S, sps::ci::addAll, [](BootstrapInfo::ValueMap &) -> Error {
        return make_error<StringError>("values builder failed");
      });
  EXPECT_THAT_EXPECTED(BI,
                       FailedWithMessage(HasSubstr("values builder failed")));
}

TEST(BootstrapInfoTest, MutableSymbolsAndValues) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  BootstrapInfo BI(S);

  int X = 0;
  std::pair<SymbolNameSpec, void *> Syms[] = {
      {SymbolNameSpec::linker("orc_rt_X"), &X}};
  EXPECT_THAT_ERROR(BI.symbols().addUnique(Syms), Succeeded());
  BI.values()["key"] = "value";

  EXPECT_EQ(BI.symbols().size(), 1U);
  EXPECT_EQ(BI.values().size(), 1U);
}

TEST(BootstrapInfoTest, CreateDefaultContainsSubtargetFeatures) {
  Session S(mockExecutorProcessInfo(), noDispatch(), noErrors);
  auto BI = BootstrapInfo::CreateDefault(S);
  ASSERT_THAT_EXPECTED(BI, Succeeded());
  ASSERT_TRUE(BI->values().count("orc-rt.Executor.SubtargetFeatures"));
  EXPECT_EQ(BI->values().at("orc-rt.Executor.SubtargetFeatures"),
            S.processInfo().targetCPUFeatures());
}
