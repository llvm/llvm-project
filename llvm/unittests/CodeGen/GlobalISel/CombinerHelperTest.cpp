//===- CombinerHelperTest.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/GlobalISel/CombinerHelper.h"
#include "GISelMITest.h"

TEST_F(AArch64GISelMITest, CombineExtendingLoadBeforeSplitting) {
  setUp();
  if (!TM)
    GTEST_SKIP();

  DefineLegalizerInfo(ExtLoad, {
    getActionDefinitionsBuilder(G_ZEXTLOAD).lowerIf([](const LegalityQuery &Q) {
      if (Q.MMODescrs.size() != 1)
        return false;
      const auto &Mem = Q.MMODescrs.front();
      return Mem.MemoryTy == LLT::scalar(24) && Mem.AlignInBits == 8 &&
             Mem.Ordering == AtomicOrdering::NotAtomic &&
             Mem.FailureOrdering == AtomicOrdering::NotAtomic;
    });
  });
  ExtLoadInfo LI(MF->getSubtarget());
  const LLT S24 = LLT::scalar(24);
  const LLT S32 = LLT::scalar(32);
  auto Ptr = B.buildIntToPtr(LLT::pointer(0, 64), Copies[0]);
  auto *MMO = MF->getMachineMemOperand(
      MachinePointerInfo(),
      MachineMemOperand::MOLoad | MachineMemOperand::MOVolatile, S24, Align(1));
  auto Load = B.buildLoad(S24, Ptr, *MMO);
  auto Ext = B.buildZExt(S32, Load);
  B.buildCopy(Copies[1], B.buildAnyExt(LLT::scalar(64), Ext));

  GISelObserverWrapper Observer;
  CombinerHelper Helper(Observer, B, /*IsPreLegalize=*/true, nullptr, nullptr,
                        &LI);
  CombinerHelper NoLIHelper(Observer, B, /*IsPreLegalize=*/true);
  CombinerHelper PostLegalizeHelper(Observer, B, /*IsPreLegalize=*/false,
                                    nullptr, nullptr, &LI);
  PreferredTuple MatchInfo;
  EXPECT_FALSE(NoLIHelper.matchCombineExtendingLoads(*Load, MatchInfo));
  EXPECT_FALSE(PostLegalizeHelper.matchCombineExtendingLoads(*Load, MatchInfo));
  ASSERT_TRUE(Helper.matchCombineExtendingLoads(*Load, MatchInfo));
  Register ExtReg = Ext.getReg(0);
  Helper.applyCombineExtendingLoads(*Load, MatchInfo);
  auto *ExtLoad = MRI->getVRegDef(ExtReg);
  ASSERT_EQ(ExtLoad->getOpcode(), TargetOpcode::G_ZEXTLOAD);
  EXPECT_EQ(MRI->getType(ExtLoad->getOperand(0).getReg()), S32);
  ASSERT_EQ(ExtLoad->memoperands().size(), 1u);
  EXPECT_EQ(ExtLoad->memoperands().front(), MMO);
}

TEST_F(AArch64GISelMITest, RejectNonByteSizedExtendingLoad) {
  setUp();
  if (!TM)
    GTEST_SKIP();

  DefineLegalizerInfo(ExtLoad, {
    getActionDefinitionsBuilder({G_ZEXTLOAD, G_SEXTLOAD}).lower();
  });
  ExtLoadInfo LI(MF->getSubtarget());
  const LLT S20 = LLT::scalar(20);
  auto Ptr = B.buildIntToPtr(LLT::pointer(0, 64), Copies[0]);
  auto *MMO = MF->getMachineMemOperand(
      MachinePointerInfo(), MachineMemOperand::MOLoad, S20, Align(1));
  auto Load = B.buildLoad(S20, Ptr, *MMO);
  auto Ext = B.buildZExt(LLT::scalar(32), Load);
  B.buildCopy(Copies[1], B.buildAnyExt(LLT::scalar(64), Ext));

  GISelObserverWrapper Observer;
  CombinerHelper Helper(Observer, B, /*IsPreLegalize=*/true, nullptr, nullptr,
                        &LI);
  PreferredTuple MatchInfo;
  EXPECT_FALSE(Helper.matchCombineExtendingLoads(*Load, MatchInfo));
}
