//===- SampleContextTrackerTest.cpp - Sample context tracker tests --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/IPO/SampleContextTracker.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::sampleprof;

namespace {

TEST(SampleContextTrackerTest, PromotionMovesContextSubtree) {
  FunctionId Caller("caller");
  FunctionId Callee("callee");
  FunctionId Leaf("leaf");
  LineLocation CallerCallsite(11, 0);
  LineLocation CalleeCallsite(22, 0);

  SampleContextFrameVector CalleeContext{{Caller, CallerCallsite},
                                         {Callee, CalleeCallsite}};
  SampleContextFrameVector LeafContext{{Caller, CallerCallsite},
                                       {Callee, CalleeCallsite},
                                       {Leaf, LineLocation(0, 0)}};

  SampleProfileMap Profiles;
  Profiles.create(SampleContext(CalleeContext)).addTotalSamples(1);
  Profiles.create(SampleContext(LeafContext)).addTotalSamples(1);
  SampleContextTracker Tracker(Profiles, nullptr);

  ContextTrieNode *CallerNode =
      Tracker.getRootContext().getChildContext(LineLocation(0, 0), Caller);
  ASSERT_NE(CallerNode, nullptr);
  ContextTrieNode *CalleeNode =
      CallerNode->getChildContext(CallerCallsite, Callee);
  ASSERT_NE(CalleeNode, nullptr);
  ContextTrieNode *LeafNode = CalleeNode->getChildContext(CalleeCallsite, Leaf);
  ASSERT_NE(LeafNode, nullptr);

  ASSERT_NE(Tracker.getBaseSamplesFor(Callee), nullptr);
  ContextTrieNode *PromotedCallee =
      Tracker.getRootContext().getChildContext(LineLocation(0, 0), Callee);
  ASSERT_NE(PromotedCallee, nullptr);
  ContextTrieNode *PromotedLeaf =
      PromotedCallee->getChildContext(CalleeCallsite, Leaf);
  ASSERT_NE(PromotedLeaf, nullptr);

  EXPECT_EQ(PromotedLeaf, LeafNode);
  EXPECT_EQ(PromotedLeaf->getParentContext(), PromotedCallee);
  EXPECT_EQ(
      Tracker.getContextNodeForProfile(PromotedLeaf->getFunctionSamples()),
      PromotedLeaf);
  EXPECT_EQ(CallerNode->getChildContext(CallerCallsite, Callee), nullptr);
}

} // namespace
