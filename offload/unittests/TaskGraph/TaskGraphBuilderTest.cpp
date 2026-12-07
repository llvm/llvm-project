//===-- TaskGraphBuilderTest.cpp - Tests for taskgraph construction -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for the two-pass construction of a taskgraph from the stream libomp
// sends, and for the check that the result is well formed.
//
//===----------------------------------------------------------------------===//

#include "TaskGraphTestSupport.h"

#include "TaskGraphBuilder.h"

#include "llvm/Support/Casting.h"

#include "gtest/gtest.h"

#include <vector>

using namespace llvm;
using namespace llvm::omp::target;
using namespace llvm::omp::target::unittest;

namespace {

TEST(TaskGraphStructure, LeavesAreCollectedInPreorder) {
  BuiltGraphTy Built(
      seq({target(1), par({enterData(2), seq({target(3), updateData(4)})}),
           irred({target(5), exitData(6)}, {{0, 1}})}));
  ASSERT_EQ(Built.whyMalformed(), nullptr);

  std::vector<int> Ids;
  for (const TaskGraphNode *Node : Built.graph().leaves())
    Ids.push_back(Built.idOf(Node));
  EXPECT_EQ(Ids, (std::vector<int>{1, 2, 3, 4, 5, 6}));
}

TEST(TaskGraphStructure, ChildrenKnowTheirPlace) {
  BuiltGraphTy Built(seq({target(1), par({target(2), target(3)}), target(4)}));
  ASSERT_EQ(Built.whyMalformed(), nullptr);

  const auto *Root = dyn_cast<TaskGraphSeqRegion>(Built.graph().getRoot());
  ASSERT_NE(Root, nullptr);
  EXPECT_EQ(Root->Parent, nullptr);
  ASSERT_EQ(Root->children().size(), 3u);
  for (uint32_t I = 0; I < 3; ++I) {
    EXPECT_EQ(Root->children()[I]->Parent, Root);
    EXPECT_EQ(Root->children()[I]->ChildIndex, I);
  }

  // A region that has been filled hands the cursor back to its parent, so the
  // leaf that follows it lands in the parent rather than in the region.
  const auto *Par = dyn_cast<TaskGraphParRegion>(Root->children()[1]);
  ASSERT_NE(Par, nullptr);
  ASSERT_EQ(Par->children().size(), 2u);
  EXPECT_EQ(Built.idOf(cast<TaskGraphNode>(Par->children()[1])), 3);
  EXPECT_EQ(Built.idOf(cast<TaskGraphNode>(Root->children()[2])), 4);
}

TEST(TaskGraphStructure, MalformedGraphHasNoLeaves) {
  BuiltGraphTy Built(irred({target(1), target(2)}, {{0, 1}, {1, 0}}));
  EXPECT_NE(Built.whyMalformed(), nullptr);
  EXPECT_TRUE(Built.graph().leaves().empty());
}

TEST(TaskGraphStructure, WellFormedGraphIsAccepted) {
  BuiltGraphTy Built(seq(
      {target(1), irred({target(2), target(3), target(4)}, {{0, 1}, {0, 2}})}));
  EXPECT_EQ(Built.whyMalformed(), nullptr);
}

TEST(TaskGraphStructure, MalformedGraphIsRejected) {
  // libomptarget checks these once so that no backend has to, which is what
  // keeps a backend from silently dropping a dependence it cannot place.
  for (const SpecTy &Spec :
       {irred({target(1), target(2)}, {{0, 1}, {1, 0}}),
        irred({target(1), target(2), target(3)}, {{0, 1}, {1, 2}, {2, 0}}),
        irred({target(1), target(2)}, {{0, 2}}),
        irred({target(1), target(2)}, {{-1, 1}})}) {
    BuiltGraphTy Built(Spec);
    EXPECT_NE(Built.whyMalformed(), nullptr);
  }
}

} // namespace
