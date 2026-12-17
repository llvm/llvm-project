//===- ScheduleDAGTest.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/ScheduleDAG.h"
#include "gtest/gtest.h"
#include <vector>

using namespace llvm;

namespace {

/// Returns the predecessor edge of \p SU that overlaps \p D.
const SDep &findPred(const SUnit &SU, const SDep &D) {
  const SDep *Found = find_if(
      SU.Preds, [&](const SDep &PredDep) { return PredDep.overlaps(D); });
  EXPECT_NE(Found, SU.Preds.end());
  return *Found;
}

// SUnit::addPred and removePred behave the same on a long predecessor list as
// on a short one.
TEST(SUnitTest, ManyPreds) {
  const unsigned NumPreds = 100;
  std::vector<SUnit> Sources;
  Sources.reserve(NumPreds);
  for (unsigned I = 0; I != NumPreds; ++I)
    Sources.emplace_back(static_cast<MachineInstr *>(nullptr), I);
  SUnit SU(static_cast<MachineInstr *>(nullptr), NumPreds);

  for (SUnit &Source : Sources)
    EXPECT_TRUE(SU.addPred(SDep(&Source, SDep::Artificial)));
  EXPECT_EQ(SU.Preds.size(), NumPreds);

  // Edges that are there already are not added again, and neither are weak
  // edges that are not required.
  for (SUnit &Source : Sources) {
    EXPECT_FALSE(SU.addPred(SDep(&Source, SDep::Artificial)));
    EXPECT_FALSE(SU.addPred(SDep(&Source, SDep::Weak), /*Required=*/false));
  }
  EXPECT_EQ(SU.Preds.size(), NumPreds);

  // Another kind of edge from the same sunit is added.
  EXPECT_TRUE(SU.addPred(SDep(&Sources[0], SDep::Barrier)));
  EXPECT_EQ(SU.Preds.size(), NumPreds + 1);

  // A larger latency extends the edge that is there.
  SDep Slow(&Sources[1], SDep::Artificial);
  Slow.setLatency(3);
  EXPECT_FALSE(SU.addPred(Slow));
  EXPECT_EQ(findPred(SU, Slow).getLatency(), 3u);
  EXPECT_EQ(Sources[1].Succs.front().getLatency(), 3u);

  // A removed edge can be added again.
  SU.removePred(SDep(&Sources[2], SDep::Artificial));
  EXPECT_FALSE(SU.isPred(&Sources[2]));
  EXPECT_TRUE(SU.addPred(SDep(&Sources[2], SDep::Artificial)));
  EXPECT_TRUE(SU.isPred(&Sources[2]));

  // Removing one of two edges from an sunit leaves the other in place.
  SU.removePred(SDep(&Sources[0], SDep::Barrier));
  EXPECT_FALSE(SU.addPred(SDep(&Sources[0], SDep::Artificial)));
  EXPECT_EQ(SU.Preds.size(), NumPreds);
}

} // end anonymous namespace
