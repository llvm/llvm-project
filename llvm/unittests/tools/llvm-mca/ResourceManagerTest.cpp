//===- ResourceManagerTest.cpp - MCA resource allocation tests -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/MCA/HardwareUnits/ResourceManager.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::mca;

namespace {

TEST(ResourceManagerTest, OverlappingGroups) {
  const unsigned G01[] = {1, 2};
  const unsigned G12[] = {2, 3};
  const unsigned G23[] = {3, 4};
  const unsigned G123[] = {2, 3, 4};
  const unsigned G13[] = {2, 4};
  MCProcResourceDesc Resources[] = {
      {"Invalid", 0, 0, -1, nullptr}, {"M0", 1, 0, -1, nullptr},
      {"M1", 1, 0, -1, nullptr},      {"M2", 1, 0, -1, nullptr},
      {"M3", 1, 0, -1, nullptr},      {"G01", 2, 0, -1, G01},
      {"G12", 2, 0, -1, G12},         {"G23", 2, 0, -1, G23},
      {"G123", 3, 0, -1, G123},       {"G13", 2, 0, -1, G13}};
  MCSchedClassDesc SC = {};
  MCSchedModel SM = {};
  SM.ProcResourceTable = Resources;
  SM.NumProcResourceKinds = std::size(Resources);
  SM.SchedClassTable = &SC;
  uint64_t Masks[std::size(Resources)];
  computeProcResourceMasks(SM, Masks);

  // In #224248, choosing M1, M2 and M3 leaves no unit for G123.
  // With G13 instead, even issuing the most constrained groups first can
  // fail. In both cases G01 must use M0.
  for (unsigned Last : {8u, 9u}) {
    SCOPED_TRACE(Resources[Last].Name);
    ResourceManager RM(SM, 1.0f);
    InstrDesc D{};
    D.HasPartiallyOverlappingGroups = true;
    // InstrBuilder counts the two contained groups G12 and G23 in G123.
    for (unsigned I : {5u, 6u, 7u, Last})
      D.Resources.emplace_back(
          Masks[I], ResourceUsage(CycleSegment(0, 1), I == 8 ? 3 : 1));

    ASSERT_EQ(0u, RM.checkAvailability(D));
    SmallVector<ResourceManager::ResourceWithCycles> Pipes;
    RM.issueInstruction(D, Pipes);
    EXPECT_EQ(4u, Pipes.size());
    EXPECT_EQ(0u, RM.getAvailableProcResUnits());
    EXPECT_NE(0u, RM.checkAvailability(D));

    SmallVector<ResourceRef> Freed;
    RM.cycleEvent(Freed);
    EXPECT_EQ(4u, Freed.size());
    EXPECT_EQ(0u, RM.checkAvailability(D));

    // A fixed use of M0 cannot be moved to accommodate a group.
    D.Resources.insert(D.Resources.begin(),
                       {Masks[1], ResourceUsage(CycleSegment(0, 1))});
    EXPECT_NE(0u, RM.checkAvailability(D));
    EXPECT_EQ(RM.getProcResUnitMask(), RM.getAvailableProcResUnits());

    // A second M1 unit allows the fixed use and all four groups to issue.
    Resources[2].NumUnits = 2;
    ResourceManager Wider(SM, 1.0f);
    ASSERT_EQ(0u, Wider.checkAvailability(D));
    Pipes.clear();
    Wider.issueInstruction(D, Pipes);
    EXPECT_EQ(5u, Pipes.size());
    EXPECT_EQ(0u, Wider.getAvailableProcResUnits());
    Resources[2].NumUnits = 1;
  }
}

} // namespace
