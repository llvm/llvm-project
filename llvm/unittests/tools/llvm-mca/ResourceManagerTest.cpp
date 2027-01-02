//===- ResourceManagerTest.cpp - Tests for MCA processor resource masks ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/MCA/HardwareUnits/ResourceManager.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/MC/MCSchedule.h"
#include "llvm/MCA/Instruction.h"
#include "llvm/MCA/Support.h"
#include "gtest/gtest.h"
#include <set>
#include <string>

using namespace llvm;
using namespace mca;

namespace {

// A synthetic scheduling model with more than 64 processor resources:
//  - ProcResource 0 is the InvalidUnit.
//  - ProcResources [1, NumUnits] are resource units with a single unit each.
//  - ProcResource NumUnits + 1 is a group of the last four resource units.
//
// Resource units are assigned bits [0, NumUnits - 1] of the processor resource
// masks, and the group is assigned bit NumUnits. Therefore, the last resource
// units, as well as the group, are identified by bits that don't fit in 64
// bits.
class MCAResourceManagerTest : public ::testing::Test {
protected:
  static constexpr unsigned NumUnits = 70;
  static constexpr unsigned NumGroupUnits = 4;
  static constexpr unsigned GroupID = NumUnits + 1;

  std::vector<std::string> Names;
  std::vector<MCProcResourceDesc> ProcResources;
  unsigned GroupSubUnits[NumGroupUnits];
  MCSchedClassDesc SchedClass = {};
  MCSchedModel SM = MCSchedModel::Default;

  void SetUp() override {
    Names.emplace_back("InvalidUnit");
    for (unsigned I = 0; I < NumUnits; ++I)
      Names.emplace_back("P" + std::to_string(I));
    Names.emplace_back("PGroup");

    ProcResources.push_back({Names[0].c_str(), 0, 0, 0, nullptr});
    for (unsigned I = 1; I <= NumUnits; ++I)
      ProcResources.push_back({Names[I].c_str(), /*NumUnits=*/1,
                               /*SuperIdx=*/0, /*BufferSize=*/-1,
                               /*SubUnitsIdxBegin=*/nullptr});
    for (unsigned I = 0; I < NumGroupUnits; ++I)
      GroupSubUnits[I] = NumUnits - NumGroupUnits + 1 + I;
    ProcResources.push_back({Names[GroupID].c_str(), NumGroupUnits,
                             /*SuperIdx=*/0, /*BufferSize=*/-1, GroupSubUnits});

    SM.ProcResourceTable = ProcResources.data();
    SM.NumProcResourceKinds = ProcResources.size();
    SM.SchedClassTable = &SchedClass;
    SM.NumSchedClasses = 1;
  }

  APInt getGroupUnitsMask() const {
    APInt Mask = APInt::getZero(getProcResourceMaskBitWidth(SM));
    for (unsigned ProcResID : GroupSubUnits)
      Mask.setBit(ProcResID - 1);
    return Mask;
  }
};

TEST_F(MCAResourceManagerTest, ComputeMasksWiderThan64Bits) {
  const unsigned BitWidth = getProcResourceMaskBitWidth(SM);
  ASSERT_GT(BitWidth, 64U);

  SmallVector<APInt> Masks(SM.getNumProcResourceKinds());
  computeProcResourceMasks(SM, Masks);

  EXPECT_TRUE(Masks[0].isZero());
  for (unsigned I = 1; I <= NumUnits; ++I) {
    EXPECT_EQ(Masks[I].getBitWidth(), BitWidth);
    EXPECT_TRUE(Masks[I].isOneBitSet(I - 1)) << "Resource " << I;
    EXPECT_EQ(getResourceStateIndex(Masks[I]), I - 1);
  }

  APInt ExpectedGroupMask = getGroupUnitsMask();
  ExpectedGroupMask.setBit(NumUnits);
  EXPECT_EQ(Masks[GroupID], ExpectedGroupMask);
  EXPECT_EQ(getResourceStateIndex(Masks[GroupID]), NumUnits);
}

TEST_F(MCAResourceManagerTest, MaskBitWidthOfSmallModels) {
  // Models with up to 64 processor resources use single-word masks.
  SM.NumProcResourceKinds = 10;
  EXPECT_EQ(getProcResourceMaskBitWidth(SM), 64U);

  SmallVector<APInt> Masks(SM.getNumProcResourceKinds());
  computeProcResourceMasks(SM, Masks);
  for (unsigned I = 1; I < SM.getNumProcResourceKinds(); ++I)
    EXPECT_EQ(Masks[I].getZExtValue(), 1ULL << (I - 1));
}

TEST_F(MCAResourceManagerTest, FormatResourceMask) {
  // Masks that fit in 64 bits are printed like format_hex(Mask, 16).
  EXPECT_EQ(formatResourceMask(APInt(64, 0)), "0x00000000000000");
  EXPECT_EQ(formatResourceMask(APInt(128, 0x80)), "0x00000000000080");
  EXPECT_EQ(formatResourceMask(APInt::getOneBitSet(128, 70)),
            "0x400000000000000000");
}

TEST_F(MCAResourceManagerTest, IssueToGroupWiderThan64Bits) {
  ResourceManager RM(SM, /*ReservationStationScaleFactor=*/1.0f);
  const unsigned BitWidth = getProcResourceMaskBitWidth(SM);
  ASSERT_EQ(RM.getResourceMaskBitWidth(), BitWidth);

  SmallVector<APInt> Masks(SM.getNumProcResourceKinds());
  computeProcResourceMasks(SM, Masks);

  // An instruction that consumes one unit of the group for one cycle.
  InstrDesc Desc;
  Desc.Resources.emplace_back(Masks[GroupID],
                              ResourceUsage(CycleSegment(0, 1)));
  Desc.UsedBuffers = APInt::getZero(BitWidth);
  Desc.UsedProcResUnits = APInt::getZero(BitWidth);
  Desc.UsedProcResGroups = APInt::getOneBitSet(BitWidth, NumUnits);
  Desc.MaxLatency = 1;
  Desc.NumMicroOps = 1;
  Desc.HasPartiallyOverlappingGroups = false;

  // Every issue selects a different unit of the group.
  std::set<uint64_t> SelectedUnits;
  for (unsigned I = 0; I < NumGroupUnits; ++I) {
    ASSERT_TRUE(RM.checkAvailability(Desc).isZero());
    SmallVector<ResourceManager::ResourceWithCycles, 4> Pipes;
    RM.issueInstruction(Desc, Pipes);
    ASSERT_EQ(Pipes.size(), 1U);
    const ResourceRef &RR = Pipes[0].first;
    EXPECT_EQ(RR.second, 1U);
    SelectedUnits.insert(RR.first);
  }

  std::set<uint64_t> ExpectedUnits(std::begin(GroupSubUnits),
                                   std::end(GroupSubUnits));
  EXPECT_EQ(SelectedUnits, ExpectedUnits);

  // All the units of the group are now busy.
  EXPECT_EQ(RM.checkAvailability(Desc), getGroupUnitsMask());
  EXPECT_FALSE(RM.getAvailableProcResUnits().intersects(getGroupUnitsMask()));

  // Units are released at the next cycle.
  SmallVector<ResourceRef, 4> Freed;
  RM.cycleEvent(Freed);
  EXPECT_EQ(Freed.size(), NumGroupUnits);
  EXPECT_TRUE(RM.checkAvailability(Desc).isZero());
  EXPECT_EQ(RM.getAvailableProcResUnits(), RM.getProcResUnitMask());
}

} // end anonymous namespace
