//===---- llvm/unittest/CodeGen/SelectionDAGUndefPoisonTest.cpp -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SelectionDAGTestBase.h"
#include "llvm/ADT/APInt.h"
#include "llvm/CodeGen/ISDOpcodes.h"
#include "llvm/Support/UndefPoison.h"

using namespace llvm;

class SelectionDAGUndefPoisonTest : public SelectionDAGTestBase {};

// A negative VECTOR_SHUFFLE mask index is UNDEF (not POISON), so a shuffle can
// create undef in a demanded lane but can never create poison.
TEST_F(SelectionDAGUndefPoisonTest, ShuffleUndefMaskIsUndefNotPoison) {
  SDLoc DL;
  EVT VecVT = MVT::v4i32;
  SDValue V0 = DAG->getCopyFromReg(DAG->getEntryNode(), DL,
                                   Register::index2VirtReg(1), VecVT);
  SDValue V1 = DAG->getCopyFromReg(DAG->getEntryNode(), DL,
                                   Register::index2VirtReg(2), VecVT);

  // Lane 1 is undef; the other lanes read from the (non-undef/poison) inputs.
  SDValue Shuf = DAG->getVectorShuffle(VecVT, DL, V0, V1, {1, -1, 3, 4});
  ASSERT_EQ(Shuf.getOpcode(), ISD::VECTOR_SHUFFLE);

  APInt AllElts = APInt::getAllOnes(4);
  APInt UndefLane = APInt::getOneBitSet(4, 1);
  APInt NoUndefLanes = AllElts;
  NoUndefLanes.clearBit(1);

  // The undef lane is demanded: can create undef, but not poison.
  EXPECT_TRUE(DAG->canCreateUndefOrPoison(
      Shuf, AllElts, UndefPoisonKind::UndefOnly, /*ConsiderFlags=*/true));
  EXPECT_TRUE(DAG->canCreateUndefOrPoison(
      Shuf, AllElts, UndefPoisonKind::UndefOrPoison, /*ConsiderFlags=*/true));
  EXPECT_FALSE(DAG->canCreateUndefOrPoison(
      Shuf, AllElts, UndefPoisonKind::PoisonOnly, /*ConsiderFlags=*/true));

  EXPECT_TRUE(DAG->canCreateUndefOrPoison(
      Shuf, UndefLane, UndefPoisonKind::UndefOnly, /*ConsiderFlags=*/true));
  EXPECT_FALSE(DAG->canCreateUndefOrPoison(
      Shuf, UndefLane, UndefPoisonKind::PoisonOnly, /*ConsiderFlags=*/true));

  // The undef lane is not demanded: nothing can be created.
  EXPECT_FALSE(DAG->canCreateUndefOrPoison(
      Shuf, NoUndefLanes, UndefPoisonKind::UndefOnly, /*ConsiderFlags=*/true));
  EXPECT_FALSE(DAG->canCreateUndefOrPoison(Shuf, NoUndefLanes,
                                           UndefPoisonKind::UndefOrPoison,
                                           /*ConsiderFlags=*/true));
  EXPECT_FALSE(DAG->canCreateUndefOrPoison(
      Shuf, NoUndefLanes, UndefPoisonKind::PoisonOnly, /*ConsiderFlags=*/true));
}

// A shuffle with no undef lanes can't create undef or poison at all.
TEST_F(SelectionDAGUndefPoisonTest, ShuffleWithoutUndefMask) {
  SDLoc DL;
  EVT VecVT = MVT::v4i32;
  SDValue V0 = DAG->getCopyFromReg(DAG->getEntryNode(), DL,
                                   Register::index2VirtReg(1), VecVT);
  SDValue V1 = DAG->getCopyFromReg(DAG->getEntryNode(), DL,
                                   Register::index2VirtReg(2), VecVT);

  SDValue Shuf = DAG->getVectorShuffle(VecVT, DL, V0, V1, {1, 2, 3, 4});
  ASSERT_EQ(Shuf.getOpcode(), ISD::VECTOR_SHUFFLE);

  APInt AllElts = APInt::getAllOnes(4);
  EXPECT_FALSE(DAG->canCreateUndefOrPoison(
      Shuf, AllElts, UndefPoisonKind::UndefOnly, /*ConsiderFlags=*/true));
  EXPECT_FALSE(DAG->canCreateUndefOrPoison(
      Shuf, AllElts, UndefPoisonKind::PoisonOnly, /*ConsiderFlags=*/true));
  EXPECT_FALSE(DAG->canCreateUndefOrPoison(
      Shuf, AllElts, UndefPoisonKind::UndefOrPoison, /*ConsiderFlags=*/true));
}
