//===- MPIntTest.cpp - Tests for MPInt ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/DynamicAPInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SlowDynamicAPInt.h"
#include "gtest/gtest.h"
#include <limits>

using namespace llvm;

namespace {
// googletest boilerplate to run the same tests with both MPInt and SlowMPInt.
template <typename> class IntTest : public testing::Test {};
using TypeList = testing::Types<DynamicAPInt, detail::SlowDynamicAPInt>;

// This is for pretty-printing the test name with the name of the class in use.
class TypeNames {
public:
  template <typename T>
  static std::string GetName(int) { // NOLINT; gtest mandates this name.
    if (std::is_same<T, DynamicAPInt>())
      return "MPInt";
    if (std::is_same<T, detail::SlowDynamicAPInt>())
      return "SlowMPInt";
    llvm_unreachable("Unknown class!");
  }
};
TYPED_TEST_SUITE(IntTest, TypeList, TypeNames);

TYPED_TEST(IntTest, ValueInit) {
  APInt ZeroWidth = APInt::getZeroWidth();
  EXPECT_EQ(TypeParam(ZeroWidth), TypeParam(0));
  APInt Large(65, 0, true);
  Large.setBit(64);
  TypeParam DynLarge(1ll << 63);
  EXPECT_EQ(TypeParam(Large), DynLarge + DynLarge);
  APInt Small(64, -1, true);
  TypeParam DynSmall(Small.getSExtValue());
  EXPECT_EQ(TypeParam(Small), DynSmall);
}

TYPED_TEST(IntTest, ops) {
  TypeParam Two(2), Five(5), Seven(7), Ten(10);
  EXPECT_EQ(Five + Five, Ten);
  EXPECT_EQ(Five * Five, 2 * Ten + Five);
  EXPECT_EQ(Five * Five, 3 * Ten - Five);
  EXPECT_EQ(Five * Two, Ten);
  EXPECT_EQ(Five / Two, Two);
  EXPECT_EQ(Five % Two, Two / Two);

  EXPECT_EQ(-Ten % Seven, -10 % 7);
  EXPECT_EQ(Ten % -Seven, 10 % -7);
  EXPECT_EQ(-Ten % -Seven, -10 % -7);
  EXPECT_EQ(Ten % Seven, 10 % 7);

  EXPECT_EQ(-Ten / Seven, -10 / 7);
  EXPECT_EQ(Ten / -Seven, 10 / -7);
  EXPECT_EQ(-Ten / -Seven, -10 / -7);
  EXPECT_EQ(Ten / Seven, 10 / 7);

  TypeParam X = Ten;
  X += Five;
  EXPECT_EQ(X, 15);
  X *= Two;
  EXPECT_EQ(X, 30);
  X /= Seven;
  EXPECT_EQ(X, 4);
  X -= Two * 10;
  EXPECT_EQ(X, -16);
  X *= 2 * Two;
  EXPECT_EQ(X, -64);
  X /= Two / -2;
  EXPECT_EQ(X, 64);

  EXPECT_LE(Ten, Ten);
  EXPECT_GE(Ten, Ten);
  EXPECT_EQ(Ten, Ten);
  EXPECT_FALSE(Ten != Ten);
  EXPECT_FALSE(Ten < Ten);
  EXPECT_FALSE(Ten > Ten);
  EXPECT_LT(Five, Ten);
  EXPECT_GT(Ten, Five);
}

TYPED_TEST(IntTest, ops64Overloads) {
  TypeParam Two(2), Five(5), Seven(7), Ten(10);
  EXPECT_EQ(Five + 5, Ten);
  EXPECT_EQ(Five + 5, 5 + Five);
  EXPECT_EQ(Five * 5, 2 * Ten + 5);
  EXPECT_EQ(Five * 5, 3 * Ten - 5);
  EXPECT_EQ(Five * Two, Ten);
  EXPECT_EQ(5 / Two, 2);
  EXPECT_EQ(Five / 2, 2);
  EXPECT_EQ(2 % Two, 0);
  EXPECT_EQ(2 - Two, 0);
  EXPECT_EQ(2 % Two, Two % 2);

  TypeParam X = Ten;
  X += 5;
  EXPECT_EQ(X, 15);
  X *= 2;
  EXPECT_EQ(X, 30);
  X /= 7;
  EXPECT_EQ(X, 4);
  X -= 20;
  EXPECT_EQ(X, -16);
  X *= 4;
  EXPECT_EQ(X, -64);
  X /= -1;
  EXPECT_EQ(X, 64);

  EXPECT_LE(Ten, 10);
  EXPECT_GE(Ten, 10);
  EXPECT_EQ(Ten, 10);
  EXPECT_FALSE(Ten != 10);
  EXPECT_FALSE(Ten < 10);
  EXPECT_FALSE(Ten > 10);
  EXPECT_LT(Five, 10);
  EXPECT_GT(Ten, 5);

  EXPECT_LE(10, Ten);
  EXPECT_GE(10, Ten);
  EXPECT_EQ(10, Ten);
  EXPECT_FALSE(10 != Ten);
  EXPECT_FALSE(10 < Ten);
  EXPECT_FALSE(10 > Ten);
  EXPECT_LT(5, Ten);
  EXPECT_GT(10, Five);
}

TYPED_TEST(IntTest, overflows) {
  TypeParam X(1ll << 60);
  EXPECT_EQ((X * X - X * X * X * X) / (X * X * X), 1 - (1ll << 60));
  TypeParam Y(1ll << 62);
  EXPECT_EQ((Y + Y + Y + Y + Y + Y) / Y, 6);
  EXPECT_EQ(-(2 * (-Y)), 2 * Y); // -(-2^63) overflow.
  X *= X;
  EXPECT_EQ(X, (Y * Y) / 16);
  Y += Y;
  Y += Y;
  Y += Y;
  Y /= 8;
  EXPECT_EQ(Y, 1ll << 62);

  TypeParam Min(std::numeric_limits<int64_t>::min());
  TypeParam One(1);
  EXPECT_EQ(floorDiv(Min, -One), -Min);
  EXPECT_EQ(ceilDiv(Min, -One), -Min);
  EXPECT_EQ(abs(Min), -Min);

  TypeParam Z = Min;
  Z /= -1;
  EXPECT_EQ(Z, -Min);
  TypeParam W(Min);
  --W;
  EXPECT_EQ(W, TypeParam(Min) - 1);
  TypeParam U(Min);
  U -= 1;
  EXPECT_EQ(U, W);

  TypeParam Max(std::numeric_limits<int64_t>::max());
  TypeParam V = Max;
  ++V;
  EXPECT_EQ(V, Max + 1);
  TypeParam T = Max;
  T += 1;
  EXPECT_EQ(T, V);
}

TYPED_TEST(IntTest, floorCeilModAbsLcmGcd) {
  TypeParam X(1ll << 50), One(1), Two(2), Three(3);

  // Run on small values and large values.
  for (const TypeParam &Y : {X, X * X}) {
    EXPECT_EQ(floorDiv(3 * Y, Three), Y);
    EXPECT_EQ(ceilDiv(3 * Y, Three), Y);
    EXPECT_EQ(floorDiv(3 * Y - 1, Three), Y - 1);
    EXPECT_EQ(ceilDiv(3 * Y - 1, Three), Y);
    EXPECT_EQ(floorDiv(3 * Y - 2, Three), Y - 1);
    EXPECT_EQ(ceilDiv(3 * Y - 2, Three), Y);

    EXPECT_EQ(mod(3 * Y, Three), 0);
    EXPECT_EQ(mod(3 * Y + 1, Three), One);
    EXPECT_EQ(mod(3 * Y + 2, Three), Two);

    EXPECT_EQ(floorDiv(3 * Y, Y), 3);
    EXPECT_EQ(ceilDiv(3 * Y, Y), 3);
    EXPECT_EQ(floorDiv(3 * Y - 1, Y), 2);
    EXPECT_EQ(ceilDiv(3 * Y - 1, Y), 3);
    EXPECT_EQ(floorDiv(3 * Y - 2, Y), 2);
    EXPECT_EQ(ceilDiv(3 * Y - 2, Y), 3);

    EXPECT_EQ(mod(3 * Y, Y), 0);
    EXPECT_EQ(mod(3 * Y + 1, Y), 1);
    EXPECT_EQ(mod(3 * Y + 2, Y), 2);

    EXPECT_EQ(abs(Y), Y);
    EXPECT_EQ(abs(-Y), Y);

    EXPECT_EQ(gcd(3 * Y, Three), Three);
    EXPECT_EQ(lcm(Y, Three), 3 * Y);
    EXPECT_EQ(gcd(2 * Y, 3 * Y), Y);
    EXPECT_EQ(lcm(2 * Y, 3 * Y), 6 * Y);
    EXPECT_EQ(gcd(15 * Y, 6 * Y), 3 * Y);
    EXPECT_EQ(lcm(15 * Y, 6 * Y), 30 * Y);
  }
}

TYPED_TEST(IntTest, HashConsistency) {
  // Equal values must produce identical hashes regardless of how they were
  // constructed or whether intermediate operations expanded the internal APInt
  // bit width.
  constexpr int64_t Min64 = std::numeric_limits<int64_t>::min();
  constexpr int64_t Max64 = std::numeric_limits<int64_t>::max();
  TypeParam FromZeroWidth(APInt::getZeroWidth());
  TypeParam Big = TypeParam(int64_t(1) << 62) * 4;
  TypeParam DivBack = Big / 4;
  TypeParam SubBack = Big - Big + 5;
  TypeParam FromWideAPInt(APInt(128, 7));
  // -INT64_MIN overflows int64_t into APInt (+2^63); negating again or
  // subtracting 1 returns values at the int64_t boundaries.
  TypeParam MinBack = -(-TypeParam(Min64));
  TypeParam MaxBack = (-TypeParam(Min64)) - 1;

  EXPECT_EQ(FromZeroWidth, TypeParam(0));
  EXPECT_EQ(DivBack, TypeParam(int64_t(1) << 62));
  EXPECT_EQ(SubBack, TypeParam(5));
  EXPECT_EQ(FromWideAPInt, TypeParam(7));
  EXPECT_EQ(MinBack, TypeParam(Min64));
  EXPECT_EQ(MaxBack, TypeParam(Max64));

  EXPECT_EQ(hash_value(FromZeroWidth), hash_value(TypeParam(0)));
  EXPECT_EQ(hash_value(DivBack), hash_value(TypeParam(int64_t(1) << 62)));
  EXPECT_EQ(hash_value(SubBack), hash_value(TypeParam(5)));
  EXPECT_EQ(hash_value(FromWideAPInt), hash_value(TypeParam(7)));
  EXPECT_EQ(hash_value(MinBack), hash_value(TypeParam(Min64)));
  EXPECT_EQ(hash_value(MaxBack), hash_value(TypeParam(Max64)));

  // Large values (> 64 significant bits) with different internal APInt widths:
  // -2^64 in 65 bits vs. 128 bits vs. 256 bits.
  APInt Neg2Pow64Bits65(65, 0, true);
  Neg2Pow64Bits65.setBit(64);
  TypeParam LargeNeg65(Neg2Pow64Bits65);
  TypeParam LargeNeg128 = TypeParam(Min64) * 2;
  TypeParam LargeNeg256 = (LargeNeg128 * LargeNeg128) / LargeNeg128;
  EXPECT_EQ(LargeNeg65, LargeNeg128);
  EXPECT_EQ(LargeNeg128, LargeNeg256);
  EXPECT_EQ(hash_value(LargeNeg65), hash_value(LargeNeg128));
  EXPECT_EQ(hash_value(LargeNeg128), hash_value(LargeNeg256));

  // +2^65 in 128 bits vs. 192 bits vs. 256 bits.
  TypeParam LargePos128 = TypeParam(int64_t(1) << 62) * 8;
  TypeParam LargePos192(APInt(192, 1) << 65);
  TypeParam LargePos256 = (LargePos128 * LargePos128) / LargePos128;
  EXPECT_EQ(LargePos128, LargePos192);
  EXPECT_EQ(LargePos128, LargePos256);
  EXPECT_EQ(hash_value(LargePos128), hash_value(LargePos192));
  EXPECT_EQ(hash_value(LargePos128), hash_value(LargePos256));

  // Word-boundary significant bit counts: -2^127 (128 sig bits) and +2^127
  // (129 sig bits) across 128/129-bit and 256-bit widths.
  TypeParam Min128(APInt::getSignedMinValue(128));
  TypeParam Min128Wide(APInt::getSignedMinValue(128).sext(256));
  TypeParam Pos2Pow127 = -Min128;
  TypeParam Pos2Pow127Wide(APInt(129, 1).shl(127).sext(320));
  EXPECT_EQ(Min128, Min128Wide);
  EXPECT_EQ(Pos2Pow127, Pos2Pow127Wide);
  EXPECT_EQ(hash_value(Min128), hash_value(Min128Wide));
  EXPECT_EQ(hash_value(Pos2Pow127), hash_value(Pos2Pow127Wide));
}

TYPED_TEST(IntTest, LcmZeroAndLargeProduct) {
  // The product of the operands does not fit in 64 bits, but the LCM does.
  TypeParam A(int64_t(3) << 40);
  TypeParam B(int64_t(5) << 40);
  EXPECT_EQ(lcm(A, B), TypeParam(int64_t(15) << 40));
  EXPECT_EQ(lcm(TypeParam(0), B), TypeParam(0));
  EXPECT_EQ(lcm(A, TypeParam(0)), TypeParam(0));
  EXPECT_EQ(lcm(TypeParam(0), TypeParam(0)), TypeParam(0));
  EXPECT_EQ(lcm(TypeParam(-4), TypeParam(6)), TypeParam(12));
}

TEST(DynamicAPIntTest, DenseMapLookupAfterOverflow) {
  // DenseMap<ArrayRef<DynamicAPInt>, ...> hashes elements via hash_value.
  // Looking up an equal row whose entries have undergone intermediate 64-bit
  // or 128-bit overflows must match the existing key rather than missing or
  // inserting a duplicate entry.
  constexpr int64_t Min64 = std::numeric_limits<int64_t>::min();
  constexpr int64_t Max64 = std::numeric_limits<int64_t>::max();
  DynamicAPInt Big = DynamicAPInt(int64_t(1) << 62) * 4;
  DynamicAPInt Large128 = DynamicAPInt(int64_t(1) << 62) * 8;
  DynamicAPInt Large256 = (Large128 * Large128) / Large128;

  SmallVector<DynamicAPInt, 6> DirectKey = {DynamicAPInt(int64_t(1) << 62),
                                            DynamicAPInt(5),
                                            DynamicAPInt(7),
                                            DynamicAPInt(Min64),
                                            DynamicAPInt(Max64),
                                            Large128};
  SmallVector<DynamicAPInt, 6> OverflowedKey = {Big / 4,
                                                Big - Big + 5,
                                                DynamicAPInt(APInt(128, 7)),
                                                -(-DynamicAPInt(Min64)),
                                                (-DynamicAPInt(Min64)) - 1,
                                                Large256};
  ASSERT_EQ(ArrayRef<DynamicAPInt>(DirectKey),
            ArrayRef<DynamicAPInt>(OverflowedKey));

  DenseMap<ArrayRef<DynamicAPInt>, int> Map;
  Map.insert({ArrayRef<DynamicAPInt>(DirectKey), 42});
  auto It = Map.find(ArrayRef<DynamicAPInt>(OverflowedKey));
  ASSERT_NE(It, Map.end());
  EXPECT_EQ(It->second, 42);
  EXPECT_FALSE(Map.insert({ArrayRef<DynamicAPInt>(OverflowedKey), 99}).second);
  EXPECT_EQ(Map.size(), 1u);
}

} // namespace
