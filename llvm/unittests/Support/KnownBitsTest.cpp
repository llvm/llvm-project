//===- llvm/unittest/Support/KnownBitsTest.cpp - KnownBits tests ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements unit tests for KnownBits functions.
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/KnownBits.h"
#include "KnownBitsTest.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "gtest/gtest.h"

using namespace llvm;

using UnaryBitsFn = llvm::function_ref<KnownBits(const KnownBits &)>;
using UnaryIntFn = llvm::function_ref<std::optional<APInt>(const APInt &)>;

using BinaryBitsFn =
    llvm::function_ref<KnownBits(const KnownBits &, const KnownBits &)>;
using BinaryIntFn =
    llvm::function_ref<std::optional<APInt>(const APInt &, const APInt &)>;

static testing::AssertionResult checkResult(Twine Name, const KnownBits &Exact,
                                            const KnownBits &Computed,
                                            ArrayRef<KnownBits> Inputs,
                                            bool CheckOptimality) {
  if (CheckOptimality) {
    // We generally don't want to return conflicting known bits, even if it is
    // legal for always poison results.
    if (Exact.hasConflict() || Computed == Exact)
      return testing::AssertionSuccess();
  } else {
    if (Computed.Zero.isSubsetOf(Exact.Zero) &&
        Computed.One.isSubsetOf(Exact.One))
      return testing::AssertionSuccess();
  }

  testing::AssertionResult Result = testing::AssertionFailure();
  Result << Name << ": ";
  Result << "Inputs = ";
  for (const KnownBits &Input : Inputs)
    Result << Input << ", ";
  Result << "Computed = " << Computed << ", Exact = " << Exact;
  return Result;
}

static void testUnaryOpExhaustive(StringRef Name, UnaryBitsFn BitsFn,
                                  UnaryIntFn IntFn,
                                  bool CheckOptimality = true) {
  for (unsigned Bits : {1, 4}) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known) {
      KnownBits Computed = BitsFn(Known);
      KnownBits Exact(Bits);
      Exact.Zero.setAllBits();
      Exact.One.setAllBits();

      ForeachNumInKnownBits(Known, [&](const APInt &N) {
        if (std::optional<APInt> Res = IntFn(N)) {
          Exact.One &= *Res;
          Exact.Zero &= ~*Res;
        }
      });

      if (!Exact.hasConflict()) {
        EXPECT_TRUE(checkResult(Name, Exact, Computed, Known, CheckOptimality));
      }
    });
  }
}

static void testBinaryOpExhaustive(StringRef Name, BinaryBitsFn BitsFn,
                                   BinaryIntFn IntFn,
                                   bool CheckOptimality = true,
                                   bool RefinePoisonToZero = false) {
  for (unsigned Bits : {1, 4}) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known1) {
      ForeachKnownBits(Bits, [&](const KnownBits &Known2) {
        KnownBits Computed = BitsFn(Known1, Known2);
        KnownBits Exact(Bits);
        Exact.Zero.setAllBits();
        Exact.One.setAllBits();

        ForeachNumInKnownBits(Known1, [&](const APInt &N1) {
          ForeachNumInKnownBits(Known2, [&](const APInt &N2) {
            if (std::optional<APInt> Res = IntFn(N1, N2)) {
              Exact.One &= *Res;
              Exact.Zero &= ~*Res;
            }
          });
        });

        if (!Exact.hasConflict()) {
          EXPECT_TRUE(checkResult(Name, Exact, Computed, {Known1, Known2},
                                  CheckOptimality));
        }
        // In some cases we choose to return zero if the result is always
        // poison.
        if (RefinePoisonToZero && Exact.hasConflict() &&
            !Known1.hasConflict() && !Known2.hasConflict()) {
          EXPECT_TRUE(Computed.isZero());
        }
      });
    });
  }
}

namespace {

TEST(KnownBitsTest, SelfAddExhaustive) {
  Twine Name = "selfadd";
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known) {
    KnownBits Exact(Bits), ExactNSW(Bits), ExactNUW(Bits), ExactNSWAndNUW(Bits);
    Exact.Zero.setAllBits();
    Exact.One.setAllBits();
    ExactNSW.Zero.setAllBits();
    ExactNSW.One.setAllBits();
    ExactNUW.Zero.setAllBits();
    ExactNUW.One.setAllBits();
    ExactNSWAndNUW.Zero.setAllBits();
    ExactNSWAndNUW.One.setAllBits();

    ForeachNumInKnownBits(Known, [&](const APInt &N) {
      bool SignedOverflow;
      bool UnsignedOverflow;
      APInt Res;
      Res = N.uadd_ov(N, UnsignedOverflow);
      Res = N.sadd_ov(N, SignedOverflow);

      Exact.One &= Res;
      Exact.Zero &= ~Res;

      if (!SignedOverflow) {
        ExactNSW.One &= Res;
        ExactNSW.Zero &= ~Res;
      }

      if (!UnsignedOverflow) {
        ExactNUW.One &= Res;
        ExactNUW.Zero &= ~Res;
      }

      if (!UnsignedOverflow && !SignedOverflow) {
        ExactNSWAndNUW.One &= Res;
        ExactNSWAndNUW.Zero &= ~Res;
      }
    });

    KnownBits Computed = KnownBits::add(Known, Known, /*NSW=*/false,
                                        /*NUW=*/false, /*SelfAdd=*/true);
    EXPECT_TRUE(checkResult(Name, Exact, Computed, {Known},
                            /*CheckOptimality=*/true));

    KnownBits ComputedNSW =
        KnownBits::add(Known, Known,
                       /*NSW=*/true, /*NUW=*/false, /*SelfAdd=*/true);
    EXPECT_TRUE(checkResult(Name + " nsw", ExactNSW, ComputedNSW, {Known},
                            /*CheckOptimality=*/true));

    KnownBits ComputedNUW =
        KnownBits::add(Known, Known,
                       /*NSW=*/false, /*NUW=*/true, /*SelfAdd=*/true);
    EXPECT_TRUE(checkResult(Name + " nuw", ExactNUW, ComputedNUW, {Known},
                            /*CheckOptimality=*/true));

    KnownBits ComputedNSWAndNUW =
        KnownBits::add(Known, Known,
                       /*NSW=*/true, /*NUW=*/true, /*SelfAdd=*/true);
    EXPECT_TRUE(checkResult(Name + " nsw nuw", ExactNSWAndNUW,
                            ComputedNSWAndNUW, {Known},
                            /*CheckOptimality=*/true));
  });
}

TEST(KnownBitsTest, SelfAddWide) {
  // SelfAdd lowers to shl(X, 1), whose getMaxShiftAmount extracts
  // Log2_32(BitWidth) bits from the shift amount. For source widths >= 512 that
  // is more than the 8-bit shift amount used by the lowering, which used to
  // assert in APInt::extractBitsAsZExtValue.
  // 1 << 23 is IntegerType::MAX_INT_BITS, the widest integer IR can produce.
  for (unsigned Bits : {256u, 512u, 1024u, 1u << 23}) {
    for (const APInt &X : {APInt(Bits, 1), APInt::getMaxValue(Bits)}) {
      KnownBits Known = KnownBits::makeConstant(X);
      KnownBits Computed = KnownBits::add(Known, Known, /*NSW=*/false,
                                          /*NUW=*/false, /*SelfAdd=*/true);
      // X + X == X << 1 (truncated to Bits); the result is fully known.
      APInt Doubled = X << 1;
      EXPECT_EQ(Computed.One, Doubled);
      EXPECT_EQ(Computed.Zero, ~Doubled);
    }
  }
}

TEST(KnownBitsTest, AddCarryExhaustive) {
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known1) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known2) {
      ForeachKnownBits(1, [&](const KnownBits &KnownCarry) {
        // Explicitly compute known bits of the addition by trying all
        // possibilities.
        KnownBits Exact(Bits);
        Exact.Zero.setAllBits();
        Exact.One.setAllBits();
        ForeachNumInKnownBits(Known1, [&](const APInt &N1) {
          ForeachNumInKnownBits(Known2, [&](const APInt &N2) {
            ForeachNumInKnownBits(KnownCarry, [&](const APInt &Carry) {
              APInt Add = N1 + N2;
              if (Carry.getBoolValue())
                ++Add;

              Exact.One &= Add;
              Exact.Zero &= ~Add;
            });
          });
        });

        KnownBits Computed =
            KnownBits::computeForAddCarry(Known1, Known2, KnownCarry);
        if (!Exact.hasConflict()) {
          EXPECT_EQ(Exact, Computed);
        }
      });
    });
  });
}

static void TestAddSubExhaustive(bool IsAdd) {
  Twine Name = IsAdd ? "add" : "sub";
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known1) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known2) {
      KnownBits Exact(Bits), ExactNSW(Bits), ExactNUW(Bits),
          ExactNSWAndNUW(Bits);
      Exact.Zero.setAllBits();
      Exact.One.setAllBits();
      ExactNSW.Zero.setAllBits();
      ExactNSW.One.setAllBits();
      ExactNUW.Zero.setAllBits();
      ExactNUW.One.setAllBits();
      ExactNSWAndNUW.Zero.setAllBits();
      ExactNSWAndNUW.One.setAllBits();

      ForeachNumInKnownBits(Known1, [&](const APInt &N1) {
        ForeachNumInKnownBits(Known2, [&](const APInt &N2) {
          bool SignedOverflow;
          bool UnsignedOverflow;
          APInt Res;
          if (IsAdd) {
            Res = N1.uadd_ov(N2, UnsignedOverflow);
            Res = N1.sadd_ov(N2, SignedOverflow);
          } else {
            Res = N1.usub_ov(N2, UnsignedOverflow);
            Res = N1.ssub_ov(N2, SignedOverflow);
          }

          Exact.One &= Res;
          Exact.Zero &= ~Res;

          if (!SignedOverflow) {
            ExactNSW.One &= Res;
            ExactNSW.Zero &= ~Res;
          }

          if (!UnsignedOverflow) {
            ExactNUW.One &= Res;
            ExactNUW.Zero &= ~Res;
          }

          if (!UnsignedOverflow && !SignedOverflow) {
            ExactNSWAndNUW.One &= Res;
            ExactNSWAndNUW.Zero &= ~Res;
          }
        });
      });

      KnownBits Computed = KnownBits::computeForAddSub(
          IsAdd, /*NSW=*/false, /*NUW=*/false, Known1, Known2);
      EXPECT_TRUE(checkResult(Name, Exact, Computed, {Known1, Known2},
                              /*CheckOptimality=*/true));

      KnownBits ComputedNSW = KnownBits::computeForAddSub(
          IsAdd, /*NSW=*/true, /*NUW=*/false, Known1, Known2);
      EXPECT_TRUE(checkResult(Name + " nsw", ExactNSW, ComputedNSW,
                              {Known1, Known2},
                              /*CheckOptimality=*/true));

      KnownBits ComputedNUW = KnownBits::computeForAddSub(
          IsAdd, /*NSW=*/false, /*NUW=*/true, Known1, Known2);
      EXPECT_TRUE(checkResult(Name + " nuw", ExactNUW, ComputedNUW,
                              {Known1, Known2},
                              /*CheckOptimality=*/true));

      KnownBits ComputedNSWAndNUW = KnownBits::computeForAddSub(
          IsAdd, /*NSW=*/true, /*NUW=*/true, Known1, Known2);
      EXPECT_TRUE(checkResult(Name + " nsw nuw", ExactNSWAndNUW,
                              ComputedNSWAndNUW, {Known1, Known2},
                              /*CheckOptimality=*/true));
    });
  });
}

TEST(KnownBitsTest, AddSubExhaustive) {
  TestAddSubExhaustive(true);
  TestAddSubExhaustive(false);
}

TEST(KnownBitsTest, SubBorrowExhaustive) {
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known1) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known2) {
      ForeachKnownBits(1, [&](const KnownBits &KnownBorrow) {
        // Explicitly compute known bits of the subtraction by trying all
        // possibilities.
        KnownBits Exact(Bits);
        Exact.Zero.setAllBits();
        Exact.One.setAllBits();
        ForeachNumInKnownBits(Known1, [&](const APInt &N1) {
          ForeachNumInKnownBits(Known2, [&](const APInt &N2) {
            ForeachNumInKnownBits(KnownBorrow, [&](const APInt &Borrow) {
              APInt Sub = N1 - N2;
              if (Borrow.getBoolValue())
                --Sub;

              Exact.One &= Sub;
              Exact.Zero &= ~Sub;
            });
          });
        });

        KnownBits Computed =
            KnownBits::computeForSubBorrow(Known1, Known2, KnownBorrow);
        if (!Exact.hasConflict()) {
          EXPECT_EQ(Exact, Computed);
        }
      });
    });
  });
}

TEST(KnownBitsTest, SignBitUnknown) {
  KnownBits Known(2);
  EXPECT_TRUE(Known.isSignUnknown());
  Known.Zero.setBit(0);
  EXPECT_TRUE(Known.isSignUnknown());
  Known.Zero.setBit(1);
  EXPECT_FALSE(Known.isSignUnknown());
  Known.Zero.clearBit(0);
  EXPECT_FALSE(Known.isSignUnknown());
  Known.Zero.clearBit(1);
  EXPECT_TRUE(Known.isSignUnknown());

  Known.One.setBit(0);
  EXPECT_TRUE(Known.isSignUnknown());
  Known.One.setBit(1);
  EXPECT_FALSE(Known.isSignUnknown());
  Known.One.clearBit(0);
  EXPECT_FALSE(Known.isSignUnknown());
  Known.One.clearBit(1);
  EXPECT_TRUE(Known.isSignUnknown());
}

TEST(KnownBitsTest, SignPredicatesExhaustive) {
  for (unsigned Bits : {1, 4}) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known) {
      if (Known.hasConflict())
        return;

      bool AllNegative = true;
      bool AllNonNegative = true;
      bool AllStrictlyPositive = true;
      bool AllNonPositive = true;
      bool AllNonZero = true;

      ForeachNumInKnownBits(Known, [&](const APInt &N) {
        AllNegative &= N.isNegative();
        AllNonNegative &= N.isNonNegative();
        AllStrictlyPositive &= N.isStrictlyPositive();
        AllNonPositive &= N.isNonPositive();
        AllNonZero &= !N.isZero();
      });

      // isNegative() is optimal: returns true iff sign bit is known one.
      EXPECT_EQ(AllNegative, Known.isNegative())
          << "isNegative: Known = " << Known;
      // isNonNegative() is optimal: returns true iff sign bit is known zero.
      EXPECT_EQ(AllNonNegative, Known.isNonNegative())
          << "isNonNegative: Known = " << Known;
      // isStrictlyPositive() is optimal: returns true iff sign bit is known
      // zero and at least one other bit is known one.
      EXPECT_EQ(AllStrictlyPositive, Known.isStrictlyPositive())
          << "isStrictlyPositive: Known = " << Known;
      // isNonPositive() is optimal: returns true iff (sign bit is known one)
      // or (known to be zero).
      EXPECT_EQ(AllNonPositive, Known.isNonPositive())
          << "isNonPositive: Known = " << Known;
      // isNonZero() is optimal: returns true iff at least one bit is known one.
      EXPECT_EQ(AllNonZero, Known.isNonZero())
          << "isNonZero: Known = " << Known;
    });
  }
}

TEST(KnownBitsTest, BinaryExhaustive) {
  testBinaryOpExhaustive(
      "and",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return Known1 & Known2;
      },
      [](const APInt &N1, const APInt &N2) { return N1 & N2; });
  testBinaryOpExhaustive(
      "or",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return Known1 | Known2;
      },
      [](const APInt &N1, const APInt &N2) { return N1 | N2; });
  testBinaryOpExhaustive(
      "xor",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return Known1 ^ Known2;
      },
      [](const APInt &N1, const APInt &N2) { return N1 ^ N2; });
  testBinaryOpExhaustive(
      "add",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::add(Known1, Known2);
      },
      [](const APInt &N1, const APInt &N2) { return N1 + N2; });
  testBinaryOpExhaustive(
      "sub",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::sub(Known1, Known2);
      },
      [](const APInt &N1, const APInt &N2) { return N1 - N2; });
  testBinaryOpExhaustive("umax", KnownBits::umax, APIntOps::umax);
  testBinaryOpExhaustive("umin", KnownBits::umin, APIntOps::umin);
  testBinaryOpExhaustive("smax", KnownBits::smax, APIntOps::smax);
  testBinaryOpExhaustive("smin", KnownBits::smin, APIntOps::smin);
  testBinaryOpExhaustive("abdu", KnownBits::abdu, APIntOps::abdu);
  testBinaryOpExhaustive("abds", KnownBits::abds, APIntOps::abds);
  testBinaryOpExhaustive(
      "udiv",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::udiv(Known1, Known2);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.isZero())
          return std::nullopt;
        return N1.udiv(N2);
      },
      /*CheckOptimality=*/false);
  testBinaryOpExhaustive(
      "udiv exact",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::udiv(Known1, Known2, /*Exact=*/true);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.isZero() || !N1.urem(N2).isZero())
          return std::nullopt;
        return N1.udiv(N2);
      },
      /*CheckOptimality=*/false);
  testBinaryOpExhaustive(
      "sdiv",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::sdiv(Known1, Known2);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.isZero() || (N1.isMinSignedValue() && N2.isAllOnes()))
          return std::nullopt;
        return N1.sdiv(N2);
      },
      /*CheckOptimality=*/false);
  testBinaryOpExhaustive(
      "sdiv exact",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::sdiv(Known1, Known2, /*Exact=*/true);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.isZero() || (N1.isMinSignedValue() && N2.isAllOnes()) ||
            !N1.srem(N2).isZero())
          return std::nullopt;
        return N1.sdiv(N2);
      },
      /*CheckOptimality=*/false);
  testBinaryOpExhaustive(
      "urem", KnownBits::urem,
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.isZero())
          return std::nullopt;
        return N1.urem(N2);
      },
      /*CheckOptimality=*/false);
  testBinaryOpExhaustive(
      "srem", KnownBits::srem,
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.isZero())
          return std::nullopt;
        return N1.srem(N2);
      },
      /*CheckOptimality=*/false);
  testBinaryOpExhaustive(
      "sadd_sat", KnownBits::sadd_sat,
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        return N1.sadd_sat(N2);
      });
  testBinaryOpExhaustive(
      "uadd_sat", KnownBits::uadd_sat,
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        return N1.uadd_sat(N2);
      });
  testBinaryOpExhaustive(
      "ssub_sat", KnownBits::ssub_sat,
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        return N1.ssub_sat(N2);
      });
  testBinaryOpExhaustive(
      "usub_sat", KnownBits::usub_sat,
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        return N1.usub_sat(N2);
      });
  testBinaryOpExhaustive(
      "sshl_sat", KnownBits::sshl_sat,
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.uge(N2.getBitWidth()))
          return std::nullopt;
        return N1.sshl_sat(N2);
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);
  testBinaryOpExhaustive(
      "ushl_sat", KnownBits::ushl_sat,
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.uge(N2.getBitWidth()))
          return std::nullopt;
        return N1.ushl_sat(N2);
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);
  testBinaryOpExhaustive(
      "shl",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::shl(Known1, Known2);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.uge(N2.getBitWidth()))
          return std::nullopt;
        return N1.shl(N2);
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);
  testBinaryOpExhaustive(
      "ushl_ov",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::shl(Known1, Known2, /*NUW=*/true);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        bool Overflow;
        APInt Res = N1.ushl_ov(N2, Overflow);
        if (Overflow)
          return std::nullopt;
        return Res;
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);
  testBinaryOpExhaustive(
      "shl nsw",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::shl(Known1, Known2, /*NUW=*/false, /*NSW=*/true);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        bool Overflow;
        APInt Res = N1.sshl_ov(N2, Overflow);
        if (Overflow)
          return std::nullopt;
        return Res;
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);
  testBinaryOpExhaustive(
      "shl nuw",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::shl(Known1, Known2, /*NUW=*/true, /*NSW=*/true);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        bool OverflowUnsigned, OverflowSigned;
        APInt Res = N1.ushl_ov(N2, OverflowUnsigned);
        (void)N1.sshl_ov(N2, OverflowSigned);
        if (OverflowUnsigned || OverflowSigned)
          return std::nullopt;
        return Res;
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);

  testBinaryOpExhaustive(
      "lshr",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::lshr(Known1, Known2);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.uge(N2.getBitWidth()))
          return std::nullopt;
        return N1.lshr(N2);
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);
  testBinaryOpExhaustive(
      "lshr exact",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::lshr(Known1, Known2, /*ShAmtNonZero=*/false,
                               /*Exact=*/true);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.uge(N2.getBitWidth()))
          return std::nullopt;
        if (!N1.extractBits(N2.getZExtValue(), 0).isZero())
          return std::nullopt;
        return N1.lshr(N2);
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);
  testBinaryOpExhaustive(
      "ashr",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::ashr(Known1, Known2);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.uge(N2.getBitWidth()))
          return std::nullopt;
        return N1.ashr(N2);
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);
  testBinaryOpExhaustive(
      "ashr exact",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::ashr(Known1, Known2, /*ShAmtNonZero=*/false,
                               /*Exact=*/true);
      },
      [](const APInt &N1, const APInt &N2) -> std::optional<APInt> {
        if (N2.uge(N2.getBitWidth()))
          return std::nullopt;
        if (!N1.extractBits(N2.getZExtValue(), 0).isZero())
          return std::nullopt;
        return N1.ashr(N2);
      },
      /*CheckOptimality=*/true, /*RefinePoisonToZero=*/true);
  testBinaryOpExhaustive(
      "mul",
      [](const KnownBits &Known1, const KnownBits &Known2) {
        return KnownBits::mul(Known1, Known2);
      },
      [](const APInt &N1, const APInt &N2) { return N1 * N2; },
      /*CheckOptimality=*/false);
  testBinaryOpExhaustive(
      "mulhs", KnownBits::mulhs,
      [](const APInt &N1, const APInt &N2) { return APIntOps::mulhs(N1, N2); },
      /*CheckOptimality=*/false);
  testBinaryOpExhaustive(
      "mulhu", KnownBits::mulhu,
      [](const APInt &N1, const APInt &N2) { return APIntOps::mulhu(N1, N2); },
      /*CheckOptimality=*/false);

  testBinaryOpExhaustive("avgFloorS", KnownBits::avgFloorS,
                         APIntOps::avgFloorS);

  testBinaryOpExhaustive("avgFloorU", KnownBits::avgFloorU,
                         APIntOps::avgFloorU);

  testBinaryOpExhaustive("avgCeilU", KnownBits::avgCeilU, APIntOps::avgCeilU);

  testBinaryOpExhaustive("avgCeilS", KnownBits::avgCeilS, APIntOps::avgCeilS);

  testBinaryOpExhaustive("clmul", KnownBits::clmul, APIntOps::clmul);
  testBinaryOpExhaustive("pext", KnownBits::pext, APIntOps::pext);
  testBinaryOpExhaustive("pdep", KnownBits::pdep, APIntOps::pdep);
}

TEST(KnownBitsTest, UnaryExhaustive) {
  testUnaryOpExhaustive(
      "abs", [](const KnownBits &Known) { return Known.abs(); },
      [](const APInt &N) { return N.abs(); });

  testUnaryOpExhaustive(
      "abs(true)", [](const KnownBits &Known) { return Known.abs(true); },
      [](const APInt &N) -> std::optional<APInt> {
        if (N.isMinSignedValue())
          return std::nullopt;
        return N.abs();
      });

  testUnaryOpExhaustive(
      "blsi", [](const KnownBits &Known) { return Known.blsi(); },
      [](const APInt &N) { return N & -N; });
  testUnaryOpExhaustive(
      "blsmsk", [](const KnownBits &Known) { return Known.blsmsk(); },
      [](const APInt &N) { return N ^ (N - 1); });

  testUnaryOpExhaustive(
      "add self",
      [](const KnownBits &Known) {
        return KnownBits::add(Known, Known, /*NSW=*/false, /*NUW=*/false,
                              /*SelfAdd=*/true);
      },
      [](const APInt &N) { return N + N; }, /*CheckOptimality=*/true);

  testUnaryOpExhaustive(
      "mul self",
      [](const KnownBits &Known) {
        return KnownBits::mul(Known, Known, /*SelfMultiply=*/true);
      },
      [](const APInt &N) { return N * N; }, /*CheckOptimality=*/false);
}

TEST(KnownBitsTest, CtlzExhaustive) {
  for (bool ZeroIsPoison : {false, true}) {
    testUnaryOpExhaustive(
        "ctlz",
        [=](const KnownBits &Known) { return Known.ctlz(ZeroIsPoison); },
        [=](const APInt &N) -> std::optional<APInt> {
          if (ZeroIsPoison && N.isZero())
            return std::nullopt;
          return APInt(N.getBitWidth(), N.countl_zero());
        });
  }
}

TEST(KnownBitsTest, Ctlz) {
  for (unsigned Bits : {1, 3, 7, 8, 31, 32, 64, 65, 128}) {
    KnownBits Known = KnownBits::makeConstant(APInt(Bits, 0));
    EXPECT_EQ(Known.ctlz(), KnownBits::makeConstant(APInt(Bits, Bits)));
    EXPECT_TRUE(Known.ctlz(/*ZeroIsPoison=*/true).isZero());

    for (unsigned I = 0; I < Bits; ++I) {
      Known = KnownBits::makeConstant(APInt::getOneBitSet(Bits, I));
      KnownBits Expected = KnownBits::makeConstant(APInt(Bits, Bits - I - 1));
      EXPECT_EQ(Known.ctlz(), Expected);
      EXPECT_EQ(Known.ctlz(/*ZeroIsPoison=*/true), Expected);
    }

    // All unknown: every count from 0 through Bits (or Bits - 1 if the zero
    // input is poison) is possible, so exactly the bits above the largest
    // count are known zero.
    Known.resetAll();
    for (bool ZeroIsPoison : {false, true}) {
      KnownBits Expected(Bits);
      Expected.Zero.setBitsFrom(bit_width(Bits - ZeroIsPoison));
      EXPECT_EQ(Known.ctlz(ZeroIsPoison), Expected);
    }

    if (Bits < 3)
      continue;

    // Only counts 0 and 2 are possible, so the low result bit stays zero.
    Known = KnownBits::makeConstant(APInt::getOneBitSet(Bits, Bits - 3));
    Known.Zero.clearBit(Bits - 1);
    KnownBits Expected(Bits);
    Expected.Zero = ~APInt(Bits, 2);
    EXPECT_EQ(Known.ctlz(), Expected);
    EXPECT_EQ(Known.ctlz(/*ZeroIsPoison=*/true), Expected);

    // Zero input is possible alongside count 2.
    Known = KnownBits::makeConstant(APInt(Bits, 0));
    Known.Zero.clearBit(Bits - 3);
    Expected = KnownBits::makeConstant(APInt(Bits, 2));
    EXPECT_EQ(Known.ctlz(/*ZeroIsPoison=*/true), Expected);
    Expected =
        Expected.intersectWith(KnownBits::makeConstant(APInt(Bits, Bits)));
    EXPECT_EQ(Known.ctlz(), Expected);
  }
}

TEST(KnownBitsTest, NonZeroDenomSDiv) {
  KnownBits Num = KnownBits::makeConstant(APInt(4, -8, true));

  KnownBits X(4);
  KnownBits Mask = KnownBits::makeConstant(APInt(4, 0b0100));
  KnownBits Denom = X & Mask;

  KnownBits Result = KnownBits::sdiv(Num, Denom);

  KnownBits Answer(4);
  Answer.One.setHighBits(3);

  EXPECT_EQ(Result, Answer);
}

TEST(KnownBitsTest, NonZeroDenomSDivI8) {
  KnownBits Num = KnownBits::makeConstant(APInt(8, -128, true));

  // 0b0??????? -> minimum non-zero denominator is 1.
  {
    KnownBits X(8);
    KnownBits Mask = KnownBits::makeConstant(APInt(8, 0b01111111));
    KnownBits Denom = X & Mask;

    KnownBits Result = KnownBits::sdiv(Num, Denom);

    KnownBits Answer(8);
    Answer.One.setHighBits(1);

    EXPECT_EQ(Result, Answer);
  }

  // 0b0??????0 -> minimum non-zero denominator is 2.
  {
    KnownBits X(8);
    KnownBits Mask = KnownBits::makeConstant(APInt(8, 0b01111110));
    KnownBits Denom = X & Mask;

    KnownBits Result = KnownBits::sdiv(Num, Denom);

    KnownBits Answer(8);
    Answer.One.setHighBits(2);

    EXPECT_EQ(Result, Answer);
  }

  // 0b0000000? -> minimum non-zero denominator is 1.
  {
    KnownBits X(8);
    KnownBits Mask = KnownBits::makeConstant(APInt(8, 0b00000001));
    KnownBits Denom = X & Mask;

    KnownBits Result = KnownBits::sdiv(Num, Denom);

    KnownBits Answer(8);
    Answer.One.setHighBits(1);

    EXPECT_EQ(Result, Answer);
  }

  // 0b000000?? -> minimum non-zero denominator is 1.
  {
    KnownBits X(8);
    KnownBits Mask = KnownBits::makeConstant(APInt(8, 0b00000011));
    KnownBits Denom = X & Mask;

    KnownBits Result = KnownBits::sdiv(Num, Denom);

    KnownBits Answer(8);
    Answer.One.setHighBits(1);

    EXPECT_EQ(Result, Answer);
  }

  // 0b00000?0? -> minimum non-zero denominator is 1.
  {
    KnownBits X(8);
    KnownBits Mask = KnownBits::makeConstant(APInt(8, 0b00000101));
    KnownBits Denom = X & Mask;

    KnownBits Result = KnownBits::sdiv(Num, Denom);

    KnownBits Answer(8);
    Answer.One.setHighBits(1);

    EXPECT_EQ(Result, Answer);
  }

  // 0b000000?0 -> minimum non-zero denominator is 2.
  {
    KnownBits X(8);
    KnownBits Mask = KnownBits::makeConstant(APInt(8, 0b00000010));
    KnownBits Denom = X & Mask;

    KnownBits Result = KnownBits::sdiv(Num, Denom);

    KnownBits Answer(8);
    Answer.One.setHighBits(2);

    EXPECT_EQ(Result, Answer);
  }

  // 0b0?000000 -> minimum non-zero denominator is 64.
  {
    KnownBits X(8);
    KnownBits Mask = KnownBits::makeConstant(APInt(8, 0b01000000));
    KnownBits Denom = X & Mask;

    KnownBits Result = KnownBits::sdiv(Num, Denom);

    KnownBits Answer(8);
    Answer.One.setHighBits(7);

    EXPECT_EQ(Result, Answer);
  }
}

TEST(KnownBitsTest, NonZeroDenomSDivI32) {
  KnownBits Num = KnownBits::makeConstant(APInt(32, INT32_MIN, true));

  KnownBits X(32);
  KnownBits Mask = KnownBits::makeConstant(APInt(32, 0x00000002));
  KnownBits Denom = X & Mask;

  KnownBits Result = KnownBits::sdiv(Num, Denom);

  KnownBits Answer(32);
  Answer.One.setHighBits(2);

  EXPECT_EQ(Result, Answer);
}

TEST(KnownBitsTest, FunnelShiftExhaustive) {
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known1) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known2) {
      if (Known1.hasConflict() || Known2.hasConflict())
        return;

      for (unsigned ShAmt = 0; ShAmt < Bits; ShAmt++) {
        KnownBits FSHLResult(Bits), FSHRResult(Bits);
        FSHLResult.setAllConflict();
        FSHRResult.setAllConflict();

        ForeachNumInKnownBits(Known1, [&](const APInt &N1) {
          ForeachNumInKnownBits(Known2, [&](const APInt &N2) {
            APInt FSHL = APIntOps::fshl(N1, N2, APInt(Bits, ShAmt));
            FSHLResult.One &= FSHL;
            FSHLResult.Zero &= ~FSHL;
            APInt FSHR = APIntOps::fshr(N1, N2, APInt(Bits, ShAmt));
            FSHRResult.One &= FSHR;
            FSHRResult.Zero &= ~FSHR;
          });
        });

        const APInt Amt(Bits, ShAmt);
        KnownBits ComputeFSHL = KnownBits::fshl(Known1, Known2, Amt);
        KnownBits ComputeFSHR = KnownBits::fshr(Known1, Known2, Amt);
        EXPECT_TRUE(FSHLResult.Zero.isSubsetOf(ComputeFSHL.Zero) &&
                    FSHLResult.One.isSubsetOf(ComputeFSHL.One));
        EXPECT_TRUE(FSHRResult.Zero.isSubsetOf(ComputeFSHR.Zero) &&
                    FSHRResult.One.isSubsetOf(ComputeFSHR.One));
      }
    });
  });
}

TEST(KnownBitsTest, WideShifts) {
  unsigned BitWidth = 128;
  KnownBits Unknown(BitWidth);
  KnownBits AllOnes = KnownBits::makeConstant(APInt::getAllOnes(BitWidth));

  KnownBits ShlResult(BitWidth);
  ShlResult.makeNegative();
  EXPECT_EQ(KnownBits::shl(AllOnes, Unknown), ShlResult);
  KnownBits LShrResult(BitWidth);
  LShrResult.One.setBit(0);
  EXPECT_EQ(KnownBits::lshr(AllOnes, Unknown), LShrResult);
  EXPECT_EQ(KnownBits::ashr(AllOnes, Unknown), AllOnes);
  EXPECT_EQ(KnownBits::sshl_sat(AllOnes, Unknown), ShlResult);
  EXPECT_EQ(KnownBits::ushl_sat(AllOnes, Unknown), AllOnes);
}

TEST(KnownBitsTest, ICmpExhaustive) {
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known1) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known2) {
      bool AllEQ = true, NoneEQ = true;
      bool AllNE = true, NoneNE = true;
      bool AllUGT = true, NoneUGT = true;
      bool AllUGE = true, NoneUGE = true;
      bool AllULT = true, NoneULT = true;
      bool AllULE = true, NoneULE = true;
      bool AllSGT = true, NoneSGT = true;
      bool AllSGE = true, NoneSGE = true;
      bool AllSLT = true, NoneSLT = true;
      bool AllSLE = true, NoneSLE = true;

      ForeachNumInKnownBits(Known1, [&](const APInt &N1) {
        ForeachNumInKnownBits(Known2, [&](const APInt &N2) {
          AllEQ &= N1.eq(N2);
          AllNE &= N1.ne(N2);
          AllUGT &= N1.ugt(N2);
          AllUGE &= N1.uge(N2);
          AllULT &= N1.ult(N2);
          AllULE &= N1.ule(N2);
          AllSGT &= N1.sgt(N2);
          AllSGE &= N1.sge(N2);
          AllSLT &= N1.slt(N2);
          AllSLE &= N1.sle(N2);
          NoneEQ &= !N1.eq(N2);
          NoneNE &= !N1.ne(N2);
          NoneUGT &= !N1.ugt(N2);
          NoneUGE &= !N1.uge(N2);
          NoneULT &= !N1.ult(N2);
          NoneULE &= !N1.ule(N2);
          NoneSGT &= !N1.sgt(N2);
          NoneSGE &= !N1.sge(N2);
          NoneSLT &= !N1.slt(N2);
          NoneSLE &= !N1.sle(N2);
        });
      });

      std::optional<bool> KnownEQ = KnownBits::eq(Known1, Known2);
      std::optional<bool> KnownNE = KnownBits::ne(Known1, Known2);
      std::optional<bool> KnownUGT = KnownBits::ugt(Known1, Known2);
      std::optional<bool> KnownUGE = KnownBits::uge(Known1, Known2);
      std::optional<bool> KnownULT = KnownBits::ult(Known1, Known2);
      std::optional<bool> KnownULE = KnownBits::ule(Known1, Known2);
      std::optional<bool> KnownSGT = KnownBits::sgt(Known1, Known2);
      std::optional<bool> KnownSGE = KnownBits::sge(Known1, Known2);
      std::optional<bool> KnownSLT = KnownBits::slt(Known1, Known2);
      std::optional<bool> KnownSLE = KnownBits::sle(Known1, Known2);

      if (Known1.hasConflict() || Known2.hasConflict())
        return;

      EXPECT_EQ(AllEQ || NoneEQ, KnownEQ.has_value());
      EXPECT_EQ(AllNE || NoneNE, KnownNE.has_value());
      EXPECT_EQ(AllUGT || NoneUGT, KnownUGT.has_value());
      EXPECT_EQ(AllUGE || NoneUGE, KnownUGE.has_value());
      EXPECT_EQ(AllULT || NoneULT, KnownULT.has_value());
      EXPECT_EQ(AllULE || NoneULE, KnownULE.has_value());
      EXPECT_EQ(AllSGT || NoneSGT, KnownSGT.has_value());
      EXPECT_EQ(AllSGE || NoneSGE, KnownSGE.has_value());
      EXPECT_EQ(AllSLT || NoneSLT, KnownSLT.has_value());
      EXPECT_EQ(AllSLE || NoneSLE, KnownSLE.has_value());

      EXPECT_EQ(AllEQ, KnownEQ.has_value() && *KnownEQ);
      EXPECT_EQ(AllNE, KnownNE.has_value() && *KnownNE);
      EXPECT_EQ(AllUGT, KnownUGT.has_value() && *KnownUGT);
      EXPECT_EQ(AllUGE, KnownUGE.has_value() && *KnownUGE);
      EXPECT_EQ(AllULT, KnownULT.has_value() && *KnownULT);
      EXPECT_EQ(AllULE, KnownULE.has_value() && *KnownULE);
      EXPECT_EQ(AllSGT, KnownSGT.has_value() && *KnownSGT);
      EXPECT_EQ(AllSGE, KnownSGE.has_value() && *KnownSGE);
      EXPECT_EQ(AllSLT, KnownSLT.has_value() && *KnownSLT);
      EXPECT_EQ(AllSLE, KnownSLE.has_value() && *KnownSLE);

      EXPECT_EQ(NoneEQ, KnownEQ.has_value() && !*KnownEQ);
      EXPECT_EQ(NoneNE, KnownNE.has_value() && !*KnownNE);
      EXPECT_EQ(NoneUGT, KnownUGT.has_value() && !*KnownUGT);
      EXPECT_EQ(NoneUGE, KnownUGE.has_value() && !*KnownUGE);
      EXPECT_EQ(NoneULT, KnownULT.has_value() && !*KnownULT);
      EXPECT_EQ(NoneULE, KnownULE.has_value() && !*KnownULE);
      EXPECT_EQ(NoneSGT, KnownSGT.has_value() && !*KnownSGT);
      EXPECT_EQ(NoneSGE, KnownSGE.has_value() && !*KnownSGE);
      EXPECT_EQ(NoneSLT, KnownSLT.has_value() && !*KnownSLT);
      EXPECT_EQ(NoneSLE, KnownSLE.has_value() && !*KnownSLE);
    });
  });
}

TEST(KnownBitsTest, GetMinMaxVal) {
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known) {
    APInt Min = APInt::getMaxValue(Bits);
    APInt Max = APInt::getMinValue(Bits);
    ForeachNumInKnownBits(Known, [&](const APInt &N) {
      Min = APIntOps::umin(Min, N);
      Max = APIntOps::umax(Max, N);
    });
    if (!Known.hasConflict()) {
      EXPECT_EQ(Min, Known.getMinValue());
      EXPECT_EQ(Max, Known.getMaxValue());
    }
  });
}

TEST(KnownBitsTest, GetSignedMinMaxVal) {
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known) {
    APInt Min = APInt::getSignedMaxValue(Bits);
    APInt Max = APInt::getSignedMinValue(Bits);
    ForeachNumInKnownBits(Known, [&](const APInt &N) {
      Min = APIntOps::smin(Min, N);
      Max = APIntOps::smax(Max, N);
    });
    if (!Known.hasConflict()) {
      EXPECT_EQ(Min, Known.getSignedMinValue());
      EXPECT_EQ(Max, Known.getSignedMaxValue());
    }
  });
}

TEST(KnownBitsTest, CountMaxActiveBits) {
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known) {
    unsigned Expected = 0;
    ForeachNumInKnownBits(Known, [&](const APInt &N) {
      Expected = std::max(Expected, N.getActiveBits());
    });
    if (!Known.hasConflict()) {
      EXPECT_EQ(Expected, Known.countMaxActiveBits());
    }
  });
}

TEST(KnownBitsTest, CountMaxSignificantBits) {
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known) {
    unsigned Expected = 0;
    ForeachNumInKnownBits(Known, [&](const APInt &N) {
      Expected = std::max(Expected, N.getSignificantBits());
    });
    if (!Known.hasConflict()) {
      EXPECT_EQ(Expected, Known.countMaxSignificantBits());
    }
  });
}

TEST(KnownBitsTest, SExtOrTrunc) {
  const unsigned NarrowerSize = 4;
  const unsigned BaseSize = 6;
  const unsigned WiderSize = 8;
  APInt NegativeFitsNarrower(BaseSize, -4, /*isSigned=*/true);
  APInt NegativeDoesntFitNarrower(BaseSize, -28, /*isSigned=*/true);
  APInt PositiveFitsNarrower(BaseSize, 14);
  APInt PositiveDoesntFitNarrower(BaseSize, 36);
  auto InitKnownBits = [&](KnownBits &Res, const APInt &Input) {
    Res = KnownBits(Input.getBitWidth());
    Res.One = Input;
    Res.Zero = ~Input;
  };

  for (unsigned Size : {NarrowerSize, BaseSize, WiderSize}) {
    for (const APInt &Input :
         {NegativeFitsNarrower, NegativeDoesntFitNarrower, PositiveFitsNarrower,
          PositiveDoesntFitNarrower}) {
      KnownBits Test;
      InitKnownBits(Test, Input);
      KnownBits Baseline;
      InitKnownBits(Baseline, Input.sextOrTrunc(Size));
      Test = Test.sextOrTrunc(Size);
      EXPECT_EQ(Test, Baseline);
    }
  }
}

TEST(KnownBitsTest, SExtInReg) {
  unsigned Bits = 4;
  for (unsigned FromBits = 1; FromBits <= Bits; ++FromBits) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known) {
      APInt CommonOne = APInt::getAllOnes(Bits);
      APInt CommonZero = APInt::getAllOnes(Bits);
      unsigned ExtBits = Bits - FromBits;
      ForeachNumInKnownBits(Known, [&](const APInt &N) {
        APInt Ext = N << ExtBits;
        Ext.ashrInPlace(ExtBits);
        CommonOne &= Ext;
        CommonZero &= ~Ext;
      });
      KnownBits KnownSExtInReg = Known.sextInReg(FromBits);
      if (!Known.hasConflict()) {
        EXPECT_EQ(CommonOne, KnownSExtInReg.One);
        EXPECT_EQ(CommonZero, KnownSExtInReg.Zero);
      }
    });
  }
}

TEST(KnownBitsTest, CommonBitsSet) {
  unsigned Bits = 4;
  ForeachKnownBits(Bits, [&](const KnownBits &Known1) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known2) {
      bool HasCommonBitsSet = false;
      ForeachNumInKnownBits(Known1, [&](const APInt &N1) {
        ForeachNumInKnownBits(Known2, [&](const APInt &N2) {
          HasCommonBitsSet |= N1.intersects(N2);
        });
      });
      if (!Known1.hasConflict() && !Known2.hasConflict()) {
        EXPECT_EQ(!HasCommonBitsSet,
                  KnownBits::haveNoCommonBitsSet(Known1, Known2));
      }
    });
  });
}

TEST(KnownBitsTest, ConcatBits) {
  unsigned Bits = 4;
  for (unsigned LoBits = 1; LoBits < Bits; ++LoBits) {
    unsigned HiBits = Bits - LoBits;
    ForeachKnownBits(LoBits, [&](const KnownBits &KnownLo) {
      ForeachKnownBits(HiBits, [&](const KnownBits &KnownHi) {
        KnownBits KnownAll = KnownHi.concat(KnownLo);

        EXPECT_EQ(KnownLo.countMinPopulation() + KnownHi.countMinPopulation(),
                  KnownAll.countMinPopulation());
        EXPECT_EQ(KnownLo.countMaxPopulation() + KnownHi.countMaxPopulation(),
                  KnownAll.countMaxPopulation());

        KnownBits ExtractLo = KnownAll.extractBits(LoBits, 0);
        KnownBits ExtractHi = KnownAll.extractBits(HiBits, LoBits);

        EXPECT_EQ(KnownLo.One.getZExtValue(), ExtractLo.One.getZExtValue());
        EXPECT_EQ(KnownHi.One.getZExtValue(), ExtractHi.One.getZExtValue());
        EXPECT_EQ(KnownLo.Zero.getZExtValue(), ExtractLo.Zero.getZExtValue());
        EXPECT_EQ(KnownHi.Zero.getZExtValue(), ExtractHi.Zero.getZExtValue());
      });
    });
  }
}

TEST(KnownBitsTest, MulExhaustive) {
  for (unsigned Bits : {1, 4}) {
    ForeachKnownBits(Bits, [&](const KnownBits &Known1) {
      ForeachKnownBits(Bits, [&](const KnownBits &Known2) {
        KnownBits Computed = KnownBits::mul(Known1, Known2);
        KnownBits Exact(Bits);
        Exact.Zero.setAllBits();
        Exact.One.setAllBits();

        ForeachNumInKnownBits(Known1, [&](const APInt &N1) {
          ForeachNumInKnownBits(Known2, [&](const APInt &N2) {
            APInt Res = N1 * N2;
            Exact.One &= Res;
            Exact.Zero &= ~Res;
          });
        });

        if (!Exact.hasConflict()) {
          // Check that the result is optimal for the contiguous known low order
          // bits.
          APInt Mask = APInt::getLowBitsSet(
              Bits, (Exact.Zero | Exact.One).countTrailingOnes());
          Exact.Zero &= Mask;
          Exact.One &= Mask;
          Computed.Zero &= Mask;
          Computed.One &= Mask;
          EXPECT_TRUE(checkResult("mul", Exact, Computed, {Known1, Known2},
                                  /*CheckOptimality=*/true));
        }
      });
    });
  }
}

TEST(KnownBitsTest, ReduceAddExhaustive) {
  unsigned Bits = 4;
  for (unsigned NumElts : {2, 4, 5}) {
    ForeachKnownBits(Bits, [&](const KnownBits &EltKnown) {
      KnownBits Computed = EltKnown.reduceAdd(NumElts);
      KnownBits Exact(Bits);
      Exact.Zero.setAllBits();
      Exact.One.setAllBits();

      llvm::function_ref<void(unsigned, APInt)> EnumerateCombinations;
      auto EnumerateCombinationsImpl = [&](unsigned Depth, APInt CurrentSum) {
        if (Depth == NumElts) {
          Exact.One &= CurrentSum;
          Exact.Zero &= ~CurrentSum;
          return;
        }
        ForeachNumInKnownBits(EltKnown, [&](const APInt &Elt) {
          EnumerateCombinations(Depth + 1, CurrentSum + Elt);
        });
      };
      EnumerateCombinations = EnumerateCombinationsImpl;

      // Here we recursively generate NumElts unique elements matching known
      // bits and collect exact known bits for all possible combinations.
      EnumerateCombinations(0, APInt(Bits, 0));

      if (!Exact.hasConflict()) {
        EXPECT_TRUE(
            checkResult("reduceAdd", Exact, Computed, {EltKnown}, false));
      }
    });
  }
}

TEST(KnownBitsTest, TruncateSatExhaustive) {
  for (unsigned FromBits : {4, 8}) {
    for (unsigned ToBits = 1; ToBits < FromBits; ++ToBits) {
      ForeachKnownBits(FromBits, [&](const KnownBits &Known) {
        // Test truncSSat
        {
          KnownBits Computed = Known.truncSSat(ToBits);
          KnownBits Exact(ToBits);
          Exact.Zero.setAllBits();
          Exact.One.setAllBits();

          ForeachNumInKnownBits(Known, [&](const APInt &N) {
            APInt Res = N.truncSSat(ToBits);
            Exact.One &= Res;
            Exact.Zero &= ~Res;
          });

          if (!Exact.hasConflict()) {
            EXPECT_TRUE(
                checkResult("truncSSat", Exact, Computed, {Known}, true));
          }
        }

        // Test truncSSatU
        {
          KnownBits Computed = Known.truncSSatU(ToBits);
          KnownBits Exact(ToBits);
          Exact.Zero.setAllBits();
          Exact.One.setAllBits();

          ForeachNumInKnownBits(Known, [&](const APInt &N) {
            APInt Res = N.truncSSatU(ToBits);
            Exact.One &= Res;
            Exact.Zero &= ~Res;
          });

          if (!Exact.hasConflict()) {
            EXPECT_TRUE(
                checkResult("truncSSatU", Exact, Computed, {Known}, true));
          }
        }

        // Test truncUSat
        {
          KnownBits Computed = Known.truncUSat(ToBits);
          KnownBits Exact(ToBits);
          Exact.Zero.setAllBits();
          Exact.One.setAllBits();

          ForeachNumInKnownBits(Known, [&](const APInt &N) {
            APInt Res = N.truncUSat(ToBits);
            Exact.One &= Res;
            Exact.Zero &= ~Res;
          });

          if (!Exact.hasConflict()) {
            EXPECT_TRUE(
                checkResult("truncUSat", Exact, Computed, {Known}, true));
          }
        }
      });
    }
  }
}

TEST(KnownBitsTest, TightenDivisionBounds) {
  KnownBits LHS(8);
  KnownBits RHS(8);

  // LHS = 0101 0??? (80-87)
  LHS.One = APInt(8, 0x50);  // 0101 0000
  LHS.Zero = APInt(8, 0xA8); // 1010 1000

  // RHS = 0000 10?? (8-11)
  RHS.One = APInt(8, 0x08);  // 0000 1000
  RHS.Zero = APInt(8, 0xF4); // 1111 0100

  // We try first with Exact set to false to get the result without tighter
  // bounds
  KnownBits InexactRes = KnownBits::udiv(LHS, RHS, /*Exact=*/false);

  // Lower Bound: 0000 0111 (7)
  // Upper Bound: 0000 1010 (10)
  // Expected Inexact result: 0000 ????
  // Only 4 Known bits are expected
  EXPECT_EQ(InexactRes.Zero, APInt(8, 0xF0)); // 11110000
  EXPECT_EQ(InexactRes.One, APInt(8, 0x00));  // 00000000
  EXPECT_FALSE(InexactRes.hasConflict());

  // We set now Exact to true to test the difference
  KnownBits Res = KnownBits::udiv(LHS, RHS, /*Exact=*/true);

  // Lower Bound: 0000 1000 (8)
  // Upper Bound: 0000 1010 (10)
  // Expected result: 0000 10??
  // We get 6 known bits when tightening the bounds, 2 more than with Exact set
  // to False
  EXPECT_EQ(Res.Zero, APInt(8, 0xF4)); // 11110100
  EXPECT_EQ(Res.One, APInt(8, 0x08));  // 00001000
  EXPECT_FALSE(Res.hasConflict());
}

TEST(KnownBitsTest, ExactDivOddQuotient) {
  // Exact division where tz(LHS) must equal tz(RHS) implies an odd quotient.
  {
    // LHS = 0b??????1?, RHS = 0b???????0 => tz(LHS) <= 1, tz(RHS) >= 1.
    // Exact division forces tz(LHS) == tz(RHS) == 1, so the quotient is odd.
    KnownBits LHS(8);
    LHS.One = APInt(8, 0b00000010);
    KnownBits RHS(8);
    RHS.Zero = APInt(8, 0b00000001);

    KnownBits UDivExact = KnownBits::udiv(LHS, RHS, /*Exact=*/true);
    EXPECT_TRUE(UDivExact.One[0]);
    EXPECT_FALSE(UDivExact.hasConflict());

    KnownBits SDivExact = KnownBits::sdiv(LHS, RHS, /*Exact=*/true);
    EXPECT_TRUE(SDivExact.One[0]);
    EXPECT_FALSE(SDivExact.hasConflict());

    // Without exact, bit 0 is not known to be 1.
    EXPECT_FALSE(KnownBits::udiv(LHS, RHS, /*Exact=*/false).One[0]);
    EXPECT_FALSE(KnownBits::sdiv(LHS, RHS, /*Exact=*/false).One[0]);
  }

  {
    // LHS = 0b?????1??, RHS = 0b??????00 => tz(LHS) <= 2, tz(RHS) >= 2.
    KnownBits LHS(8);
    LHS.One = APInt(8, 0b00000100);
    KnownBits RHS(8);
    RHS.Zero = APInt(8, 0b00000011);

    EXPECT_TRUE(KnownBits::udiv(LHS, RHS, /*Exact=*/true).One[0]);
    EXPECT_TRUE(KnownBits::sdiv(LHS, RHS, /*Exact=*/true).One[0]);
  }

  {
    // Negative test: LHS = 0b?????1??, RHS = 0b???????0 => MaxTZ = 1.
    // Quotient may be even (4 / 2 = 2) or odd (4 / 4 = 1).
    KnownBits LHS(8);
    LHS.One = APInt(8, 0b00000100);
    KnownBits RHS(8);
    RHS.Zero = APInt(8, 0b00000001);

    EXPECT_FALSE(KnownBits::udiv(LHS, RHS, /*Exact=*/true).One[0]);
    EXPECT_FALSE(KnownBits::sdiv(LHS, RHS, /*Exact=*/true).One[0]);
  }

  {
    // Odd LHS with unknown RHS (subsumed special case): quotient must be odd.
    KnownBits LHS(8);
    LHS.One = APInt(8, 0b00000001);
    KnownBits RHS(8);

    EXPECT_TRUE(KnownBits::udiv(LHS, RHS, /*Exact=*/true).One[0]);
    EXPECT_TRUE(KnownBits::sdiv(LHS, RHS, /*Exact=*/true).One[0]);
  }
}

} // end anonymous namespace
