//===- KnownFPClassTest.cpp - KnownFPClass tests --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/KnownFPClass.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/Support/KnownBits.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

static void expectConstant(const char *SemanticsName, const char *ValueName,
                           const fltSemantics &Semantics, APInt ValueBits,
                           FPClassTest PositiveClass, bool Negative) {
  if (Negative)
    ValueBits.setBit(Semantics.sizeInBits - 1);

  SCOPED_TRACE(testing::Message()
               << SemanticsName << ' ' << (Negative ? "negative " : "positive ")
               << ValueName);
  KnownFPClass Known =
      KnownFPClass::bitcast(Semantics, KnownBits::makeConstant(ValueBits));
  FPClassTest ExpectedClass =
      Negative ? llvm::fneg(PositiveClass) : PositiveClass;
  EXPECT_EQ(ExpectedClass, Known.getKnownFPClasses());
  EXPECT_EQ(Negative, Known.getSignBit());
}

TEST(KnownFPClassTest, BitcastExhaustiveIEEEHalf) {
  const fltSemantics &Semantics = APFloat::IEEEhalf();

  for (uint64_t RawBits = 0; RawBits != (1u << 16); ++RawBits) {
    APInt ValueBits(16, RawBits);
    KnownFPClass Known =
        KnownFPClass::bitcast(Semantics, KnownBits::makeConstant(ValueBits));
    KnownFPClass Expected(APFloat(Semantics, ValueBits));

    ASSERT_EQ(Expected.getKnownFPClasses(), Known.getKnownFPClasses())
        << RawBits;
    ASSERT_EQ(Expected.getSignBit(), Known.getSignBit()) << RawBits;
  }
}

TEST(KnownFPClassTest, BitcastConflict) {
  const fltSemantics &Semantics = APFloat::IEEEsingle();
  KnownBits Bits(Semantics.sizeInBits);
  Bits.setAllConflict();

  ASSERT_TRUE(Bits.hasConflict());
  KnownFPClass Known = KnownFPClass::bitcast(Semantics, Bits);
  EXPECT_EQ(fcAllFlags, Known.getKnownFPClasses());
  EXPECT_EQ(std::nullopt, Known.getSignBit());
}

TEST(KnownFPClassTest, BitcastPartialConflict) {
  const fltSemantics &Semantics = APFloat::IEEEsingle();
  KnownBits Bits(Semantics.sizeInBits);
  Bits.Zero.setAllBits();
  Bits.One.setBit(0);

  ASSERT_TRUE(Bits.hasConflict());
  KnownFPClass Known = KnownFPClass::bitcast(Semantics, Bits);
  EXPECT_EQ(fcAllFlags, Known.getKnownFPClasses());
  EXPECT_EQ(std::nullopt, Known.getSignBit());
}

TEST(KnownFPClassTest, BitcastConstant) {
  struct SemanticsCase {
    const char *Name;
    const fltSemantics *Semantics;
  };

  for (const SemanticsCase &TestCase :
       {SemanticsCase{"ieee_binary16", &APFloat::IEEEhalf()},
        SemanticsCase{"bfloat16", &APFloat::BFloat()},
        SemanticsCase{"ieee_binary32", &APFloat::IEEEsingle()},
        SemanticsCase{"ieee_binary64", &APFloat::IEEEdouble()},
        SemanticsCase{"ieee_binary128", &APFloat::IEEEquad()},
        SemanticsCase{"x87float80", &APFloat::x87DoubleExtended()}}) {
    const fltSemantics &Semantics = *TestCase.Semantics;
    const unsigned BitWidth = Semantics.sizeInBits;
    const APInt AllOnesPayload = APInt::getAllOnes(BitWidth);
    APInt SNaNLSBSetPayload =
        APFloat::getInf(Semantics).bitcastToAPInt() | APInt(BitWidth, 1);
    APFloat MaxSubnormal = APFloat::getSmallestNormalized(Semantics);
    ASSERT_EQ(APFloat::opOK, MaxSubnormal.next(/*nextDown=*/true));

    for (bool Negative : {false, true}) {
      expectConstant(TestCase.Name, "0.0", Semantics,
                     APFloat::getZero(Semantics).bitcastToAPInt(), fcPosZero,
                     Negative);
      expectConstant(TestCase.Name, "min_subnormal", Semantics,
                     APFloat::getSmallest(Semantics).bitcastToAPInt(),
                     fcPosSubnormal, Negative);
      expectConstant(TestCase.Name, "max_subnormal", Semantics,
                     MaxSubnormal.bitcastToAPInt(), fcPosSubnormal, Negative);
      expectConstant(TestCase.Name, "min_normal", Semantics,
                     APFloat::getSmallestNormalized(Semantics).bitcastToAPInt(),
                     fcPosNormal, Negative);
      expectConstant(TestCase.Name, "1.0", Semantics,
                     APFloat::getOne(Semantics).bitcastToAPInt(), fcPosNormal,
                     Negative);
      expectConstant(TestCase.Name, "max_normal", Semantics,
                     APFloat::getLargest(Semantics).bitcastToAPInt(),
                     fcPosNormal, Negative);
      expectConstant(TestCase.Name, "inf", Semantics,
                     APFloat::getInf(Semantics).bitcastToAPInt(), fcPosInf,
                     Negative);

      // An sNaN has a clear quiet bit and a non-zero payload.
      expectConstant(TestCase.Name, "snan_lsb_set_payload", Semantics,
                     SNaNLSBSetPayload, fcSNan, Negative);

      expectConstant(
          TestCase.Name, "snan_all_ones_payload", Semantics,
          APFloat::getSNaN(Semantics, false, &AllOnesPayload).bitcastToAPInt(),
          fcSNan, Negative);

      // A qNaN has a set quiet bit. The remaining payload bits may be zero.
      expectConstant(TestCase.Name, "qnan_no_payload", Semantics,
                     APFloat::getQNaN(Semantics).bitcastToAPInt(), fcQNan,
                     Negative);

      expectConstant(
          TestCase.Name, "qnan_all_ones_payload", Semantics,
          APFloat::getQNaN(Semantics, false, &AllOnesPayload).bitcastToAPInt(),
          fcQNan, Negative);
    }
  }
}

TEST(KnownFPClassTest, BitcastUnsupported) {
  auto IsSupported = [](const fltSemantics &Semantics) {
    switch (APFloat::SemanticsToEnum(Semantics)) {
    case APFloatBase::S_IEEEhalf:
    case APFloatBase::S_BFloat:
    case APFloatBase::S_IEEEsingle:
    case APFloatBase::S_IEEEdouble:
    case APFloatBase::S_IEEEquad:
    case APFloatBase::S_x87DoubleExtended:
      return true;
    default:
      return false;
    }
  };

  for (unsigned I = 0; I != APFloat::S_MaxSemantics + 1; ++I) {
    APFloat::Semantics SemanticsKind = static_cast<APFloat::Semantics>(I);
    const fltSemantics &Semantics = APFloat::EnumToSemantics(SemanticsKind);

    for (const APInt &ValueBits : {APInt::getZero(Semantics.sizeInBits),
                                   APInt::getAllOnes(Semantics.sizeInBits)}) {
      SCOPED_TRACE(testing::Message()
                   << "Semantics = " << I << ", bits = " << ValueBits);
      KnownFPClass Known =
          KnownFPClass::bitcast(Semantics, KnownBits::makeConstant(ValueBits));
      if (IsSupported(Semantics)) {
        // We should be able to make at least one deduction for "Supported"
        // types.
        EXPECT_FALSE(Known.isUnknown());
      } else {
        EXPECT_TRUE(Known.isUnknown());
      }
    }
  }
}

TEST(KnownFPClassTest, ToKnownBitsUnsupported) {
  auto IsSupported = [](const fltSemantics &Semantics) {
    switch (APFloat::SemanticsToEnum(Semantics)) {
    case APFloatBase::S_IEEEhalf:
    case APFloatBase::S_BFloat:
    case APFloatBase::S_IEEEsingle:
    case APFloatBase::S_IEEEdouble:
    case APFloatBase::S_IEEEquad:
    case APFloatBase::S_x87DoubleExtended:
      return true;
    default:
      return false;
    }
  };

  for (unsigned I = 0; I != APFloat::S_MaxSemantics + 1; ++I) {
    APFloat::Semantics SemanticsKind = static_cast<APFloat::Semantics>(I);
    const fltSemantics &Semantics = APFloat::EnumToSemantics(SemanticsKind);

    for (FPClassTest FPClass : {fcPosZero, fcPosNormal}) {
      SCOPED_TRACE(testing::Message()
                   << "Semantics = " << I << ", class = " << FPClass);
      KnownBits Known = KnownFPClass(FPClass, false).toKnownBits(Semantics);
      if (IsSupported(Semantics)) {
        // The following expectations are true for all "supported" types.
        EXPECT_TRUE(Known.isNonNegative());
        if (FPClass == fcPosZero)
          EXPECT_TRUE(Known.isZero());
      } else {
        EXPECT_TRUE(Known.isUnknown());
      }
    }
  }
}

static APInt makeX87Bits(uint16_t Exponent, bool IntegerBit,
                         uint64_t Fraction) {
  return (APInt(80, Exponent) << 64) | (APInt(80, IntegerBit) << 63) |
         APInt(80, Fraction);
}

TEST(KnownFPClassTest, BitcastNonCanonicalX87) {
  const fltSemantics &Semantics = APFloat::x87DoubleExtended();
  constexpr uint64_t QuietBit = UINT64_C(1) << 62;
  constexpr uint64_t AllOnesPayload = (UINT64_C(1) << 62) - 1;
  constexpr uint64_t AllOnesFraction = (UINT64_C(1) << 63) - 1;
  constexpr uint16_t InfNanExponent = UINT16_C(0x7FFF);
  constexpr uint16_t MaxFiniteExponent = InfNanExponent - 1;

  // TODO: Currently, APFloat's classification of non-canonical NaN may be
  // inconsistent with real x87 FPU behavior. To be conservative, we will not
  // rule out qNaN/sNaN for non-canonical NaN based on the quiet bit.
  for (bool Negative : {false, true}) {
    // An exponent of zero with a set integer bit is a pseudo-denormal, which
    // APFloat classifies as normal.
    expectConstant("x87float80", "pseudo_denormal_zero_fraction", Semantics,
                   makeX87Bits(0, true, 0), fcPosNormal, Negative);
    expectConstant("x87float80", "pseudo_denormal_lsb_set_fraction", Semantics,
                   makeX87Bits(0, true, 1), fcPosNormal, Negative);
    expectConstant("x87float80", "pseudo_denormal_all_ones_fraction", Semantics,
                   makeX87Bits(0, true, AllOnesFraction), fcPosNormal,
                   Negative);

    // An all-ones exponent with a clear integer bit is a pseudo-infinity or
    // pseudo-NaN, which APFloat classifies as sNaN/qNaN.
    expectConstant("x87float80", "pseudo_infinity", Semantics,
                   makeX87Bits(InfNanExponent, false, 0), fcNan, Negative);
    expectConstant("x87float80", "pseudo_snan_lsb_set_payload", Semantics,
                   makeX87Bits(InfNanExponent, false, 1), fcNan, Negative);
    expectConstant("x87float80", "pseudo_snan_all_ones_payload", Semantics,
                   makeX87Bits(InfNanExponent, false, AllOnesPayload), fcNan,
                   Negative);
    expectConstant("x87float80", "pseudo_qnan", Semantics,
                   makeX87Bits(InfNanExponent, false, QuietBit), fcNan,
                   Negative);
    expectConstant(
        "x87float80", "pseudo_qnan_all_ones_payload", Semantics,
        makeX87Bits(InfNanExponent, false, QuietBit | AllOnesPayload), fcNan,
        Negative);

    // A nonzero, non-all-ones exponent with a clear integer bit is an
    // unnormal, which APFloat classifies as sNaN/qNaN.
    expectConstant("x87float80", "unnormal_zero_fraction", Semantics,
                   makeX87Bits(1, false, 0), fcNan, Negative);
    expectConstant("x87float80", "unnormal_snan_lsb_set_payload", Semantics,
                   makeX87Bits(1, false, 1), fcNan, Negative);
    expectConstant("x87float80", "unnormal_snan_all_ones_payload", Semantics,
                   makeX87Bits(1, false, AllOnesPayload), fcNan, Negative);
    expectConstant("x87float80", "unnormal_qnan", Semantics,
                   makeX87Bits(1, false, QuietBit), fcNan, Negative);
    expectConstant("x87float80", "unnormal_qnan_all_ones_payload", Semantics,
                   makeX87Bits(1, false, QuietBit | AllOnesPayload), fcNan,
                   Negative);

    expectConstant("x87float80", "unnormal_zero_fraction", Semantics,
                   makeX87Bits(MaxFiniteExponent, false, 0), fcNan, Negative);
    expectConstant("x87float80", "unnormal_snan_lsb_set_payload", Semantics,
                   makeX87Bits(MaxFiniteExponent, false, 1), fcNan, Negative);
    expectConstant("x87float80", "unnormal_snan_all_ones_payload", Semantics,
                   makeX87Bits(MaxFiniteExponent, false, AllOnesPayload), fcNan,
                   Negative);
    expectConstant("x87float80", "unnormal_qnan", Semantics,
                   makeX87Bits(MaxFiniteExponent, false, QuietBit), fcNan,
                   Negative);
    expectConstant(
        "x87float80", "unnormal_qnan_all_ones_payload", Semantics,
        makeX87Bits(MaxFiniteExponent, false, QuietBit | AllOnesPayload), fcNan,
        Negative);
  }
}

static void expectClassRange(const char *SemanticsName, const char *ClassName,
                             const fltSemantics &Semantics, APInt MinBits,
                             APInt MaxBits, FPClassTest PositiveClass,
                             bool Negative) {
  if (Negative) {
    MinBits.setSignBit();
    MaxBits.setSignBit();
  }

  SCOPED_TRACE(testing::Message()
               << SemanticsName << ' ' << (Negative ? "negative " : "positive ")
               << ClassName);

  KnownFPClass Known(Negative ? llvm::fneg(PositiveClass) : PositiveClass,
                     Negative);
  auto [UnsignedMin, UnsignedMax] = Known.toUnsignedRange(Semantics);
  EXPECT_EQ(MinBits, UnsignedMin);
  EXPECT_EQ(MaxBits, UnsignedMax);
  auto [SignedMin, SignedMax] = Known.toSignedRange(Semantics);
  EXPECT_EQ(MinBits, SignedMin);
  EXPECT_EQ(MaxBits, SignedMax);
}

TEST(KnownFPClassTest, ToRangeConstant) {
  struct SemanticsCase {
    const char *Name;
    const fltSemantics *Semantics;
  };

  for (const SemanticsCase &TestCase :
       {SemanticsCase{"ieee_binary16", &APFloat::IEEEhalf()},
        SemanticsCase{"bfloat16", &APFloat::BFloat()},
        SemanticsCase{"ieee_binary32", &APFloat::IEEEsingle()},
        SemanticsCase{"ieee_binary64", &APFloat::IEEEdouble()},
        SemanticsCase{"ieee_binary128", &APFloat::IEEEquad()}}) {
    const fltSemantics &Semantics = *TestCase.Semantics;
    const unsigned BitWidth = Semantics.sizeInBits;
    const APInt AllOnesPayload = APInt::getAllOnes(BitWidth);
    APInt SNaNLSBSetPayload =
        APFloat::getInf(Semantics).bitcastToAPInt() | APInt(BitWidth, 1);
    APFloat MaxSubnormal = APFloat::getSmallestNormalized(Semantics);
    ASSERT_EQ(APFloat::opOK, MaxSubnormal.next(/*nextDown=*/true));

    for (bool Negative : {false, true}) {
      expectClassRange(TestCase.Name, "zero", Semantics,
                       APFloat::getZero(Semantics).bitcastToAPInt(),
                       APFloat::getZero(Semantics).bitcastToAPInt(), fcPosZero,
                       Negative);
      expectClassRange(TestCase.Name, "subnormal", Semantics,
                       APFloat::getSmallest(Semantics).bitcastToAPInt(),
                       MaxSubnormal.bitcastToAPInt(), fcPosSubnormal, Negative);
      expectClassRange(
          TestCase.Name, "normal", Semantics,
          APFloat::getSmallestNormalized(Semantics).bitcastToAPInt(),
          APFloat::getLargest(Semantics).bitcastToAPInt(), fcPosNormal,
          Negative);
      expectClassRange(TestCase.Name, "inf", Semantics,
                       APFloat::getInf(Semantics).bitcastToAPInt(),
                       APFloat::getInf(Semantics).bitcastToAPInt(), fcPosInf,
                       Negative);

      // An sNaN has a clear quiet bit and a non-zero payload.
      expectClassRange(
          TestCase.Name, "snan", Semantics, SNaNLSBSetPayload,
          APFloat::getSNaN(Semantics, false, &AllOnesPayload).bitcastToAPInt(),
          fcSNan, Negative);

      // A qNaN has a set quiet bit. The remaining payload bits may be zero.
      expectClassRange(
          TestCase.Name, "qnan", Semantics,
          APFloat::getQNaN(Semantics).bitcastToAPInt(),
          APFloat::getQNaN(Semantics, false, &AllOnesPayload).bitcastToAPInt(),
          fcQNan, Negative);
    }
  }
}

TEST(KnownFPClassTest, ToRange) {
  const fltSemantics &FP16 = APFloat::IEEEhalf();
  const fltSemantics &BF16 = APFloat::BFloat();

  // Bounds are inclusive.
  auto Check = [](const fltSemantics &Sem, KnownFPClass Known, uint64_t UMin,
                  uint64_t UMax, uint64_t SMin, uint64_t SMax) {
    unsigned BitWidth = Sem.sizeInBits;
    auto [UnsignedMin, UnsignedMax] = Known.toUnsignedRange(Sem);
    EXPECT_EQ(APInt(BitWidth, UMin), UnsignedMin);
    EXPECT_EQ(APInt(BitWidth, UMax), UnsignedMax);
    auto [SignedMin, SignedMax] = Known.toSignedRange(Sem);
    EXPECT_EQ(APInt(BitWidth, SMin), SignedMin);
    EXPECT_EQ(APInt(BitWidth, SMax), SignedMax);
  };

  Check(FP16, fcAllFlags, 0x0000, 0xFFFF, 0x8000, 0x7FFF);
  Check(FP16, fcNone, 0x0000, 0xFFFF, 0x8000, 0x7FFF);

  // Cannot refine for unsigned.
  Check(FP16, FPClassMask::kfcPosZero | FPClassMask::kfcNegQNan, 0x0000, 0xFFFF,
        0xFE00, 0x0000);
  // Cannot refine for signed.
  Check(FP16, FPClassMask::kfcNegZero | FPClassMask::kfcPosQNan, 0x7E00, 0x8000,
        0x8000, 0x7FFF);

  Check(FP16, FPClassMask::kfcPosQNan | FPClassMask::kfcNegSNan, 0x7E00, 0xFDFF,
        0xFC01, 0x7FFF);
  Check(BF16, FPClassMask::kfcPosQNan | FPClassMask::kfcNegSNan, 0x7FC0, 0xFFBF,
        0xFF81, 0x7FFF);

  Check(FP16, fcNegSubnormal | fcPosNormal, 0x0400, 0x83FF, 0x8001, 0x7BFF);
  Check(BF16, fcNegSubnormal | fcPosNormal, 0x0080, 0x807F, 0x8001, 0x7F7F);

  Check(FP16, fcNegNormal | fcPosSubnormal, 0x0001, 0xFBFF, 0x8400, 0x03FF);
  Check(BF16, fcNegNormal | fcPosSubnormal, 0x0001, 0xFF7F, 0x8080, 0x007F);

  // Bail out for PPCDoubleDouble.
  const fltSemantics &PPCF128 = APFloat::PPCDoubleDouble();
  KnownFPClass PosInf(fcPosInf);
  auto [UnsignedMin, UnsignedMax] = PosInf.toUnsignedRange(PPCF128);
  EXPECT_EQ(APInt::getMinValue(128), UnsignedMin);
  EXPECT_EQ(APInt::getMaxValue(128), UnsignedMax);
  auto [SignedMin, SignedMax] = PosInf.toSignedRange(PPCF128);
  EXPECT_EQ(APInt::getSignedMinValue(128), SignedMin);
  EXPECT_EQ(APInt::getSignedMaxValue(128), SignedMax);
}

TEST(KnownFPClassTest, FromRange) {
  const fltSemantics &FP16 = APFloat::IEEEhalf();
  const fltSemantics &BF16 = APFloat::BFloat();
  const fltSemantics &FP80 = APFloat::x87DoubleExtended();
  const fltSemantics &PPCF128 = APFloat::PPCDoubleDouble();

  // Bounds are inclusive.
  auto Unsigned = [](const fltSemantics &Sem, uint64_t Min, uint64_t Max) {
    return KnownFPClass::fromUnsignedRange(Sem, APInt(16, Min), APInt(16, Max));
  };
  auto Signed = [](const fltSemantics &Sem, uint64_t Min, uint64_t Max) {
    return KnownFPClass::fromSignedRange(Sem, APInt(16, Min), APInt(16, Max));
  };

  EXPECT_TRUE(Unsigned(FP16, 0x0000, 0xFFFF).isUnknown());
  EXPECT_TRUE(Signed(FP16, 0x8000, 0x7FFF).isUnknown());

  // Each single class round trips.
  for (const fltSemantics *Sem :
       {&FP16, &BF16, &APFloat::IEEEsingle(), &APFloat::IEEEdouble(),
        &APFloat::IEEEquad()}) {
    for (unsigned Bit = 0; Bit != 12; ++Bit) {
      KnownFPClass Known(static_cast<FPClassMask>(1u << Bit));
      auto [UnsignedMin, UnsignedMax] = Known.toUnsignedRange(*Sem);
      EXPECT_EQ(Known, KnownFPClass::fromUnsignedRange(*Sem, UnsignedMin,
                                                       UnsignedMax));
      auto [SignedMin, SignedMax] = Known.toSignedRange(*Sem);
      EXPECT_EQ(Known,
                KnownFPClass::fromSignedRange(*Sem, SignedMin, SignedMax));
    }
  }

  // The same bounds are different classes for different semantics.
  EXPECT_EQ(KnownFPClass(fcPosNormal), Unsigned(FP16, 0x0400, 0x7BFF));
  EXPECT_EQ(KnownFPClass(fcPosSubnormal | fcPosNormal),
            Unsigned(BF16, 0x007F, 0x7BFF));

  // Crosses from the largest positive qNaN to -0.0.
  EXPECT_EQ(KnownFPClass(FPClassMask::kfcPosQNan | FPClassMask::kfcNegZero),
            Unsigned(FP16, 0x7FFF, 0x8000));
  // Crosses from the largest negative qNaN to +0.0.
  EXPECT_EQ(KnownFPClass(FPClassMask::kfcNegQNan | FPClassMask::kfcPosZero),
            Signed(FP16, 0xFFFF, 0x0000));

  // [INT_MIN, -inf] has no NaN.
  EXPECT_EQ(KnownFPClass(FPClassMask::kfcNegative),
            Signed(FP16, 0x8000, 0xFC00));
  EXPECT_EQ(KnownFPClass(FPClassMask::kfcNegative | FPClassMask::kfcNegSNan),
            Signed(FP16, 0x8000, 0xFC01));

  // x86_fp80 only uses the common leading bits.
  APInt FP80Inf = APFloat::getInf(FP80).bitcastToAPInt();
  EXPECT_EQ(KnownFPClass(fcPosInf),
            KnownFPClass::fromUnsignedRange(FP80, FP80Inf, FP80Inf));
  EXPECT_EQ(KnownFPClass(FPClassMask::kfcPosInf | FPClassMask::kfcPosSNan),
            KnownFPClass::fromUnsignedRange(FP80, FP80Inf, FP80Inf + 1));
  // Zero has the same leading bits as a subnormal.
  APInt FP80MinSubnormal = APFloat::getSmallest(FP80, true).bitcastToAPInt();
  APFloat FP80MaxSubnormal = APFloat::getSmallestNormalized(FP80, true);
  ASSERT_EQ(APFloat::opOK, FP80MaxSubnormal.next(/*nextDown=*/false));
  EXPECT_EQ(KnownFPClass(fcNegSubnormal | fcNegZero),
            KnownFPClass::fromSignedRange(FP80, FP80MinSubnormal,
                                          FP80MaxSubnormal.bitcastToAPInt()));

  // Bail out for PPCDoubleDouble.
  APInt Zero = APInt::getZero(128);
  EXPECT_TRUE(KnownFPClass::fromUnsignedRange(PPCF128, Zero, Zero).isUnknown());
  EXPECT_TRUE(KnownFPClass::fromSignedRange(PPCF128, Zero, Zero).isUnknown());
}

} // end anonymous namespace
