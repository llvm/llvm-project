//===- llvm/Support/KnownFPClass.cpp - Stores known fpclass ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains a class for representing known fpclasses used by
// computeKnownFPClass.
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/KnownFPClass.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/KnownBits.h"
#include <climits>

using namespace llvm;

KnownFPClass::KnownFPClass(const APFloat &C)
    : KnownFPClass(C.classify(), C.isNegative()) {}

KnownFPClass KnownFPClass::applyInputDenormalMode(const KnownFPClass &KnownSrc,
                                                  DenormalMode Mode) {
  KnownFPClass Known = KnownSrc;
  switch (Mode.Input) {
  case DenormalMode::IEEE:
    return Known;
  case DenormalMode::PreserveSign:
    if (!KnownSrc.isKnownNever(fcPosSubnormal))
      Known |= fcPosZero;
    if (!KnownSrc.isKnownNever(fcNegSubnormal))
      Known |= fcNegZero;
    return Known;
  case DenormalMode::PositiveZero:
    if (!KnownSrc.isKnownNever(fcSubnormal))
      Known |= fcPosZero;
    return Known;
  default:
    if (!KnownSrc.isKnownNever(fcSubnormal))
      Known |= fcPosZero;
    if (!KnownSrc.isKnownNever(fcNegSubnormal))
      Known |= fcNegZero;
    return Known;
  }

  llvm_unreachable("covered switch over denormal mode");
}

KnownFPClass KnownFPClass::applyOutputDenormalMode(const KnownFPClass &KnownSrc,
                                                   DenormalMode Mode) {
  KnownFPClass Known = KnownSrc;
  switch (Mode.Output) {
  case DenormalMode::IEEE:
    return Known;
  case DenormalMode::PreserveSign:
    if (!KnownSrc.isKnownNever(fcPosSubnormal))
      Known |= fcPosZero;
    if (!KnownSrc.isKnownNever(fcNegSubnormal))
      Known |= fcNegZero;
    return Known;
  case DenormalMode::PositiveZero:
    if (!KnownSrc.isKnownNever(fcSubnormal))
      Known |= fcPosZero;
    return Known;
  default:
    if (!KnownSrc.isKnownNever(fcSubnormal))
      Known |= fcPosZero;
    if (!KnownSrc.isKnownNever(fcNegSubnormal))
      Known |= fcNegZero;
    return Known;
  }

  llvm_unreachable("covered switch over denormal mode");
}

KnownFPClass KnownFPClass::applyOutputDenormalTininess(
    const KnownFPClass &Src, DenormalMode Mode, bool NeverPosTinyBeforeRounding,
    bool NeverNegTinyBeforeRounding) {
  KnownFPClass Known = applyOutputDenormalMode(Src, Mode);
  switch (Mode.Output) {
  case DenormalMode::IEEE:
    return Known;
  case DenormalMode::PreserveSign:
    if (!NeverPosTinyBeforeRounding)
      Known |= fcPosZero;
    if (!NeverNegTinyBeforeRounding)
      Known |= fcNegZero;
    return Known;
  case DenormalMode::PositiveZero:
    if (!NeverPosTinyBeforeRounding)
      Known |= fcPosZero;
    // Tiny values may be a negative subnormal that flushes to positive zero, or
    // negative underflow that becomes negative zero.
    if (!NeverNegTinyBeforeRounding)
      Known |= fcZero;
    return Known;
  default:
    if (!NeverPosTinyBeforeRounding)
      Known |= fcPosZero;
    // Ditto above.
    if (!NeverNegTinyBeforeRounding)
      Known |= fcZero;
    return Known;
  }

  llvm_unreachable("covered switch over denormal mode");
}

bool KnownFPClass::isKnownNeverLogicalZero(DenormalMode Mode) const {
  return applyInputDenormalMode(*this, Mode).isKnownNever(fcZero);
}

bool KnownFPClass::isKnownNeverLogicalNegZero(DenormalMode Mode) const {
  return applyInputDenormalMode(*this, Mode).isKnownNever(fcNegZero);
}

bool KnownFPClass::isKnownNeverLogicalPosZero(DenormalMode Mode) const {
  return applyInputDenormalMode(*this, Mode).isKnownNever(fcPosZero);
}

KnownFPClass KnownFPClass::minMaxLike(const KnownFPClass &KnownLHS_,
                                      const KnownFPClass &KnownRHS_,
                                      MinMaxKind Kind, DenormalMode Mode,
                                      bool MayBeNSZ) {
  KnownFPClass KnownLHS = applyInputDenormalMode(KnownLHS_, Mode);
  KnownFPClass KnownRHS = applyInputDenormalMode(KnownRHS_, Mode);

  KnownFPClass Known;

  Known.propagateNonNaN(KnownLHS, KnownRHS);

  // The *num functions return the non-NaN operand if only one operand is a
  // qNaN. minnum/maxnum may still return a NaN if either operand is an sNaN,
  // while minimumnum/maximumnum quiet sNaN operands instead.
  const bool IsNumKind =
      Kind == MinMaxKind::minnum || Kind == MinMaxKind::maxnum ||
      Kind == MinMaxKind::minimumnum || Kind == MinMaxKind::maximumnum;
  const bool SNaNSafe =
      Kind == MinMaxKind::minimumnum || Kind == MinMaxKind::maximumnum ||
      (KnownLHS.isKnownNever(fcSNan) && KnownRHS.isKnownNever(fcSNan));
  if (IsNumKind && SNaNSafe &&
      (KnownLHS.isKnownNeverNaN() || KnownRHS.isKnownNeverNaN()))
    Known.knownNot(fcNan);

  switch (Kind) {
  case MinMaxKind::maxnum: {
    if (KnownLHS.isKnownNeverNaN())
      Known.knownNot(orderedStrictlyLess(KnownLHS.getKnownFPClasses(),
                                         /*OrderedZeroSign=*/false));
    if (KnownRHS.isKnownNeverNaN())
      Known.knownNot(orderedStrictlyLess(KnownRHS.getKnownFPClasses(),
                                         /*OrderedZeroSign=*/false));
    break;
  }
  case MinMaxKind::minnum: {
    if (KnownLHS.isKnownNeverNaN())
      Known.knownNot(orderedStrictlyGreater(KnownLHS.getKnownFPClasses(),
                                            /*OrderedZeroSign=*/false));
    if (KnownRHS.isKnownNeverNaN())
      Known.knownNot(orderedStrictlyGreater(KnownRHS.getKnownFPClasses(),
                                            /*OrderedZeroSign=*/false));
    break;
  }
  case MinMaxKind::maximumnum: {
    if (KnownLHS.isKnownNeverNaN())
      Known.knownNot(orderedStrictlyLess(KnownLHS.getKnownFPClasses(),
                                         /*OrderedZeroSign=*/!MayBeNSZ));
    if (KnownRHS.isKnownNeverNaN())
      Known.knownNot(orderedStrictlyLess(KnownRHS.getKnownFPClasses(),
                                         /*OrderedZeroSign=*/!MayBeNSZ));
    break;
  }
  case MinMaxKind::minimumnum: {
    if (KnownLHS.isKnownNeverNaN())
      Known.knownNot(orderedStrictlyGreater(KnownLHS.getKnownFPClasses(),
                                            /*OrderedZeroSign=*/!MayBeNSZ));
    if (KnownRHS.isKnownNeverNaN())
      Known.knownNot(orderedStrictlyGreater(KnownRHS.getKnownFPClasses(),
                                            /*OrderedZeroSign=*/!MayBeNSZ));
    break;
  }
  case MinMaxKind::maximum: {
    Known.knownNot(orderedStrictlyLess(KnownLHS.getKnownFPClasses(),
                                       /*OrderedZeroSign=*/!MayBeNSZ) |
                   orderedStrictlyLess(KnownRHS.getKnownFPClasses(),
                                       /*OrderedZeroSign=*/!MayBeNSZ));
    break;
  }
  case MinMaxKind::minimum: {
    Known.knownNot(orderedStrictlyGreater(KnownLHS.getKnownFPClasses(),
                                          /*OrderedZeroSign=*/!MayBeNSZ) |
                   orderedStrictlyGreater(KnownRHS.getKnownFPClasses(),
                                          /*OrderedZeroSign=*/!MayBeNSZ));
    break;
  }
  }

  // Remove impossible non-NaN classes.
  FPClassTest PossibleClasses =
      KnownLHS.getKnownFPClasses() | KnownRHS.getKnownFPClasses() | fcNan;
  Known.knownNot(~PossibleClasses);

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::canonicalize(const KnownFPClass &KnownSrc,
                                        const fltSemantics &Flt,
                                        DenormalMode Mode, bool MayBeNSZ) {
  KnownFPClass Known;

  // TODO: implement for x86_fp80
  if (!APFloat::isIEEELikeFP(Flt))
    return Known;

  // Canonicalize may flush denormals to zero, so we have to consider the
  // denormal mode to preserve known-not-0 knowledge.
  Known = KnownSrc | fcZero | fcQNan;

  // Stronger version of propagateNaN
  // Canonicalize is guaranteed to quiet signaling NaNs.
  if (KnownSrc.isKnownNeverNaN())
    Known.knownNot(fcNan);
  else
    Known.knownNot(fcSNan);

  // DenormalMode and NSZ only matter if the input could be zero or subnormal.
  if (KnownSrc.isKnownNever(fcZero | fcSubnormal)) {
    Known.knownNot(fcZero);
    return Known;
  }

  // If the parent function flushes denormals, the canonical output cannot be a
  // denormal.
  if (Mode == DenormalMode::getIEEE()) {
    if (KnownSrc.isKnownNever(fcZero) ||
        (!MayBeNSZ && KnownSrc.isKnownNever(fcPosZero)))
      Known.knownNot(fcPosZero);
    if (KnownSrc.isKnownNever(fcZero) ||
        (!MayBeNSZ && KnownSrc.isKnownNever(fcNegZero)))
      Known.knownNot(fcNegZero);
    return Known;
  }

  if (Mode.inputsAreZero() || Mode.outputsAreZero())
    Known.knownNot(fcSubnormal);

  // TODO: Refine results under NSZ.
  if (MayBeNSZ)
    return Known;

  if (Mode == DenormalMode::getPreserveSign()) {
    if (KnownSrc.isKnownNever(fcPosZero | fcPosSubnormal))
      Known.knownNot(fcPosZero);
    if (KnownSrc.isKnownNever(fcNegZero | fcNegSubnormal))
      Known.knownNot(fcNegZero);
    return Known;
  }

  if (Mode.Input == DenormalMode::PositiveZero ||
      (Mode.Output == DenormalMode::PositiveZero &&
       Mode.Input == DenormalMode::IEEE)) {
    // -0.0 is not a subnormal and should not be flushed.
    if (KnownSrc.isKnownNever(fcNegZero))
      Known.knownNot(fcNegZero);

    if (KnownSrc.isKnownNever(fcPosZero | fcSubnormal))
      Known.knownNot(fcPosZero);
  }

  return Known;
}

KnownFPClass KnownFPClass::bitcast(const fltSemantics &FltSemantics,
                                   const KnownBits &Bits) {
  assert(FltSemantics.sizeInBits == Bits.getBitWidth() &&
         "Bitcast operand has incorrect bit width");
  KnownFPClass Known;

  // Conflicting known bits do not describe a concrete value. Return unknown.
  if (Bits.hasConflict())
    return Known;

  // Return unknown for types we have not validated.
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
  if (!IsSupported(FltSemantics))
    return Known;

  // Transfer information from the sign bit.
  if (Bits.isNonNegative())
    Known.signBitMustBeZero();
  else if (Bits.isNegative())
    Known.signBitMustBeOne();

  switch (APFloatBase::SemanticsToEnum(FltSemantics)) {
  case APFloatBase::S_IEEEhalf:
  case APFloatBase::S_BFloat:
  case APFloatBase::S_IEEEsingle:
  case APFloatBase::S_IEEEdouble:
  case APFloatBase::S_IEEEquad: {
    const unsigned MantissaBits = FltSemantics.precision - 1;
    const APInt ExponentMask = APInt::getBitsSet(
        FltSemantics.sizeInBits, MantissaBits, FltSemantics.sizeInBits - 1);
    const APInt MantissaMask =
        APInt::getLowBitsSet(FltSemantics.sizeInBits, MantissaBits);

    const bool ExponentKnownAllZeros =
        (Bits.Zero & ExponentMask) == ExponentMask;
    const bool ExponentKnownAllOnes = (Bits.One & ExponentMask) == ExponentMask;
    const bool ExponentKnownNotAllZeros = !(Bits.One & ExponentMask).isZero();
    const bool ExponentKnownNotAllOnes = !(Bits.Zero & ExponentMask).isZero();

    const bool MantissaKnownAllZeros =
        (Bits.Zero & MantissaMask) == MantissaMask;
    const bool MantissaKnownNotAllZeros = !(Bits.One & MantissaMask).isZero();

    // Zero and subnormal require an exponent with all zero bits.
    if (ExponentKnownNotAllZeros)
      Known.knownNot(fcZero | fcSubnormal);

    // Infinity and NaN require an exponent with all one bits.
    if (ExponentKnownNotAllOnes)
      Known.knownNot(fcInf | fcNan);

    // Normal values have an exponent that is not all zeros or all ones.
    if (ExponentKnownAllZeros || ExponentKnownAllOnes)
      Known.knownNot(fcNormal);

    // Zero and infinity require a mantissa with all zero bits.
    if (MantissaKnownNotAllZeros)
      Known.knownNot(fcZero | fcInf);

    // Subnormal and NaN require a non-zero mantissa.
    if (MantissaKnownAllZeros)
      Known.knownNot(fcSubnormal | fcNan);

    const bool QuietBitKnownSet = Bits.One[MantissaBits - 1];
    const bool QuietBitKnownClear = Bits.Zero[MantissaBits - 1];

    if (QuietBitKnownSet)
      Known.knownNot(fcSNan);
    else if (QuietBitKnownClear)
      Known.knownNot(fcQNan);

    break;
  }
  // Invalid for Motorola's 80-bit floating-point format.
  case APFloatBase::S_x87DoubleExtended: {
    // Layout of the x87 floating point type:
    // [0:62] fraction
    // [63] explicit integer bit
    // [64:78] exponent
    // [79] sign bit
    // APFloat treats the x87 pseudo encodings as documented in
    // fltSemantics::hasExplicitIntegerBit.
    constexpr unsigned BitWidth = 80;
    constexpr unsigned FractionBits = 63;
    constexpr unsigned IntegerBitIndex = FractionBits;
    const APInt FractionMask = APInt::getLowBitsSet(BitWidth, FractionBits);
    const APInt ExponentMask =
        APInt::getBitsSet(BitWidth, FractionBits + 1, BitWidth - 1);

    const bool ExponentKnownAllZeros =
        (Bits.Zero & ExponentMask) == ExponentMask;
    const bool ExponentKnownAllOnes = (Bits.One & ExponentMask) == ExponentMask;
    const bool ExponentKnownNotAllZeros = !(Bits.One & ExponentMask).isZero();
    const bool ExponentKnownNotAllOnes = !(Bits.Zero & ExponentMask).isZero();
    const bool FractionKnownAllZeros =
        (Bits.Zero & FractionMask) == FractionMask;
    const bool FractionKnownNotAllZeros = !(Bits.One & FractionMask).isZero();
    const bool IntegerBitKnownSet = Bits.One[IntegerBitIndex];
    const bool IntegerBitKnownClear = Bits.Zero[IntegerBitIndex];

    // Zero and subnormal require an exponent with all zero bits and a cleared
    // integer bit.
    if (ExponentKnownNotAllZeros || IntegerBitKnownSet)
      Known.knownNot(fcZero | fcSubnormal);

    // Zero requires a zero fraction.
    if (FractionKnownNotAllZeros)
      Known.knownNot(fcZero);

    // Infinity requires an exponent with all one bits, a set integer bit, and
    // a zero fraction.
    if (ExponentKnownNotAllOnes || IntegerBitKnownClear ||
        FractionKnownNotAllZeros)
      Known.knownNot(fcInf);

    // A normal x87 value has its integer bit set. A zero exponent with that
    // bit set is the x87 pseudodenormal encoding, which APFloat treats as
    // normal.
    if (IntegerBitKnownClear || ExponentKnownAllOnes)
      Known.knownNot(fcNormal);

    // A subnormal has a nonzero fraction; NaNs are possible with a zero
    // fraction through pseudoinfinity and unnormal encodings.
    if (FractionKnownAllZeros)
      Known.knownNot(fcSubnormal);

    // We can rule out NaN if the value has all exponent bits set to zero, or
    // if the value is a canonical normal or infinity.
    if (ExponentKnownAllZeros ||
        (IntegerBitKnownSet &&
         (ExponentKnownNotAllOnes || FractionKnownAllZeros)))
      Known.knownNot(fcNan);

    // Non-canonical NaN has a non-zero exponent with the integer bit cleared.
    const bool NeverNonCanonicalNaN =
        ExponentKnownAllZeros || IntegerBitKnownSet;

    // Be conservative when handling non-canonical NaN.
    if (NeverNonCanonicalNaN) {
      const bool QuietBitKnownSet = Bits.One[FractionBits - 1];
      const bool QuietBitKnownClear = Bits.Zero[FractionBits - 1];

      if (QuietBitKnownSet)
        Known.knownNot(fcSNan);
      else if (QuietBitKnownClear)
        Known.knownNot(fcQNan);
    }

    break;
  }
  default:
    llvm_unreachable("unhandled supported type");
  }

  return Known;
}

KnownBits KnownFPClass::toKnownBits(const fltSemantics &FltSemantics) const {
  KnownBits Known(FltSemantics.sizeInBits);

  // Return unknown if poison.
  if (KnownFPMask == FPClassMask::kfcNone)
    return Known;

  // Return unknown for types we have not validated.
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
  if (!IsSupported(FltSemantics))
    return Known;

  switch (APFloat::SemanticsToEnum(FltSemantics)) {
  case APFloatBase::S_IEEEhalf:
  case APFloatBase::S_BFloat:
  case APFloatBase::S_IEEEsingle:
  case APFloatBase::S_IEEEdouble:
  case APFloatBase::S_IEEEquad: {
    // For ieee types, we cannot deduce anything if the source could be normal.
    if ((KnownFPMask & FPClassMask::kfcNormal) != FPClassMask::kfcNone)
      break;

    Known.setAllConflict();

    const unsigned BitWidth = FltSemantics.sizeInBits;
    const unsigned MantissaBits = FltSemantics.precision - 1;
    const unsigned ExponentBits = BitWidth - MantissaBits - 1;

    APInt MantissaMask = APInt::getLowBitsSet(BitWidth, MantissaBits);
    APInt ExponentMask =
        APInt::getBitsSet(BitWidth, MantissaBits, MantissaBits + ExponentBits);

    const unsigned QuietBitIndex = MantissaBits - 1;
    APInt PayloadMask = MantissaMask;
    PayloadMask.clearBit(QuietBitIndex);

    if ((KnownFPMask & FPClassMask::kfcNan) != FPClassMask::kfcNone) {
      // Exponent bits cannot be zeros.
      Known.Zero &= ~ExponentMask;
      // No individual payload bit is known.
      Known.Zero &= ~PayloadMask;
      Known.One &= ~PayloadMask;

      if ((KnownFPMask & FPClassMask::kfcQNan) != FPClassMask::kfcNone)
        Known.Zero.clearBit(QuietBitIndex);
      if ((KnownFPMask & FPClassMask::kfcSNan) != FPClassMask::kfcNone)
        Known.One.clearBit(QuietBitIndex);
    }
    if ((KnownFPMask & FPClassMask::kfcInf) != FPClassMask::kfcNone) {
      // Exponent bits cannot be zeros.
      Known.Zero &= ~ExponentMask;
      // Mantissa bits cannot be ones.
      Known.One &= ~MantissaMask;
    }
    if ((KnownFPMask & FPClassMask::kfcSubnormal) != FPClassMask::kfcNone) {
      // Exponent bits cannot be ones.
      Known.One &= ~ExponentMask;
      // Unknown mantissa.
      Known.One &= ~MantissaMask;
      Known.Zero &= ~MantissaMask;
    }
    if ((KnownFPMask & FPClassMask::kfcZero) != FPClassMask::kfcNone) {
      // Exponent bits cannot be ones.
      Known.One &= ~ExponentMask;
      // Mantissa cannot be ones.
      Known.One &= ~MantissaMask;
    }

    break;
  }
  case APFloatBase::S_x87DoubleExtended: {
    if ((KnownFPMask & (FPClassMask::kfcNormal | FPClassMask::kfcSubnormal |
                        FPClassMask::kfcNan)) != FPClassMask::kfcNone)
      break;

    Known.setAllConflict();

    if ((KnownFPMask & FPClassMask::kfcInf) != FPClassMask::kfcNone)
      Known = Known.intersectWith(KnownBits::makeConstant(
          APFloat::getInf(FltSemantics).bitcastToAPInt()));

    if ((KnownFPMask & FPClassMask::kfcZero) != FPClassMask::kfcNone)
      Known = Known.intersectWith(
          KnownBits::makeConstant(APInt::getZero(FltSemantics.sizeInBits)));

    break;
  }
  default:
    llvm_unreachable("unhandled supported semantics");
  }

  Known.Zero.clearSignBit();
  Known.One.clearSignBit();
  if (std::optional<bool> Sign = getSignBit()) {
    if (*Sign)
      Known.makeNegative();
    else
      Known.makeNonNegative();
  }

  return Known;
}

static APInt getSmallestPositive(FPClassMask Mask, const fltSemantics &Flt) {
  if ((Mask & FPClassMask::kfcPosZero) != FPClassMask::kfcNone)
    return APFloat::getZero(Flt, false).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcPosSubnormal) != FPClassMask::kfcNone)
    return APFloat::getSmallest(Flt, false).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcPosNormal) != FPClassMask::kfcNone)
    return APFloat::getSmallestNormalized(Flt, false).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcPosInf) != FPClassMask::kfcNone)
    return APFloat::getInf(Flt, false).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcPosSNan) != FPClassMask::kfcNone)
    return APFloat::getInf(Flt, false).bitcastToAPInt() + 1;
  if ((Mask & FPClassMask::kfcPosQNan) != FPClassMask::kfcNone)
    return APFloat::getQNaN(Flt, false).bitcastToAPInt();

  llvm_unreachable("expected positive class");
}

static APInt getLargestPositive(FPClassMask Mask, const fltSemantics &Flt) {
  if ((Mask & FPClassMask::kfcPosQNan) != FPClassMask::kfcNone)
    return APInt::getSignedMaxValue(Flt.sizeInBits);
  if ((Mask & FPClassMask::kfcPosSNan) != FPClassMask::kfcNone)
    return APFloat::getQNaN(Flt, false).bitcastToAPInt() - 1;
  if ((Mask & FPClassMask::kfcPosInf) != FPClassMask::kfcNone)
    return APFloat::getInf(Flt, false).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcPosNormal) != FPClassMask::kfcNone)
    return APFloat::getLargest(Flt, false).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcPosSubnormal) != FPClassMask::kfcNone)
    return APFloat::getSmallestNormalized(Flt, false).bitcastToAPInt() - 1;
  if ((Mask & FPClassMask::kfcPosZero) != FPClassMask::kfcNone)
    return APFloat::getZero(Flt, false).bitcastToAPInt();

  llvm_unreachable("expected positive class");
}

static APInt getLargestNegative(FPClassMask Mask, const fltSemantics &Flt) {
  if ((Mask & FPClassMask::kfcNegQNan) != FPClassMask::kfcNone)
    return APInt::getAllOnes(Flt.sizeInBits);
  if ((Mask & FPClassMask::kfcNegSNan) != FPClassMask::kfcNone)
    return APFloat::getQNaN(Flt, true).bitcastToAPInt() - 1;
  if ((Mask & FPClassMask::kfcNegInf) != FPClassMask::kfcNone)
    return APFloat::getInf(Flt, true).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcNegNormal) != FPClassMask::kfcNone)
    return APFloat::getLargest(Flt, true).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcNegSubnormal) != FPClassMask::kfcNone)
    return APFloat::getSmallestNormalized(Flt, true).bitcastToAPInt() - 1;
  if ((Mask & FPClassMask::kfcNegZero) != FPClassMask::kfcNone)
    return APFloat::getZero(Flt, true).bitcastToAPInt();

  llvm_unreachable("expected negative class");
}

static APInt getSmallestNegative(FPClassMask Mask, const fltSemantics &Flt) {
  if ((Mask & FPClassMask::kfcNegZero) != FPClassMask::kfcNone)
    return APFloat::getZero(Flt, true).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcNegSubnormal) != FPClassMask::kfcNone)
    return APFloat::getSmallest(Flt, true).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcNegNormal) != FPClassMask::kfcNone)
    return APFloat::getSmallestNormalized(Flt, true).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcNegInf) != FPClassMask::kfcNone)
    return APFloat::getInf(Flt, true).bitcastToAPInt();
  if ((Mask & FPClassMask::kfcNegSNan) != FPClassMask::kfcNone)
    return APFloat::getInf(Flt, true).bitcastToAPInt() + 1;
  if ((Mask & FPClassMask::kfcNegQNan) != FPClassMask::kfcNone)
    return APFloat::getQNaN(Flt, true).bitcastToAPInt();

  llvm_unreachable("expected negative class");
}

static APInt getUnsignedMin(FPClassMask Mask, const fltSemantics &Flt) {
  if ((Mask & FPClassMask::kfcPosSignBit) != FPClassMask::kfcNone)
    return getSmallestPositive(Mask, Flt);
  if ((Mask & FPClassMask::kfcNegSignBit) != FPClassMask::kfcNone)
    return getSmallestNegative(Mask, Flt);
  return APInt::getMinValue(Flt.sizeInBits);
}

static APInt getUnsignedMax(FPClassMask Mask, const fltSemantics &Flt) {
  if ((Mask & FPClassMask::kfcNegSignBit) != FPClassMask::kfcNone)
    return getLargestNegative(Mask, Flt);
  if ((Mask & FPClassMask::kfcPosSignBit) != FPClassMask::kfcNone)
    return getLargestPositive(Mask, Flt);
  return APInt::getMaxValue(Flt.sizeInBits);
}

static APInt getSignedMin(FPClassMask Mask, const fltSemantics &Flt) {
  if ((Mask & FPClassMask::kfcNegSignBit) != FPClassMask::kfcNone)
    return getSmallestNegative(Mask, Flt);
  if ((Mask & FPClassMask::kfcPosSignBit) != FPClassMask::kfcNone)
    return getSmallestPositive(Mask, Flt);
  return APInt::getSignedMinValue(Flt.sizeInBits);
}

static APInt getSignedMax(FPClassMask Mask, const fltSemantics &Flt) {
  if ((Mask & FPClassMask::kfcPosSignBit) != FPClassMask::kfcNone)
    return getLargestPositive(Mask, Flt);
  if ((Mask & FPClassMask::kfcNegSignBit) != FPClassMask::kfcNone)
    return getLargestNegative(Mask, Flt);
  return APInt::getSignedMaxValue(Flt.sizeInBits);
}

std::pair<APInt, APInt>
KnownFPClass::toUnsignedRange(const fltSemantics &Flt) const {
  if (!APFloat::isIEEELikeFP(Flt)) {
    // Delegate to toKnownBits.
    KnownBits Known = toKnownBits(Flt);
    APInt Min = Known.getMinValue();
    APInt Max = Known.getMaxValue();
    return {Min, Max};
  }
  APInt Min = getUnsignedMin(KnownFPMask, Flt);
  APInt Max = getUnsignedMax(KnownFPMask, Flt);
  return {Min, Max};
}

std::pair<APInt, APInt>
KnownFPClass::toSignedRange(const fltSemantics &Flt) const {
  if (!APFloat::isIEEELikeFP(Flt)) {
    // Delegate to toKnownBits.
    KnownBits Known = toKnownBits(Flt);
    APInt Min = Known.getSignedMinValue();
    APInt Max = Known.getSignedMaxValue();
    return {Min, Max};
  }
  APInt Min = getSignedMin(KnownFPMask, Flt);
  APInt Max = getSignedMax(KnownFPMask, Flt);
  return {Min, Max};
}

static KnownFPClass scaleByExpRange(const KnownFPClass &KnownSrc_, int MinExp,
                                    int MaxExp, bool Negate,
                                    const fltSemantics &Flt, RoundingMode RM,
                                    DenormalMode Mode) {
  // Return unknown if the range contradicts itself.
  if (MinExp > MaxExp)
    return KnownFPClass();

  // We are assuming that fcNormal has a magnitude strictly larger than
  // fcSubnormal, which does not hold for PPCDoubleDouble.
  if (&Flt == &APFloat::PPCDoubleDouble())
    return KnownFPClass();

  KnownFPClass KnownSrc = KnownFPClass::applyInputDenormalMode(KnownSrc_, Mode);

  // We need to negate first to properly handle asymmetric rounding modes such
  // as TowardsPositive and TowardsNegative.
  if (Negate)
    KnownSrc.fneg();

  const bool IsRNE = RM == RoundingMode::NearestTiesToEven;

  KnownFPClass Known;

  Known.propagateNonNaN(KnownSrc);

  const int Precision = APFloat::semanticsPrecision(Flt);

  const int MinNormalExp = APFloat::semanticsMinExponent(Flt);
  const int MinSubnormalExp = MinNormalExp - Precision + 1;
  const int UnderflowExp = MinSubnormalExp - 1;
  const int OverflowExp = APFloat::semanticsMaxExponent(Flt) + 1;

  const bool RaisedAllSubnormals = MinExp >= Precision - 1;

  const bool SubnormalNeverZero = MinExp >= 0;
  const bool SubnormalNeverSubnormal =
      RaisedAllSubnormals || (IsRNE && MaxExp <= UnderflowExp - MinNormalExp);
  const bool SubnormalNeverNormal =
      MaxExp <= 0 || (IsRNE && MinExp >= OverflowExp - MinSubnormalExp);
  const bool SubnormalNeverInfinity = MaxExp <= OverflowExp - MinNormalExp;

  const bool NormalNeverZero = MinExp >= 1 - Precision;
  const bool NormalNeverSubnormal =
      MinExp >= 0 || (IsRNE && MaxExp <= UnderflowExp - OverflowExp);
  const bool NormalNeverNormal =
      MaxExp < MinNormalExp - OverflowExp ||
      (IsRNE && MinExp >= OverflowExp - MinNormalExp);
  const bool NormalNeverInfinity = MaxExp <= 0;

  const bool NeverPosTinyBeforeRounding =
      (KnownSrc.isKnownNever(fcPosNormal) || MinExp >= 0) &&
      (KnownSrc.isKnownNever(fcPosSubnormal) || RaisedAllSubnormals);
  const bool NeverNegTinyBeforeRounding =
      (KnownSrc.isKnownNever(fcNegNormal) || MinExp >= 0) &&
      (KnownSrc.isKnownNever(fcNegSubnormal) || RaisedAllSubnormals);

  if (KnownSrc.isKnownNever(fcPosZero) &&
      (KnownSrc.isKnownNever(fcPosSubnormal) || SubnormalNeverZero) &&
      (KnownSrc.isKnownNever(fcPosNormal) || NormalNeverZero))
    Known.knownNot(fcPosZero);
  if (KnownSrc.isKnownNever(fcNegZero) &&
      (KnownSrc.isKnownNever(fcNegSubnormal) || SubnormalNeverZero) &&
      (KnownSrc.isKnownNever(fcNegNormal) || NormalNeverZero))
    Known.knownNot(fcNegZero);

  if ((KnownSrc.isKnownNever(fcPosSubnormal) || SubnormalNeverSubnormal) &&
      (KnownSrc.isKnownNever(fcPosNormal) || NormalNeverSubnormal))
    Known.knownNot(fcPosSubnormal);
  if ((KnownSrc.isKnownNever(fcNegSubnormal) || SubnormalNeverSubnormal) &&
      (KnownSrc.isKnownNever(fcNegNormal) || NormalNeverSubnormal))
    Known.knownNot(fcNegSubnormal);

  if ((KnownSrc.isKnownNever(fcPosSubnormal) || SubnormalNeverNormal) &&
      (KnownSrc.isKnownNever(fcPosNormal) || NormalNeverNormal))
    Known.knownNot(fcPosNormal);
  if ((KnownSrc.isKnownNever(fcNegSubnormal) || SubnormalNeverNormal) &&
      (KnownSrc.isKnownNever(fcNegNormal) || NormalNeverNormal))
    Known.knownNot(fcNegNormal);

  if (KnownSrc.isKnownNever(fcPosInf) &&
      (KnownSrc.isKnownNever(fcPosSubnormal) || SubnormalNeverInfinity) &&
      (KnownSrc.isKnownNever(fcPosNormal) || NormalNeverInfinity))
    Known.knownNot(fcPosInf);
  if (KnownSrc.isKnownNever(fcNegInf) &&
      (KnownSrc.isKnownNever(fcNegSubnormal) || SubnormalNeverInfinity) &&
      (KnownSrc.isKnownNever(fcNegNormal) || NormalNeverInfinity))
    Known.knownNot(fcNegInf);

  return KnownFPClass::applyOutputDenormalTininess(
      Known, Mode, NeverPosTinyBeforeRounding, NeverNegTinyBeforeRounding);
}

// Handle known sign bit and NaN cases for fadd and fsub. Invalid for fma.
static KnownFPClass fadd_impl(const KnownFPClass &KnownLHS,
                              const KnownFPClass &KnownRHS, RoundingMode RM) {
  KnownFPClass Known;

  Known.propagateNonSNaN(KnownLHS, KnownRHS);

  // Adding positive and negative infinity produces NaN, but only if both
  // opposite-sign infinity combinations are possible.
  if (KnownLHS.isKnownNeverNaN() && KnownRHS.isKnownNeverNaN() &&
      (KnownLHS.isKnownNever(fcPosInf) || KnownRHS.isKnownNever(fcNegInf)) &&
      (KnownLHS.isKnownNever(fcNegInf) || KnownRHS.isKnownNever(fcPosInf)))
    Known.knownNot(fcNan);

  // Rule out infinity.
  if (KnownLHS.isKnownNever(fcPosInf) && KnownRHS.isKnownNever(fcPosInf)) {
    switch (RM) {
    case RoundingMode::TowardZero:
    case RoundingMode::TowardNegative:
      // Positive overflow saturates to max-pos-normal.
      Known.knownNot(fcPosInf);
      break;
    case RoundingMode::NearestTiesToEven:
    case RoundingMode::NearestTiesToAway:
      // Adding two large finite positive values may overflow.
      if (KnownLHS.isKnownNever(fcPosNormal) ||
          KnownRHS.isKnownNever(fcPosNormal))
        Known.knownNot(fcPosInf);
      break;
    default:
      // Adding a non-zero finite positive value to a large finite positive
      // value may overflow.
      if ((KnownLHS.isKnownNever(fcPosNormal) ||
           KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal)) &&
          (KnownRHS.isKnownNever(fcPosNormal) ||
           KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal)))
        Known.knownNot(fcPosInf);
      break;
    }
  }
  if (KnownLHS.isKnownNever(fcNegInf) && KnownRHS.isKnownNever(fcNegInf)) {
    switch (RM) {
    case RoundingMode::TowardZero:
    case RoundingMode::TowardPositive:
      // Negative overflow saturates to max-neg-normal.
      Known.knownNot(fcNegInf);
      break;
    case RoundingMode::NearestTiesToEven:
    case RoundingMode::NearestTiesToAway:
      // Adding two large finite negative values may overflow.
      if (KnownLHS.isKnownNever(fcNegNormal) ||
          KnownRHS.isKnownNever(fcNegNormal))
        Known.knownNot(fcNegInf);
      break;
    default:
      // Adding a non-zero finite negative value to a large finite negative
      // value may overflow.
      if ((KnownLHS.isKnownNever(fcNegNormal) ||
           KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal)) &&
          (KnownRHS.isKnownNever(fcNegNormal) ||
           KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal)))
        Known.knownNot(fcNegInf);
      break;
    }
  }

  // pnorm + finite and psub + psub may produce pnorm.
  if (KnownLHS.isKnownNever(fcPosNormal) &&
      KnownRHS.isKnownNever(fcPosNormal) &&
      (KnownLHS.isKnownNever(fcPosSubnormal) ||
       KnownRHS.isKnownNever(fcPosSubnormal)))
    Known.knownNot(fcPosNormal);
  // nnorm + finite and nsub + nsub may produce nnorm.
  if (KnownLHS.isKnownNever(fcNegNormal) &&
      KnownRHS.isKnownNever(fcNegNormal) &&
      (KnownLHS.isKnownNever(fcNegSubnormal) ||
       KnownRHS.isKnownNever(fcNegSubnormal)))
    Known.knownNot(fcNegNormal);

  // psub + (zero | sub) and pnorm + (nsub | nnorm) may produce psub.
  if ((KnownLHS.isKnownNever(fcPosSubnormal) ||
       KnownRHS.isKnownNever(fcZero | fcSubnormal)) &&
      (KnownRHS.isKnownNever(fcPosSubnormal) ||
       KnownLHS.isKnownNever(fcZero | fcSubnormal)) &&
      (KnownLHS.isKnownNever(fcPosNormal) ||
       KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal)) &&
      (KnownRHS.isKnownNever(fcPosNormal) ||
       KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal)))
    Known.knownNot(fcPosSubnormal);
  // nsub + (zero | sub) and nnorm + (psub | pnorm) may produce nsub.
  if ((KnownLHS.isKnownNever(fcNegSubnormal) ||
       KnownRHS.isKnownNever(fcZero | fcSubnormal)) &&
      (KnownRHS.isKnownNever(fcNegSubnormal) ||
       KnownLHS.isKnownNever(fcZero | fcSubnormal)) &&
      (KnownLHS.isKnownNever(fcNegNormal) ||
       KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal)) &&
      (KnownRHS.isKnownNever(fcNegNormal) ||
       KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal)))
    Known.knownNot(fcNegSubnormal);

  // x + y is zero if x == -y (cancellation) or if x and y are both zeros.
  if ((KnownLHS.isKnownNever(fcPosNormal) ||
       KnownRHS.isKnownNever(fcNegNormal)) &&
      (KnownRHS.isKnownNever(fcPosNormal) ||
       KnownLHS.isKnownNever(fcNegNormal)) &&
      (KnownLHS.isKnownNever(fcPosSubnormal) ||
       KnownRHS.isKnownNever(fcNegSubnormal)) &&
      (KnownRHS.isKnownNever(fcPosSubnormal) ||
       KnownLHS.isKnownNever(fcNegSubnormal))) {
    // zero + non-zero == non-zero.
    if (KnownLHS.isKnownNever(fcZero) || KnownRHS.isKnownNever(fcZero))
      Known.knownNot(fcZero);
    // -0.0 + -0.0 != +0.0
    if (KnownLHS.isKnownNever(fcPosZero) && KnownRHS.isKnownNever(fcPosZero))
      Known.knownNot(fcPosZero);
    // +0.0 + +0.0 != -0.0
    if (KnownLHS.isKnownNever(fcNegZero) && KnownRHS.isKnownNever(fcNegZero))
      Known.knownNot(fcNegZero);
  }

  switch (RM) {
  case RoundingMode::NearestTiesToEven:
  case RoundingMode::NearestTiesToAway:
  case RoundingMode::TowardZero:
  case RoundingMode::TowardPositive:
    // Only -0.0 + -0.0 produces -0.0 for these rounding modes.
    if (KnownLHS.isKnownNever(fcNegZero) || KnownRHS.isKnownNever(fcNegZero))
      Known.knownNot(fcNegZero);
    break;
  case RoundingMode::TowardNegative:
    // Only +0.0 + +0.0 produces +0.0 when rounding towards negative infinity.
    if (KnownLHS.isKnownNever(fcPosZero) || KnownRHS.isKnownNever(fcPosZero))
      Known.knownNot(fcPosZero);
    break;
  default:
    break;
  }

  return Known;
}

static KnownFPClass fadd_constant(const APFloat &CLHS, const KnownFPClass &RHS_,
                                  RoundingMode RM, DenormalMode Mode,
                                  bool NegateRHS) {
  KnownFPClass RHS = KnownFPClass::applyInputDenormalMode(RHS_, Mode);
  KnownFPClass LHS =
      KnownFPClass::applyInputDenormalMode(KnownFPClass(CLHS), Mode);

  if (NegateRHS)
    RHS.fneg();

  const auto &Semantics = CLHS.getSemantics();

  KnownFPClass Known = fadd_impl(LHS, RHS, RM);

  // Only refine for normal constants, excluding PPCDoubleDouble.
  if (CLHS.isNormal() && &Semantics != &APFloat::PPCDoubleDouble()) {
    int MinExp = APFloat::semanticsMinExponent(Semantics);
    int Precision = static_cast<int>(APFloat::semanticsPrecision(Semantics));
    int ThresholdExp = MinExp + Precision - 1;

    // If |C| > T, X + C cannot be subnormal under any rounding mode.
    int Exponent = ilogb(CLHS);
    if (Exponent > ThresholdExp ||
        (Exponent == ThresholdExp && CLHS.getExactLog2Abs() == INT_MIN))
      Known.knownNot(fcSubnormal);
  }

  return KnownFPClass::applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::fadd(const KnownFPClass &KnownLHS_,
                                const KnownFPClass &KnownRHS_, RoundingMode RM,
                                DenormalMode Mode) {
  KnownFPClass KnownLHS = applyInputDenormalMode(KnownLHS_, Mode);
  KnownFPClass KnownRHS = applyInputDenormalMode(KnownRHS_, Mode);

  KnownFPClass Known = fadd_impl(KnownLHS, KnownRHS, RM);

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::fadd(const KnownFPClass &KnownLHS_,
                                const APFloat &RHS, RoundingMode RM,
                                DenormalMode Mode) {
  // fadd is commutative, allowing us to reorder the operands.
  return fadd_constant(RHS, KnownLHS_, RM, Mode, /*NegateRHS=*/false);
}

KnownFPClass KnownFPClass::fadd_self(const KnownFPClass &KnownSrc_,
                                     RoundingMode RM, DenormalMode Mode) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  KnownFPClass Known;

  Known.propagateNonNaN(KnownSrc);

  switch (RM) {
  case RoundingMode::TowardZero:
  case RoundingMode::TowardNegative:
    // Positive overflow saturates to max-pos-normal.
    if (KnownSrc.isKnownNever(fcPosInf))
      Known.knownNot(fcPosInf);
    break;
  default:
    if (KnownSrc.isKnownNever(fcPosNormal | fcPosInf))
      Known.knownNot(fcPosInf);
    break;
  }
  switch (RM) {
  case RoundingMode::TowardZero:
  case RoundingMode::TowardPositive:
    // Negative overflow saturates to max-neg-normal.
    if (KnownSrc.isKnownNever(fcNegInf))
      Known.knownNot(fcNegInf);
    break;
  default:
    if (KnownSrc.isKnownNever(fcNegNormal | fcNegInf))
      Known.knownNot(fcNegInf);
    break;
  }

  if (KnownSrc.isKnownNever(fcPosSubnormal | fcPosNormal))
    Known.knownNot(fcPosNormal);
  if (KnownSrc.isKnownNever(fcNegSubnormal | fcNegNormal))
    Known.knownNot(fcNegNormal);

  if (KnownSrc.isKnownNever(fcPosSubnormal))
    Known.knownNot(fcPosSubnormal);
  if (KnownSrc.isKnownNever(fcNegSubnormal))
    Known.knownNot(fcNegSubnormal);

  // Doubling 0.0 will give the same 0.0.
  if (KnownSrc.isKnownNever(fcPosZero))
    Known.knownNot(fcPosZero);
  if (KnownSrc.isKnownNever(fcNegZero))
    Known.knownNot(fcNegZero);

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::fsub(const KnownFPClass &KnownLHS_,
                                const KnownFPClass &KnownRHS_, RoundingMode RM,
                                DenormalMode Mode) {
  KnownFPClass KnownLHS = applyInputDenormalMode(KnownLHS_, Mode);
  KnownFPClass KnownRHS = applyInputDenormalMode(KnownRHS_, Mode);

  // fsub(x, y) == fadd(x, -y) as long as we negate after subnormals are
  // flushed.
  KnownRHS.fneg();

  KnownFPClass Known = fadd_impl(KnownLHS, KnownRHS, RM);

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::fsub(const APFloat &LHS,
                                const KnownFPClass &KnownRHS_, RoundingMode RM,
                                DenormalMode Mode) {
  return fadd_constant(LHS, KnownRHS_, RM, Mode, /*NegateRHS=*/true);
}

KnownFPClass KnownFPClass::fmul(const KnownFPClass &KnownLHS_,
                                const KnownFPClass &KnownRHS_,
                                DenormalMode Mode) {
  KnownFPClass KnownLHS = applyInputDenormalMode(KnownLHS_, Mode);
  KnownFPClass KnownRHS = applyInputDenormalMode(KnownRHS_, Mode);

  KnownFPClass Known;

  // fmul will xor the sign-bit of non-NaN inputs:
  // +X * +Y or -X * -Y => +Q
  // +X * -Y or -X * +Y => -Q

  Known.propagateNonSNaN(KnownLHS, KnownRHS);

  // NaN is generated from 0.0 * inf and inf * 0.0.
  if (KnownLHS.isKnownNeverNaN() && KnownRHS.isKnownNeverNaN() &&
      (KnownRHS.isKnownNeverInfinity() || KnownLHS.isKnownNever(fcZero)) &&
      (KnownLHS.isKnownNeverInfinity() || KnownRHS.isKnownNever(fcZero)))
    Known.knownNot(fcNan);

  // Infinity may be produced from two non-zero inputs.
  if ((KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf) ||
       KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf)) &&
      (KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf) ||
       KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf)))
    Known.knownNot(fcPosInf);
  if ((KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf) ||
       KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf)) &&
      (KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf) ||
       KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf)))
    Known.knownNot(fcNegInf);

  // Normal and subnormal results require two non-zero finite operands.
  if ((KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal) ||
       KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal)) &&
      (KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal) ||
       KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal)))
    Known.knownNot(fcPosSubnormal | fcPosNormal);
  if ((KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal) ||
       KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal)) &&
      (KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal) ||
       KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal)))
    Known.knownNot(fcNegSubnormal | fcNegNormal);

  // Zero may be produced from two finite inputs.
  if ((KnownLHS.isKnownNever(fcPosFinite) ||
       KnownRHS.isKnownNever(fcPosFinite)) &&
      (KnownLHS.isKnownNever(fcNegFinite) ||
       KnownRHS.isKnownNever(fcNegFinite)))
    Known.knownNot(fcPosZero);
  if ((KnownLHS.isKnownNever(fcPosFinite) ||
       KnownRHS.isKnownNever(fcNegFinite)) &&
      (KnownLHS.isKnownNever(fcNegFinite) ||
       KnownRHS.isKnownNever(fcPosFinite)))
    Known.knownNot(fcNegZero);

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::neg_square(const KnownFPClass &Src,
                                      DenormalMode Mode) {
  // neg_square matches (-x) * x or x * (-x), not -(x * x). The latter differs
  // when denormals are flushed to +0.0 (DAPZ/FTPZ) since fneg does not flush.
  KnownFPClass Known = fmul(fneg(Src), Src, Mode);

  // -X * X is always negative, zero, or a NaN.
  Known.knownNot(fcPosSubnormal | fcPosNormal | fcPosInf);

  // Zero results are -0 unless a denormal is flushed to +0.
  if (!Mode.inputsMayBePositiveZero() && !Mode.outputsMayBePositiveZero())
    Known.knownNot(fcPosZero);

  Known.propagateNonNaN(Src);
  return Known;
}

// TODO: This generalizes to known ranges
KnownFPClass KnownFPClass::fmul(const KnownFPClass &KnownLHS,
                                const APFloat &CRHS, DenormalMode Mode) {
  // Match denormal scaling pattern, similar to the case in ldexp. If the
  // constant's exponent is sufficiently large, the result cannot be subnormal.

  const fltSemantics &Flt = CRHS.getSemantics();
  unsigned Precision = APFloat::semanticsPrecision(Flt);
  const int MantissaBits = Precision - 1;

  int MinKnownExponent = ilogb(CRHS);
  bool CannotBeSubnormal = MinKnownExponent >= MantissaBits ||
                           (KnownLHS.isKnownNeverSubnormal() &&
                            CRHS.isNormal() && MinKnownExponent >= 0);

  KnownFPClass Known = KnownFPClass::fmul(KnownLHS, KnownFPClass(CRHS), Mode);
  if (CannotBeSubnormal)
    Known.knownNot(fcSubnormal);

  // Multiply of values <= 1 cannot introduce overflow.
  if (KnownLHS.isKnownNever(fcInf)) {
    if (MinKnownExponent < 0)
      Known.knownNot(fcInf);
    else if (MinKnownExponent == 0 && CRHS.compareAbsoluteValue(APFloat::getOne(
                                          Flt)) == APFloat::cmpEqual)
      Known.knownNot(fcInf);
  }

  return Known;
}

KnownFPClass KnownFPClass::square(const KnownFPClass &KnownSrc_,
                                  DenormalMode Mode) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  KnownFPClass Known = fmul(KnownSrc, KnownSrc, DenormalMode::getIEEE());

  // 0.0 * inf and inf * 0.0 are impossible.
  Known.propagateNonNaN(KnownSrc);

  // X * X is always non-negative or a NaN.
  Known.knownNot(fcNegative);

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::fdiv(const KnownFPClass &KnownLHS_,
                                const KnownFPClass &KnownRHS_,
                                DenormalMode Mode) {
  KnownFPClass KnownLHS = applyInputDenormalMode(KnownLHS_, Mode);
  KnownFPClass KnownRHS = applyInputDenormalMode(KnownRHS_, Mode);

  KnownFPClass Known;

  // fdiv will xor the sign-bit of non-NaN inputs:
  // +X / +Y or -X / -Y => +Q
  // +X / -Y or -X / +Y => -Q

  Known.propagateNonSNaN(KnownLHS, KnownRHS);

  // NaN is generated from 0.0 / 0.0 and inf / inf.
  if (KnownLHS.isKnownNeverNaN() && KnownRHS.isKnownNeverNaN() &&
      (KnownLHS.isKnownNeverInfinity() || KnownRHS.isKnownNeverInfinity()) &&
      (KnownLHS.isKnownNever(fcZero) || KnownRHS.isKnownNever(fcZero)))
    Known.knownNot(fcNan);

  // Infinity may be produced from non-zero / finite.
  if ((KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf) ||
       KnownRHS.isKnownNever(fcPosFinite)) &&
      (KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf) ||
       KnownRHS.isKnownNever(fcNegFinite)))
    Known.knownNot(fcPosInf);
  if ((KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf) ||
       KnownRHS.isKnownNever(fcNegFinite)) &&
      (KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf) ||
       KnownRHS.isKnownNever(fcPosFinite)))
    Known.knownNot(fcNegInf);

  // Normal and subnormal results require two non-zero finite operands.
  if ((KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal) ||
       KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal)) &&
      (KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal) ||
       KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal)))
    Known.knownNot(fcPosSubnormal | fcPosNormal);
  if ((KnownLHS.isKnownNever(fcPosSubnormal | fcPosNormal) ||
       KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal)) &&
      (KnownLHS.isKnownNever(fcNegSubnormal | fcNegNormal) ||
       KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal)))
    Known.knownNot(fcNegSubnormal | fcNegNormal);

  // Zero may be produced from finite / non-zero.
  if ((KnownLHS.isKnownNever(fcPosFinite) ||
       KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf)) &&
      (KnownLHS.isKnownNever(fcNegFinite) ||
       KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf)))
    Known.knownNot(fcPosZero);
  if ((KnownLHS.isKnownNever(fcPosFinite) ||
       KnownRHS.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf)) &&
      (KnownLHS.isKnownNever(fcNegFinite) ||
       KnownRHS.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf)))
    Known.knownNot(fcNegZero);

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::frem(const KnownFPClass &KnownLHS_,
                                const KnownFPClass &KnownRHS_,
                                DenormalMode Mode, bool MayBeNSZ) {
  // frem can ignore the sign bit of RHS.
  KnownFPClass KnownLHS = applyInputDenormalMode(KnownLHS_, Mode);
  KnownFPClass KnownRHS = applyInputDenormalMode(KnownRHS_, Mode);

  if (MayBeNSZ && !KnownLHS.isKnownNever(fcZero))
    KnownLHS |= fcZero;

  KnownFPClass Known;

  // We are assuming that frem(x, Inf) is already handled elsewhere.

  Known.knownNot(fcInf);

  Known.propagateNonSNaN(KnownLHS, KnownRHS);

  // frem(Inf, x) and frem(x, 0) produce NaN.
  if (KnownLHS.isKnownNeverInfOrNaN() && KnownRHS.isKnownNeverNaN() &&
      KnownRHS.isKnownNever(fcZero)) {
    Known.knownNot(fcNan);
  }

  // The sign for frem is the same as the first operand.
  if (KnownLHS.isKnownNever(fcPosNormal | fcPosSubnormal))
    Known.knownNot(fcPosNormal | fcPosSubnormal);
  if (KnownLHS.isKnownNever(fcNegNormal | fcNegSubnormal))
    Known.knownNot(fcNegNormal | fcNegSubnormal);

  // A negative zero result requires a negative finite first operand.
  if (KnownLHS.isKnownNever(fcNegFinite))
    Known.knownNot(fcNegZero);

  // A positive zero result requires a positive finite first operand.
  if (KnownLHS.isKnownNever(fcPosFinite))
    Known.knownNot(fcPosZero);

  return applyOutputDenormalMode(Known, Mode);
}

static KnownFPClass fma_impl(const KnownFPClass &KnownLHS,
                             const KnownFPClass &KnownRHS) {
  KnownFPClass Known;

  if (KnownLHS.cannotBeOrderedLessThanZero() &&
      KnownRHS.cannotBeOrderedLessThanZero()) {
    Known.knownNot(KnownFPClass::OrderedLessThanZeroMask);

    // This can't underflow if one of the operands is known normal.
    if (KnownLHS.isKnownNever(fcZero | fcPosSubnormal) ||
        KnownRHS.isKnownNever(fcZero | fcPosSubnormal))
      Known.knownNot(fcZero | fcPosSubnormal);
  }

  if (KnownLHS.cannotBeOrderedGreaterThanZero() &&
      KnownRHS.cannotBeOrderedGreaterThanZero()) {
    Known.knownNot(KnownFPClass::OrderedGreaterThanZeroMask);

    // This can't underflow if one of the operands is known normal.
    if (KnownLHS.isKnownNever(fcZero | fcNegSubnormal) ||
        KnownRHS.isKnownNever(fcZero | fcNegSubnormal))
      Known.knownNot(fcZero | fcNegSubnormal);
  }

  return Known;
}

KnownFPClass KnownFPClass::fma(const KnownFPClass &KnownLHS_,
                               const KnownFPClass &KnownRHS_,
                               const KnownFPClass &KnownAddend_,
                               DenormalMode Mode) {
  KnownFPClass KnownLHS = applyInputDenormalMode(KnownLHS_, Mode);
  KnownFPClass KnownRHS = applyInputDenormalMode(KnownRHS_, Mode);
  KnownFPClass KnownAddend = applyInputDenormalMode(KnownAddend_, Mode);

  KnownFPClass Mul = fmul(KnownLHS, KnownRHS, DenormalMode::getIEEE());

  // FMA differs from the base fmul + fadd handling only in the treatment of -0
  // results.
  //
  // If the multiply is a -0 due to rounding, the final -0 + 0 will be -0,
  // unlike for a separate fadd.
  KnownFPClass Known = fma_impl(Mul, KnownAddend);

  // propagateNonSNaN for 3 arguments.
  if (KnownLHS.isKnownNever(fcSNan) && KnownRHS.isKnownNever(fcSNan) &&
      KnownAddend.isKnownNever(fcSNan))
    Known.knownNot(fcSNan);

  // Rule out NaN.
  if (KnownLHS.isKnownNeverNaN() && KnownRHS.isKnownNeverNaN() &&
      KnownAddend.isKnownNeverNaN()) {
    // NaN is produced when zero is multiplied by infinity, or when adding two
    // exact infinities of the opposite sign. An exact infinity requires at
    // least one infinite operand.

    const bool NeverZeroMulInf =
        (KnownLHS.isKnownNever(fcInf) || KnownRHS.isKnownNever(fcZero)) &&
        (KnownRHS.isKnownNever(fcInf) || KnownLHS.isKnownNever(fcZero));
    // Multiplying infinity by a non-zero finite may change the sign.
    const bool NeverExactPosInf =
        (KnownLHS.isKnownNever(fcPosInf) ||
         KnownRHS.isKnownNever(fcPosInf | fcPosNormal | fcPosSubnormal)) &&
        (KnownRHS.isKnownNever(fcPosInf) ||
         KnownLHS.isKnownNever(fcPosInf | fcPosNormal | fcPosSubnormal)) &&
        (KnownLHS.isKnownNever(fcNegInf) ||
         KnownRHS.isKnownNever(fcNegInf | fcNegNormal | fcNegSubnormal)) &&
        (KnownRHS.isKnownNever(fcNegInf) ||
         KnownLHS.isKnownNever(fcNegInf | fcNegNormal | fcNegSubnormal));
    const bool NeverExactNegInf =
        (KnownLHS.isKnownNever(fcPosInf) ||
         KnownRHS.isKnownNever(fcNegInf | fcNegNormal | fcNegSubnormal)) &&
        (KnownRHS.isKnownNever(fcPosInf) ||
         KnownLHS.isKnownNever(fcNegInf | fcNegNormal | fcNegSubnormal)) &&
        (KnownLHS.isKnownNever(fcNegInf) ||
         KnownRHS.isKnownNever(fcPosInf | fcPosNormal | fcPosSubnormal)) &&
        (KnownRHS.isKnownNever(fcNegInf) ||
         KnownLHS.isKnownNever(fcPosInf | fcPosNormal | fcPosSubnormal));
    if (NeverZeroMulInf &&
        (KnownAddend.isKnownNever(fcPosInf) || NeverExactNegInf) &&
        (KnownAddend.isKnownNever(fcNegInf) || NeverExactPosInf))
      Known.knownNot(fcNan);
  }

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::fmuladd(const KnownFPClass &KnownLHS,
                                   const KnownFPClass &KnownRHS,
                                   const KnownFPClass &KnownAddend,
                                   DenormalMode Mode) {
  // fmuladd can lower to either fma(x, y, z) or fadd(fmul(x, y), z). Compute
  // the intersection of both possibilities.
  KnownFPClass FMA = fma(KnownLHS, KnownRHS, KnownAddend, Mode);
  KnownFPClass MulAdd = fadd(fmul(KnownLHS, KnownRHS, Mode), KnownAddend,
                             RoundingMode::NearestTiesToEven, Mode);
  return FMA | MulAdd;
}

KnownFPClass KnownFPClass::fma_square(const KnownFPClass &KnownSquared_,
                                      const KnownFPClass &KnownAddend_,
                                      DenormalMode Mode) {
  KnownFPClass KnownSquared = applyInputDenormalMode(KnownSquared_, Mode);
  KnownFPClass KnownAddend = applyInputDenormalMode(KnownAddend_, Mode);

  KnownFPClass Squared = square(KnownSquared, DenormalMode::getIEEE());
  KnownFPClass Known = fma_impl(Squared, KnownAddend);

  Known.propagateNonSNaN(KnownSquared, KnownAddend);

  // Only fma(+inf, +inf, -inf) and fma(-inf, -inf, -inf) produce NaN when
  // squaring.
  if (KnownSquared.isKnownNeverNaN() && KnownAddend.isKnownNeverNaN() &&
      (KnownSquared.isKnownNever(fcInf) || KnownAddend.isKnownNever(fcNegInf)))
    Known.knownNot(fcNan);

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::fma_neg_square(const KnownFPClass &KnownSquared_,
                                          const KnownFPClass &KnownAddend_,
                                          DenormalMode Mode) {
  KnownFPClass KnownSquared = applyInputDenormalMode(KnownSquared_, Mode);
  KnownFPClass KnownAddend = applyInputDenormalMode(KnownAddend_, Mode);

  KnownFPClass NegSquared =
      neg_square(KnownSquared_, DenormalMode(DenormalMode::IEEE, Mode.Input));
  KnownFPClass Known = fma_impl(NegSquared, KnownAddend);

  // A NaN can only arise from non-NaN inputs via fma(-inf, -(-inf), +inf) and
  // fma(+inf, -(+inf), +inf).
  if (KnownSquared.isKnownNeverNaN() && KnownAddend.isKnownNeverNaN() &&
      (KnownSquared.isKnownNeverInfinity() ||
       KnownAddend.isKnownNeverPosInfinity()))
    Known.knownNot(fcNan);

  Known.propagateNonSNaN(KnownSquared, KnownAddend);

  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::fmuladd_square(const KnownFPClass &KnownSquared,
                                          const KnownFPClass &KnownAddend,
                                          DenormalMode Mode) {
  KnownFPClass FMA = fma_square(KnownSquared, KnownAddend, Mode);
  KnownFPClass MulAdd = fadd(square(KnownSquared, Mode), KnownAddend,
                             RoundingMode::NearestTiesToEven, Mode);
  return FMA | MulAdd;
}

KnownFPClass KnownFPClass::fmuladd_neg_square(const KnownFPClass &KnownSquared,
                                              const KnownFPClass &KnownAddend,
                                              DenormalMode Mode) {
  KnownFPClass FMA = fma_neg_square(KnownSquared, KnownAddend, Mode);
  KnownFPClass MulAdd = fadd(neg_square(KnownSquared, Mode), KnownAddend,
                             RoundingMode::NearestTiesToEven, Mode);
  return FMA | MulAdd;
}

KnownFPClass KnownFPClass::exp(const KnownFPClass &KnownSrc) {
  KnownFPClass Known;
  Known.knownNot(fcNegative);

  Known.propagateNonNaN(KnownSrc);

  // The following deductions assume that exp10(-1.0) = +0.1 and
  // exp10(+1.0) = +10.0 are both finite normal values.

  // Zero can only be produced if x < -1.0.
  if (KnownSrc.isKnownNever(fcNegNormal | fcNegInf))
    Known.knownNot(fcPosZero);

  // Subnormals can only be produced if x < -1.0 and x is finite.
  if (KnownSrc.isKnownNever(fcNegNormal))
    Known.knownNot(fcPosSubnormal);

  // Infinity can only be produced if x > +1.0.
  if (KnownSrc.isKnownNever(fcPosNormal | fcPosInf))
    Known.knownNot(fcPosInf);

  return Known;
}

KnownFPClass KnownFPClass::log(const KnownFPClass &KnownSrc_, DenormalMode Mode,
                               bool IsMultiUnitFPType) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);
  KnownFPClass Known;

  // PPCDoubleDouble can represent the exact value of 1.0 + subnormal, and
  // log(1.0 + subnormal) = subnormal.
  if (!IsMultiUnitFPType)
    Known.knownNot(fcNegZero | fcSubnormal);

  Known.propagateNonSNaN(KnownSrc);

  if (KnownSrc.isKnownNeverPosInfinity())
    Known.knownNot(fcPosInf);

  if (KnownSrc.isKnownNeverNaN() && KnownSrc.cannotBeOrderedLessThanZero())
    Known.knownNot(fcNan);

  if (KnownSrc.isKnownNever(fcZero))
    Known.knownNot(fcNegInf);

  // This only matters for PPCDoubleDouble.
  return applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::sqrt(const KnownFPClass &KnownSrc_,
                                DenormalMode Mode, bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (!KnownSrc.isKnownNever(fcZero) && MayBeNSZ)
    KnownSrc |= fcZero;

  KnownFPClass Known;
  Known.knownNot(fcPosSubnormal);

  if (KnownSrc.isKnownNeverPosInfinity())
    Known.knownNot(fcPosInf);

  Known.propagateNonSNaN(KnownSrc);

  // Any negative value besides -0.0 returns a NaN.
  if (KnownSrc.isKnownNeverNaN() && KnownSrc.cannotBeOrderedLessThanZero())
    Known.knownNot(fcNan);

  // The only negative value that can be returned is -0.0 for -0.0 inputs.
  Known.knownNot(fcNegInf | fcNegSubnormal | fcNegNormal);

  // Only sqrt(+0.0) == +0.0.
  if (KnownSrc.isKnownNever(fcPosZero))
    Known.knownNot(fcPosZero);

  // Only sqrt(-0.0) == -0.0.
  if (KnownSrc.isKnownNever(fcNegZero))
    Known.knownNot(fcNegZero);

  return Known;
}

KnownFPClass KnownFPClass::sin(const KnownFPClass &KnownSrc) {
  KnownFPClass Known;

  Known.propagateNonSNaN(KnownSrc);

  // Return NaN on infinite inputs.
  Known.knownNot(fcInf);
  if (KnownSrc.isKnownNeverNaN() && KnownSrc.isKnownNeverInfinity())
    Known.knownNot(fcNan);

  return Known;
}

KnownFPClass KnownFPClass::sinpi(const KnownFPClass &KnownSrc,
                                 bool IsMultiUnitFPType) {
  KnownFPClass Known;

  Known.propagateNonSNaN(KnownSrc);

  // Return NaN on infinite inputs.
  Known.knownNot(fcInf);
  if (KnownSrc.isKnownNeverNaN() && KnownSrc.isKnownNeverInfinity())
    Known.knownNot(fcNan);

  // sinpi is only subnormal if x is subnormal, except for PPCDoubleDouble.
  if (KnownSrc.isKnownNeverSubnormal() && !IsMultiUnitFPType)
    Known.knownNot(fcSubnormal);

  return Known;
}

KnownFPClass KnownFPClass::cos(const KnownFPClass &KnownSrc) {
  KnownFPClass Known;

  Known.propagateNonSNaN(KnownSrc);

  // Return NaN on infinite inputs.
  Known.knownNot(fcInf);
  if (KnownSrc.isKnownNeverNaN() && KnownSrc.isKnownNeverInfinity())
    Known.knownNot(fcNan);

  return Known;
}

KnownFPClass KnownFPClass::cospi(const KnownFPClass &KnownSrc,
                                 bool IsMultiUnitFPType) {
  KnownFPClass Known;

  Known.propagateNonSNaN(KnownSrc);

  // Return NaN on infinite inputs.
  Known.knownNot(fcInf);
  if (KnownSrc.isKnownNeverNaN() && KnownSrc.isKnownNeverInfinity())
    Known.knownNot(fcNan);

  // cospi is never subnormal, except for PPCDoubleDouble.
  if (!IsMultiUnitFPType)
    Known.knownNot(fcSubnormal);

  return Known;
}

KnownFPClass KnownFPClass::tan(const KnownFPClass &KnownSrc,
                               const fltSemantics &Flt) {
  KnownFPClass Known;

  if (&Flt == &APFloat::IEEEhalf()) {
    // tan(+177.5) == -66347.418, which overflows for ieee_binary16. No other
    // input overflows.
    if (KnownSrc.isKnownNever(fcPosNormal))
      Known.knownNot(fcNegInf);
    if (KnownSrc.isKnownNever(fcNegNormal))
      Known.knownNot(fcPosInf);
  } else {
    // TODO: We have not proven that tan(x) will never overflow to infinity for
    // x86_fp80 and fp128, although it probably does not.
    Known.knownNot(fcInf);
  }

  Known.propagateNonSNaN(KnownSrc);

  // NaN propagates. tan(+-Inf) is NaN.
  if (KnownSrc.isKnownNeverNaN() && KnownSrc.isKnownNeverInfinity())
    Known.knownNot(fcNan);

  return Known;
}

KnownFPClass KnownFPClass::sinh(const KnownFPClass &KnownSrc_,
                                DenormalMode Mode, bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (MayBeNSZ && !KnownSrc.isKnownNever(fcZero))
    KnownSrc |= fcZero;

  KnownFPClass Known;

  // sinh is sign-preserving: sinh(x) < 0 iff x < 0.
  if (KnownSrc.isKnownNever(fcNegative))
    Known.knownNot(fcNegSubnormal | fcNegNormal | fcNegInf);

  // A nonzero positive result requires a nonzero positive input.
  // Zero remains possible: sinh(+/-0.0) = +/-0.0, and flushing a subnormal
  // may produce +0.0.
  if (KnownSrc.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf))
    Known.knownNot(fcPosSubnormal | fcPosNormal | fcPosInf);

  if (KnownSrc.isKnownNever(fcNegative))
    Known.knownNot(fcNegZero);

  Known.propagateNonNaN(KnownSrc);

  return Known;
}

KnownFPClass KnownFPClass::cosh(const KnownFPClass &KnownSrc) {
  KnownFPClass Known;

  // cosh(x) >= 1 for all real x; cosh(+-Inf) = +Inf. Never negative,
  // zero, or subnormal.
  Known.knownNot(fcNegative | fcZero | fcSubnormal);

  Known.propagateNonNaN(KnownSrc);

  return Known;
}

KnownFPClass KnownFPClass::tanh(const KnownFPClass &KnownSrc_,
                                DenormalMode Mode, bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (MayBeNSZ && !KnownSrc.isKnownNever(fcZero))
    KnownSrc |= fcZero;

  KnownFPClass Known;

  // tanh is bounded to [-1, 1], never Inf.
  Known.knownNot(fcInf);

  // tanh is sign-preserving: tanh(x) < 0 iff x < 0.
  if (KnownSrc.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf))
    Known.knownNot(fcNegSubnormal | fcNegNormal);

  // Likewise, tanh(x) > 0 iff x > 0. Zero is not ruled out: tanh(+-0.0) =
  // +-0.0, and a flushed subnormal may become +0.0.
  if (KnownSrc.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf))
    Known.knownNot(fcPosSubnormal | fcPosNormal);

  if (KnownSrc.isKnownNever(fcNegative))
    Known.knownNot(fcNegZero);

  Known.propagateNonNaN(KnownSrc);

  return Known;
}

KnownFPClass KnownFPClass::asin(const KnownFPClass &KnownSrc_,
                                DenormalMode Mode, bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (MayBeNSZ && !KnownSrc.isKnownNever(fcZero))
    KnownSrc |= fcZero;

  KnownFPClass Known;

  // asin is bounded to [-pi/2, pi/2], never Inf.
  Known.knownNot(fcInf);

  Known.propagateNonSNaN(KnownSrc);

  // asin is sign-preserving for finite arguments.
  if (KnownSrc.isKnownNever(fcNegFinite))
    Known.knownNot(fcNegSubnormal | fcNegNormal);

  if (KnownSrc.isKnownNever(fcPosSubnormal | fcPosNormal))
    Known.knownNot(fcPosSubnormal | fcPosNormal);

  if (KnownSrc.isKnownNever(fcNegFinite))
    Known.knownNot(fcNegZero);

  // NaN propagates. asin(x) is also NaN for |x| > 1, so we cannot rule
  // out NaN without knowing the source is in [-1, 1].
  return Known;
}

KnownFPClass KnownFPClass::acos(const KnownFPClass &KnownSrc) {
  KnownFPClass Known;

  // acos(x) is bounded to [0, pi] for -1 <= x <= 1, and is never negative,
  // infinite, or subnormal. The smallest non-zero value occurs when x is
  // close to 1.0, where acos(x) can be approximated by sqrt(2 * (1 - x)).
  // Since sqrt cannot produce a subnormal result, we can conclude that
  // acos(x) will also never produce a subnormal result.
  Known.knownNot(fcNegative | fcInf | fcSubnormal);

  // acos(x) == +0.0 iff x == +1.0
  if (KnownSrc.isKnownNever(fcPosNormal))
    Known.knownNot(fcZero);

  Known.propagateNonSNaN(KnownSrc);

  // NaN propagates. acos(x) is also NaN for |x| > 1, so we cannot rule
  // out NaN without knowing the source is in [-1, 1].
  return Known;
}

KnownFPClass KnownFPClass::atan(const KnownFPClass &KnownSrc_,
                                DenormalMode Mode, bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (MayBeNSZ && !KnownSrc.isKnownNever(fcZero))
    KnownSrc |= fcZero;

  KnownFPClass Known;

  // atan is bounded to [-pi/2, pi/2], never Inf. atan(+-Inf) = +-pi/2 (finite).
  Known.knownNot(fcInf);

  // Ruling out Subnormal/Normal from the result requires the
  // input to never be finite-nonzero and never inf, since
  // atan(+-inf) = +-pi/2
  if (KnownSrc.isKnownNever(fcNegSubnormal | fcNegNormal | fcNegInf))
    Known.knownNot(fcNegSubnormal | fcNegNormal);

  if (KnownSrc.isKnownNever(fcPosSubnormal | fcPosNormal | fcPosInf))
    Known.knownNot(fcPosSubnormal | fcPosNormal);

  // atan(-0.0) = -0.0. Negative finite inputs may also produce -0.0
  // if the result rounds to a negative subnormal that is flushed to zero.
  if (KnownSrc.isKnownNever(fcNegNormal | fcNegSubnormal | fcNegZero))
    Known.knownNot(fcNegZero);

  Known.propagateNonNaN(KnownSrc);

  return Known;
}

KnownFPClass KnownFPClass::atan2(const KnownFPClass &KnownY_,
                                 const KnownFPClass &KnownX_, DenormalMode Mode,
                                 bool MayBeNSZ) {
  KnownFPClass KnownY = applyInputDenormalMode(KnownY_, Mode);
  KnownFPClass KnownX = applyInputDenormalMode(KnownX_, Mode);

  if (MayBeNSZ && !KnownY.isKnownNever(fcZero))
    KnownY |= fcZero;
  if (MayBeNSZ && !KnownX.isKnownNever(fcZero))
    KnownX |= fcZero;

  KnownFPClass Known;

  // Even though these deductions are correct, we are ignoring the following
  // potentially erroneous cases:
  //   * atan2(y, inf) is not subnormal
  //   * atan2(inf, x) is not zero or subnormal

  // atan2 result is in (-pi, pi], never Inf.
  Known.knownNot(fcInf);

  Known.propagateNonNaN(KnownY, KnownX);

  // If x <= -0.0, then |atan2(y, x)| >= pi/2
  if (KnownX.isKnownNever(fcPositive))
    Known.knownNot(fcZero | fcSubnormal);

  // If y >= +0.0, then atan2(y, x) >= +0.0
  if (KnownY.isKnownNever(fcNegative))
    Known.knownNot(fcNegative);

  // If y <= -0.0, then atan2(y, x) <= -0.0
  if (KnownY.isKnownNever(fcPositive))
    Known.knownNot(fcPositive);

  return applyOutputDenormalMode(Known, Mode);
}

static KnownFPClass fpconvert(const KnownFPClass &KnownSrc_,
                              const fltSemantics &DstSem,
                              const fltSemantics &SrcSem, RoundingMode RM,
                              DenormalMode Mode) {
  KnownFPClass Known;
  APFloatBase::Semantics DstType = APFloatBase::SemanticsToEnum(DstSem);
  APFloatBase::Semantics SrcType = APFloatBase::SemanticsToEnum(SrcSem);
  auto IsSupported = [](APFloatBase::Semantics SemType) -> bool {
    switch (SemType) {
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

  // Return unknown for types we have not validated.
  // TODO: Add support for lossless casts to PPCDoubleDouble.
  if (!IsSupported(SrcType) || !IsSupported(DstType))
    return Known;

  KnownFPClass KnownSrc = KnownFPClass::applyInputDenormalMode(KnownSrc_, Mode);

  // We shall assume that RoundingMode::Dynamic also includes potential future
  // rounding modes such as roundAwayZero (not the same as roundNearestTiesAway)
  // and roundToOdd (jamming).

  Known.propagateNonNaN(KnownSrc);

  const bool PosOverflowIsNeverPosInf =
      RM == RoundingMode::TowardZero || RM == RoundingMode::TowardNegative;
  const bool NegOverflowIsNeverNegInf =
      RM == RoundingMode::TowardZero || RM == RoundingMode::TowardPositive;

  const bool NormalSrcIsFiniteDst = DstSem.maxExponent > SrcSem.maxExponent ||
                                    (DstSem.maxExponent == SrcSem.maxExponent &&
                                     DstSem.precision >= SrcSem.precision);

  // True if the dst can represent all non-zero finite values of src.
  const bool NonZeroFiniteSrcIsNonZeroInDst =
      DstSem.minExponent <= SrcSem.minExponent &&
      DstSem.precision >= SrcSem.precision;

  // For example: f32 = bf16, f128 = f80
  const bool NormalIsNormalAndSubnormalIsSubnormal =
      DstSem.minExponent == SrcSem.minExponent &&
      DstSem.maxExponent >= SrcSem.maxExponent &&
      DstSem.precision >= SrcSem.precision;

  // Rule out infinity.
  // We are assuming that subnormal values have a magnitude less than 1.0.
  if (KnownSrc.isKnownNever(fcPosInf) &&
      (KnownSrc.isKnownNever(fcPosNormal) || NormalSrcIsFiniteDst ||
       PosOverflowIsNeverPosInf))
    Known.knownNot(fcPosInf);
  if (KnownSrc.isKnownNever(fcNegInf) &&
      (KnownSrc.isKnownNever(fcNegNormal) || NormalSrcIsFiniteDst ||
       NegOverflowIsNeverNegInf))
    Known.knownNot(fcNegInf);

  // Rule out non-zero finite.
  if (NormalIsNormalAndSubnormalIsSubnormal) {
    // Normal never becomes subnormal, and vice-versa.
    if (KnownSrc.isKnownNever(fcPosNormal))
      Known.knownNot(fcPosNormal);
    if (KnownSrc.isKnownNever(fcNegNormal))
      Known.knownNot(fcNegNormal);
    if (KnownSrc.isKnownNever(fcPosSubnormal))
      Known.knownNot(fcPosSubnormal);
    if (KnownSrc.isKnownNever(fcNegSubnormal))
      Known.knownNot(fcNegSubnormal);
  } else {
    if (KnownSrc.isKnownNever(fcPosNormal | fcPosSubnormal))
      Known.knownNot(fcPosNormal | fcPosSubnormal);
    if (KnownSrc.isKnownNever(fcNegNormal | fcNegSubnormal))
      Known.knownNot(fcNegNormal | fcNegSubnormal);
  }

  // Source subnormals cannot round to destination normals when the
  // destination's minimum normal exponent is larger.
  if (DstSem.minExponent > SrcSem.minExponent) {
    if (KnownSrc.isKnownNever(fcPosNormal))
      Known.knownNot(fcPosNormal);
    if (KnownSrc.isKnownNever(fcNegNormal))
      Known.knownNot(fcNegNormal);
  }

  // Rule out subnormal.
  if (APFloat::isRepresentableAsNormalIn(SrcSem, DstSem))
    Known.knownNot(fcSubnormal);

  // Rule out positive zero.
  if (KnownSrc.isKnownNever(fcPosZero) &&
      (KnownSrc.isKnownNever(fcPosNormal | fcPosSubnormal) ||
       NonZeroFiniteSrcIsNonZeroInDst))
    Known.knownNot(fcPosZero);

  // Rule out negative zero.
  if (KnownSrc.isKnownNever(fcNegZero) &&
      (KnownSrc.isKnownNever(fcNegNormal | fcNegSubnormal) ||
       NonZeroFiniteSrcIsNonZeroInDst))
    Known.knownNot(fcNegZero);

  return KnownFPClass::applyOutputDenormalMode(Known, Mode);
}

// Determine what the input and output denormal modes are for fpconvert from
// the denormal modes for the dst and src types.
//
// TODO: We are currently conservative, and assume DenormalMode::getDynamic() if
// the dst or src denormal mode is not IEEE.
static DenormalMode getConvertDenormalMode(DenormalMode DstMode,
                                           DenormalMode SrcMode) {
  if (DstMode == DenormalMode::getIEEE() && SrcMode == DenormalMode::getIEEE())
    return DenormalMode::getIEEE();
  return DenormalMode::getDynamic();
}

KnownFPClass KnownFPClass::fpext(const KnownFPClass &KnownSrc,
                                 const fltSemantics &DstTy,
                                 const fltSemantics &SrcTy,
                                 DenormalMode DstMode, DenormalMode SrcMode) {
  // Note that fpext may round for some bizarre type combinations.
  // Such as ieee_binary256 = fpext(PPCDoubleDouble) if we add support for
  // ieee_binary256 in the future. PPCDoubleDouble can represent values such as
  // DBL_MAX + DBL_TRUE_MIN which would normally require 2098 bits of precision
  // to represent.
  return fpconvert(KnownSrc, DstTy, SrcTy, RoundingMode::Dynamic,
                   getConvertDenormalMode(DstMode, SrcMode));
}

KnownFPClass KnownFPClass::fptrunc(const KnownFPClass &KnownSrc,
                                   const fltSemantics &DstTy,
                                   const fltSemantics &SrcTy, RoundingMode RM,
                                   DenormalMode DstMode, DenormalMode SrcMode) {
  return fpconvert(KnownSrc, DstTy, SrcTy, RM,
                   getConvertDenormalMode(DstMode, SrcMode));
}

KnownFPClass KnownFPClass::roundToIntegral(const KnownFPClass &KnownSrc_,
                                           bool MayBeMultiUnitFPType,
                                           DenormalMode Mode, bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (MayBeNSZ && !KnownSrc.isKnownNever(fcZero))
    KnownSrc |= fcZero;

  KnownFPClass Known;

  // Integer results cannot be subnormal.
  Known.knownNot(fcSubnormal);

  Known.propagateNonNaN(KnownSrc);

  // Pass through infinities, except PPCDoubleDouble is a special case for
  // intrinsics. While it is possible to refine +-inf results for
  // PPCDoubleDouble (roundToIntegral(positive) cannot be -inf for example), it
  // is not worth implementing for a rarely used type.
  if (!MayBeMultiUnitFPType) {
    if (KnownSrc.isKnownNeverPosInfinity())
      Known.knownNot(fcPosInf);
    if (KnownSrc.isKnownNeverNegInfinity())
      Known.knownNot(fcNegInf);
  }

  if (KnownSrc.isKnownNever(fcPosNormal | fcPosSubnormal))
    Known.knownNot(fcPosNormal);

  if (KnownSrc.isKnownNever(fcNegNormal | fcNegSubnormal))
    Known.knownNot(fcNegNormal);

  // Negative round ups towards zero produce negative zero.
  if (KnownSrc.isKnownNever(fcNegFinite))
    Known.knownNot(fcNegZero);

  if (KnownSrc.isKnownNever(fcPosFinite))
    Known.knownNot(fcPosZero);

  // Output denormal mode does not matter here.
  return Known;
}

KnownFPClass KnownFPClass::trunc(const KnownFPClass &KnownSrc_,
                                 DenormalMode Mode, bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (MayBeNSZ && !KnownSrc.isKnownNever(fcZero))
    KnownSrc |= fcZero;

  KnownFPClass Known;
  Known.knownNot(fcSubnormal);
  Known.propagateNonNaN(KnownSrc);

  // PPCDoubleDouble will not overflow for trunc as the magnitude never
  // increases.

  // trunc(x) == -inf iff x == -inf
  if (KnownSrc.isKnownNeverNegInfinity())
    Known.knownNot(fcNegInf);

  // trunc(x) <= -1.0 iff x <= -1.0
  if (KnownSrc.isKnownNever(fcNegNormal))
    Known.knownNot(fcNegNormal);

  // trunc(x) == -0.0 iff -1.0 < x <= -0.0
  if (KnownSrc.isKnownNever(fcNegFinite))
    Known.knownNot(fcNegZero);

  // trunc(x) == +0.0 iff +0.0 <= x < +1.0
  if (KnownSrc.isKnownNever(fcPosFinite))
    Known.knownNot(fcPosZero);

  // trunc(x) >= +1.0 iff x >= +1.0
  if (KnownSrc.isKnownNever(fcPosNormal))
    Known.knownNot(fcPosNormal);

  // trunc(x) == +inf iff x == +inf
  if (KnownSrc.isKnownNeverPosInfinity())
    Known.knownNot(fcPosInf);

  return Known;
}

KnownFPClass KnownFPClass::floor(const KnownFPClass &KnownSrc_,
                                 bool IsMultiUnitFPType, DenormalMode Mode,
                                 bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (MayBeNSZ && !KnownSrc.isKnownNever(fcZero))
    KnownSrc |= fcZero;

  KnownFPClass Known;
  Known.knownNot(fcSubnormal);
  Known.propagateNonNaN(KnownSrc);

  // PPCDoubleDouble can overflow to negative infinity. See roundToIntegral for
  // rationale.
  if (!IsMultiUnitFPType && KnownSrc.isKnownNeverNegInfinity())
    Known.knownNot(fcNegInf);

  // floor(x) <= -1.0 iff x < -0.0
  if (KnownSrc.isKnownNever(fcNegNormal | fcNegSubnormal))
    Known.knownNot(fcNegNormal);

  // floor(x) == -0.0 iff x == -0.0
  if (KnownSrc.isKnownNever(fcNegZero))
    Known.knownNot(fcNegZero);

  // floor(x) == +0.0 iff +0.0 <= x < +1.0
  if (KnownSrc.isKnownNever(fcPosFinite))
    Known.knownNot(fcPosZero);

  // floor(x) >= +1.0 iff x >= +1.0
  if (KnownSrc.isKnownNever(fcPosNormal))
    Known.knownNot(fcPosNormal);

  // floor(x) == +inf iff x == +inf
  if (KnownSrc.isKnownNeverPosInfinity())
    Known.knownNot(fcPosInf);

  return Known;
}

KnownFPClass KnownFPClass::ceil(const KnownFPClass &KnownSrc_,
                                bool IsMultiUnitFPType, DenormalMode Mode,
                                bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (MayBeNSZ && !KnownSrc.isKnownNever(fcZero))
    KnownSrc |= fcZero;

  KnownFPClass Known;
  Known.knownNot(fcSubnormal);
  Known.propagateNonNaN(KnownSrc);

  // ceil(x) == -inf iff x == -inf
  if (KnownSrc.isKnownNeverNegInfinity())
    Known.knownNot(fcNegInf);

  // ceil(x) <= -1.0 iff x <= -1.0
  if (KnownSrc.isKnownNever(fcNegNormal))
    Known.knownNot(fcNegNormal);

  // ceil(x) == -0.0 iff -1.0 < x <= -0.0
  if (KnownSrc.isKnownNever(fcNegFinite))
    Known.knownNot(fcNegZero);

  // ceil(x) == +0.0 iff x == +0.0
  if (KnownSrc.isKnownNever(fcPosZero))
    Known.knownNot(fcPosZero);

  // ceil(x) >= +1.0 iff x > +0.0
  if (KnownSrc.isKnownNever(fcPosNormal | fcPosSubnormal))
    Known.knownNot(fcPosNormal);

  // PPCDoubleDouble can overflow to positive infinity. See roundToIntegral for
  // rationale.
  if (!IsMultiUnitFPType && KnownSrc.isKnownNeverPosInfinity())
    Known.knownNot(fcPosInf);

  return Known;
}

KnownFPClass KnownFPClass::frexp_mant(const KnownFPClass &KnownSrc_,
                                      DenormalMode Mode) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);
  KnownFPClass Known;

  Known.knownNot(fcSubnormal);

  Known.propagateNonNaN(KnownSrc);

  if (KnownSrc.isKnownNeverPosInfinity())
    Known.knownNot(fcPosInf);
  if (KnownSrc.isKnownNeverNegInfinity())
    Known.knownNot(fcNegInf);

  if (KnownSrc.isKnownNever(fcPosZero))
    Known.knownNot(fcPosZero);
  if (KnownSrc.isKnownNever(fcNegZero))
    Known.knownNot(fcNegZero);

  if (KnownSrc.isKnownNever(fcPosNormal | fcPosSubnormal))
    Known.knownNot(fcPosNormal);
  if (KnownSrc.isKnownNever(fcNegNormal | fcNegSubnormal))
    Known.knownNot(fcNegNormal);

  return Known;
}

// The pre-existing ldexp code path, kept frozen for PPCDoubleDouble because
// scaleByExpRange does not work for PPCDoubleDouble.
static KnownFPClass ldexpPPCDoubleDouble(const KnownFPClass &KnownSrc_,
                                         const APInt &ConstantRangeExpMin,
                                         const APInt &ConstantRangeExpMax,
                                         DenormalMode Mode, bool MayBeNSZ) {
  // Return unknown if the range contradicts itself.
  if (ConstantRangeExpMin.sgt(ConstantRangeExpMax))
    return KnownFPClass();

  KnownFPClass Known;

  KnownFPClass KnownSrc = KnownFPClass::applyInputDenormalMode(KnownSrc_, Mode);
  if (!KnownSrc.isKnownNever(fcZero) && MayBeNSZ)
    KnownSrc |= fcZero;

  if (ConstantRangeExpMin.isZero() && ConstantRangeExpMax.isZero()) {
    // ldexp(x, 0) -> x
    // Here we make sure to properly propagate sNaN and denormals.
    Known = KnownSrc | fcNan;
    Known.propagateNonNaN(KnownSrc);
    return KnownFPClass::applyOutputDenormalMode(Known, Mode);
  }

  Known.propagateNonNaN(KnownSrc);

  // Sign is preserved, but underflows may produce zeroes.
  if (KnownSrc.isKnownNever(fcNegative))
    Known.knownNot(fcNegative);
  else if (KnownSrc.cannotBeOrderedLessThanZero())
    Known.knownNot(KnownFPClass::OrderedLessThanZeroMask);

  if (KnownSrc.isKnownNever(fcPositive))
    Known.knownNot(fcPositive);
  else if (KnownSrc.cannotBeOrderedGreaterThanZero())
    Known.knownNot(KnownFPClass::OrderedGreaterThanZeroMask);

  if (ConstantRangeExpMax.isNonPositive()) {
    // If we know the power is <= 0, can't introduce inf
    if (KnownSrc.isKnownNeverPosInfinity())
      Known.knownNot(fcPosInf);
    if (KnownSrc.isKnownNeverNegInfinity())
      Known.knownNot(fcNegInf);
  } else if (ConstantRangeExpMin.isNonNegative()) {
    // If we know the power is >= 0, can't introduce subnormal or zero
    if (KnownSrc.isKnownNeverPosSubnormal())
      Known.knownNot(fcPosSubnormal);
    if (KnownSrc.isKnownNeverNegSubnormal())
      Known.knownNot(fcNegSubnormal);
    if (KnownSrc.isKnownNever(fcPosZero))
      Known.knownNot(fcPosZero);
    if (KnownSrc.isKnownNever(fcNegZero))
      Known.knownNot(fcNegZero);
  }

  return KnownFPClass::applyOutputDenormalMode(Known, Mode);
}

KnownFPClass KnownFPClass::ldexp(const KnownFPClass &KnownSrc_,
                                 const APInt &ConstantRangeExpMin,
                                 const APInt &ConstantRangeExpMax,
                                 const fltSemantics &Flt, DenormalMode Mode,
                                 bool MayBeNSZ) {
  // Use frozen code path for PPCDoubleDouble.
  if (&Flt == &APFloat::PPCDoubleDouble())
    return ldexpPPCDoubleDouble(KnownSrc_, ConstantRangeExpMin,
                                ConstantRangeExpMax, Mode, MayBeNSZ);

  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);
  if (!KnownSrc.isKnownNever(fcZero) && MayBeNSZ)
    KnownSrc |= fcZero;

  // The exponent operand can be any integer width. Truncating it could map a
  // huge exponent onto a small one and invert the tests below.
  auto SaturatedIntExp = [](const APInt &Exp) {
    if (Exp.isSignedIntN(sizeof(int) * CHAR_BIT))
      return static_cast<int>(Exp.getSExtValue());
    return Exp.isNegative() ? INT_MIN : INT_MAX;
  };

  return scaleByExpRange(KnownSrc, SaturatedIntExp(ConstantRangeExpMin),
                         SaturatedIntExp(ConstantRangeExpMax),
                         /*Negate=*/false, Flt, RoundingMode::NearestTiesToEven,
                         Mode);
}

KnownFPClass KnownFPClass::ldexp(const KnownFPClass &KnownSrc,
                                 const KnownBits &ExpBits,
                                 const fltSemantics &Flt, DenormalMode Mode,
                                 bool MayBeNSZ) {
  return ldexp(KnownSrc, ExpBits.getSignedMinValue(),
               ExpBits.getSignedMaxValue(), Flt, Mode, MayBeNSZ);
}

KnownFPClass KnownFPClass::pow(const KnownFPClass &KnownLHS_,
                               const KnownFPClass &KnownRHS, DenormalMode Mode,
                               bool MayBeNSZ) {
  // pow(x, +-0.0) == +1.0 or NaN
  KnownFPClass KnownLHS = applyInputDenormalMode(KnownLHS_, Mode);

  if (MayBeNSZ && !KnownLHS.isKnownNever(fcZero))
    KnownLHS |= fcZero;

  KnownFPClass Known;

  Known.propagateNonSNaN(KnownLHS, KnownRHS);

  // pow may return NaN if one of the arguments is NaN. NaN may be produced from
  // a non-zero-finite-negative base and a non-integer exponent.
  if (KnownLHS.isKnownNever(fcNan | fcNegNormal | fcNegSubnormal) &&
      KnownRHS.isKnownNeverNaN())
    Known.knownNot(fcNan);

  // We could rule out negative and subnormal results when exponent is known to
  // never be a normal value, but having either argument being known to never be
  // normal is unlikely and not worth considering.

  // Only a negative base raised to an odd power returns a negative value.
  if (KnownLHS.isKnownNever(fcNegative)) {
    Known.knownNot(fcNegative);
  } else if (KnownLHS.isKnownNever(fcNegNormal | fcNegSubnormal)) {
    Known.knownNot(fcNegNormal | fcNegSubnormal);
    // See if we can also rule out -0.0 or -inf.
    // Here at least one of -0.0 or -inf is a possible base.

    // pow(-0.0, odd-positive) = -0.0
    // pow(-inf, odd-negative) = -0.0
    if ((KnownLHS.isKnownNever(fcNegZero) ||
         KnownRHS.isKnownNever(fcPosNormal)) &&
        (KnownLHS.isKnownNever(fcNegInf) || KnownRHS.isKnownNever(fcNegNormal)))
      Known.knownNot(fcNegZero);

    // pow(-0.0, odd-negative) = -inf
    // pow(-inf, odd-positive) = -inf
    if ((KnownLHS.isKnownNever(fcNegZero) ||
         KnownRHS.isKnownNever(fcNegNormal)) &&
        (KnownLHS.isKnownNever(fcNegInf) || KnownRHS.isKnownNever(fcPosNormal)))
      Known.knownNot(fcNegInf);
  }

  return Known;
}

KnownFPClass KnownFPClass::powi(const KnownFPClass &KnownSrc_,
                                const KnownBits &ExponentKnownBits,
                                DenormalMode Mode, bool MayBeNSZ) {
  KnownFPClass KnownSrc = applyInputDenormalMode(KnownSrc_, Mode);

  if (MayBeNSZ && !KnownSrc.isKnownNever(fcZero))
    KnownSrc |= fcZero;

  KnownFPClass Known;
  Known.propagateNonNaN(KnownSrc);

  if (ExponentKnownBits.isZero()) {
    // powi(QNaN, 0) returns 1.0, and powi(SNaN, 0) may non-deterministically
    // return 1.0 or a NaN.
    if (KnownSrc.isKnownNever(fcSNan)) {
      Known.knownNot(~fcPosNormal);
      return Known;
    }

    Known.knownNot(~(fcPosNormal | fcNan));
    return Known;
  }

  // Given that exp is an integer, here are the
  // ways that powi can return a negative value:
  //
  //   powi(x, exp)    --> negative if exp is odd and x is negative.
  //   powi(-0, exp)   --> -inf if exp is negative odd.
  //   powi(-0, exp)   --> -0 if exp is positive odd.
  //   powi(-inf, exp) --> -0 if exp is negative odd.
  //   powi(-inf, exp) --> -inf if exp is positive odd.
  if (KnownSrc.isKnownNever(fcNegative) || ExponentKnownBits.isEven()) {
    Known.knownNot(fcNegative);
  } else if (KnownSrc.isKnownNever(fcNegNormal | fcNegSubnormal)) {
    Known.knownNot(fcNegNormal | fcNegSubnormal);
    // See if we can also rule out -0.0 or -inf.
    // Here at least one of -0.0 or -inf is a possible base.

    // We already know that ExponentKnownBits.isEven() is false here.
    const bool IsKnownNeverOddPositive = ExponentKnownBits.isNegative();
    const bool IsKnownNeverOddNegative = ExponentKnownBits.isNonNegative();

    // powi(-0.0, odd-positive) = -0.0
    // powi(-inf, odd-negative) = -0.0
    if ((KnownSrc.isKnownNever(fcNegZero) || IsKnownNeverOddPositive) &&
        (KnownSrc.isKnownNever(fcNegInf) || IsKnownNeverOddNegative))
      Known.knownNot(fcNegZero);

    // powi(-0.0, odd-negative) = -inf
    // powi(-inf, odd-positive) = -inf
    if ((KnownSrc.isKnownNever(fcNegZero) || IsKnownNeverOddNegative) &&
        (KnownSrc.isKnownNever(fcNegInf) || IsKnownNeverOddPositive))
      Known.knownNot(fcNegInf);
  }

  // powi(x, exp) --> inf
  // when:
  //   * powi(inf, exp), exp > 0
  //   * powi(+/-0, exp), exp < 0
  //   * powi(finite, exp), |exp| > 1
  //   * powi(subnormal, -1)
  // TODO:
  //   1. This simple all or nothing approach. We can do better
  //      and cover sign/parity and exp > 1 vs exp < -1 separately.
  //   2. powi(0/nan, exp), exp > 0 can be refinable
  //      to fcNan | fcZero | fcPosNormal.
  {
    APInt MinExp = ExponentKnownBits.getSignedMinValue();
    APInt MaxExp = ExponentKnownBits.getSignedMaxValue();

    // powi(inf, exp), exp > 0
    bool MayInfSrc =
        !KnownSrc.isKnownNever(fcInf) && MaxExp.isStrictlyPositive();

    // powi(+/-0, exp), exp < 0
    bool MayDivByZero = !KnownSrc.isKnownNever(fcZero) && MinExp.isNegative();

    // powi(finite, exp), |exp| > 1
    bool MayFinite = !KnownSrc.isKnownNever(fcNormal | fcSubnormal);
    bool MayAbsExpGT1 = MinExp.slt(-1) || MaxExp.sgt(1);
    bool MayFiniteOverflow = MayFinite && MayAbsExpGT1;

    // powi(subnormal, -1)
    bool MayBeNegOne = ExponentKnownBits.Zero.isZero();
    bool MaySubnormInv = !KnownSrc.isKnownNever(fcSubnormal) && MayBeNegOne;

    if (!MayInfSrc && !MayDivByZero && !MayFiniteOverflow && !MaySubnormInv)
      Known.knownNot(fcInf);
  }

  return Known;
}
