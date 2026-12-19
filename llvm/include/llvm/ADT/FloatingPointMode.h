//===- llvm/Support/FloatingPointMode.h -------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Utilities for dealing with flags related to floating point properties and
/// mode controls.
///
//===----------------------------------------------------------------------===/

#ifndef LLVM_ADT_FLOATINGPOINTMODE_H
#define LLVM_ADT_FLOATINGPOINTMODE_H

#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/raw_ostream.h"

namespace llvm {

/// Rounding mode.
///
/// Enumerates supported rounding modes, as well as some special values. The set
/// of the modes must agree with IEEE-754, 4.3.1 and 4.3.2. The constants
/// assigned to the IEEE rounding modes must agree with the values used by
/// FLT_ROUNDS (C11, 5.2.4.2.2p8).
///
/// This value is packed into bitfield in some cases, including \c FPOptions, so
/// the rounding mode values and the special value \c Dynamic must fit into the
/// the bit field (now - 3 bits). The value \c Invalid is used only in values
/// returned by intrinsics to indicate errors, it should never be stored as
/// rounding mode value, so it does not need to fit the bit fields.
///
enum class RoundingMode : int8_t {
  // Rounding mode defined in IEEE-754.
  TowardZero        = 0,    ///< roundTowardZero.
  NearestTiesToEven = 1,    ///< roundTiesToEven.
  TowardPositive    = 2,    ///< roundTowardPositive.
  TowardNegative    = 3,    ///< roundTowardNegative.
  NearestTiesToAway = 4,    ///< roundTiesToAway.

  // Special values.
  Dynamic = 7,    ///< Denotes mode unknown at compile time.
  Invalid = -1    ///< Denotes invalid value.
};

/// Returns text representation of the given rounding mode.
inline StringRef spell(RoundingMode RM) {
  switch (RM) {
  case RoundingMode::TowardZero: return "towardzero";
  case RoundingMode::NearestTiesToEven: return "tonearest";
  case RoundingMode::TowardPositive: return "upward";
  case RoundingMode::TowardNegative: return "downward";
  case RoundingMode::NearestTiesToAway: return "tonearestaway";
  case RoundingMode::Dynamic: return "dynamic";
  default: return "invalid";
  }
}

inline raw_ostream &operator << (raw_ostream &OS, RoundingMode RM) {
  OS << spell(RM);
  return OS;
}

/// Represent subnormal handling kind for floating point instruction inputs and
/// outputs.
struct DenormalMode {
  /// Represent handled modes for denormal (aka subnormal) modes in the floating
  /// point environment.
  enum DenormalModeKind : int8_t {
    Invalid = -1,

    /// IEEE-754 denormal numbers preserved.
    IEEE = 0,

    /// The sign of a flushed-to-zero number is preserved in the sign of 0
    PreserveSign = 1,

    /// Denormals are flushed to positive zero.
    PositiveZero = 2,

    /// Denormals have unknown treatment.
    Dynamic = 3
  };

  /// Denormal flushing mode for floating point instruction results in the
  /// default floating point environment.
  DenormalModeKind Output = DenormalModeKind::Invalid;

  /// Denormal treatment kind for floating point instruction inputs in the
  /// default floating-point environment. If this is not DenormalModeKind::IEEE,
  /// floating-point instructions implicitly treat the input value as 0.
  DenormalModeKind Input = DenormalModeKind::Invalid;

  constexpr DenormalMode() = default;
  constexpr DenormalMode(const DenormalMode &) = default;
  constexpr DenormalMode(DenormalModeKind Out, DenormalModeKind In) :
    Output(Out), Input(In) {}

  DenormalMode &operator=(const DenormalMode &) = default;

  static constexpr DenormalMode getInvalid() {
    return DenormalMode(DenormalModeKind::Invalid, DenormalModeKind::Invalid);
  }

  /// Return the assumed default mode for a function without denormal-fp-math.
  static constexpr DenormalMode getDefault() {
    return getIEEE();
  }

  static constexpr DenormalMode getIEEE() {
    return DenormalMode(DenormalModeKind::IEEE, DenormalModeKind::IEEE);
  }

  static constexpr DenormalMode getPreserveSign() {
    return DenormalMode(DenormalModeKind::PreserveSign,
                        DenormalModeKind::PreserveSign);
  }

  static constexpr DenormalMode getPositiveZero() {
    return DenormalMode(DenormalModeKind::PositiveZero,
                        DenormalModeKind::PositiveZero);
  }

  static constexpr DenormalMode getDynamic() {
    return DenormalMode(DenormalModeKind::Dynamic, DenormalModeKind::Dynamic);
  }

  constexpr uint32_t toIntValue() const {
    assert(Input != Invalid && Output != Invalid);
    return (static_cast<uint32_t>(Input) << 2) | static_cast<uint32_t>(Output);
  }

  static constexpr DenormalMode createFromIntValue(uint32_t Data) {
    uint32_t OutputMode = Data & 0x3;
    uint32_t InputMode = (Data >> 2) & 0x3;

    return {static_cast<DenormalModeKind>(OutputMode),
            static_cast<DenormalModeKind>(InputMode)};
  }

  constexpr bool operator==(DenormalMode Other) const {
    return Output == Other.Output && Input == Other.Input;
  }

  constexpr bool operator!=(DenormalMode Other) const {
    return !(*this == Other);
  }

  constexpr bool isSimple() const { return Input == Output; }

  constexpr bool isValid() const {
    return Output != DenormalModeKind::Invalid &&
           Input != DenormalModeKind::Invalid;
  }

  /// Return true if input denormals must be implicitly treated as 0.
  constexpr bool inputsAreZero() const {
    return Input == DenormalModeKind::PreserveSign ||
           Input == DenormalModeKind::PositiveZero;
  }

  /// Return true if input denormals may be implicitly treated as 0.
  constexpr bool inputsMayBeZero() const {
    return inputsAreZero() || Input == DenormalMode::Dynamic;
  }

  /// Return true if output denormals should be flushed to 0.
  constexpr bool outputsAreZero() const {
    return Output == DenormalModeKind::PreserveSign ||
           Output == DenormalModeKind::PositiveZero;
  }

  /// Return true if output denormals may be implicitly treated as 0.
  constexpr bool outputsMayBeZero() const {
    return outputsAreZero() || Output == DenormalMode::Dynamic;
  }

  /// Return true if input denormals could be flushed to +0.
  constexpr bool inputsMayBePositiveZero() const {
    return Input == DenormalMode::PositiveZero ||
           Input == DenormalMode::Dynamic;
  }

  /// Return true if output denormals could be flushed to +0.
  constexpr bool outputsMayBePositiveZero() const {
    return Output == DenormalMode::PositiveZero ||
           Output == DenormalMode::Dynamic;
  }

  /// Get the effective denormal mode if the mode if this caller calls into a
  /// function with \p Callee. This promotes dynamic modes to the mode of the
  /// caller.
  constexpr DenormalMode mergeCalleeMode(DenormalMode Callee) const {
    DenormalMode MergedMode = Callee;
    if (Callee.Input == DenormalMode::Dynamic)
      MergedMode.Input = Input;
    if (Callee.Output == DenormalMode::Dynamic)
      MergedMode.Output = Output;
    return MergedMode;
  }

  inline void print(raw_ostream &OS, bool Legacy = true,
                    bool OmitIfSame = false) const;

  inline std::string str() const {
    std::string storage;
    raw_string_ostream OS(storage);
    print(OS);
    return storage;
  }
};

inline raw_ostream& operator<<(raw_ostream &OS, DenormalMode Mode) {
  Mode.print(OS);
  return OS;
}

/// Parse the expected names from the denormal-fp-math attribute.
inline DenormalMode::DenormalModeKind
parseDenormalFPAttributeComponent(StringRef Str) {
  // Assume ieee on unspecified attribute.
  return StringSwitch<DenormalMode::DenormalModeKind>(Str)
      .Cases({"", "ieee"}, DenormalMode::IEEE)
      .Cases({"preservesign", "preserve-sign"}, DenormalMode::PreserveSign)
      .Cases({"positivezero", "positive-zero"}, DenormalMode::PositiveZero)
      .Case("dynamic", DenormalMode::Dynamic)
      .Default(DenormalMode::Invalid);
}

/// Return the name used for the denormal handling mode used by the
/// expected names from the denormal-fp-math attribute.
constexpr StringRef denormalModeKindName(DenormalMode::DenormalModeKind Mode,
                                         bool LegacyName = true) {
  switch (Mode) {
  case DenormalMode::IEEE:
    return "ieee";
  case DenormalMode::PreserveSign:
    return LegacyName ? "preserve-sign" : "preservesign";
  case DenormalMode::PositiveZero:
    return LegacyName ? "positive-zero" : "positivezero";
  case DenormalMode::Dynamic:
    return "dynamic";
  default:
    return "";
  }
}

/// Returns the denormal mode to use for inputs and outputs.
inline DenormalMode parseDenormalFPAttribute(StringRef Str) {
  StringRef OutputStr, InputStr;
  std::tie(OutputStr, InputStr) = Str.split(',');

  DenormalMode Mode;
  Mode.Output = parseDenormalFPAttributeComponent(OutputStr);

  // Maintain compatibility with old form of the attribute which only specified
  // one component.
  Mode.Input = InputStr.empty() ? Mode.Output  :
               parseDenormalFPAttributeComponent(InputStr);

  return Mode;
}

void DenormalMode::print(raw_ostream &OS, bool Legacy, bool OmitIfSame) const {
  OS << denormalModeKindName(Output, Legacy);
  if (!OmitIfSame || Input != Output) {
    OS << (Legacy ? ',' : '|');
    OS << denormalModeKindName(Input, Legacy);
  }
}

/// Represents the full denormal controls for a function, including the default
/// mode and the f16 and f32 specific overrides.
struct DenormalFPEnv {
private:
  static constexpr unsigned BitsPerEntry = 2;
  static constexpr unsigned BitsPerMode = 4;
  static constexpr unsigned ModeMask = (1 << BitsPerMode) - 1;
  static constexpr unsigned F16ModePresent = 1u << (3 * BitsPerMode);

public:
  DenormalMode DefaultMode;
  DenormalMode F32Mode;
  DenormalMode F16Mode;

  constexpr DenormalFPEnv(DenormalMode BaseMode,
                          DenormalMode FloatMode = DenormalMode::getInvalid(),
                          DenormalMode HalfMode = DenormalMode::getInvalid())
      : DefaultMode(BaseMode),
        F32Mode(FloatMode.Output == DenormalMode::Invalid ? BaseMode.Output
                                                          : FloatMode.Output,
                FloatMode.Input == DenormalMode::Invalid ? BaseMode.Input
                                                         : FloatMode.Input),
        F16Mode(HalfMode.Output == DenormalMode::Invalid ? BaseMode.Output
                                                         : HalfMode.Output,
                HalfMode.Input == DenormalMode::Invalid ? BaseMode.Input
                                                        : HalfMode.Input) {}

  static constexpr DenormalFPEnv getDefault() {
    return DenormalFPEnv(DenormalMode::getIEEE(), DenormalMode::getIEEE());
  }

  constexpr uint32_t toIntValue() const {
    assert(DefaultMode.isValid() && F32Mode.isValid() && F16Mode.isValid());
    uint32_t Data =
        DefaultMode.toIntValue() | (F32Mode.toIntValue() << BitsPerMode);

    // A presence bit distinguishes an IEEE half override from old bitcode,
    // where half inherits the default mode. Preserve the old encoding when
    // there is no override.
    if (F16Mode != DefaultMode)
      Data |= F16ModePresent | (F16Mode.toIntValue() << (2 * BitsPerMode));
    assert(isUInt<13>(Data));
    return Data;
  }

  static constexpr DenormalFPEnv createFromIntValue(uint32_t Data) {
    return {DenormalMode::createFromIntValue(Data),
            DenormalMode::createFromIntValue(Data >> BitsPerMode),
            Data & F16ModePresent
                ? DenormalMode::createFromIntValue(Data >> (2 * BitsPerMode))
                : DenormalMode::getInvalid()};
  }

  constexpr bool operator==(DenormalFPEnv Other) const {
    return DefaultMode == Other.DefaultMode && F32Mode == Other.F32Mode &&
           F16Mode == Other.F16Mode;
  }

  constexpr bool operator!=(DenormalFPEnv Other) const {
    return !(*this == Other);
  }

  LLVM_ABI void print(raw_ostream &OS, bool OmitIfSame = true) const;

  DenormalFPEnv mergeCalleeMode(DenormalFPEnv Callee) const {
    return DenormalFPEnv{DefaultMode.mergeCalleeMode(Callee.DefaultMode),
                         F32Mode.mergeCalleeMode(Callee.F32Mode),
                         F16Mode.mergeCalleeMode(Callee.F16Mode)};
  }
};

inline raw_ostream &operator<<(raw_ostream &OS, DenormalFPEnv FPEnv) {
  FPEnv.print(OS);
  return OS;
}

/// Floating-point class tests, supported by 'is_fpclass' intrinsic. Actual
/// test may be an OR combination of basic tests.
enum FPClassTest : unsigned {
  fcNone = 0,

  fcSNan = 0x0001,
  fcQNan = 0x0002,
  fcNegInf = 0x0004,
  fcNegNormal = 0x0008,
  fcNegSubnormal = 0x0010,
  fcNegZero = 0x0020,
  fcPosZero = 0x0040,
  fcPosSubnormal = 0x0080,
  fcPosNormal = 0x0100,
  fcPosInf = 0x0200,

  fcNan = fcSNan | fcQNan,
  fcInf = fcPosInf | fcNegInf,
  fcNormal = fcPosNormal | fcNegNormal,
  fcSubnormal = fcPosSubnormal | fcNegSubnormal,
  fcZero = fcPosZero | fcNegZero,
  fcPosFinite = fcPosNormal | fcPosSubnormal | fcPosZero,
  fcNegFinite = fcNegNormal | fcNegSubnormal | fcNegZero,
  fcFinite = fcPosFinite | fcNegFinite,
  fcPositive = fcPosFinite | fcPosInf,
  fcNegative = fcNegFinite | fcNegInf,

  fcAllFlags = fcNan | fcInf | fcFinite,
};

LLVM_DECLARE_ENUM_AS_BITMASK(FPClassTest, /* LargestValue */ fcPosInf);

/// Return the test mask which returns true if the value's sign bit is flipped.
LLVM_ABI FPClassTest fneg(FPClassTest Mask);

/// Return the test mask which returns true after fabs is applied to the value.
LLVM_ABI FPClassTest inverse_fabs(FPClassTest Mask);

/// Return the test mask which returns true if the value could have the same set
/// of classes, but with a different sign.
LLVM_ABI FPClassTest unknown_sign(FPClassTest Mask);

/// Write a human readable form of \p Mask to \p OS
LLVM_ABI raw_ostream &operator<<(raw_ostream &OS, FPClassTest Mask);

/// Returns true if all values in \p LHS must be less than or equal to those in
/// \p RHS. That is, the comparison `fcmp ogt LHS, RHS` will always return
/// false.
///
/// If \p OrderedZeroSign is true, -0 will be treated as ordered less than +0,
/// unlike fcmp.
LLVM_ABI bool cannotOrderStrictlyGreater(FPClassTest LHS, FPClassTest RHS,
                                         bool OrderedZeroSign = false);

/// Returns true if all values in \p LHS must be less than those in \p RHS. That
/// is, the comparison `fcmp oge LHS, RHS` will always return false.
//
// If \p OrderedZeroSign is true, -0 will be treated as ordered less than +0,
// unlike fcmp.
LLVM_ABI bool cannotOrderStrictlyGreaterEq(FPClassTest LHS, FPClassTest RHS,
                                           bool OrderedZeroSign = false);

/// Returns true if all values in \p LHS must be greater than or equal to those
/// in \p RHS. That is, the comparison `fcmp olt LHS, RHS` will always return
/// false.
///
/// If \p OrderedZeroSign is true, -0 will be treated as ordered less than +0,
/// unlike fcmp.
LLVM_ABI bool cannotOrderStrictlyLess(FPClassTest LHS, FPClassTest RHS,
                                      bool OrderedZeroSign = false);

/// Returns true if all values in \p LHS must be greater than to those in \p
/// RHS. That is, the comparison `fcmp ole LHS, RHS` will always return false.
///
/// If \p OrderedZeroSign is true, -0 will be treated as ordered less than +0,
/// unlike fcmp.
LLVM_ABI bool cannotOrderStrictlyLessEq(FPClassTest LHS, FPClassTest RHS,
                                        bool OrderedZeroSign = false);

/// Returns all FPClasses which are less than all values in \p Mask
/// That is, return all classes for which the comparison
/// `fcmp ole LHS, RHS` will always return false.
/// Ignores nan and treats the sign of the zeroes as ordered.
///
/// If \p OrderedZeroSign is true, -0 will be treated as ordered less than +0,
/// unlike fcmp.
LLVM_ABI FPClassTest orderedStrictlyLess(FPClassTest Mask,
                                         bool OrderedZeroSign = false);

/// Returns all FPClasses which are greater than all values in \p Mask
/// That is, return all classes for which the comparison
/// `fcmp ole LHS, RHS` will always return false.
/// Ignores nan and treats the sign of the zeroes as ordered.
///
/// If \p OrderedZeroSign is true, -0 will be treated as ordered less than +0,
/// unlike fcmp.
LLVM_ABI FPClassTest orderedStrictlyGreater(FPClassTest Mask,
                                            bool OrderedZeroSign = false);

} // namespace llvm

#endif // LLVM_ADT_FLOATINGPOINTMODE_H
