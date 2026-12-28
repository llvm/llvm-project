//===- GuardedIntrinsicInfo.h - Target intrinsic availability ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_GUARDEDINTRINSICINFO_H
#define LLVM_CODEGEN_GUARDEDINTRINSICINFO_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringTable.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Support/Compiler.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include <cassert>
#include <cstdint>

namespace llvm {

class TargetSubtargetInfo;

struct IntrinsicFeatureGuard {
  /// Offset in GuardStrings for the original feature expression, retained for
  /// diagnostics.
  StringTable::Offset ExpressionOffset;
  /// Offset in GuardStrings for the guard's diagnostic name.
  StringTable::Offset NameOffset;
  /// Offset of this guard's first alternative in FeatureBits.
  uint16_t FirstClause;
  /// Offset of this guard's implied features in FeatureBits.
  uint16_t ImpliedFeaturesOffset;
  /// Number of alternative feature clauses in FeatureBits.
  uint8_t NumClauses;
  /// Index of this guard's predicate in the generated switch.
  uint8_t PredicateIndex;
};

enum class IntrinsicGuardCheckResult { Inactive, MissingFeatures, Available };

struct GuardedIntrinsicVariant {
  /// Offset of this variant's overload type encoding in OverloadTypeEncodings.
  uint16_t FirstTypeByte;
  /// Offset of this variant's first guard index in GuardIndices.
  uint16_t FirstGuard;
  /// Number of bytes in OverloadTypeEncodings for this variant; zero means it
  /// applies to every valid overload.
  uint8_t NumTypeBytes;
  /// Number of entries in GuardIndices for this variant.
  uint8_t NumGuards;
};

struct GuardedIntrinsicEntry {
  /// Intrinsic described by this entry.
  Intrinsic::ID ID;
  /// Offset of this intrinsic's first variant in Variants.
  uint16_t FirstVariant;
  /// Number of entries in Variants for this intrinsic.
  uint8_t NumVariants;
};

/// Target intrinsic information. TableGen emits a target-specific subclass;
/// targets can derive from it to customize guard predicates.
class LLVM_ABI GuardedIntrinsicInfo {
public:
  using VariantMap = DenseMap<Intrinsic::ID, ArrayRef<GuardedIntrinsicVariant>>;

  struct CheckResult {
    /// Whether the intrinsic has any feature guards.
    bool HasGuards = false;
    /// Whether a variant matches the intrinsic's overload signature.
    bool FoundSignature = false;
    /// Whether a matching variant is available on the subtarget.
    bool Valid = false;
    /// Guard that failed when a matching variant is unavailable.
    const IntrinsicFeatureGuard *Failed = nullptr;
  };

  GuardedIntrinsicInfo(ArrayRef<FeatureBitset> FeatureBits,
                       ArrayRef<unsigned char> OverloadTypeEncodings,
                       ArrayRef<uint16_t> GuardIndices,
                       ArrayRef<IntrinsicFeatureGuard> Guards,
                       ArrayRef<GuardedIntrinsicVariant> Variants,
                       ArrayRef<GuardedIntrinsicEntry> Entries,
                       StringTable GuardStrings)
      : FeatureBits(FeatureBits), OverloadTypeEncodings(OverloadTypeEncodings),
        GuardIndices(GuardIndices), Guards(Guards), GuardStrings(GuardStrings) {
    VariantsByID.reserve(Entries.size());
    // TODO: Replace the map by a simple index look-up (this requires modifying
    // the order of IID's so that all guarded intrinsics are grouped together).
    for (const GuardedIntrinsicEntry &Entry : Entries)
      VariantsByID.try_emplace(
          Entry.ID, Variants.slice(Entry.FirstVariant, Entry.NumVariants));
  }

  virtual ~GuardedIntrinsicInfo() = default;

  /// Returns a CheckResult that describes whether the intrinsic is valid
  /// for the given subtarget.
  CheckResult verifyIntrinsicInst(const IntrinsicInst &II,
                                  const TargetSubtargetInfo &STI) const;

  /// Returns the variants for \p ID or an empty array if the intrinsic has no
  /// guards.
  ArrayRef<GuardedIntrinsicVariant> getVariants(Intrinsic::ID ID) const {
    auto It = VariantsByID.find(ID);
    return It == VariantsByID.end() ? ArrayRef<GuardedIntrinsicVariant>{}
                                    : It->second;
  }

  /// Returns guard \p Index of \p Variant.
  const IntrinsicFeatureGuard &getGuard(const GuardedIntrinsicVariant &Variant,
                                        unsigned Index) const {
    assert(Index < Variant.NumGuards &&
           "invalid intrinsic feature guard index");
    return Guards[GuardIndices[Variant.FirstGuard + Index]];
  }

  /// Returns the diagnostic name of \p Guard.
  StringRef getGuardName(const IntrinsicFeatureGuard &Guard) const {
    return GuardStrings[Guard.NameOffset];
  }

  /// Returns the original feature expression of \p Guard as a string.
  StringRef getGuardExpression(const IntrinsicFeatureGuard &Guard) const {
    return GuardStrings[Guard.ExpressionOffset];
  }

  /// Returns the features implied by \p Guard from FeatureBits.
  const FeatureBitset &
  getImpliedFeatures(const IntrinsicFeatureGuard &Guard) const {
    return FeatureBits[Guard.ImpliedFeaturesOffset];
  }

  /// Returns the feature sets starting at FirstClause in FeatureBits.
  ArrayRef<FeatureBitset>
  getAlternatives(const IntrinsicFeatureGuard &Guard) const {
    return FeatureBits.slice(Guard.FirstClause, Guard.NumClauses);
  }

  /// Checks whether \p Guard applies and its required features are available.
  IntrinsicGuardCheckResult checkGuard(const IntrinsicFeatureGuard &Guard,
                                       const TargetSubtargetInfo &STI) const;

protected:
  /// Returns whether \p Guard applies to \p STI.
  virtual bool checkGuardPredicate(const IntrinsicFeatureGuard &Guard,
                                   const TargetSubtargetInfo &STI) const = 0;

private:
  /// Returns the encoded overload signature of \p Variant from
  /// OverloadTypeEncodings.
  ArrayRef<unsigned char>
  getOverloadTypeEncoding(const GuardedIntrinsicVariant &Variant) const {
    return OverloadTypeEncodings.slice(Variant.FirstTypeByte,
                                       Variant.NumTypeBytes);
  }

  /// Returns whether \p Variant has an available guard and no failing guard.
  /// Sets \p Failed to the first guard with missing features, if any.
  bool checkVariant(const GuardedIntrinsicVariant &Variant,
                    const TargetSubtargetInfo &STI,
                    const IntrinsicFeatureGuard *&Failed) const;

  /// Feature bitsets indexed by each guard's FirstClause and
  /// ImpliedFeaturesOffset.
  ArrayRef<FeatureBitset> FeatureBits;
  /// Encoded overload signatures.
  ArrayRef<unsigned char> OverloadTypeEncodings;
  /// Indices into Guards for each variant.
  ArrayRef<uint16_t> GuardIndices;
  /// Feature guards shared by variants.
  ArrayRef<IntrinsicFeatureGuard> Guards;
  /// Guard names and expressions.
  StringTable GuardStrings;
  /// Variants indexed by intrinsic ID.
  VariantMap VariantsByID;
};

} // namespace llvm

#endif // LLVM_CODEGEN_GUARDEDINTRINSICINFO_H
