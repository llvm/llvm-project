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

namespace llvm {

class TargetSubtargetInfo;

struct IntrinsicFeatureGuard {
  // Offset of this guard's first alternative in the feature clause table.
  unsigned FirstClause;
  // Number of alternative feature clauses.
  unsigned NumClauses;
  // Offset in string table for original feature expression, retained for
  // diagnostics.
  StringTable::Offset ExpressionOffset;
  // Index of the shared predicate and implied feature bits.
  unsigned Index;
  StringTable::Offset NameOffset;
};

enum class IntrinsicGuardCheckResult { Inactive, MissingFeatures, Available };

struct IntrinsicFeatureVariant {
  unsigned FirstTypeByte;
  // Zero means the guard applies to every valid overload.
  unsigned NumTypeBytes;
  unsigned FirstGuard;
  unsigned NumGuards;
};

struct GuardedIntrinsicEntry {
  Intrinsic::ID ID;
  unsigned FirstVariant;
  unsigned NumVariants;
};

/// Target intrinsic information. TableGen emits a target-specific subclass;
/// targets can derive from it to customize guard predicates.
class LLVM_ABI GuardedIntrinsicInfo {
public:
  using VariantMap = DenseMap<Intrinsic::ID, ArrayRef<IntrinsicFeatureVariant>>;

  struct CheckResult {
    bool HasGuards = false;
    bool FoundSignature = false;
    bool Valid = false;
    const IntrinsicFeatureGuard *Failed = nullptr;
  };

  GuardedIntrinsicInfo(ArrayRef<FeatureBitset> Clauses,
                       ArrayRef<FeatureBitset> ImpliedFeatureBits,
                       ArrayRef<unsigned char> OverloadTypeEncodings,
                       ArrayRef<unsigned> GuardIndices,
                       ArrayRef<IntrinsicFeatureGuard> Guards,
                       ArrayRef<IntrinsicFeatureVariant> Variants,
                       ArrayRef<GuardedIntrinsicEntry> Entries,
                       StringTable GuardStrings)
      : Clauses(Clauses), ImpliedFeatureBits(ImpliedFeatureBits),
        OverloadTypeEncodings(OverloadTypeEncodings),
        GuardIndices(GuardIndices), Guards(Guards), GuardStrings(GuardStrings) {
    VariantsByID.reserve(Entries.size());
    for (const GuardedIntrinsicEntry &Entry : Entries)
      VariantsByID.try_emplace(
          Entry.ID, Variants.slice(Entry.FirstVariant, Entry.NumVariants));
  }

  virtual ~GuardedIntrinsicInfo() = default;

  CheckResult checkIntrinsic(const IntrinsicInst &II,
                             const TargetSubtargetInfo &STI) const;

  ArrayRef<IntrinsicFeatureVariant> getVariants(Intrinsic::ID ID) const {
    auto It = VariantsByID.find(ID);
    return It == VariantsByID.end() ? ArrayRef<IntrinsicFeatureVariant>{}
                                    : It->second;
  }

  const IntrinsicFeatureGuard &getGuard(const IntrinsicFeatureVariant &Variant,
                                        unsigned Index) const {
    assert(Index < Variant.NumGuards &&
           "invalid intrinsic feature guard index");
    return Guards[GuardIndices[Variant.FirstGuard + Index]];
  }

  StringRef getGuardName(const IntrinsicFeatureGuard &Guard) const {
    return GuardStrings[Guard.NameOffset];
  }

  StringRef getGuardExpression(const IntrinsicFeatureGuard &Guard) const {
    return GuardStrings[Guard.ExpressionOffset];
  }

  const FeatureBitset &
  getImpliedFeatures(const IntrinsicFeatureGuard &Guard) const {
    return ImpliedFeatureBits[Guard.Index];
  }

  ArrayRef<FeatureBitset>
  getAlternatives(const IntrinsicFeatureGuard &Guard) const {
    return Clauses.slice(Guard.FirstClause, Guard.NumClauses);
  }

  IntrinsicGuardCheckResult checkGuard(const IntrinsicFeatureGuard &Guard,
                                       const TargetSubtargetInfo &STI) const;

protected:
  virtual bool checkGuardPredicate(const IntrinsicFeatureGuard &Guard,
                                   const TargetSubtargetInfo &STI) const = 0;

private:
  ArrayRef<unsigned char>
  getOverloadTypeEncoding(const IntrinsicFeatureVariant &Variant) const {
    return OverloadTypeEncodings.slice(Variant.FirstTypeByte,
                                       Variant.NumTypeBytes);
  }

  bool checkVariant(const IntrinsicFeatureVariant &Variant,
                    const TargetSubtargetInfo &STI,
                    const IntrinsicFeatureGuard *&Failed) const;

  ArrayRef<FeatureBitset> Clauses;
  ArrayRef<FeatureBitset> ImpliedFeatureBits;
  ArrayRef<unsigned char> OverloadTypeEncodings;
  ArrayRef<unsigned> GuardIndices;
  ArrayRef<IntrinsicFeatureGuard> Guards;
  StringTable GuardStrings;
  VariantMap VariantsByID;
};

} // namespace llvm

#endif // LLVM_CODEGEN_GUARDEDINTRINSICINFO_H
