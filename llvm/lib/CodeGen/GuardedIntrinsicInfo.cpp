//===- GuardedIntrinsicInfo.cpp - Target Intrinsic availability -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/GuardedIntrinsicInfo.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"

using namespace llvm;

IntrinsicGuardCheckResult
GuardedIntrinsicInfo::checkGuard(const IntrinsicFeatureGuard &Guard,
                                 const TargetSubtargetInfo &STI) const {
  if (!checkGuardPredicate(Guard, STI))
    return IntrinsicGuardCheckResult::Inactive;
  FeatureBitset Available = STI.getFeatureBits() | getImpliedFeatures(Guard);
  for (const FeatureBitset &Required : getAlternatives(Guard))
    if ((Available & Required) == Required)
      return IntrinsicGuardCheckResult::Available;
  return IntrinsicGuardCheckResult::MissingFeatures;
}

bool GuardedIntrinsicInfo::checkVariant(
    const IntrinsicFeatureVariant &Variant, const TargetSubtargetInfo &STI,
    const IntrinsicFeatureGuard *&Failed) const {
  Failed = nullptr;
  bool HasAvailableGuard = false;
  for (unsigned I = 0; I < Variant.NumGuards; ++I) {
    const IntrinsicFeatureGuard &Guard = getGuard(Variant, I);
    switch (checkGuard(Guard, STI)) {
    case IntrinsicGuardCheckResult::Inactive:
      break;
    case IntrinsicGuardCheckResult::MissingFeatures:
      Failed = &Guard;
      return false;
    case IntrinsicGuardCheckResult::Available:
      HasAvailableGuard = true;
      break;
    }
  }
  return HasAvailableGuard;
}

GuardedIntrinsicInfo::CheckResult
GuardedIntrinsicInfo::checkIntrinsic(const IntrinsicInst &II,
                                     const TargetSubtargetInfo &STI) const {
  CheckResult Result;
  Intrinsic::ID ID = II.getIntrinsicID();
  ArrayRef<IntrinsicFeatureVariant> Variants = getVariants(ID);
  if (Variants.empty())
    return Result;
  Result.HasGuards = true;

  SmallVector<Type *, 4> OverloadTys;
  if (!Intrinsic::isSignatureValid(ID, II.getFunctionType(), OverloadTys))
    return Result;

  for (const IntrinsicFeatureVariant &V : Variants) {
    if (V.NumTypeBytes) {
      SmallVector<Type *, 4> Expected;
      Intrinsic::decodeConcreteTypes(II.getContext(),
                                     getOverloadTypeEncoding(V), Expected);
      if (OverloadTys != Expected)
        continue;
    }
    Result.FoundSignature = true;
    const IntrinsicFeatureGuard *Failed;
    if (checkVariant(V, STI, Failed)) {
      Result.Valid = true;
      Result.Failed = nullptr;
      return Result;
    }
    if (Failed)
      Result.Failed = Failed;
  }
  return Result;
}
