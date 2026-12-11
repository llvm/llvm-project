//===------------------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a target parser to recognise hardware features such as
// FPU/CPU/ARCH names as well as specific support such as HDIV, etc.
//
//===----------------------------------------------------------------------===//

#include "BasicSubtarget.h"
#include "llvm/ADT/ArrayRef.h"

using namespace llvm;

/// For each feature that is (transitively) implied by this feature, set it.
static void setImpliedBits(FeatureBitset &Bits, const FeatureBitset &Implies,
                           ArrayRef<BasicSubtargetFeatureKV> FeatureTable) {
  // OR the Implies bits in outside the loop. This allows the Implies for CPUs
  // which might imply features not in FeatureTable to use this.
  Bits |= Implies;
  for (const auto &FE : FeatureTable)
    if (Implies.test(FE.Value))
      setImpliedBits(Bits, FE.Implies.getAsBitset(), FeatureTable);
}

/// For each feature that (transitively) implies this feature, set it.
static void setImpliedByBits(FeatureBitset &Bits, unsigned Value,
                             ArrayRef<BasicSubtargetFeatureKV> FeatureTable) {
  for (const auto &FE : FeatureTable) {
    if (FE.Implies.getAsBitset().test(Value) && !Bits.test(FE.Value)) {
      Bits.set(FE.Value);
      setImpliedByBits(Bits, FE.Value, FeatureTable);
    }
  }
}

std::optional<llvm::StringMap<bool>> llvm::getCPUDefaultTargetFeatures(
    StringRef CPU, StringTable StrTab,
    ArrayRef<BasicSubtargetSubTypeKV> ProcDesc,
    ArrayRef<BasicSubtargetFeatureKV> ProcFeatures) {
  if (CPU.empty())
    return std::nullopt;

  const BasicSubtargetSubTypeKV *CPUEntry =
      findInBasicSubtargetKV(CPU, StrTab, ProcDesc);
  if (!CPUEntry)
    return std::nullopt;

  // Set the features implied by this CPU feature if there is a match.
  FeatureBitset Bits;
  llvm::StringMap<bool> DefaultFeatures;
  setImpliedBits(Bits, CPUEntry->Implies.getAsBitset(), ProcFeatures);

  [[maybe_unused]] unsigned BitSize = Bits.size();
  for (const BasicSubtargetFeatureKV &FE : ProcFeatures) {
    assert(FE.Value < BitSize && "Target Feature is out of range");
    if (Bits[FE.Value])
      DefaultFeatures[StrTab[FE.KeyOff]] = true;
  }
  return DefaultFeatures;
}

void llvm::updateBasicImpliedFeatures(
    StringRef Feature, bool Enabled, StringMap<bool> &Features,
    StringTable StrTab, ArrayRef<BasicSubtargetFeatureKV> ProcFeatures) {
  Features[Feature] = Enabled;
  const BasicSubtargetFeatureKV *FE =
      findInBasicSubtargetKV(Feature, StrTab, ProcFeatures);
  if (!FE)
    return;

  FeatureBitset Bits;
  if (Enabled)
    setImpliedBits(Bits, FE->Implies.getAsBitset(), ProcFeatures);
  else
    setImpliedByBits(Bits, FE->Value, ProcFeatures);

  for (const BasicSubtargetFeatureKV &KV : ProcFeatures)
    if (Bits[KV.Value])
      Features[StrTab[KV.KeyOff]] = Enabled;
}
