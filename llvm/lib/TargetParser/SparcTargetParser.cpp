//===-- SparcTargetParser.cpp - Parser for SPARC target features ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a target parser to recognise hardware features
// for SPARC CPUs.
//
//===----------------------------------------------------------------------===//

#include "llvm/TargetParser/SparcTargetParser.h"
#include "BasicSubtarget.h"
#include "llvm/ADT/STLExtras.h"

#define GET_SUBTARGETFEATURES_ENUM
#define GET_SUBTARGETFEATURES_KV
#include "llvm/TargetParser/SparcGenTargetFeatures.inc"

namespace llvm {
namespace Sparc {

bool isValidCPU(StringRef CPU) {
  return findInBasicSubtargetKV(CPU, BasicFeatureStrTab,
                                ArrayRef(BasicSparcSubTypeKV));
}

void fillValidCPUList(SmallVectorImpl<StringRef> &Values) {
  for (const BasicSubtargetSubTypeKV &P : BasicSparcSubTypeKV)
    Values.emplace_back(BasicFeatureStrTab[P.KeyOff]);
}

StringRef getNormalizedSparcTargetCPU(const Triple &T, StringRef CPUName) {
  if (!CPUName.empty())
    return CPUName;
  return T.isSPARC64() ? "v9" : "v8";
}

std::optional<StringMap<bool>> getSparcDefaultTargetFeatures(StringRef CPU) {
  return getCPUDefaultTargetFeatures(CPU, BasicFeatureStrTab,
                                     BasicSparcSubTypeKV, BasicSparcFeatureKV);
}

bool isValidFeatureName(StringRef Name) {
  return findInBasicSubtargetKV(Name, BasicFeatureStrTab,
                                ArrayRef(BasicSparcFeatureKV));
}

void updateImpliedFeatures(StringRef Feature, bool Enabled,
                           StringMap<bool> &Features) {
  updateBasicImpliedFeatures(Feature, Enabled, Features, BasicFeatureStrTab,
                             BasicSparcFeatureKV);
}

} // namespace Sparc
} // namespace llvm
