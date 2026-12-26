//===----------------------------------------------------------------------===//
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

#ifndef LLVM_LIB_TARGETPARSER_BASICSUBTARGET_H
#define LLVM_LIB_TARGETPARSER_BASICSUBTARGET_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringTable.h"
#include "llvm/Support/Compiler.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include <optional>

namespace llvm {

struct BasicSubtargetFeatureKV {
  StringTable::Offset KeyOff; ///< K-V key string
  unsigned Value;             ///< K-V integer value
  FeatureBitArray Implies;    ///< K-V bit mask
};

/// Used to provide key value pairs for feature and CPU bit flags.
struct BasicSubtargetSubTypeKV {
  StringTable::Offset KeyOff; ///< K-V key string
  FeatureBitArray Implies;    ///< K-V bit mask
};

/// Find KV in array using binary search.
template <typename T>
static const T *findInBasicSubtargetKV(StringRef S, StringTable StrTab,
                                       ArrayRef<T> A) {
  // Binary search the array
  const T *F = llvm::lower_bound(A, S, [StrTab](const T &LHS, StringRef RHS) {
    return StrTab[LHS.KeyOff] < RHS;
  });
  // If not found then return NULL
  if (F == A.end() || StrTab[F->KeyOff] != S)
    return nullptr;
  // Return the found array item
  return F;
}

std::optional<llvm::StringMap<bool>>
getCPUDefaultTargetFeatures(StringRef CPU, StringTable StrTab,
                            ArrayRef<BasicSubtargetSubTypeKV> ProcDesc,
                            ArrayRef<BasicSubtargetFeatureKV> ProcFeatures);

/// Set \p Feature in \p Features to \p Enabled. As in the backend, enabling
/// a feature also enables the features it implies, and disabling a feature
/// also disables the features that imply it.
void updateBasicImpliedFeatures(StringRef Feature, bool Enabled,
                                StringMap<bool> &Features, StringTable StrTab,
                                ArrayRef<BasicSubtargetFeatureKV> ProcFeatures);
} // namespace llvm

#endif
