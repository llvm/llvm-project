//===- llvm/BundleAttributes.h - LLVM Bundle Attributes ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_IR_BUNDLE_ATTRIBUTES_H
#define LLVM_IR_BUNDLE_ATTRIBUTES_H

#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/InstrTypes.h"
#include <cstdint>

namespace llvm {

enum class BAProperty {
  None = 0,

  // Bundles with this property are on a single value, which is the first
  // argument. For example, this is not the case when the bundle describes a
  // relationship between two values (like `separate_storage`).
  SingleValue = 1 << 0,
  LLVM_BITMASK_LARGEST_ENUMERATOR = SingleValue,
};

enum class BundleAttr {
  None,
#define ATTR(Name, String, Properties) Name,
#include "BundleAttributes.def"
};

LLVM_ABI StringRef getNameFromBundleAttr(BundleAttr);
LLVM_ABI BundleAttr getBundleAttrFromID(uint32_t);

inline BundleAttr getBundleAttrFromOBU(OperandBundleUse OBU) {
  return getBundleAttrFromID(OBU.getTagID());
}

LLVM_ABI bool bundleAttrHasProperties(BundleAttr, BAProperty);

inline bool isSingleValueBundleAttr(BundleAttr BA) {
  return bundleAttrHasProperties(BA, BAProperty::SingleValue);
}

struct AssumeAlignInfo {
  const Use &Ptr;
  const Use &Alignment;
  const Use *Offset;
  std::optional<uint64_t> AlignmentVal;
  std::optional<uint64_t> OffsetVal;
};

LLVM_ABI AssumeAlignInfo getAssumeAlignInfo(OperandBundleUse);

struct AssumeDereferenceableInfo {
  const Use &Ptr;
  const Use &Count;
  std::optional<uint64_t> CountVal;
};

LLVM_ABI
AssumeDereferenceableInfo getAssumeDereferenceableInfo(OperandBundleUse);

struct AssumeNonNullInfo {
  const Use &Ptr;
};

LLVM_ABI AssumeNonNullInfo getAssumeNonNullInfo(OperandBundleUse);

struct AssumeNoUndefInfo {
  const Use &Val;
};

LLVM_ABI AssumeNoUndefInfo getAssumeNoUndefInfo(OperandBundleUse);

struct AssumeRangeInfo {
  const Use &Val;
  ConstantRange Range;
};

LLVM_ABI AssumeRangeInfo getAssumeRangeInfo(OperandBundleUse);

struct AssumeSeparateStorageInfo {
  const Use &Ptr1;
  const Use &Ptr2;
};

LLVM_ABI
AssumeSeparateStorageInfo getAssumeSeparateStorageInfo(OperandBundleUse);

LLVM_ABI bool assumeBundleImpliesNonNull(const Value *Val,
                                         const Function *Context,
                                         OperandBundleUse OBU);

/// Bitmask flags encoded in the third operand of a diagnostic "kcfi" operand
/// bundle: [ "kcfi"(i32 <ExpectedHash>, ptr <CFICheckFailData>, i32 <Flags>) ].
enum class KCFIBundleFlags : uint32_t {
  None = 0,
  Recover = 1U << 0,
  MinimalRuntime = 1U << 1,
  PreserveAllRegs = 1U << 2,
  NoMerge = 1U << 3,
  LLVM_MARK_AS_BITMASK_ENUM(/*LargestValue=*/NoMerge),
};

} // namespace llvm

#endif // LLVM_IR_BUNDLE_ATTRIBUTES_H
