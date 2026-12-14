//===- BTFUtils.h - Helpers for BTF emission -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_BTFUTILS_H
#define LLVM_CODEGEN_BTFUTILS_H

#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/Support/ErrorHandling.h"

namespace llvm {

/// Strip typedefs and qualifiers, stopping at pointers.
inline const DIType *getBTFValueType(const DIType *Ty) {
  while (const auto *DTy = dyn_cast_or_null<DIDerivedType>(Ty)) {
    switch (DTy->getTag()) {
    case dwarf::DW_TAG_atomic_type:
    case dwarf::DW_TAG_const_type:
    case dwarf::DW_TAG_restrict_type:
    case dwarf::DW_TAG_typedef:
    case dwarf::DW_TAG_volatile_type:
      Ty = DTy->getBaseType();
      break;
    default:
      return Ty;
    }
  }
  return Ty;
}

/// Return the bit offset used to order an element of a BTF structure record.
inline uint64_t getBTFRecordElementOffset(const DINode *Element) {
  switch (Element->getTag()) {
  case dwarf::DW_TAG_inheritance:
  case dwarf::DW_TAG_member:
    return cast<DIDerivedType>(Element)->getOffsetInBits();
  case dwarf::DW_TAG_variant_part:
    return cast<DICompositeType>(Element)->getOffsetInBits();
  default:
    llvm_unreachable("Unexpected DI tag of a struct element");
  }
}

} // namespace llvm

#endif
