//===- ODRHash.h - ODR checker table format -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_BINARYFORMAT_ODRHASH_H
#define LLVM_BINARYFORMAT_ODRHASH_H

#include "llvm/BinaryFormat/ELF.h"
#include <cstdint>

namespace llvm::odr {

// One SHT_LLVM_ODRTAB section holds one filename-grouped table. Role and hash
// mode are section flags. Records contain the checking identity, location,
// hash and a separate ELF symbol name (empty for types). SHF_COMPRESSED tables
// use the standard ELF compression header and exactly one zlib stream.
constexpr uint64_t SectionFlagMask =
    ELF::SHF_LLVM_ODR_CHECK | ELF::SHF_LLVM_ODR_EMBED | ELF::SHF_LLVM_ODR_MODE;

enum class HashMode : uint32_t {
  TypeLayout,
  FullDefinition,
};

constexpr uint64_t sectionFlags(HashMode mode) {
  return ELF::SHF_LLVM_ODR_CHECK |
         (mode == HashMode::TypeLayout ? uint64_t(ELF::SHF_LLVM_ODR_MODE) : 0);
}

// This checker accepts check-only tables; embedded tables are outside its
// supported transport. The reserved embed bit distinguishes those inputs.
constexpr bool hasValidSectionFlags(uint64_t flags) {
  return (flags & SectionFlagMask) == sectionFlags(HashMode::TypeLayout) ||
         (flags & SectionFlagMask) == sectionFlags(HashMode::FullDefinition);
}

} // namespace llvm::odr

#endif
