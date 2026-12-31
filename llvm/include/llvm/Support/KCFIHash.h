//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Helpers for computing the 32-bit KCFI type ID from a mangled type name and
// configuring the KCFI hash algorithm.
//
// This lives in Support rather than Transforms/Utils because KCFIHashAlgorithm
// is embedded in Clang frontend options (clang/Basic/CodeGenOptions.h), while
// the hash helpers are shared between Clang code generation (clang/CodeGen)
// and LLVM IR transforms (llvm/Transforms/Utils), and the implementation
// depends only on Support.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_SUPPORT_KCFIHASH_H
#define LLVM_SUPPORT_KCFIHASH_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Compiler.h"
#include <cstdint>

namespace llvm {

enum class KCFIHashAlgorithm { xxHash64, FNV1a };

/// Parse a KCFI hash algorithm name.
/// Returns xxHash64 if the name is not recognized.
LLVM_ABI KCFIHashAlgorithm parseKCFIHashAlgorithm(StringRef Name);

/// Convert a KCFI hash algorithm enum to its string representation.
LLVM_ABI StringRef stringifyKCFIHashAlgorithm(KCFIHashAlgorithm Algorithm);

/// Compute KCFI type ID from mangled type name.
/// The algorithm can be xxHash64 or FNV-1a.
LLVM_ABI uint32_t getKCFITypeID(StringRef MangledTypeName,
                                KCFIHashAlgorithm Algorithm);

} // end namespace llvm

#endif // LLVM_SUPPORT_KCFIHASH_H
