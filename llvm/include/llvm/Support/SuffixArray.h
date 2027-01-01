//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_SUPPORT_SUFFIXARRAY_H
#define LLVM_SUPPORT_SUFFIXARRAY_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

// Call Fn with the length and the ascending start indices of each repeated
// substring of at least two symbols whose occurrences are not all followed by
// the same symbol. A longer substring comes before its prefixes.
//
// Symbols from BoundaryStart on must be unique, and the last symbol must be one
// of them. BoundaryStart should be small, as the other symbols index an array.
//
// If !AllOccurrences, omit those that extend to a longer repeated substring.
LLVM_ABI void forEachRepeatedSubstring(
    ArrayRef<unsigned> Str, unsigned BoundaryStart, bool AllOccurrences,
    function_ref<void(unsigned Len, ArrayRef<unsigned> Starts)> Fn);

} // namespace llvm

#endif
