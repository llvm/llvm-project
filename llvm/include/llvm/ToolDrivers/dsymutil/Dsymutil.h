//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLDRIVERS_DSYMUTIL_DSYMUTIL_H
#define LLVM_TOOLDRIVERS_DSYMUTIL_DSYMUTIL_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

namespace llvm::dsymutil {
/// Link the symbols in a Mach-O binary into a dSYM bundle. An empty Bundle
/// selects the input name followed by ".dSYM". The caller must initialize the
/// target info, target, target MC and assembly printer for each architecture.
/// ObjectPrefix, when provided, is prepended to the object paths in the debug
/// map, as with dsymutil's --oso-prepend-path option.
LLVM_ABI Error linkDsymBundle(StringRef Input, StringRef Bundle,
                              raw_ostream &Diagnostics,
                              StringRef ObjectPrefix = {});
} // namespace llvm::dsymutil

#endif
