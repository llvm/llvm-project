//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "IROptions.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/Option/LibraryOptions.h"

#define OPTIONS_STRUCT_DEFS
#include "IROptions.inc"

LLVM_REGISTER_LIBRARY_OPTIONS(llvm::IROptions)

llvm::StringRef
llvm::getPreserveHoistedSourceLocationsOption(const LLVMContext &C) {
  if (!getIROptions(C).preserve_hoisted_source_locations)
    return {};
  return IROptions::optTable().getOptionPrefixedName(
      OPT_preserve_hoisted_source_locations);
}
