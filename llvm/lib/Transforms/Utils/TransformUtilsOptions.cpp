//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TransformUtilsOptions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Option/LibraryOptions.h"

#define OPTIONS_STRUCT_DEFS
#include "TransformUtilsOptions.inc"

using namespace llvm;

LLVM_REGISTER_LIBRARY_OPTIONS(llvm::TransformUtilsOptions)

const TransformUtilsOptions &
llvm::getTransformUtilsOptions(const LLVMContext &C) {
  return C.getLibraryOptions().get<TransformUtilsOptions>();
}
