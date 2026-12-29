//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_SANDBOXIR_SANDBOXIROPTIONS_H
#define LLVM_LIB_SANDBOXIR_SANDBOXIROPTIONS_H

#include "llvm/IR/LLVMContext.h"

#define OPTIONS_STRUCT_DECL
#include "SandboxIROptions.inc"
#include "llvm/SandboxIR/Context.h"

namespace llvm {

inline const SandboxIROptions &
getSandboxIROptions(const sandboxir::Context &Ctx) {
  return Ctx.getLibraryOptions().get<SandboxIROptions>();
}

} // namespace llvm

#endif // LLVM_LIB_SANDBOXIR_SANDBOXIROPTIONS_H
