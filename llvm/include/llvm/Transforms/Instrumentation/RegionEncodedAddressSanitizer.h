//===- RegionEncodedAddressSanitizer.h - REASan pass ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_INSTRUMENTATION_DEVICEADDRESSSANITIZER_H
#define LLVM_TRANSFORMS_INSTRUMENTATION_DEVICEADDRESSSANITIZER_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

struct RegionEncodedAddressSanitizerOptions {
  bool Recover = false;
};

struct RegionEncodedAddressSanitizerPass
    : public RequiredPassInfoMixin<RegionEncodedAddressSanitizerPass> {
  RegionEncodedAddressSanitizerPass() = default;
  explicit RegionEncodedAddressSanitizerPass(
      RegionEncodedAddressSanitizerOptions Options)
      : Options(Options) {}

  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM);

private:
  RegionEncodedAddressSanitizerOptions Options;
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_INSTRUMENTATION_DEVICEADDRESSSANITIZER_H
