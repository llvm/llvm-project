//===- RISCVZicondConversion.h - RISC-V Zicond conversion -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BOLT_PASSES_RISCVZICONDCONVERSION_H
#define BOLT_PASSES_RISCVZICONDCONVERSION_H

#include "bolt/Passes/BinaryPasses.h"

namespace llvm {
namespace bolt {

/// Fold conditional clears and register-or-zero selects into Zicond operations.
/// Both forms use one czero instruction and need no scratch register.
class RISCVZicondConversion : public BinaryFunctionPass {
  uint64_t NumConverted{0};
  uint64_t DynamicCount{0};

  void runOnFunction(BinaryFunction &BF);

public:
  RISCVZicondConversion() : BinaryFunctionPass(false) {}

  const char *getName() const override { return "RISC-V Zicond conversion"; }
  Error runOnFunctions(BinaryContext &BC) override;
};

} // namespace bolt
} // namespace llvm

#endif
