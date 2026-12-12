//===- bolt/Passes/DeduBB.h - Fold repeated machine code --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// DeduBB keeps one copy of machine code that repeats across a binary and makes
// the other copies jump to it. See DeduBB.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef BOLT_PASSES_DEDUBB_H
#define BOLT_PASSES_DEDUBB_H

#include "bolt/Passes/BinaryPasses.h"

namespace llvm {
namespace bolt {

class DeduBB : public BinaryFunctionPass {
public:
  explicit DeduBB(const cl::opt<bool> &PrintPass)
      : BinaryFunctionPass(PrintPass) {}

  const char *getName() const override { return "dedubb"; }

  Error runOnFunctions(BinaryContext &BC) override;
};

} // namespace bolt
} // namespace llvm

#endif
