//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the pass that removes EmitC include operations.
///
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/EmitC/Transforms/Passes.h"

namespace mlir {
namespace emitc {
#define GEN_PASS_DEF_REMOVEEMITCINCLUDESPASS
#include "mlir/Dialect/EmitC/Transforms/Passes.h.inc"

namespace {
struct RemoveEmitCIncludesPass
    : public impl::RemoveEmitCIncludesPassBase<RemoveEmitCIncludesPass> {
  void runOnOperation() override {
    getOperation().walk([](IncludeOp includeOp) { includeOp.erase(); });
  }
};
} // namespace
} // namespace emitc
} // namespace mlir
