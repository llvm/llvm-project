//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements a pass to remove duplicate standard EmitC includes.
///
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/EmitC/Transforms/Passes.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace emitc {
#define GEN_PASS_DEF_DEDUPLICATEINCLUDESPASS
#include "mlir/Dialect/EmitC/Transforms/Passes.h.inc"
} // namespace emitc
} // namespace mlir

using namespace mlir;
using namespace mlir::emitc;

namespace {
struct DeduplicateIncludesPass
    : emitc::impl::DeduplicateIncludesPassBase<DeduplicateIncludesPass> {
  void runOnOperation() override {
    llvm::DenseSet<StringAttr> headers;
    for (IncludeOp include :
         llvm::make_early_inc_range(getOperation().getOps<IncludeOp>())) {
      // is this a standard include whose header name we’ve already seen?
      if (include.getIsStandardInclude() &&
          !headers.insert(include.getIncludeAttr()).second)
        include.erase();
    }
  }
};
} // namespace
