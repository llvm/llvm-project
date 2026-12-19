//===- CIRBlockAddressAnalysis.cpp - Address-taken labels -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Analysis/CIRBlockAddressAnalysis.h"

using namespace cir;

GlobalBlockAddresses::GlobalBlockAddresses(mlir::ModuleOp module) {
  for (mlir::Operation &top : *module.getBody()) {
    if (mlir::isa<FuncOp>(top))
      continue;
    top.walk([&](mlir::Operation *op) {
      walkBlockAddressLabels(op, [&](mlir::StringAttr func, LabelAttr label) {
        labels[func].insert(label);
      });
    });
  }
}

llvm::ArrayRef<LabelAttr>
GlobalBlockAddresses::getLabels(mlir::StringAttr func) const {
  auto it = labels.find(func);
  return it == labels.end() ? llvm::ArrayRef<LabelAttr>()
                            : it->second.getArrayRef();
}

FuncBlockAddresses::FuncBlockAddresses(FuncOp func) {
  // Labels named by cir.block_address ops go after those named by attributes.
  llvm::SmallVector<LabelAttr> opLabels;
  func.getBody().walk([&](mlir::Operation *op) {
    walkBlockAddressLabels(op, [&](mlir::StringAttr, LabelAttr label) {
      if (mlir::isa<BlockAddressOp>(op))
        opLabels.push_back(label);
      else
        labels.insert(label);
    });
  });
  labels.insert_range(opLabels);
}
