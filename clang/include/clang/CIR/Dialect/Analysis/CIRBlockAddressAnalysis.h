//===- CIRBlockAddressAnalysis.h - Address-taken labels ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the analyses that collect the labels whose address is
// taken: those held by module-level ops such as globals, and those taken
// inside a function.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_ANALYSIS_CIRBLOCKADDRESSANALYSIS_H
#define CLANG_CIR_DIALECT_ANALYSIS_CIRBLOCKADDRESSANALYSIS_H

#include "mlir/IR/BuiltinOps.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include <memory>

namespace mlir {
class Pass;
} // namespace mlir

namespace cir {

/// The labels whose address is taken outside any function, by the function
/// they belong to: by a `#cir.block_addr_info` or `#cir.block_addr_diff` held
/// by a `cir.global` or by an op nested in it (see walkBlockAddressLabels).
///
/// The labels of a function come in the post-order of a walk over the
/// module's top-level ops other than functions. A label is listed once, at
/// its first occurrence.
///
/// The result reflects the module when the analysis was constructed. A pass
/// that adds, removes or changes a block address outside a function, or
/// renames a function, must not mark it preserved.
class GlobalBlockAddresses {
public:
  explicit GlobalBlockAddresses(mlir::ModuleOp module);

  /// The labels of the function named `func` whose address is taken outside
  /// any function.
  llvm::ArrayRef<LabelAttr> getLabels(mlir::StringAttr func) const;

private:
  llvm::DenseMap<mlir::StringAttr, llvm::SmallSetVector<LabelAttr, 4>> labels;
};

/// The labels whose address a function takes in its own body: by a
/// `cir.block_address`, or by a block address attribute held by an op such as
/// `cir.const`. The verifier ensures they all belong to the function.
///
/// The labels come in a fixed order: first those named by attributes, then
/// those named by `cir.block_address` ops, each in the post-order of a walk of
/// the body. A label is listed once, at its first occurrence.
///
/// The result reflects the function when the analysis was constructed. A pass
/// that adds, removes or changes a block address in the function must not
/// mark it preserved.
class FuncBlockAddresses {
public:
  explicit FuncBlockAddresses(FuncOp func);

  llvm::ArrayRef<LabelAttr> getLabels() const { return labels.getArrayRef(); }

private:
  llvm::SmallSetVector<LabelAttr, 4> labels;
};

/// Creates a module pass that computes GlobalBlockAddresses and preserves every
/// analysis. Function passes nested after it in the same pass manager read the
/// result with getCachedParentAnalysis, without computing module analyses from
/// several threads.
std::unique_ptr<mlir::Pass> createGlobalBlockAddressesPass();

} // namespace cir

#endif // CLANG_CIR_DIALECT_ANALYSIS_CIRBLOCKADDRESSANALYSIS_H
