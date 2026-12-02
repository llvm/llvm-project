//===- CIRFunctionExitAnalysis.h - How control leaves a function ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares an analysis that classifies how control can leave a
// function: through an explicit return, by reaching the end of the body, or
// not at all. It is the CIR counterpart of Sema's CFG-based CheckFallThrough
// behind -Wreturn-type, and runs on CIRGen output, where the terminator emitted
// at the end of a body is marked `implicit`.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_ANALYSIS_CIRFUNCTIONEXITANALYSIS_H
#define CLANG_CIR_DIALECT_ANALYSIS_CIRFUNCTIONEXITANALYSIS_H

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace cir {

/// How control can leave a function. Mirrors Sema's ControlFlowKind.
enum class FunctionExitKind {
  /// Not analyzed, e.g. no body.
  Unknown,
  /// Returns; never reaches the end of the body.
  ReturnOnly,
  /// Neither returns nor reaches the end.
  NoReturn,
  /// Reaches the end on some paths only.
  MayReachEnd,
  /// Leaves only by reaching the end.
  MustReachEnd,
};

llvm::StringRef stringifyFunctionExitKind(FunctionExitKind kind);

/// A plain description of `kind`.
llvm::StringRef describeFunctionExitKind(FunctionExitKind kind);

/// Classify how control can leave `func`.
FunctionExitKind analyzeFunctionExits(cir::FuncOp func);

struct FunctionExitResult {
  cir::FuncOp func;
  FunctionExitKind kind = FunctionExitKind::Unknown;

  /// Emits an analysis remark with `kind` at `func`'s location, under the
  /// "function-exit" category. `subCategory` names the client, if any.
  void emitRemark(llvm::StringRef subCategory = {}) const;
};

/// analyzeFunctionExits over the module's definitions, in parallel when
/// allowed. In module order.
llvm::SmallVector<FunctionExitResult>
analyzeFunctionExits(mlir::ModuleOp module);

} // namespace cir

#endif // CLANG_CIR_DIALECT_ANALYSIS_CIRFUNCTIONEXITANALYSIS_H
