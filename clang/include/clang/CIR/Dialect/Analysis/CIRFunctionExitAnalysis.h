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

#include "mlir/Pass/AnalysisManager.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/SmallVector.h"

namespace cir {

/// How control can leave a function. Mirrors Sema's ControlFlowKind.
enum class FunctionExitKind {
  /// Not analyzed, e.g. the body has a construct the analysis cannot classify
  /// the way Sema does.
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

struct FunctionExitResult {
  cir::FuncOp func;
  FunctionExitKind kind = FunctionExitKind::Unknown;
  /// An operation the analysis does not support, and why.
  struct Unsupported {
    mlir::Operation *op;
    llvm::StringRef reason;
  };
  /// For Unknown, the reachable operations the analysis does not support.
  llvm::SmallVector<Unsupported, 1> unsupported;

  /// Whether control may reach the end of a function that has to return a
  /// value (see mustReturnValue), which -Wreturn-type reports.
  bool mayReachEndWithoutValue() const;

  /// Emits an analysis remark with `kind` at `func`'s location, under the
  /// "function-exit" category, and a missed remark for each unsupported
  /// operation. `subCategory` names the client, if any.
  void emitRemark(llvm::StringRef subCategory = {}) const;
};

/// Whether `func` has to return a value, so reaching its end is missing one:
/// a non-void function or a coroutine that is neither noreturn nor naked.
bool mustReturnValue(cir::FuncOp func);

/// How control can leave a function defined in a module, as an analysis of
/// the function.
///
/// When the function has an indirect goto, the analysis reads the module's
/// GlobalBlockAddresses, which has to be cached already: a function pass that
/// uses it runs nested after createGlobalBlockAddressesPass().
class FunctionExitAnalysis {
public:
  FunctionExitAnalysis(cir::FuncOp func, mlir::AnalysisManager &am);

  const FunctionExitResult &getResult() const { return result; }

private:
  FunctionExitResult result;
};

} // namespace cir

#endif // CLANG_CIR_DIALECT_ANALYSIS_CIRFUNCTIONEXITANALYSIS_H
