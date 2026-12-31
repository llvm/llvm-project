//===- AnalysisInstrumentor.h - Analysis instrumentation --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_ANALYSIS_ANALYSISINSTRUMENTOR_H
#define MLIR_ANALYSIS_ANALYSISINSTRUMENTOR_H

#include "mlir/Support/TypeID.h"

namespace mlir {
class Operation;

/// Receives callbacks when an analysis is computed for an operation.
/// A cache hit emits neither callback. If the analysis computes a dependency,
/// the dependency's callbacks run between the two callbacks for this analysis.
class AnalysisInstrumentor {
public:
  virtual ~AnalysisInstrumentor();

  /// Called before computing the analysis named `name` with type ID `id` for
  /// operation `op`.
  virtual void runBeforeAnalysis(StringRef name, TypeID id, Operation *op) = 0;

  /// Called after the result for the same `name`, `id`, and `op` is cached.
  virtual void runAfterAnalysis(StringRef name, TypeID id, Operation *op) = 0;
};
} // namespace mlir

#endif // MLIR_ANALYSIS_ANALYSISINSTRUMENTOR_H
