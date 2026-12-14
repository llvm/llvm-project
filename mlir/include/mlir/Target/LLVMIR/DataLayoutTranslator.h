//===- DataLayoutTranslator.h - MLIR/LLVM data layouts ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TARGET_LLVMIR_DATALAYOUTTRANSLATOR_H
#define MLIR_TARGET_LLVMIR_DATALAYOUTTRANSLATOR_H

#include "mlir/Support/LogicalResult.h"
#include "llvm/IR/DataLayout.h"

namespace mlir {
class DataLayout;
class DataLayoutSpecInterface;
class Location;
class MLIRContext;

/// Translate an MLIR data layout to LLVM, including entries inherited from
/// surrounding scopes. Emits a diagnostic at \p loc if the specification
/// cannot be represented in LLVM IR.
FailureOr<llvm::DataLayout> translateDataLayout(const DataLayout &dataLayout,
                                                Location loc);

/// Translate an LLVM data layout into a structured MLIR layout specification.
DataLayoutSpecInterface translateDataLayout(const llvm::DataLayout &dataLayout,
                                            MLIRContext *context);
} // namespace mlir

#endif // MLIR_TARGET_LLVMIR_DATALAYOUTTRANSLATOR_H
