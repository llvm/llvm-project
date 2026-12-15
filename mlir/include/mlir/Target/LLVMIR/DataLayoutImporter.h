//===- DataLayoutImporter.h - LLVM to MLIR data layout conversion -*- C++ -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the translation between the LLVMIR data layout and the
// corresponding MLIR representation.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TARGET_LLVMIR_DATALAYOUTIMPORTER_H
#define MLIR_TARGET_LLVMIR_DATALAYOUTIMPORTER_H

#include "mlir/IR/Location.h"
#include <optional>

namespace llvm {
class DataLayout;
} // namespace llvm

namespace mlir {
class DataLayoutSpecInterface;
class FloatType;
class MLIRContext;

namespace LLVM::detail {
/// Returns a supported MLIR floating point type of the given bit width or
/// null if the bit width is not supported.
FloatType getFloatType(MLIRContext *context, unsigned width);

/// Translate the properties representable in DLTI. When importing a module,
/// pass its location to diagnose unsupported properties and return a null
/// attribute on error.
DataLayoutSpecInterface importDataLayout(const llvm::DataLayout &layout,
                                         MLIRContext *context,
                                         std::optional<Location> loc);
} // namespace LLVM::detail
} // namespace mlir

#endif // MLIR_TARGET_LLVMIR_DATALAYOUTIMPORTER_H
