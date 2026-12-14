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

/// Translate an MLIR data layout specification to LLVM. The scoped layout
/// provides type properties for the entries in the specification. Emits a
/// diagnostic at \p loc if the specification cannot be represented.
FailureOr<llvm::DataLayout> translateDataLayout(DataLayoutSpecInterface spec,
                                                const DataLayout &dataLayout,
                                                Location loc);

/// Translate the LLVM data layout to a DLTI specification without emitting
/// diagnostics. Omit vector alignment rules (including element alignment) and
/// floating-point alignments for widths other than 16, 32, 64, 80 and 128 bits.
/// Pointer entries retain the address space number, size, ABI and preferred
/// alignments and index width, but omit address space names, nonzero null
/// pointer values, external state and unstable representations.
DataLayoutSpecInterface translateDataLayout(const llvm::DataLayout &dataLayout,
                                            MLIRContext *context);
} // namespace mlir

#endif // MLIR_TARGET_LLVMIR_DATALAYOUTTRANSLATOR_H
