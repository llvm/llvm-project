//===- FortranVariableInterface.h -------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains a set of interfaces for operations defining Fortran
// variables.
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_OPTIMIZER_DIALECT_FORTRANVARIABLEINTERFACE_H
#define FORTRAN_OPTIMIZER_DIALECT_FORTRANVARIABLEINTERFACE_H

#include "flang/Optimizer/Dialect/FIRAttr.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
class OpOperand;
} // namespace mlir

namespace fir::detail {
/// Verify operations implementing FortranVariableStorageOpInterface.
mlir::LogicalResult verifyFortranVariableStorageOpInterface(mlir::Operation *);
} // namespace fir::detail

namespace fir {
LLVM_ENABLE_BITMASK_ENUMS_IN_NAMESPACE();

/// Where the bits stored by an operation implementing
/// FortranObjectStoreOpInterface come from. `Contents` is one dereference, so
/// `Operand | Contents` is the memory identified by an operand and
/// `Symbol | Contents` is the data of a symbol. `Symbol` alone is the
/// symbol's address.
enum class StoredSourceKind : uint8_t {
  Unknown = 0,       // a source this operation cannot name
  Operand = 1 << 0,  // the SSA value of an operand, e.g. fir.store
  Contents = 1 << 1, // one dereference of Operand or Symbol
  Symbol = 1 << 2,   // a symbol's address
  LLVM_MARK_AS_BITMASK_ENUM(Symbol)
};

struct StoredSource {
  StoredSourceKind kind = StoredSourceKind::Unknown;
  mlir::OpOperand *operand = nullptr; // set when Operand is set
  mlir::SymbolRefAttr symbol = {};    // set when Symbol is set
};

/// Null destination means an unknown place.
struct StoreLocation {
  mlir::OpOperand *destination = nullptr;
};

struct StoredValue {
  StoredSource source;
  llvm::SmallVector<StoreLocation, 1> locations;
};

/// The source of the data of the Fortran entity in \p operand, e.g. of the
/// right-hand side of an assignment. The data of an address or a descriptor
/// is one dereference of it, and a value is its own data. The data of a
/// descriptor in memory is two dereferences away, so its source is unknown.
StoredSource getDataSource(mlir::OpOperand &operand);
} // namespace fir

#include "flang/Optimizer/Dialect/FortranVariableInterface.h.inc"

#endif // FORTRAN_OPTIMIZER_DIALECT_FORTRANVARIABLEINTERFACE_H
