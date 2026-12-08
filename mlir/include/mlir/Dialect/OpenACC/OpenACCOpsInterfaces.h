//===- OpenACCOpsInterfaces.h - OpenACC op interfaces -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file holds C++ types used by OpenACC operation interface signatures
// and includes the generated interface declarations. StoreLikeOpInterface
// uses the stored-value types defined here. Types for another interface go
// in this file as well, above the generated include.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_OPENACCOPSINTERFACES_H
#define MLIR_DIALECT_OPENACC_OPENACCOPSINTERFACES_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
class OpOperand;

namespace acc {
LLVM_ENABLE_BITMASK_ENUMS_IN_NAMESPACE();

/// Where the stored bits come from. `Contents` is one dereference, so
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
  OpOperand *operand = nullptr; // set when Operand is set
  SymbolRefAttr symbol = {};    // set when Symbol is set
};

/// Null destination means an unknown place.
struct StoreLocation {
  OpOperand *destination = nullptr;
};

struct StoredValue {
  StoredSource source;
  llvm::SmallVector<StoreLocation, 1> locations;
};
} // namespace acc
} // namespace mlir

#include "mlir/Dialect/OpenACC/OpenACCOpsInterfaces.h.inc"

#endif // MLIR_DIALECT_OPENACC_OPENACCOPSINTERFACES_H
