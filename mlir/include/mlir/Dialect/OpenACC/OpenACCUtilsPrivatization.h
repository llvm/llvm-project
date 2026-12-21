//===- OpenACCUtilsPrivatization.h - Privatization utilities ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines utility functions for OpenACC privatization: following a
// value forward to the results that carry the same storage, and backward to
// the allocation it is derived from.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_OPENACCUTILSPRIVATIZATION_H_
#define MLIR_DIALECT_OPENACC_OPENACCUTILSPRIVATIZATION_H_

#include "mlir/Dialect/OpenACC/OpenACCOpsInterfaces.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace acc {
/// Returns true if \p user passes \p operand through to some of its results,
/// and appends those results to \p results.
///
/// The recognized pass-throughs are:
///   - the `acc.yield` of an `acc.reduction_init` region that yields
///     \p operand, passing it to the `acc.reduction_init` result.
///   - a `ViewLikeOpInterface` whose view source is \p operand.
///   - a complete view of \p operand through `PartialEntityAccessOpInterface`.
///   - a data clause operation whose variable is \p operand.
///   - an operation free of memory effects, passing \p operand to each of its
///     pointer-like and mappable results.
bool collectPassThroughResults(Operation *user, Value operand,
                               SmallVectorImpl<Value> &results);

/// Collects into \p otherAddrOfs the address-of-global operations, other than
/// \p addrOfIface, that reference the same global as \p addrOfIface.
///
/// Returns false when the global's address may escape: the symbol is not in
/// \p symTab, does not implement `GlobalVariableOpInterface`, does not have
/// local linkage, has a user other than itself that is not an
/// address-of-global operation, or has users that cannot be determined.
/// \p otherAddrOfs may be partially filled on a false return.
///
/// When \p symbolUsers is provided, the users of the global are read from it
/// instead of from SymbolTable::getSymbolUses, which walks the whole symbol
/// table on every call. The map must be built on a symbol table with no
/// parent, so that it sees every use of a public global, and rebuilt after an
/// operation that references a symbol is created or erased.
bool collectOtherAddressOfs(
    AddressOfGlobalOpInterface addrOfIface, const SymbolTable &symTab,
    const SymbolUserMap *symbolUsers,
    SmallVectorImpl<AddressOfGlobalOpInterface> &otherAddrOfs);

/// Returns the allocation that \p v is derived from, or a null value if none
/// is found.
///
/// The walk goes backward from \p v through `acc.reduction_init` to the value
/// its region yields, through `PartialEntityAccessOpInterface` to the base
/// entity, including from a complete view, and through `ViewLikeOpInterface`
/// to the view source. It stops at a value whose defining operation reports a
/// `MemoryEffects::Allocate` effect on it. A block argument, or a value
/// defined by any other operation, ends the walk without a root.
///
/// When \p symTab is provided, the result of an address-of-global is also a
/// root, provided the address-of is nested in a `FunctionOpInterface`
/// operation, collectOtherAddressOfs succeeds for it, and all of the
/// address-of operations it finds are nested in that same function.
/// \p symbolUsers is passed to collectOtherAddressOfs.
Value findAllocationRoot(Value v, const SymbolTable *symTab = nullptr,
                         const SymbolUserMap *symbolUsers = nullptr);
} // namespace acc
} // namespace mlir

#endif // MLIR_DIALECT_OPENACC_OPENACCUTILSPRIVATIZATION_H_
