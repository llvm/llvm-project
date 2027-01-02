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
// the allocation or variable it is derived from, and querying the effect of an
// operation on that storage.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_OPENACCUTILSPRIVATIZATION_H_
#define MLIR_DIALECT_OPENACC_OPENACCUTILSPRIVATIZATION_H_

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/OpenACC/OpenACCOpsInterfaces.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace acc {
/// Returns true if \p user is known to pass \p operand through to results that
/// refer to the same storage, such as a view of it or the result of a data
/// clause operation on it, and appends those results to \p results. Results
/// that do not refer to the storage, such as a size read from it, are not
/// appended. Returns false if \p user is not known to pass \p operand through,
/// so a caller tracking the storage must treat that use conservatively.
bool collectPassThroughResults(Operation *user, Value operand,
                               SmallVectorImpl<Value> &results);

/// Collects into \p otherAddrOfs every address-of-global operation, other than
/// \p addrOfIface, that refers to the same global.
///
/// Returns true only if those operations are the global's only uses, so that
/// its address cannot be obtained any other way. This requires the global to
/// have local linkage. \p otherAddrOfs may be partially filled on a false
/// return.
///
/// \p symbolUsers, if provided, supplies the global's users so that \p symTab
/// is not walked on every call. It must be built on the top-level symbol table
/// and be up to date with the IR.
bool collectOtherAddressOfs(
    AddressOfGlobalOpInterface addrOfIface, const SymbolTable &symTab,
    const SymbolUserMap *symbolUsers,
    SmallVectorImpl<AddressOfGlobalOpInterface> &otherAddrOfs);

/// Returns the value that allocates the storage \p v refers to, or a null
/// value if it cannot be determined. The search follows \p v backward through
/// operations that return another handle on the same storage, such as views,
/// and stops at the operation that allocates it.
///
/// When \p symTab is provided, the address of a global is also treated as an
/// allocation if, as determined by collectOtherAddressOfs, its address is only
/// taken within a single function. \p symbolUsers is passed to
/// collectOtherAddressOfs.
Value findAllocationRoot(Value v, const SymbolTable *symTab = nullptr,
                         const SymbolUserMap *symbolUsers = nullptr);

/// Returns the value that stands for the variable \p value refers to, so that
/// two handles on the same variable compare equal. A compute region block
/// argument is followed to its operand, a view to its source, and the result
/// of a data clause operation to its variable. A partial entity access stops
/// the search unless \p followCompleteView is true and the access is a
/// complete view, in which case it is followed to its base entity.
Value getCanonicalBase(Value value, bool followCompleteView);

/// Returns the effect of \p op on \p location, computed from the memory effects
/// \p op declares itself and not from the operations nested in its regions.
///
/// An effect on a value counts if \p aa finds that the value may alias
/// \p location. An effect without a value counts unless its resource is not
/// addressable. An operation with recursive memory effects and no effects of
/// its own is NoModRef. An operation without the memory effect interface is
/// ModAndRef.
ModRefResult getNonRecursiveModRef(AliasAnalysis &aa, Operation *op,
                                   Value location);
} // namespace acc
} // namespace mlir

#endif // MLIR_DIALECT_OPENACC_OPENACCUTILSPRIVATIZATION_H_
