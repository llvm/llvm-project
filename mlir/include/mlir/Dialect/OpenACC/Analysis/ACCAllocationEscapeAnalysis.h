//===- ACCAllocationEscapeAnalysis.h - Escape analysis --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// For an address of a local allocation, determines whether that address is
// published to an operation this analysis cannot see. When the address is not
// published, reports which operations read or write the memory.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_ANALYSIS_ACCALLOCATIONESCAPEANALYSIS_H
#define MLIR_DIALECT_OPENACC_ANALYSIS_ACCALLOCATIONESCAPEANALYSIS_H

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>

namespace mlir {
namespace acc {
/// Escape analysis for addresses of local allocations.
///
/// A candidate is tracked when it is the address of a local allocation and no
/// use publishes that address to an operation this analysis cannot see. For a
/// tracked candidate, `getModRef` is the effect of an operation on its memory,
/// or NoModRef when that operation is not one that reads or writes it. The
/// recorded operations are the one that touches the memory and each of its
/// ancestors.
///
/// `symbolUsers`, when provided, answers the users of a global without scanning
/// the module. It must be built on the top-level symbol table.
///
/// `followComputeRegionInputs` follows an `acc.compute_region` input to the
/// block argument it is threaded to, so uses of that argument are recorded,
/// and treats `acc.kernel_environment` as a consumer of its operands.
class ACCAllocationEscapeAnalysis {
public:
  ACCAllocationEscapeAnalysis() = default;

  ACCAllocationEscapeAnalysis(const SymbolTable &symTab,
                              ArrayRef<Value> candidates,
                              const SymbolUserMap *symbolUsers = nullptr,
                              bool followComputeRegionInputs = false);

  /// The effect of `op` on `base` when `base` is a tracked candidate.
  /// NoModRef when `op` was not recorded for it. std::nullopt when `base` is
  /// not tracked, either because it escaped or because it is not the address
  /// of a local allocation.
  std::optional<ModRefResult> getModRef(Operation *op, Value base) const;

private:
  /// For each tracked candidate, the operations recorded for it.
  DenseMap<Value, DenseMap<Operation *, ModRefResult>> accessorMap;
};
} // namespace acc
} // namespace mlir

#endif // MLIR_DIALECT_OPENACC_ANALYSIS_ACCALLOCATIONESCAPEANALYSIS_H
