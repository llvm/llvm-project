//===- ACCBarrierAnalysis.h - Shared-memory accesses of threads -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Helpers shared by the passes that decide where the threads of a compute
// region need a barrier.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LIB_DIALECT_OPENACC_TRANSFORMS_ACCBARRIERANALYSIS_H
#define MLIR_LIB_DIALECT_OPENACC_TRANSFORMS_ACCBARRIERANALYSIS_H

#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir {
namespace acc {
namespace detail {
/// Set on a ThreadX loop when its lanes need no barrier after it. A loop
/// without it gets the barrier, so dropping the attribute is always safe.
inline constexpr llvm::StringLiteral noBarrierAfterAttrName =
    "acc.no_barrier_after";

/// The storage that a set of memory accesses refers to, identified by the value
/// that names it. \c unknown is set when an access refers
/// to storage that could not be identified, which then may alias anything.
struct SharedStorage {
  /// Maps a root to one of its accesses when they all touch the same element
  /// that only the accessing lane owns (see isSameOwnElement), else to null.
  llvm::SmallDenseMap<Value, Operation *, 8> roots;
  bool unknown = false;
  /// The compute region when lanes own elements for the accesses, else null.
  Operation *region = nullptr;

  bool empty() const { return roots.empty() && !unknown; }
  bool isSameOwnElement(Operation *a, Operation *b) const;
  void insert(Value root, Operation *access) {
    auto [it, isNew] = roots.try_emplace(root, access);
    if (!isNew && !isSameOwnElement(it->second, access))
      it->second = nullptr;
  }
  void insert(const SharedStorage &other) {
    for (auto [root, access] : other.roots)
      insert(root, access);
    unknown |= other.unknown;
  }
};

/// True when \p op is a loop whose iterations run one after the other and are
/// repeated by every thread that reaches it.
bool isRedundantSequentialLoop(Operation *op);

/// True when \p root, inside \p region, may read (\p reads) or write
/// (\p writes) memory that is not private to a single thread. Storage
/// allocated inside \p localScope is private to it. With \p workerLevel,
/// worker-private storage also counts as private, because the lanes of a
/// worker-partitioned loop do not share it with other workers. Operations
/// inside \p ignore are skipped. When \p collect is given, the walk does not
/// stop at the first access and records the storage of every shared access in
/// it. When \p filter is given, accesses to storage known to differ from the
/// storage in \p filter are ignored.
bool mayAccessSharedMemory(ComputeRegionOp region, Operation *root, bool reads,
                           bool writes, bool workerLevel, Operation *localScope,
                           Operation *ignore = nullptr,
                           SharedStorage *collect = nullptr,
                           const SharedStorage *filter = nullptr);
} // namespace detail
} // namespace acc
} // namespace mlir

#endif // MLIR_LIB_DIALECT_OPENACC_TRANSFORMS_ACCBARRIERANALYSIS_H
