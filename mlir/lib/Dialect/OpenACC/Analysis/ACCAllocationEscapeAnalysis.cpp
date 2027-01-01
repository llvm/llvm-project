//===- ACCAllocationEscapeAnalysis.cpp - Escape analysis ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/Analysis/ACCAllocationEscapeAnalysis.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCUtils.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsPrivatization.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include <optional>

#define DEBUG_TYPE "acc-allocation-escape-analysis"

namespace mlir {
namespace acc {
/// Returns true if `op` is an ACC data exit operation.
static bool isACCDataExitOp(Operation *op) {
  return isa<ACC_DATA_EXIT_OPS>(op);
}

/// Returns true if `op` is an ACC compute or data construct.
static bool isACCConstructOp(Operation *op) {
  return isa<ACC_COMPUTE_LOOP_AND_DATA_CONSTRUCT_OPS>(op);
}

/// How one operand participates in the values a store-like operation stores.
///
/// `storesAddress` means a source entry names this operand as the stored SSA
/// value, rather than as a pure dereference (`Operand | Contents`).
/// `readsContents` means a source entry is that pure dereference.
/// `isDestination` means an entry writes through this operand. An entry with
/// no destination does not: the stored bits went somewhere unnamed. An operand
/// can be a source of one entry and a destination of another. A later contents
/// entry does not clear `storesAddress`.
struct StoreLikeOperand {
  bool storesAddress = false;
  bool readsContents = false;
  bool isDestination = false;
};

/// Classifies `operand` against every value `storeLike` stores.
static StoreLikeOperand classifyStoreLikeOperand(StoreLikeOpInterface storeLike,
                                                 OpOperand &operand) {
  SmallVector<StoredValue, 2> stored;
  storeLike.getStoredValues(stored);
  StoreLikeOperand result;
  for (const StoredValue &entry : stored) {
    if (entry.source.operand == &operand) {
      using Kind = StoredSourceKind;
      // Only a pure dereference leaves the SSA value unstored.
      if (entry.source.kind == (Kind::Operand | Kind::Contents))
        result.readsContents = true;
      else
        result.storesAddress = true;
    }
    for (const StoreLocation &location : entry.locations)
      if (location.destination == &operand)
        result.isDestination = true;
  }
  return result;
}

/// The read `op` declares on `current`, for an operation that only forwards
/// or consumes the address.
static ModRefResult getDeclaredRead(Operation *op, Value current) {
  if (hasEffect<MemoryEffects::Read>(op, current))
    return ModRefResult::getRef();
  return ModRefResult::getNoModRef();
}

/// Classifies `use` of the address `current`. `tracked` is the candidate
/// `current` refers to. Returns std::nullopt if the address escapes through
/// `use`. Otherwise returns the effect of `use`'s owner on the address, which
/// is NoModRef for a use that only forwards or consumes it. Values that
/// receive the address are appended to `forwarded`.
static std::optional<ModRefResult>
classifyUse(OpOperand &use, Value tracked, Value current,
            SymbolTableCollection &symbolTables, bool followComputeRegionInputs,
            SmallVectorImpl<Value> &forwarded) {
  Operation *userOp = use.getOwner();

  // A pass-through can still declare a read of this address.
  if (collectPassThroughResults(userOp, current, forwarded))
    return getDeclaredRead(userOp, current);

  // Storing this SSA value publishes it. A write through it, or a read of its
  // contents, does not.
  if (auto storeLike = dyn_cast<StoreLikeOpInterface>(userOp)) {
    StoreLikeOperand stored = classifyStoreLikeOperand(storeLike, use);
    if (!stored.storesAddress && stored.isDestination)
      return stored.readsContents ? ModRefResult::getModAndRef()
                                  : ModRefResult::getMod();
    if (!stored.storesAddress && stored.readsContents)
      return ModRefResult::getRef();
  }
  // memref.store does not implement StoreLikeOpInterface. A store through
  // this address writes its contents; storing the address falls through.
  if (auto storeOp = dyn_cast<memref::StoreOp>(userOp))
    if (storeOp.getMemref() == current)
      return ModRefResult::getMod();
  // These composites dereference their pointer operands and do not implement
  // StoreLikeOpInterface. The write is on the destination, so the source must
  // be classified here: a write that names no particular value is an escape.
  if (auto accumulateOp = dyn_cast<ReductionAccumulateOp>(userOp))
    if (accumulateOp.getMemref() == current)
      return ModRefResult::getModAndRef();
  if (auto combineOp = dyn_cast<ReductionCombineOp>(userOp)) {
    if (combineOp.getDestMemref() == current)
      return ModRefResult::getModAndRef();
    if (combineOp.getSrcMemref() == current)
      return ModRefResult::getRef();
  }

  // A data exit or a compute or data construct consumes the address.
  if (isACCDataExitOp(userOp) || isACCConstructOp(userOp))
    return getDeclaredRead(userOp, current);

  if (followComputeRegionInputs) {
    if (isa<KernelEnvironmentOp>(userOp))
      return getDeclaredRead(userOp, current);
    if (BlockArgument arg = getACCBlockArgForOperand(use)) {
      forwarded.push_back(arg);
      return getDeclaredRead(userOp, current);
    }
  }

  // The callee cannot use `tracked` after it returns, so a later operation
  // cannot read that storage through the call.
  if (auto callLike = dyn_cast<CallLikeOpInterface>(userOp))
    if (callLike.isAddressNotCaptured(tracked, current, &symbolTables))
      return ModRefResult::getModAndRef();

  // A write this analysis cannot account for may store the address. An
  // operation that implements StoreLikeOpInterface has already named every
  // value it stores. Only this operation's own effects count: an operation
  // nested in its regions is a use of its own.
  if (hasEffect<MemoryEffects::Write>(userOp))
    return std::nullopt;

  // Releasing the storage cannot publish the address, and the memory is
  // undefined afterwards. Every effect must be a free, including effects on
  // other values and effects with no value: an operation that also reads the
  // contents observes them. The free must name this address. A result could
  // carry the address, so an operation with results escapes.
  if (userOp->getNumResults() == 0 &&
      hasSingleEffect<MemoryEffects::Free>(userOp) &&
      hasSingleEffect<MemoryEffects::Free>(userOp, current))
    return ModRefResult::getNoModRef();

  // A declared read of this address is a dereference, not a capture. A call
  // is excluded: reading through an argument does not stop the callee from
  // keeping it, and only the capture query above can accept a call. A result
  // whose type is the loaded element is the contents, not the address. Any
  // other pointer-like or mappable result is followed.
  if (!isa<CallOpInterface, CallLikeOpInterface>(userOp) &&
      hasSingleEffect<MemoryEffects::Read>(userOp, current)) {
    auto ptrTy = dyn_cast<PointerLikeType>(current.getType());
    for (Value result : userOp->getResults()) {
      if (ptrTy && result.getType() == ptrTy.getElementType())
        continue;
      if (isPointerLikeType(result.getType()) ||
          isMappableType(result.getType()))
        forwarded.push_back(result);
    }
    return ModRefResult::getRef();
  }

  return std::nullopt;
}

ACCAllocationEscapeAnalysis::ACCAllocationEscapeAnalysis(
    const SymbolTable &symTab, ArrayRef<Value> candidates,
    const SymbolUserMap *symbolUsers, bool followComputeRegionInputs) {
  SymbolTableCollection symbolTables;
  for (Value candidate : candidates) {
    if (!candidate)
      continue;

    Value root = findAllocationRoot(candidate, &symTab, symbolUsers);
    if (!root) {
      LLVM_DEBUG(llvm::dbgs()
                 << "escape-analysis: no local allocation root for "
                 << candidate << "\n");
      continue;
    }

    LLVM_DEBUG(llvm::dbgs() << "escape-analysis: analyzing allocation root "
                            << root << "\n");

    DenseMap<Operation *, ModRefResult> accessors;
    SmallVector<Value, 16> worklist;
    DenseSet<Value> visited;
    bool escaped = false;

    worklist.push_back(root);
    visited.insert(root);

    // Other address-of operations for a local-linkage global alias the same
    // storage.
    SmallVector<AddressOfGlobalOpInterface> otherAddrOfs;
    if (auto addrOfIface =
            dyn_cast_or_null<AddressOfGlobalOpInterface>(root.getDefiningOp()))
      collectOtherAddressOfs(addrOfIface, symTab, symbolUsers, otherAddrOfs);
    for (AddressOfGlobalOpInterface other : otherAddrOfs) {
      if (other->getNumResults() != 1) {
        escaped = true;
        break;
      }
      Value result = other->getResult(0);
      if (visited.insert(result).second)
        worklist.push_back(result);
    }

    // A query may name an ancestor of the operation that touches the memory.
    auto recordAccessor = [&accessors](Operation *userOp, ModRefResult effect) {
      for (Operation *op = userOp; op; op = op->getParentOp()) {
        auto [it, inserted] = accessors.try_emplace(op, effect);
        if (!inserted)
          it->second = it->second.merge(effect);
      }
    };

    SmallVector<Value, 2> forwarded;
    while (!worklist.empty() && !escaped) {
      Value current = worklist.pop_back_val();

      for (OpOperand &use : current.getUses()) {
        forwarded.clear();
        std::optional<ModRefResult> access =
            classifyUse(use, candidate, current, symbolTables,
                        followComputeRegionInputs, forwarded);
        if (!access) {
          LLVM_DEBUG(llvm::dbgs() << "escape-analysis: escaped via "
                                  << *use.getOwner() << "\n");
          escaped = true;
          break;
        }

        for (Value result : forwarded)
          if (visited.insert(result).second)
            worklist.push_back(result);

        if (!access->isNoModRef())
          recordAccessor(use.getOwner(), *access);
      }
    }

    if (!escaped) {
      LLVM_DEBUG(llvm::dbgs()
                 << "escape-analysis: non-escaping, " << accessors.size()
                 << " accessor(s) for " << candidate << "\n");
      accessorMap[candidate] = std::move(accessors);
    }
  }
}

std::optional<ModRefResult>
ACCAllocationEscapeAnalysis::getModRef(Operation *op, Value base) const {
  auto it = accessorMap.find(base);
  if (it == accessorMap.end())
    return std::nullopt;
  auto opIt = it->second.find(op);
  if (opIt == it->second.end())
    return ModRefResult::getNoModRef();
  return opIt->second;
}
} // namespace acc
} // namespace mlir
