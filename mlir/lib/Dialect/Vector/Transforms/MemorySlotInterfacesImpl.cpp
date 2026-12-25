//===- MemorySlotInterfacesImpl.cpp - Mem2Reg for Vector ops --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements memory slot interface models for `vector.load`,
// `vector.store`, `vector.transfer_read`, `vector.transfer_write`, and
// `vector.mask`. They implement `PromotableMemOpInterface` so Mem2Reg can
// replace vector accesses with uses and definitions of a vector SSA value.
// The models for `memref.copy` and `memref.subview` live in the MemRef dialect.
//
// A read uses the slot's current value or extracts a constant-offset sub-vector
// from the slot vector; a write defines its next value.
// Static subviews use a vector matching the subview's shape: reads extract that
// sub-vector from the parent, and writes insert it back into the parent.
// Supported transfers through dynamic subviews use a vector type matching the
// whole static parent, and the subview's slot holds that whole vector. Writes
// preserve the previous value of lanes outside the runtime extent. Transfers
// must be in-bounds, so lanes past the extent are expected to be masked off.
// `arith.select` implements masking by a transfer's mask operand.
//
// Plain loads and stores require whole-slot accesses at zero indices. Dynamic
// subviews are not supported for these operations.
//
// `vector.mask` owns its wrapped transfer's blocking use and is promoted as a
// whole. Its region cannot accept extra operations, so `arith.select` is built
// outside it.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Vector/Transforms/MemorySlotInterfacesImpl.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/MemorySlotInterfaces.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::vector;

//===----------------------------------------------------------------------===//
//  Utilities
//===----------------------------------------------------------------------===//

/// Checks that the sole blocking use is the slot's base, the vector type
/// matches the slot value type, and all access indices are constant zero.
/// The allocation or alias model determines the slot value type; matching it
/// alone does not guarantee an in-bounds access through a dynamic subview.
template <typename VectorAccessOpTy>
static bool
isWholeSlotAccessAtZero(VectorAccessOpTy op, const MemorySlot &slot,
                        const SmallPtrSetImpl<OpOperand *> &blockingUses) {
  if (blockingUses.size() != 1 || (*blockingUses.begin())->get() != slot.ptr ||
      op.getBase() != slot.ptr || op.getVectorType() != slot.valueType)
    return false;

  for (Value index : op.getIndices()) {
    std::optional<int64_t> constIndex = getConstantIntValue(index);
    if (!constIndex || *constIndex != 0)
      return false;
  }
  return true;
}

/// Load/store accesses must cover the slot from its origin with an exactly
/// matching vector type. Dynamic subviews are not supported.
template <typename LoadStoreOpTy>
static bool
isPromotableLoadStore(LoadStoreOpTy op, const MemorySlot &slot,
                      const SmallPtrSetImpl<OpOperand *> &blockingUses) {
  if (!isWholeSlotAccessAtZero(op, slot, blockingUses))
    return false;

  // A dynamic subview's slot holds the whole parent vector, which may be
  // larger than the view. Matching that type does not prove a whole-view
  // access, and plain loads/stores do not have transfer padding/mask semantics.
  auto subView = slot.ptr.getDefiningOp<memref::SubViewOp>();
  return !subView || subView.getType().hasStaticShape();
}

/// Return whether the transfer's only blocking use is its memref slot base.
static bool
isTransferSlotAccess(VectorTransferOpInterface xferOp, const MemorySlot &slot,
                     const SmallPtrSetImpl<OpOperand *> &blockingUses) {
  return blockingUses.size() == 1 &&
         (*blockingUses.begin())->get() == slot.ptr &&
         xferOp.getBase() == slot.ptr;
}

/// Return constant offsets for a slice contained in the slot vector. Requires:
/// - Fixed-size vectors of equal rank and element type.
/// - Constant nonnegative indices.
/// - Matching memref/slot shapes, or a zero-offset, unit-stride, same-rank
///   dynamic subview of a static parent.
///
/// Static memref shapes prove bounds even without `in_bounds`; dynamic subview
/// reads must explicitly guarantee that every dimension is in-bounds.
/// The caller checks slot access and the identity permutation map.
static FailureOr<SmallVector<int64_t>>
getPromotableReadSliceOffsets(TransferReadOp readOp, const MemorySlot &slot) {
  auto slotType = dyn_cast<VectorType>(slot.valueType);
  VectorType readType = readOp.getVectorType();
  if (!slotType || slotType.isScalable() || readType.isScalable() ||
      readType.getRank() != slotType.getRank() ||
      readType.getElementType() != slotType.getElementType())
    return failure();

  // Dynamic subview bounds cannot be inferred from the parent slot's shape.
  if (readOp.hasOutOfBoundsDim() &&
      !cast<MemRefType>(slot.ptr.getType()).hasStaticShape())
    return failure();

  SmallVector<int64_t> offsets;
  for (auto [index, size, extent] : llvm::zip_equal(
           readOp.getIndices(), readType.getShape(), slotType.getShape())) {
    auto offset = getConstantIntValue(index);
    // Subtract first to avoid overflowing offset + size in the bounds check.
    if (!offset || *offset < 0 || size > extent || *offset > extent - size)
      return failure();
    offsets.push_back(*offset);
  }
  return offsets;
}

/// Returns whether `xferOp` can be promoted to use or define `slot`'s vector
/// value. The transfer must access the slot pointer with an identity map.
/// Reads may extract a supported sub-vector; writes require the whole slot
/// vector at zero. Bounds are inferred from matching static shapes; other
/// whole-buffer transfers require explicit in-bounds guarantees for promotion.
///
/// More general transfers may be supportable, but their value depends on
/// motivating use cases, implementation complexity, and generated code quality.
static bool
isPromotableTransfer(VectorTransferOpInterface xferOp, const MemorySlot &slot,
                     const SmallPtrSetImpl<OpOperand *> &blockingUses) {
  if (!isTransferSlotAccess(xferOp, slot, blockingUses) ||
      !xferOp.getPermutationMap().isIdentity())
    return false;

  // Only reads can use a vector type different from the whole slot.
  if (xferOp.getVectorType() != slot.valueType) {
    auto readOp = dyn_cast<TransferReadOp>(xferOp.getOperation());
    return readOp && succeeded(getPromotableReadSliceOffsets(readOp, slot));
  }

  // Access must start at the buffer origin in every dimension.
  for (Value index : xferOp.getIndices()) {
    std::optional<int64_t> constIndex = getConstantIntValue(index);
    if (!constIndex || *constIndex != 0)
      return false;
  }

  // A fixed-size whole-buffer transfer at zero is statically in bounds.
  auto memrefType = cast<MemRefType>(slot.ptr.getType());
  VectorType vectorType = xferOp.getVectorType();
  if (!vectorType.isScalable() && memrefType.hasStaticShape() &&
      memrefType.getShape() == vectorType.getShape())
    return true;

  return !xferOp.hasOutOfBoundsDim();
}

//===----------------------------------------------------------------------===//
//  PromotableMemOpInterface models
//===----------------------------------------------------------------------===//

namespace {
/// `PromotableMemOpInterface` model for `vector.load`.
struct LoadOpMemOpModel
    : public PromotableMemOpInterface::ExternalModel<LoadOpMemOpModel,
                                                     vector::LoadOp> {
  bool loadsFrom(Operation *op, const MemorySlot &slot) const {
    return cast<vector::LoadOp>(op).getBase() == slot.ptr;
  }

  bool storesTo(Operation *op, const MemorySlot &slot) const { return false; }

  Value getStored(Operation *op, const MemorySlot &slot, OpBuilder &builder,
                  Value reachingDef, const DataLayout &dataLayout) const {
    llvm_unreachable("getStored should not be called on LoadOp");
  }

  bool canUsesBeRemoved(Operation *op, const MemorySlot &slot,
                        const SmallPtrSetImpl<OpOperand *> &blockingUses,
                        SmallVectorImpl<OpOperand *> &newBlockingUses,
                        const DataLayout &dataLayout) const {
    return isPromotableLoadStore(cast<vector::LoadOp>(op), slot, blockingUses);
  }

  DeletionKind
  removeBlockingUses(Operation *op, const MemorySlot &slot,
                     const SmallPtrSetImpl<OpOperand *> &blockingUses,
                     OpBuilder &builder, Value reachingDefinition,
                     const DataLayout &dataLayout) const {
    cast<vector::LoadOp>(op).getResult().replaceAllUsesWith(reachingDefinition);
    return DeletionKind::Delete;
  }
};

/// `PromotableMemOpInterface` model for `vector.store`.
struct StoreOpMemOpModel
    : public PromotableMemOpInterface::ExternalModel<StoreOpMemOpModel,
                                                     vector::StoreOp> {
  bool loadsFrom(Operation *op, const MemorySlot &slot) const { return false; }

  bool storesTo(Operation *op, const MemorySlot &slot) const {
    return cast<vector::StoreOp>(op).getBase() == slot.ptr;
  }

  Value getStored(Operation *op, const MemorySlot &slot, OpBuilder &builder,
                  Value reachingDef, const DataLayout &dataLayout) const {
    return cast<vector::StoreOp>(op).getValueToStore();
  }

  bool canUsesBeRemoved(Operation *op, const MemorySlot &slot,
                        const SmallPtrSetImpl<OpOperand *> &blockingUses,
                        SmallVectorImpl<OpOperand *> &newBlockingUses,
                        const DataLayout &dataLayout) const {
    return isPromotableLoadStore(cast<vector::StoreOp>(op), slot, blockingUses);
  }

  DeletionKind
  removeBlockingUses(Operation *op, const MemorySlot &slot,
                     const SmallPtrSetImpl<OpOperand *> &blockingUses,
                     OpBuilder &builder, Value reachingDefinition,
                     const DataLayout &dataLayout) const {
    return DeletionKind::Delete;
  }
};

/// `PromotableMemOpInterface` model for `vector.transfer_read`.
struct TransferReadOpMemOpModel
    : public PromotableMemOpInterface::ExternalModel<TransferReadOpMemOpModel,
                                                     vector::TransferReadOp> {
  bool loadsFrom(Operation *op, const MemorySlot &slot) const {
    return cast<vector::TransferReadOp>(op).getBase() == slot.ptr;
  }

  bool storesTo(Operation *op, const MemorySlot &slot) const { return false; }

  Value getStored(Operation *op, const MemorySlot &slot, OpBuilder &builder,
                  Value reachingDef, const DataLayout &dataLayout) const {
    llvm_unreachable("getStored should not be called on TransferReadOp");
  }

  bool canUsesBeRemoved(Operation *op, const MemorySlot &slot,
                        const SmallPtrSetImpl<OpOperand *> &blockingUses,
                        SmallVectorImpl<OpOperand *> &newBlockingUses,
                        const DataLayout &dataLayout) const {
    return isPromotableTransfer(cast<VectorTransferOpInterface>(op), slot,
                                blockingUses);
  }

  // Replace the read with the reaching definition, selecting padding for lanes
  // disabled by the transfer's mask.
  DeletionKind
  removeBlockingUses(Operation *op, const MemorySlot &slot,
                     const SmallPtrSetImpl<OpOperand *> &blockingUses,
                     OpBuilder &builder, Value reachingDefinition,
                     const DataLayout &dataLayout) const {
    auto readOp = cast<vector::TransferReadOp>(op);
    Location loc = op->getLoc();
    Value result = reachingDefinition;
    if (readOp.getVectorType() != slot.valueType) {
      auto offsets = getPromotableReadSliceOffsets(readOp, slot);
      assert(succeeded(offsets) && "expected a promotable read slice");
      SmallVector<int64_t> strides(offsets->size(), 1);
      result = vector::ExtractStridedSliceOp::create(
          builder, loc, result, *offsets, readOp.getVectorType().getShape(),
          strides);
    }
    if (Value mask = readOp.getMask()) {
      Value padSplat = vector::BroadcastOp::create(
          builder, loc, readOp.getVectorType(), readOp.getPadding());
      result = arith::SelectOp::create(builder, loc, mask, result, padSplat);
    }
    readOp.getResult().replaceAllUsesWith(result);
    return DeletionKind::Delete;
  }
};

/// `PromotableMemOpInterface` model for `vector.transfer_write`.
struct TransferWriteOpMemOpModel
    : public PromotableMemOpInterface::ExternalModel<TransferWriteOpMemOpModel,
                                                     vector::TransferWriteOp> {
  bool loadsFrom(Operation *op, const MemorySlot &slot) const { return false; }

  bool storesTo(Operation *op, const MemorySlot &slot) const {
    return cast<vector::TransferWriteOp>(op).getBase() == slot.ptr;
  }

  // The stored value is the transfer's vector, with inactive lanes preserved
  // from the reaching definition when the transfer has a mask.
  Value getStored(Operation *op, const MemorySlot &slot, OpBuilder &builder,
                  Value reachingDef, const DataLayout &dataLayout) const {
    auto writeOp = cast<vector::TransferWriteOp>(op);
    Value stored = writeOp.getValueToStore();
    // PromotableAliaserInterface::projectAliasValueToSlotValue separately
    // preserves parent lanes outside a dynamic subview's extent.
    if (Value mask = writeOp.getMask())
      stored = arith::SelectOp::create(builder, op->getLoc(), mask, stored,
                                       reachingDef);
    return stored;
  }

  bool canUsesBeRemoved(Operation *op, const MemorySlot &slot,
                        const SmallPtrSetImpl<OpOperand *> &blockingUses,
                        SmallVectorImpl<OpOperand *> &newBlockingUses,
                        const DataLayout &dataLayout) const {
    return isPromotableTransfer(cast<VectorTransferOpInterface>(op), slot,
                                blockingUses);
  }

  // `getStored` already provided the value for later uses, so the write can
  // simply be erased.
  DeletionKind
  removeBlockingUses(Operation *op, const MemorySlot &slot,
                     const SmallPtrSetImpl<OpOperand *> &blockingUses,
                     OpBuilder &builder, Value reachingDefinition,
                     const DataLayout &dataLayout) const {
    return DeletionKind::Delete;
  }
};

/// Returns the operation wrapped by the `vector.mask` `op`.
PromotableMemOpInterface getWrappedMemOp(Operation *op) {
  Operation *maskableOp = cast<vector::MaskOp>(op).getMaskableOp();
  if (!maskableOp)
    return {};
  if (!isa<vector::TransferReadOp, vector::TransferWriteOp>(maskableOp))
    return {};
  return cast<PromotableMemOpInterface>(maskableOp);
}

/// `PromotableMemOpInterface` model for `vector.mask` wrapping a promotable
/// memory operation. `vector.mask` owns the wrapped operation's slot use,
/// delegates promotion to it, and applies its mask to the result.
struct MaskOpMemOpModel
    : public PromotableMemOpInterface::ExternalModel<MaskOpMemOpModel,
                                                     vector::MaskOp> {
  bool ownsWrappedBlockingUses(Operation *op) const {
    return static_cast<bool>(getWrappedMemOp(op));
  }

  bool loadsFrom(Operation *op, const MemorySlot &slot) const {
    PromotableMemOpInterface memOp = getWrappedMemOp(op);
    return memOp && memOp.loadsFrom(slot);
  }

  bool storesTo(Operation *op, const MemorySlot &slot) const {
    PromotableMemOpInterface memOp = getWrappedMemOp(op);
    return memOp && memOp.storesTo(slot);
  }

  Value getStored(Operation *op, const MemorySlot &slot, OpBuilder &builder,
                  Value reachingDef, const DataLayout &dataLayout) const {
    Value stored =
        getWrappedMemOp(op).getStored(slot, builder, reachingDef, dataLayout);
    return arith::SelectOp::create(builder, op->getLoc(),
                                   cast<vector::MaskOp>(op).getMask(), stored,
                                   reachingDef);
  }

  bool canUsesBeRemoved(Operation *op, const MemorySlot &slot,
                        const SmallPtrSetImpl<OpOperand *> &blockingUses,
                        SmallVectorImpl<OpOperand *> &newBlockingUses,
                        const DataLayout &dataLayout) const {
    PromotableMemOpInterface memOp = getWrappedMemOp(op);
    // Transfers with their own mask operand are unsupported.
    if (!memOp || cast<VectorTransferOpInterface>(*memOp).getMask())
      return false;
    return memOp.canUsesBeRemoved(slot, blockingUses, newBlockingUses,
                                  dataLayout);
  }

  // Let the wrapped memory op promote itself, then apply the wrapper's mask to
  // the value it now yields.
  DeletionKind
  removeBlockingUses(Operation *op, const MemorySlot &slot,
                     const SmallPtrSetImpl<OpOperand *> &blockingUses,
                     OpBuilder &builder, Value reachingDefinition,
                     const DataLayout &dataLayout) const {
    auto maskOp = cast<vector::MaskOp>(op);
    PromotableMemOpInterface memOp = getWrappedMemOp(op);
    memOp.removeBlockingUses(slot, blockingUses, builder, reachingDefinition,
                             dataLayout);
    auto readOp = dyn_cast<vector::TransferReadOp>(*memOp);
    if (!readOp)
      return DeletionKind::Delete;

    Location loc = op->getLoc();
    Value enabled = maskOp.getMaskBlock()->getTerminator()->getOperand(0);
    Value disabled =
        maskOp.hasPassthru()
            ? maskOp.getPassthru()
            : vector::BroadcastOp::create(builder, loc, readOp.getVectorType(),
                                          readOp.getPadding());
    Value result = arith::SelectOp::create(builder, loc, maskOp.getMask(),
                                           enabled, disabled);
    maskOp->getResult(0).replaceAllUsesWith(result);
    return DeletionKind::Delete;
  }
};
} // namespace

//===----------------------------------------------------------------------===//
//  Register external models
//===----------------------------------------------------------------------===//

void mlir::vector::registerMemorySlotInterfacesExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, vector::VectorDialect *dialect) {
    LoadOp::attachInterface<LoadOpMemOpModel>(*ctx);
    StoreOp::attachInterface<StoreOpMemOpModel>(*ctx);
    TransferReadOp::attachInterface<TransferReadOpMemOpModel>(*ctx);
    TransferWriteOp::attachInterface<TransferWriteOpMemOpModel>(*ctx);
    MaskOp::attachInterface<MaskOpMemOpModel>(*ctx);
  });
}
