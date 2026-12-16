//===- AllocationOpInterfaceImpl.cpp - Impl. of AllocationOpInterface -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/MemRef/Transforms/AllocationOpInterfaceImpl.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/AllocationOpInterface.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"

using namespace mlir;

namespace {
struct DefaultAllocationInterface
    : public bufferization::AllocationOpInterface::ExternalModel<
          DefaultAllocationInterface, memref::AllocOp> {
  static bool supportsBufferType(Type type) {
    return isa<BaseMemRefType>(type);
  }
  static std::optional<Operation *> buildDealloc(OpBuilder &builder,
                                                 Value alloc) {
    if (!isa<BaseMemRefType>(alloc.getType()))
      return std::nullopt;
    return memref::DeallocOp::create(builder, alloc.getLoc(), alloc)
        .getOperation();
  }
  /// Builds a clone of a memref as `memref.alloc` and `memref.copy` operations.
  /// In the dynamic-shape case, it also emits additional dim and constant
  /// operations to determine the shape. The allocation has the identity layout
  /// and is cast to the type of the memref. Returns std::nullopt if the buffer
  /// is not a memref or if that cast is not possible.
  static std::optional<Value> buildClone(OpBuilder &builder, Value alloc) {
    Location loc = alloc.getLoc();
    Type type = alloc.getType();
    Value clone;

    if (auto unrankedType = dyn_cast<UnrankedMemRefType>(type)) {
      // Constants
      Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
      Value one = arith::ConstantIndexOp::create(builder, loc, 1);

      // Dynamically evaluate the size and shape of the unranked memref
      Value rank = memref::RankOp::create(builder, loc, alloc);
      MemRefType allocType =
          MemRefType::get({ShapedType::kDynamic}, builder.getIndexType());
      Value shape = memref::AllocaOp::create(builder, loc, allocType, rank);

      // Create a loop to query dimension sizes, store them as a shape, and
      // compute the total size of the memref
      auto loopBody = [&](OpBuilder &builder, Location loc, Value i,
                          ValueRange args) {
        auto acc = args.front();
        auto dim = memref::DimOp::create(builder, loc, alloc, i);

        memref::StoreOp::create(builder, loc, dim, shape, i);
        acc = arith::MulIOp::create(builder, loc, acc, dim);

        scf::YieldOp::create(builder, loc, acc);
      };
      auto size = scf::ForOp::create(builder, loc, zero, rank, one,
                                     ValueRange(one), loopBody)
                      .getResult(0);

      MemRefType memrefType = MemRefType::get({ShapedType::kDynamic},
                                              unrankedType.getElementType());

      // Allocate new memref with 1D dynamic shape, then reshape into the
      // shape of the original unranked memref
      clone = memref::AllocOp::create(builder, loc, memrefType, size);
      clone =
          memref::ReshapeOp::create(builder, loc, unrankedType, clone, shape);
    } else {
      auto memrefType = dyn_cast<MemRefType>(type);
      if (!memrefType)
        return std::nullopt;
      MemRefLayoutAttrInterface layout;
      auto allocType =
          MemRefType::get(memrefType.getShape(), memrefType.getElementType(),
                          layout, memrefType.getMemorySpace());
      // Since this implementation always allocates, a memref of certain types
      // cannot be cloned.
      if (!memref::CastOp::areCastCompatible({allocType}, {memrefType}))
        return std::nullopt;

      // Build alloc + copy operations and pay attention to the shape
      // dimensions.
      SmallVector<Value, 4> dynamicOperands;
      for (int i = 0; i < memrefType.getRank(); ++i) {
        if (!memrefType.isDynamicDim(i))
          continue;
        Value dim = builder.createOrFold<memref::DimOp>(loc, alloc, i);
        dynamicOperands.push_back(dim);
      }

      // Allocate a memref with identity layout.
      clone = memref::AllocOp::create(builder, loc, allocType, dynamicOperands);
      // Cast the allocation to the specified type if needed.
      if (memrefType != allocType)
        clone = memref::CastOp::create(builder, loc, memrefType, clone);
    }

    memref::CopyOp::create(builder, loc, alloc, clone);
    return clone;
  }
  static ::mlir::HoistingKind getHoistingKind() {
    return HoistingKind::Loop | HoistingKind::Block;
  }
  static ::std::optional<::mlir::Operation *>
  buildPromotedAlloc(OpBuilder &builder, Value alloc) {
    auto allocOp = cast<memref::AllocOp>(alloc.getDefiningOp());
    memref::AllocaOp allocaOp = memref::AllocaOp::create(
        builder, allocOp.getLoc(), allocOp.getType(), allocOp.getDynamicSizes(),
        allocOp.getSymbolOperands(), allocOp.getAlignmentAttr());
    allocaOp->setDiscardableAttrs(allocOp->getDiscardableAttrDictionary());
    return allocaOp.getOperation();
  }
};

struct DefaultAutomaticAllocationHoistingInterface
    : public bufferization::AllocationOpInterface::ExternalModel<
          DefaultAutomaticAllocationHoistingInterface, memref::AllocaOp> {
  static ::mlir::HoistingKind getHoistingKind() { return HoistingKind::Loop; }
  static bool supportsBufferType(Type type) {
    return isa<BaseMemRefType>(type);
  }
};

struct DefaultReallocationInterface
    : public bufferization::AllocationOpInterface::ExternalModel<
          DefaultReallocationInterface, memref::ReallocOp> {
  static bool supportsBufferType(Type type) {
    return isa<BaseMemRefType>(type);
  }
  static std::optional<Operation *> buildDealloc(OpBuilder &builder,
                                                 Value realloc) {
    return memref::DeallocOp::create(builder, realloc.getLoc(), realloc)
        .getOperation();
  }
};
} // namespace

void mlir::memref::registerAllocationOpInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, memref::MemRefDialect *dialect) {
    memref::AllocOp::attachInterface<DefaultAllocationInterface>(*ctx);
    memref::AllocaOp::attachInterface<
        DefaultAutomaticAllocationHoistingInterface>(*ctx);
    memref::ReallocOp::attachInterface<DefaultReallocationInterface>(*ctx);
  });
}
