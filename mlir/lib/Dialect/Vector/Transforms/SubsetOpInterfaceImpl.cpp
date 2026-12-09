//===- SubsetOpInterfaceImpl.cpp - Tensor subsets -------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Vector/Transforms/SubsetOpInterfaceImpl.h"

#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SubsetOpInterface.h"

using namespace mlir;
using namespace mlir::vector;

namespace {

template <typename OpTy>
struct XferOpSubsetOpInterface
    : public SubsetOpInterface::ExternalModel<XferOpSubsetOpInterface<OpTy>,
                                              OpTy> {
  FailureOr<HyperrectangularSlice>
  getAccessedHyperrectangularSlice(Operation *op) const {
    auto xferOp = cast<OpTy>(op);
    if (xferOp.getMask() || xferOp.isMasked())
      return failure();
    Builder b(xferOp->getContext());
    SmallVector<OpFoldResult> offsets = llvm::map_to_vector(
        xferOp.getIndices(), [](Value v) -> OpFoldResult { return v; });
    SmallVector<OpFoldResult> sizes = llvm::map_to_vector(
        xferOp.getTransferChunkAccessed(),
        [&](int64_t sz) -> OpFoldResult { return b.getIndexAttr(sz); });
    return HyperrectangularSlice(offsets, sizes);
  }

  bool operatesOnEquivalentSubset(
      Operation *op, SubsetOpInterface candidate,
      llvm::function_ref<bool(Value, Value)> equivalenceFn) const {
    auto xferOp = cast<OpTy>(op);
    // A masked Xfer is not equivalent to an access of its whole slice.
    // Return false instead of asserting in the default implementation.
    if (xferOp.getMask() || xferOp.isMasked())
      return false;
    // Subset ops on equivalent subsets may be paired up and replaced with the
    // transferred vector (e.g., by loop-invariant subset hoisting). This
    // requires that each lane maps to the same element in both transfers, so
    // conservatively return false if the permutation maps differ.
    if (auto other =
            dyn_cast<VectorTransferOpInterface>(candidate.getOperation())) {
      if (xferOp.getPermutationMap() != other.getPermutationMap())
        return false;
    }
    return ::mlir::detail::defaultOperatesOnEquivalentSubset(xferOp, candidate,
                                                             equivalenceFn);
  }

  bool operatesOnDisjointSubset(
      Operation *op, SubsetOpInterface candidate,
      llvm::function_ref<bool(Value, Value)> equivalenceFn) const {
    auto xferOp = cast<OpTy>(op);
    // A masked Xfer is conservatively not provably disjoint.
    if (xferOp.getMask() || xferOp.isMasked())
      return false;
    return ::mlir::detail::defaultOperatesOnDisjointSubset(xferOp, candidate,
                                                           equivalenceFn);
  }
};

struct TransferReadOpSubsetExtractionOpInterface
    : public SubsetExtractionOpInterface::ExternalModel<
          TransferReadOpSubsetExtractionOpInterface, vector::TransferReadOp> {
  OpOperand &getSourceOperand(Operation *op) const {
    return cast<vector::TransferReadOp>(op).getBaseMutable();
  }
};

struct TransferWriteOpSubsetInsertionOpInterface
    : public SubsetInsertionOpInterface::ExternalModel<
          TransferWriteOpSubsetInsertionOpInterface, vector::TransferWriteOp> {
  OpOperand &getSourceOperand(Operation *op) const {
    return cast<vector::TransferWriteOp>(op).getValueToStoreMutable();
  }

  OpOperand &getDestinationOperand(Operation *op) const {
    return cast<vector::TransferWriteOp>(op).getBaseMutable();
  }

  Value buildSubsetExtraction(Operation *op, OpBuilder &builder,
                              Location loc) const {
    // TODO: Implement when needed.
    return Value();
  }

  SmallVector<Value>
  getValuesNeededToBuildSubsetExtraction(Operation *op) const {
    // TODO: Implement when needed.
    return {};
  }
};

} // namespace

void mlir::vector::registerSubsetOpInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, vector::VectorDialect *dialect) {
    TransferReadOp::attachInterface<XferOpSubsetOpInterface<TransferReadOp>>(
        *ctx);
    TransferReadOp::attachInterface<TransferReadOpSubsetExtractionOpInterface>(
        *ctx);
    TransferWriteOp::attachInterface<XferOpSubsetOpInterface<TransferWriteOp>>(
        *ctx);
    TransferWriteOp::attachInterface<TransferWriteOpSubsetInsertionOpInterface>(
        *ctx);
  });
}
