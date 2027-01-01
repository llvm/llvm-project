//===-- FIRMemRefOpsInterfaces.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// External models of FortranObjectViewOpInterface for memref views, so that
/// FIR alias analysis can look through them, and of
/// FortranObjectLoadOpInterface and FortranObjectStoreOpInterface for
/// memref.load and memref.store, so that it can tell which values they read
/// and store. fir-to-memref creates memref.reinterpret_cast, memref.load and
/// memref.store; canonicalization can introduce memref.cast; and alignment
/// annotations introduce memref.assume_alignment.
///
/// We assume the result of a view stays within the object of the source, as we
/// do elsewhere in FIR alias analysis.
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FortranVariableInterface.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include <optional>

namespace {

/// Must be specialized for each operation to state its view offset.
template <typename OP>
struct MemRefViewModel
    : public fir::FortranObjectViewOpInterface::ExternalModel<
          MemRefViewModel<OP>, OP> {
  mlir::Value getViewSource(mlir::Operation *op, mlir::OpResult) const {
    return mlir::cast<mlir::ViewLikeOpInterface>(op).getViewSource();
  }
  std::optional<std::int64_t> getViewOffset(mlir::Operation *op,
                                            mlir::OpResult resultView) const;
};

template <>
std::optional<std::int64_t>
MemRefViewModel<mlir::memref::AssumeAlignmentOp>::getViewOffset(
    mlir::Operation *, mlir::OpResult) const {
  // Address is the same as the source.
  return 0;
}

template <>
std::optional<std::int64_t>
MemRefViewModel<mlir::memref::CastOp>::getViewOffset(mlir::Operation *,
                                                     mlir::OpResult) const {
  // Address is the same as the source.
  return 0;
}

template <>
std::optional<std::int64_t>
MemRefViewModel<mlir::memref::ReinterpretCastOp>::getViewOffset(
    mlir::Operation *op, mlir::OpResult) const {
  auto cast = mlir::cast<mlir::memref::ReinterpretCastOp>(op);

  llvm::SmallVector<std::int64_t> strides;
  std::int64_t srcOffset;

  // Address is only the same as the source if both offsets are zero, since the
  // offset is relative to the base buffer.

  // If the source is unranked there is no static offset.
  auto srcTy = mlir::dyn_cast<mlir::MemRefType>(cast.getSource().getType());
  if (srcTy && mlir::succeeded(srcTy.getStridesAndOffset(strides, srcOffset)) &&
      srcOffset == 0) {
    // The result offset can be a constant operand.
    std::optional<std::int64_t> resOffset =
        mlir::getConstantIntValue(cast.getMixedOffsets()[0]);
    if (resOffset == 0)
      return 0;
  }

  return std::nullopt;
}

/// memref.load reads its result from the memory at its memref.
struct MemRefLoadModel
    : public fir::FortranObjectLoadOpInterface::ExternalModel<
          MemRefLoadModel, mlir::memref::LoadOp> {
  mlir::Value getLoadSource(mlir::Operation *op, mlir::OpResult) const {
    return mlir::cast<mlir::memref::LoadOp>(op).getMemref();
  }
};

/// memref.store stores its value into the memory at its memref.
struct MemRefStoreModel
    : public fir::FortranObjectStoreOpInterface::ExternalModel<
          MemRefStoreModel, mlir::memref::StoreOp> {
  void getStoredValues(mlir::Operation *op,
                       llvm::SmallVectorImpl<fir::StoredValue> &stored) const {
    auto store = mlir::cast<mlir::memref::StoreOp>(op);
    stored.push_back(
        {{fir::StoredSourceKind::Operand, &store.getValueMutable(), {}},
         {fir::StoreLocation{&store.getMemrefMutable()}}});
  }
};

} // namespace

void fir::registerMemRefFortranObjectExternalModels(
    mlir::DialectRegistry &registry) {
  registry.addExtension(
      +[](mlir::MLIRContext *ctx, mlir::memref::MemRefDialect *dialect) {
        mlir::memref::AssumeAlignmentOp::attachInterface<
            MemRefViewModel<mlir::memref::AssumeAlignmentOp>>(*ctx);
        mlir::memref::CastOp::attachInterface<
            MemRefViewModel<mlir::memref::CastOp>>(*ctx);
        mlir::memref::ReinterpretCastOp::attachInterface<
            MemRefViewModel<mlir::memref::ReinterpretCastOp>>(*ctx);
        mlir::memref::LoadOp::attachInterface<MemRefLoadModel>(*ctx);
        mlir::memref::StoreOp::attachInterface<MemRefStoreModel>(*ctx);
      });
}
