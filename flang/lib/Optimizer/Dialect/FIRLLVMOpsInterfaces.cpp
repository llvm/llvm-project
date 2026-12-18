//===-- FIRLLVMOpsInterfaces.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// External model of FortranObjectStoreOpInterface for llvm.intr.memmove, so
/// that FIR alias analysis can tell which values it stores. Lowering creates
/// llvm.intr.memmove to copy characters.
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FortranVariableInterface.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/DialectRegistry.h"

namespace {

/// llvm.intr.memmove stores the contents of the memory at its source into the
/// memory at its destination.
struct LLVMMemmoveModel
    : public fir::FortranObjectStoreOpInterface::ExternalModel<
          LLVMMemmoveModel, mlir::LLVM::MemmoveOp> {
  void getStoredValues(mlir::Operation *op,
                       llvm::SmallVectorImpl<fir::StoredValue> &stored) const {
    auto copy = mlir::cast<mlir::LLVM::MemmoveOp>(op);
    stored.push_back(
        {{fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
          &copy.getSrcMutable(),
          {}},
         {fir::StoreLocation{&copy.getDstMutable()}}});
  }
};

} // namespace

void fir::registerLLVMFortranObjectStoreExternalModels(
    mlir::DialectRegistry &registry) {
  registry.addExtension(
      +[](mlir::MLIRContext *ctx, mlir::LLVM::LLVMDialect *dialect) {
        mlir::LLVM::MemmoveOp::attachInterface<LLVMMemmoveModel>(*ctx);
      });
}
