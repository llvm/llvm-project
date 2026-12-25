//===- TosaToTensorPass.cpp - Lowering Tosa to Tensor Dialect -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This transformation pass legalizes Tosa operations to the Tensor dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/TosaToTensor/TosaToTensor.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Dialect/Tosa/Transforms/Passes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
#define GEN_PASS_DEF_TOSATOTENSORPASS
#include "mlir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace tosa;

// Returns true if the given shape operation is only used, possibly through
// other shape operations, to compute the shape of a 'tosa.reshape'. Any other
// user needs a TOSA shape operand, so its shape must not be converted.
static bool onlyComputesReshapeShape(Operation *shapeOp) {
  bool usedByReshape = false;
  SmallPtrSet<Operation *, 8> visited;
  SmallVector<Operation *> worklist = {shapeOp};
  while (!worklist.empty()) {
    for (Operation *user : worklist.pop_back_val()->getUsers()) {
      if (isa<tosa::ReshapeOp>(user)) {
        usedByReshape = true;
        continue;
      }
      if (!user->hasTrait<OpTrait::tosa::TosaShapeOperator>() ||
          isa<tosa::AssertEqualShapeOp>(user))
        return false;
      if (visited.insert(user).second)
        worklist.push_back(user);
    }
  }
  return usedByReshape;
}

namespace {
struct TosaToTensor : public impl::TosaToTensorPassBase<TosaToTensor> {
public:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    ConversionTarget target(getContext());
    target.addIllegalOp<tosa::ConcatOp>();
    target.addIllegalOp<tosa::ReshapeOp>();
    target.addIllegalOp<tosa::SliceOp>();
    target.addIllegalOp<tosa::PadOp>();
    target.addDynamicallyLegalOp<
        tosa::AddShapeOp, tosa::ConcatShapeOp, tosa::DimOp,
        tosa::DivCeilShapeOp, tosa::DivFloorShapeOp, tosa::Exp2ShapeOp,
        tosa::Log2CeilShapeOp, tosa::Log2FloorShapeOp, tosa::MaxShapeOp,
        tosa::MinShapeOp, tosa::ModShapeOp, tosa::MulShapeOp,
        tosa::SliceShapeOp, tosa::SubShapeOp>(
        [](Operation *op) { return !onlyComputesReshapeShape(op); });
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalDialect<cf::ControlFlowDialect>();
    target.addLegalDialect<tensor::TensorDialect>();

    TypeConverter converter;
    mlir::tosa::populateTosaTypeConversion(converter);
    mlir::tosa::populateTosaShapeToTensorTypeConversion(converter);

    mlir::tosa::populateTosaToTensorConversionPatterns(converter, &patterns);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace
