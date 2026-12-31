//===- TosaFolders.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Fold TOSA operations
//
//===----------------------------------------------------------------------===//

#include <numeric>

#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Dialect/Tosa/Transforms/Passes.h"
#include "mlir/Dialect/Tosa/Utils/ConversionUtils.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::tosa;

namespace {

template <typename RangeType>
auto transposeValues(const RangeType &data, ShapedType inputType,
                     ShapedType outputType,
                     llvm::ArrayRef<int64_t> permValues) {
  using ElementType = std::decay_t<decltype(*std::begin(data))>;

  assert(inputType.getElementType() == outputType.getElementType());

  if (inputType.getNumElements() == 0)
    return SmallVector<ElementType>{};

  auto inputShape = inputType.getShape();

  // The inverted permutation map and strides of the output are used to compute
  // the contribution of a given dimension to the destination linear index in
  // an order-independent way.
  auto outputStrides = computeStrides(outputType.getShape());
  auto invertedPermValues = invertPermutationVector(permValues);

  auto initialValue = *std::begin(data);
  SmallVector<ElementType> outputValues(inputType.getNumElements(),
                                        initialValue);

  for (const auto &it : llvm::enumerate(data)) {
    auto srcLinearIndex = it.index();

    uint64_t dstLinearIndex = 0;
    for (int64_t dim = inputShape.size() - 1; dim >= 0; --dim) {
      // Compute the index into the current dimension of the source vector.
      auto sourceIndexForDim = srcLinearIndex % inputShape[dim];
      srcLinearIndex /= inputShape[dim];

      // Add the contribution of the current dimension to the output using the
      // permutation map.
      dstLinearIndex +=
          outputStrides[invertedPermValues[dim]] * sourceIndexForDim;
    }

    outputValues[dstLinearIndex] = it.value();
  }

  return outputValues;
}

template <typename RangeType>
DenseElementsAttr transposeType(const RangeType &data, ShapedType inputType,
                                ShapedType outputType,
                                llvm::ArrayRef<int64_t> permValues) {
  using ElementType = std::decay_t<decltype(*std::begin(data))>;
  SmallVector<ElementType> outputValues =
      transposeValues(data, inputType, outputType, permValues);
  return DenseElementsAttr::get(outputType,
                                llvm::ArrayRef<ElementType>(outputValues));
}

template <typename RangeType>
DenseElementsAttr transposeRawType(const RangeType &data, ShapedType inputType,
                                   ShapedType outputType,
                                   llvm::ArrayRef<int64_t> permValues) {
  using StorageType = std::decay_t<decltype(*std::begin(data))>;
  SmallVector<StorageType> outputValues =
      transposeValues(data, inputType, outputType, permValues);
  llvm::ArrayRef<char> rawData(
      reinterpret_cast<const char *>(outputValues.data()),
      outputValues.size() * sizeof(StorageType));
  return DenseElementsAttr::getFromRawBuffer(outputType, rawData);
}

// A type specialized transposition of an ElementsAttr.
// This implementation tries to operate on the underlying data in its raw
// representation when possible to avoid allocating a large number of Attribute
// objects.
DenseElementsAttr transpose(ElementsAttr attr, ShapedType inputType,
                            ShapedType outputType,
                            llvm::ArrayRef<int64_t> permValues) {
  // Handle generic ElementsAttr
  if (auto data = attr.tryGetValues<bool>())
    return transposeType(*data, inputType, outputType, permValues);

  if (auto data = attr.tryGetValues<int8_t>())
    return transposeType(*data, inputType, outputType, permValues);

  if (auto data = attr.tryGetValues<int16_t>())
    return transposeType(*data, inputType, outputType, permValues);

  if (auto data = attr.tryGetValues<int32_t>())
    return transposeType(*data, inputType, outputType, permValues);

  if (auto data = attr.tryGetValues<int64_t>())
    return transposeType(*data, inputType, outputType, permValues);

  if (auto data = attr.tryGetValues<float>())
    return transposeType(*data, inputType, outputType, permValues);

  if (auto data = attr.tryGetValues<APFloat>())
    return transposeType(*data, inputType, outputType, permValues);

  // Handle DenseResourceElementsAttr
  if (isa<DenseResourceElementsAttr>(attr)) {
    auto elementTy = attr.getElementType();

    if (auto data = tryGetDenseResourceValues<bool>(attr);
        data && elementTy.isInteger(1))
      return transposeType(*data, inputType, outputType, permValues);

    if (auto data = tryGetDenseResourceValues<int8_t>(attr);
        data && elementTy.isInteger(8))
      return transposeType(*data, inputType, outputType, permValues);

    if (auto data = tryGetDenseResourceValues<int16_t>(attr);
        data && elementTy.isInteger(16))
      return transposeType(*data, inputType, outputType, permValues);

    if (auto data = tryGetDenseResourceValues<int32_t>(attr);
        data && elementTy.isInteger(32))
      return transposeType(*data, inputType, outputType, permValues);

    if (auto data = tryGetDenseResourceValues<int64_t>(attr);
        data && elementTy.isInteger(64))
      return transposeType(*data, inputType, outputType, permValues);

    if (auto data = tryGetDenseResourceValues<float>(attr);
        data && elementTy.isF32())
      return transposeType(*data, inputType, outputType, permValues);

    if (auto data = tryGetDenseResourceValues<uint8_t>(attr);
        data && isa<Float4E2M1FNType, Float8E4M3FNType, Float8E5M2Type,
                    Float8E8M0FNUType>(elementTy))
      return transposeRawType(*data, inputType, outputType, permValues);

    if (auto data = tryGetDenseResourceValues<uint16_t>(attr);
        data && isa<Float16Type, BFloat16Type>(elementTy))
      return transposeRawType(*data, inputType, outputType, permValues);

    if (auto data = tryGetDenseResourceValues<double>(attr);
        data && elementTy.isF64())
      return transposeType(*data, inputType, outputType, permValues);
  }

  return nullptr;
}

struct TosaFoldConstantTranspose : public OpRewritePattern<tosa::TransposeOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(tosa::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    auto outputType = cast<ShapedType>(op.getType());
    if (!outputType.hasRank() || !outputType.hasStaticShape())
      return failure();
    // TOSA supports quantized types.
    if (!outputType.getElementType().isIntOrIndexOrFloat())
      return failure();

    ElementsAttr inputValues;
    if (!matchPattern(op.getInput1(), m_Constant(&inputValues)))
      return failure();
    // Make sure the input is a constant that has a single user.
    if (!llvm::hasSingleElement(op.getInput1().getDefiningOp()->getUsers()))
      return failure();

    auto permValues = llvm::map_to_vector(
        op.getPerms(), [](const int32_t v) { return static_cast<int64_t>(v); });

    auto inputType = cast<ShapedType>(op.getInput1().getType());

    auto resultAttr = transpose(inputValues, inputType, outputType, permValues);
    if (!resultAttr) {
      return rewriter.notifyMatchFailure(
          op, "unsupported attribute or element type");
    }

    rewriter.replaceOpWithNewOp<tosa::ConstOp>(op, outputType, resultAttr);
    return success();
  }
};

struct TosaFoldConstantReciprocal : public OpRewritePattern<ReciprocalOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(ReciprocalOp recip,
                                PatternRewriter &rewriter) const override {
    auto input = recip.getInput1();
    auto constant = input.getDefiningOp<ConstOp>();
    if (!constant || !isa<FloatType>(input.getType().getElementType()))
      return rewriter.notifyMatchFailure(
          recip, "expected a floating-point TOSA constant");

    if (input.getType() != recip.getType())
      return rewriter.notifyMatchFailure(
          recip, "input tensor and reciprocal output have different type");

    auto values = dyn_cast<DenseElementsAttr>(constant.getValues());
    if (!values) {
      auto resource = dyn_cast<DenseResourceElementsAttr>(constant.getValues());
      if (!resource)
        return rewriter.notifyMatchFailure(recip,
                                           "unsupported constant storage");
      if (!resource.getType().hasStaticShape())
        return rewriter.notifyMatchFailure(
            recip, "resource tensor must have a static shape");
      auto *blob = resource.getRawHandle().getBlob();
      if (!blob || !DenseElementsAttr::isValidRawBuffer(resource.getType(),
                                                        blob->getData()))
        return rewriter.notifyMatchFailure(recip, "unavailable resource data");
      values = DenseElementsAttr::getFromRawBuffer(resource.getType(),
                                                   blob->getData());
    }

    // Shared inputs remain live after folding, so only fold non-splats when
    // the input has a single use to avoid increasing constant memory.
    if (!input.hasOneUse() && !values.isSplat())
      return rewriter.notifyMatchFailure(
          recip, "folding a shared non-splat constant is disabled");

    SmallVector<APFloat> result;
    if (values.isSplat()) {
      result.push_back(
          ReciprocalOp::calcOneElement(values.getSplatValue<APFloat>()));
    } else {
      result.reserve(values.getNumElements());
      for (const APFloat &value : values.getValues<APFloat>())
        result.push_back(ReciprocalOp::calcOneElement(value));
    }
    auto folded = DenseElementsAttr::get(values.getType(), result);
    rewriter.replaceOpWithNewOp<ConstOp>(recip, recip.getType(), folded);
    return success();
  }
};

/// Getting the axes position of the element which is located
/// in the tensor at the counter index

llvm::SmallVector<int64_t>
getPositionFromIndex(int64_t index, llvm::ArrayRef<int64_t> tensorShape) {
  int64_t remaining = index;
  llvm::SmallVector<int64_t> position(tensorShape.size(), 0);
  for (int64_t i = tensorShape.size() - 1; i >= 0; --i) {
    position[i] = remaining % tensorShape[i];
    remaining /= tensorShape[i];
  }
  return position;
}

/// Getting the index of the element which is located at the
/// axes position in the tensor

int64_t getIndexFromPosition(llvm::ArrayRef<int64_t> position,
                             llvm::ArrayRef<int64_t> tensorShape) {
  int64_t index = 0;
  int64_t multiplierTmp = 1;
  for (int64_t i = position.size() - 1; i >= 0; --i) {
    index += position[i] * multiplierTmp;
    multiplierTmp *= tensorShape[i];
  }
  return index;
}

template <typename OperationType>
llvm::APInt calculateReducedValue(const mlir::ElementsAttr &oldTensorAttr,
                                  llvm::ArrayRef<int64_t> oldShape,
                                  int64_t reductionAxis,
                                  int64_t reductionIndex) {

  llvm::SmallVector<int64_t> newShape(oldShape);
  newShape[reductionAxis] = 1;
  /// Let's calculate the position of the index
  llvm::SmallVector<int64_t> position =
      getPositionFromIndex(reductionIndex, newShape);
  auto oldTensor = oldTensorAttr.getValues<llvm::APInt>();
  /// Starting from the first positon along the reduction axis
  position[reductionAxis] = 0;
  int64_t indexAtOldTensor = getIndexFromPosition(position, oldShape);
  llvm::APInt reducedValue = oldTensor[indexAtOldTensor];

  for (int64_t reductionAxisVal = 1; reductionAxisVal < oldShape[reductionAxis];
       ++reductionAxisVal) {

    int64_t stride = llvm::product_of(oldShape.drop_front(reductionAxis + 1));
    int64_t index = indexAtOldTensor + stride * reductionAxisVal;
    reducedValue =
        OperationType::calcOneElement(reducedValue, oldTensor[index]);
  }
  return reducedValue;
}

template <typename OperationType>
struct ReduceConstantOptimization : public OpRewritePattern<OperationType> {

  ReduceConstantOptimization(MLIRContext *context,
                             bool aggressiveReduceConstant)
      : OpRewritePattern<OperationType>(context),
        aggressiveReduceConstant(aggressiveReduceConstant) {}

  using OpRewritePattern<OperationType>::OpRewritePattern;

  LogicalResult matchAndRewrite(OperationType op,
                                PatternRewriter &rewriter) const override {
    Value inputOp = op.getInput();
    auto constOp = inputOp.getDefiningOp<tosa::ConstOp>();

    if (!constOp)
      return rewriter.notifyMatchFailure(
          op, "reduce input must be const operation");

    if (!inputOp.hasOneUse() && !this->aggressiveReduceConstant)
      return rewriter.notifyMatchFailure(
          op, "input operation has more than one user");

    auto resultType = cast<ShapedType>(op.getOutput().getType());

    if (!resultType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "result type shape is not static");

    auto reductionAxis = op.getAxis();
    const auto denseElementsAttr = constOp.getValues();
    const auto shapedOldElementsValues =
        cast<ShapedType>(denseElementsAttr.getType());

    if (!llvm::isa<IntegerType>(shapedOldElementsValues.getElementType()))
      return rewriter.notifyMatchFailure(
          op, "reduce input currently supported with integer type");

    auto oldShape = shapedOldElementsValues.getShape();
    auto newShape = resultType.getShape();

    int64_t newNumOfElements = llvm::product_of(newShape);
    llvm::SmallVector<APInt> newReducedTensor(newNumOfElements);

    for (int64_t reductionIndex = 0; reductionIndex < newNumOfElements;
         ++reductionIndex) {

      /// Let's reduce all the elements along this reduction axis
      newReducedTensor[reductionIndex] = calculateReducedValue<OperationType>(
          denseElementsAttr, oldShape, reductionAxis, reductionIndex);
    }

    auto rankedTensorType = cast<RankedTensorType>(resultType);
    auto denseAttr =
        mlir::DenseElementsAttr::get(rankedTensorType, newReducedTensor);
    rewriter.replaceOpWithNewOp<tosa::ConstOp>(op, rankedTensorType, denseAttr);
    return success();
  }
  const bool aggressiveReduceConstant;
};

} // namespace

void mlir::tosa::populateTosaConstantReduction(MLIRContext *ctx,
                                               RewritePatternSet &patterns,
                                               bool aggressiveReduceConstant) {
  patterns.add<ReduceConstantOptimization<ReduceAllOp>>(
      ctx, aggressiveReduceConstant);
  patterns.add<ReduceConstantOptimization<ReduceAnyOp>>(
      ctx, aggressiveReduceConstant);
  patterns.add<ReduceConstantOptimization<ReduceMaxOp>>(
      ctx, aggressiveReduceConstant);
  patterns.add<ReduceConstantOptimization<ReduceMinOp>>(
      ctx, aggressiveReduceConstant);
  patterns.add<ReduceConstantOptimization<ReduceProductOp>>(
      ctx, aggressiveReduceConstant);
  patterns.add<ReduceConstantOptimization<ReduceSumOp>>(
      ctx, aggressiveReduceConstant);
}

void mlir::tosa::populateTosaFoldConstantTransposePatterns(
    MLIRContext *ctx, RewritePatternSet &patterns) {
  patterns.add<TosaFoldConstantTranspose>(ctx);
}

void mlir::tosa::populateTosaFoldConstantReciprocalPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns) {
  patterns.add<TosaFoldConstantReciprocal>(ctx);
}
