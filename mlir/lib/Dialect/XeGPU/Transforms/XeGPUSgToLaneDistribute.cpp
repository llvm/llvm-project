//===- XeGPUSgToLaneDistribute.cpp - XeGPU SG to Lane Pass ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Dialect/XeGPU/Transforms/Passes.h"
#include "mlir/Dialect/XeGPU/Transforms/Transforms.h"
#include "mlir/Dialect/XeGPU/Transforms/XeGPULayoutImpl.h"
#include "mlir/Dialect/XeGPU/Utils/XeGPUUtils.h"
#include "mlir/Dialect/XeGPU/uArch/uArchCommon.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>

#define GEN_PASS_DEF_XEGPUSGTOLANEDISTRIBUTE
#include "mlir/Dialect/XeGPU/Transforms/Passes.h.inc"

using namespace mlir;

#define DEBUG_TYPE "xegpu-sg-to-lane-distribute"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")

namespace {

/// Casts the given vector value `v` to the expected vector type `expectedTy`.
static Value castValueTo(ConversionPatternRewriter &rewriter,
                         TypedValue<VectorType> v, VectorType expectedTy) {
  // If the type matches, simply return the value itself.
  if (v.getType() == expectedTy)
    return v;
  // If only shape differs, use shape cast.
  if (isa<VectorType>(v.getType()) &&
      v.getType().getNumElements() == expectedTy.getNumElements())
    return vector::ShapeCastOp::create(rewriter, v.getLoc(), expectedTy, v);

  // Else create an unrealized cast.
  auto newOp = UnrealizedConversionCastOp::create(rewriter, v.getLoc(),
                                                  expectedTy, ValueRange{v});
  return newOp.getResult(0);
}

/// A vector::MultiDimReductionOp at subgroup level in expected form if, it has
/// exactly 1 reduction dimension, it had valid result layout attribute, and
/// result type can be distributed to lanes using the layout.
static bool isValidSubgroupMultiReductionOp(vector::MultiDimReductionOp op) {
  auto resLayout = xegpu::getTemporaryLayout(op->getOpResult(0));
  // If no layout, not valid.
  if (!resLayout || !resLayout.isForSubgroup())
    return false;
  // Scalar result (e.g., vector<32xf32> to f32) is valid.
  if (op.getType().isIntOrFloat())
    return op.getReductionDims().size() == 1;
  VectorType resTy = dyn_cast<VectorType>(op.getType());
  if (!resTy)
    return false;
  // Compute the distributed result vector type based on the layout.
  FailureOr<VectorType> resDistTypeOrFailure =
      getDistVecTypeBasedOnLaneLayout(resLayout, resTy);
  if (failed(resDistTypeOrFailure))
    return false;
  return op.getReductionDims().size() == 1;
}

/// A vector::MultiDimReductionOp reduces lane-locally when no data is combined
/// across lanes, which holds exactly when the source's lane_layout along the
/// reduction dimension is 1: every reduced element then lives in one lane.
static bool isReductionLaneLocal(vector::MultiDimReductionOp op) {
  // Must be valid MultiDimReductionOp.
  assert(isValidSubgroupMultiReductionOp(op) && "Expecting a valid subgroup "
                                                "MultiDimReductionOp");
  auto srcLayout = xegpu::getTemporaryLayout(op->getOpOperand(0));
  ArrayRef<int64_t> reductionDims = op.getReductionDims();
  assert(reductionDims.size() == 1 &&
         "Expecting single reduction dimension for subgroup multi "
         "reduction op");
  int64_t reductionDim = reductionDims[0];
  SmallVector<int64_t> srcLaneLayout = srcLayout.getEffectiveLaneLayoutAsInt();
  assert(reductionDim < static_cast<int64_t>(srcLaneLayout.size()) &&
         "Expecting a source lane_layout covering the reduction dimension");
  return srcLaneLayout[reductionDim] == 1;
}

/// Given a vector type and its distributed vector type, return the list of
/// dimensions that are distributed.
static SmallVector<int64_t> getDistributedDims(VectorType originalType,
                                               VectorType distributedType) {
  assert(originalType.getRank() == distributedType.getRank() &&
         "original and distributed vector types must have the same rank");
  SmallVector<int64_t> distributedDims;
  for (int64_t i = 0; i < originalType.getRank(); ++i) {
    if (distributedType.getDimSize(i) != originalType.getDimSize(i))
      distributedDims.push_back(i);
  }
  return distributedDims;
}

/// Distributes a subgroup-level CreateNdDesc op to lane-level CreateNdDesc
/// op. This simply drops the layout attribute from the tensor descriptor type.
struct SgToLaneCreateNdDesc
    : public OpConversionPattern<xegpu::CreateNdDescOp> {
  using OpConversionPattern<xegpu::CreateNdDescOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::CreateNdDescOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::TensorDescType resultType = op.getType();
    // If no layout, nothing to do.
    if (!resultType.getLayout())
      return failure();

    auto newOp = xegpu::CreateNdDescOp::create(
        rewriter, op.getLoc(), TypeRange{resultType.dropLayouts()},
        op.getOperands(), op.getProperties(),
        op->getDiscardableAttrDictionary().getValue());
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

/// Distributes a subgroup-level LoadNd op to lane-level LoadNd op. Output
/// of lane-level LoadNd op is 1D. ShapeCast is added to restore the
/// original rank.
struct SgToLaneLoadNd : public OpConversionPattern<xegpu::LoadNdOp> {
  using OpConversionPattern<xegpu::LoadNdOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::LoadNdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr layout = op.getAnchorLayout();
    // If no layout, nothing to do.
    if (!layout)
      return failure();
    // Check if the layout attached to the tensor descriptor is same as the
    // anchor layout. Otherwise, this is a conflict.
    if (op.getTensorDescType().getLayout() != layout)
      return rewriter.notifyMatchFailure(
          op, "conflicting layout attributes on tensor descriptor and anchor");
    const auto *uArch =
        xegpu::uArch::getUArch(xegpu::getChipStr(op).value_or(""));
    if (!uArch)
      return rewriter.notifyMatchFailure(
          op, "xegpu::LoadNdOp require target attribute attached to "
              "determine transpose "
              "requirement");
    auto supportedLaneResultTyOrFailure =
        xegpu::getDistributedVectorType(op.getTensorDescType());
    auto expectedLaneResultTyOrFailure =
        xegpu::getDistVecTypeBasedOnLaneLayout(layout, op.getType());
    if (failed(supportedLaneResultTyOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute the lane vector type for LoadNdOp");
    if (failed(expectedLaneResultTyOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute expected lane vector type from lane layout");
    auto newOp = xegpu::LoadNdOp::create(
        rewriter, op.getLoc(), supportedLaneResultTyOrFailure.value(),
        adaptor.getTensorDesc(), op.getMixedOffsets(), op.getPackedAttr(),
        op.getTransposeAttr(), op.getL1HintAttr(), op.getL2HintAttr(),
        op.getL3HintAttr(), /**layout**/ nullptr);
    // Set the packed attribute if the layout requires it.
    newOp.setPacked(xegpu::requirePacked(cast<xegpu::LayoutAttr>(layout)));
    // Set the transpose attribute if the layout requires it.
    if (xegpu::requireTranspose(cast<xegpu::LayoutAttr>(layout), uArch))
      newOp.setTranspose(DenseI64ArrayAttr::get(rewriter.getContext(), {1, 0}));
    rewriter.replaceOp(op, castValueTo(rewriter, newOp.getResult(),
                                       expectedLaneResultTyOrFailure.value()));
    return success();
  }
};

/// Distributes a subgroup-level StoreNd op to lane-level StoreNd op. Stored
/// value in lane-level StoreNd op is 1D. ShapeCast is added to cast the
/// incoming value to 1D.
struct SgToLaneStoreNd : public OpConversionPattern<xegpu::StoreNdOp> {
  using OpConversionPattern<xegpu::StoreNdOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::StoreNdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr layout = op.getAnchorLayout();
    // If no layout, nothing to do.
    if (!layout)
      return failure();
    // Check if the layout attached to the tensor descriptor and value layout is
    // same as the anchor layout. Otherwise, this is a conflict.
    if (op.getTensorDescType().getLayout() != layout)
      return rewriter.notifyMatchFailure(
          op, "conflicting layout attributes on tensor descriptor and anchor");
    auto valueLayout = xegpu::getDistributeLayoutAttr(op->getOpOperand(0));
    if (valueLayout != layout)
      return rewriter.notifyMatchFailure(
          op, "conflicting layout attributes on value and anchor");
    auto supportedLaneValueTyOrFailure =
        xegpu::getDistributedVectorType(op.getTensorDescType());
    if (failed(supportedLaneValueTyOrFailure))
      return rewriter.notifyMatchFailure(
          op,
          "unable to compute lane vector type for StoreNdOp value from tensor "
          "descriptor");

    xegpu::StoreNdOp::create(
        rewriter, op.getLoc(),
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getValue()),
                    supportedLaneValueTyOrFailure.value()),
        adaptor.getTensorDesc(), op.getMixedOffsets(), op.getL1HintAttr(),
        op.getL2HintAttr(), op.getL3HintAttr(), /**layout**/ nullptr);
    rewriter.eraseOp(op);
    return success();
  }
};

/// Distributes a subgroup-level Dpas op to lane-level Dpas op. All inpputs
/// and output of lane-level Dpas op are 1D. Necessary casts are added to
/// convert the inputs and output to/from 1D.
struct SgToLaneDpas : public OpConversionPattern<xegpu::DpasOp> {
  using OpConversionPattern<xegpu::DpasOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::DpasOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Check if the op has A, B and CD layouts attached.
    auto layoutA = cast<xegpu::LayoutAttr>(op.getLayoutAAttr());
    auto layoutB = cast<xegpu::LayoutAttr>(op.getLayoutBAttr());
    auto layoutCd = cast<xegpu::LayoutAttr>(op.getLayoutCdAttr());
    if (!layoutA || !layoutB || !layoutCd)
      return failure();
    auto laneResultTyOrFailure =
        xegpu::getDistributedVectorType(op.getType(), layoutCd);
    auto laneATypeOrFailure =
        xegpu::getDistributedVectorType(op.getLhs().getType(), layoutA);
    auto laneBTypeOrFailure =
        xegpu::getDistributedVectorType(op.getRhs().getType(), layoutB);
    auto expectedLaneResultTyOrFailure =
        xegpu::getDistVecTypeBasedOnLaneLayout(layoutCd, op.getType());
    if (failed(laneResultTyOrFailure) || failed(laneATypeOrFailure) ||
        failed(laneBTypeOrFailure))
      return rewriter.notifyMatchFailure(
          op, "failed to calculate supported lane vector types for DpasOp "
              "from layouts");
    if (failed(expectedLaneResultTyOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute expected lane vector type for DpasOp from "
              "lane layout");

    // Validate bit widths match uArch packed format requirements
    const auto *uArch =
        xegpu::uArch::getUArch(xegpu::getChipStr(op).value_or(""));
    if (uArch) {
      const auto *uArchInstruction =
          dyn_cast<xegpu::uArch::SubgroupMatrixMultiplyAcc>(
              uArch->getInstruction(
                  xegpu::uArch::InstructionKind::SubgroupMatrixMultiplyAcc));
      if (uArchInstruction) {
        auto laneAType = laneATypeOrFailure.value();
        auto laneBType = laneBTypeOrFailure.value();
        // Calculate total packed bit width = element bit width * vector size
        unsigned aPackedBitWidth =
            laneAType.getElementTypeBitWidth() * laneAType.getNumElements();
        unsigned bPackedBitWidth =
            laneBType.getElementTypeBitWidth() * laneBType.getNumElements();
        unsigned expectedABitSize = uArchInstruction->getPackedFormatBitSizeA();
        unsigned expectedBBitSize = uArchInstruction->getPackedFormatBitSizeB();

        if (aPackedBitWidth % expectedABitSize != 0)
          return rewriter.notifyMatchFailure(
              op,
              "A operand packed bit width must be a multiple of uArch packed "
              "format requirement");
        if (bPackedBitWidth % expectedBBitSize != 0)
          return rewriter.notifyMatchFailure(
              op,
              "B operand packed bit width must be a multiple of uArch packed "
              "format requirement");
      }
    }

    auto newOp = xegpu::DpasOp::create(
        rewriter, op->getLoc(), laneResultTyOrFailure.value(),
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getLhs()),
                    laneATypeOrFailure.value()),
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getRhs()),
                    laneBTypeOrFailure.value()),
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getAcc()),
                    laneResultTyOrFailure.value()),
        /** layoutA**/ nullptr,
        /** layoutB**/ nullptr, /** layoutCd**/ nullptr);
    // Explicitly set the new types to enable correct type materializations.
    rewriter.replaceOp(op, castValueTo(rewriter, newOp.getResult(),
                                       expectedLaneResultTyOrFailure.value()));
    return success();
  }
};

/// Distributes elementwise ops to lane-level elementwise ops. This
/// currently handles elementwise ops with single result only.
struct SgToLaneElementWise : public ConversionPattern {
  SgToLaneElementWise(TypeConverter &typeConverter, MLIRContext *ctx)
      : ConversionPattern(MatchAnyOpTypeTag(), /*benefit=*/1, ctx) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    // Only match ops with elementwise trait and single result.
    if (!OpTrait::hasElementwiseMappableTraits(op) || op->getNumResults() != 1)
      return failure();

    auto resultType = dyn_cast<VectorType>(op->getResult(0).getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(
          op, "operation result is not a vector type");

    xegpu::DistributeLayoutAttr layout =
        xegpu::getTemporaryLayout(llvm::cast<OpResult>(op->getResult(0)));
    if (!layout || !layout.isForSubgroup())
      return rewriter.notifyMatchFailure(
          op, "operation result does not have subgroup distribute layout");

    auto laneShapeOrFailure =
        xegpu::getDistVecTypeBasedOnLaneLayout(layout, resultType);

    if (failed(laneShapeOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute lane vector type from the layout");

    VectorType newResultType = laneShapeOrFailure.value();
    OperationState state(op->getLoc(), op->getName());
    state.addOperands(operands);
    state.addTypes(newResultType);
    // Copy all attributes except for DistributeLayoutAttr.
    for (auto attr : op->getDiscardableAttrDictionary().getValue()) {
      if (!isa<xegpu::DistributeLayoutAttr>(attr.getValue()))
        state.addAttribute(attr.getName(), attr.getValue());
    }
    state.propertiesAttr = op->getPropertiesAsAttribute();
    Operation *newOp = rewriter.create(state);

    rewriter.replaceOp(op, newOp->getResult(0));
    return success();
  }
};

/// Distributes a subgroup-level arith ConstantOp to lane-level arith
/// ConstantOp.
///
/// Splat constants are rebuilt with the lane-local vector type. Non-splat
/// constants are distributed by extracting each lane_data-sized block from
/// the full constant and inserting it at the correct position in the
/// distributed vector using insert_strided_slice.
struct SgToLaneArithConstant : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<VectorType>(op.getType());
    if (!resultType)
      return failure();

    // Only handle dense vector constants.
    auto denseAttr = dyn_cast<DenseElementsAttr>(op.getValue());
    if (!denseAttr)
      return rewriter.notifyMatchFailure(
          op, "only dense vector constants are supported");

    xegpu::DistributeLayoutAttr layout =
        xegpu::getTemporaryLayout(llvm::cast<OpResult>(op.getResult()));
    if (!layout || !layout.isForSubgroup())
      return rewriter.notifyMatchFailure(
          op, "operation result does not have subgroup distribute layout");

    auto laneShapeOrFailure =
        xegpu::getDistVecTypeBasedOnLaneLayout(layout, resultType);

    if (failed(laneShapeOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute lane vector type from the layout");

    VectorType newResultType = laneShapeOrFailure.value();
    Location loc = op.getLoc();

    // Splat constants: every lane gets the same value, so just rebuild the
    // splat with the distributed type.
    if (denseAttr.isSplat()) {
      auto scalarValue = denseAttr.getSplatValue<Attribute>();
      auto newDenseAttr = DenseElementsAttr::get(newResultType, scalarValue);
      auto newOp =
          arith::ConstantOp::create(rewriter, loc, newResultType, newDenseAttr);
      rewriter.replaceOp(op, newOp.getResult());
      return success();
    }

    // Non-splat constants: each lane extracts the elements it owns from the
    // full constant using the distributed coordinates from the layout.
    auto fullConst =
        arith::ConstantOp::create(rewriter, loc, resultType, denseAttr);

    Value laneId = gpu::LaneIdOp::create(rewriter, loc, rewriter.getIndexType(),
                                         /*upperBound=*/mlir::IntegerAttr());
    auto maybeCoordsVec = layout.computeDistributedCoords(
        rewriter, loc, laneId, resultType.getShape());
    if (failed(maybeCoordsVec))
      return rewriter.notifyMatchFailure(
          op, "failed to compute distributed coordinates from layout");

    SmallVector<SmallVector<Value>> coordsVec = maybeCoordsVec.value();
    SmallVector<int64_t> laneData = layout.getEffectiveLaneDataAsInt();
    ArrayRef<int64_t> distShape = newResultType.getShape();
    int64_t rank = newResultType.getRank();

    // Each lane owns one lane_data-sized block per distribution unit.
    // computeDistributedCoords returns those block starts in row-major order
    // over the block grid (distShape / laneData).
    SmallVector<int64_t> blockGridShape(rank);
    for (int64_t d = 0; d < rank; d++)
      blockGridShape[d] = distShape[d] / laneData[d];
    SmallVector<int64_t> blockGridStrides = computeStrides(blockGridShape);

    auto blockType = VectorType::get(laneData, newResultType.getElementType());
    SmallVector<int64_t> unitTile(rank, 1);
    SmallVector<int64_t> strides(rank, 1);

    Value result = arith::ConstantOp::create(
        rewriter, loc, newResultType, rewriter.getZeroAttr(newResultType));

    for (auto [blockIdx, blockStart] : llvm::enumerate(coordsVec)) {
      // Gather the block's elements from the full constant. The block start is
      // lane-dynamic, so extract element-by-element (row-major over lane_data)
      // instead.
      SmallVector<Value> blockElems;
      for (SmallVector<int64_t> off :
           StaticTileOffsetRange(laneData, unitTile)) {
        SmallVector<OpFoldResult> pos(rank);
        for (int64_t d = 0; d < rank; d++)
          pos[d] = getAsOpFoldResult(arith::AddIOp::create(
              rewriter, loc, blockStart[d],
              arith::ConstantIndexOp::create(rewriter, loc, off[d])));
        blockElems.push_back(vector::ExtractOp::create(
            rewriter, loc, fullConst.getResult(), pos));
      }

      // Rebuild the block keeping its lane_data shape, then place it with
      // insert_strided_slice so the block keeps its orientation in the
      // distributed vector (e.g. a [2, 1] block stays a vertical 2x1 slice).
      Value block =
          vector::FromElementsOp::create(rewriter, loc, blockType, blockElems);
      SmallVector<int64_t> blockGridPos =
          delinearize(blockIdx, blockGridStrides);
      SmallVector<int64_t> offsets(rank);
      for (int64_t d = 0; d < rank; d++)
        offsets[d] = blockGridPos[d] * laneData[d];
      result = vector::InsertStridedSliceOp::create(rewriter, loc, block,
                                                    result, offsets, strides);
    }

    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Distributes a subgroup-level PrefetchNd op to lane-level PrefetchNd op.
struct SgToLanePrefetchNd : public OpConversionPattern<xegpu::PrefetchNdOp> {
  using OpConversionPattern<xegpu::PrefetchNdOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::PrefetchNdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr layout = op.getAnchorLayout();
    // If no layout, nothing to do.
    if (!layout)
      return failure();

    xegpu::PrefetchNdOp::create(rewriter, op.getLoc(), adaptor.getTensorDesc(),
                                op.getMixedOffsets(), op.getL1HintAttr(),
                                op.getL2HintAttr(), op.getL3HintAttr(),
                                /**layout**/ nullptr);
    rewriter.eraseOp(op);
    return success();
  }
};

/// Distributes a subgroup-level LoadGather (xegpu.load) op to lane-level.
///
/// Example 1 (1D):
///   layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>
///   %mask = producer_op : vector<16xi1>
///   %offset = producer_op : vector<16xindex>
///   %0 = xegpu.load %src[%offset], %mask : memref<256xf16>,
///     vector<16xindex>, vector<16xi1> -> vector<16xf16>
/// Distributed to:
///   %mask = producer_op : vector<1xi1>
///   %offset = producer_op : vector<1xindex>
///   %0 = xegpu.load %src[%offset], %mask : memref<256xf16>,
///     vector<1xindex>, vector<1xi1> -> vector<1xf16>
///
/// Example 2 (3D with leading unit dims):
///   layout = #xegpu.layout<lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>
///   %mask = producer_op : vector<1x1x16xi1>
///   %offset = producer_op : vector<1x1x16xindex>
///   %0 = xegpu.load %src[%offset], %mask : memref<256xf16>,
///     vector<1x1x16xindex>, vector<1x1x16xi1> -> vector<1x1x16xf16>
/// Distributed to:
///   %mask = producer_op : vector<1x1x1xi1>
///   %offset = producer_op : vector<1x1x1xindex>
///   %0 = xegpu.load %src[%offset], %mask : memref<256xf16>,
///     vector<1xindex>, vector<1xi1> -> vector<1xf16>
struct SgToLaneLoadGather : public OpConversionPattern<xegpu::LoadGatherOp> {
  using OpConversionPattern<xegpu::LoadGatherOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::LoadGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr layout = op.getAnchorLayout();
    if (!layout)
      return failure();

    VectorType origResultTy = op.getValueType();
    if (!origResultTy)
      return failure();

    // Check that leading dimensions are unit.
    int effectiveVecRank = 1;
    ArrayRef<int64_t> shape = origResultTy.getShape();
    if (llvm::any_of(
            shape.take_front(origResultTy.getRank() - effectiveVecRank),
            [](int64_t d) { return d != 1; }))
      return rewriter.notifyMatchFailure(
          op, "Only unit dimensions allowed for the leading "
              "dimensions of the load vector!");

    auto distResultTyOrFailure =
        xegpu::getDistVecTypeBasedOnLaneLayout(layout, origResultTy);
    if (failed(distResultTyOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute expected lane vector type from lane layout");

    VectorType distResultTy = distResultTyOrFailure.value();
    VectorType distResultTy1D = VectorType::get({distResultTy.getNumElements()},
                                                distResultTy.getElementType());

    // Flatten offsets and mask to 1D to match the 1D result type.
    Value distOffsets = adaptor.getOffsets();
    auto distOffsetsTy = cast<VectorType>(distOffsets.getType());
    VectorType offsetsTy1D = VectorType::get({distOffsetsTy.getNumElements()},
                                             distOffsetsTy.getElementType());
    distOffsets = castValueTo(
        rewriter, cast<TypedValue<VectorType>>(distOffsets), offsetsTy1D);

    Value distMask = adaptor.getMask();
    auto distMaskTy = cast<VectorType>(distMask.getType());
    VectorType maskTy1D = VectorType::get({distMaskTy.getNumElements()},
                                          distMaskTy.getElementType());
    distMask =
        castValueTo(rewriter, cast<TypedValue<VectorType>>(distMask), maskTy1D);

    Value distSource = adaptor.getSource();
    auto newOp = xegpu::LoadGatherOp::create(
        rewriter, op.getLoc(), distResultTy1D, distSource, distOffsets,
        distMask, op.getL1HintAttr(), op.getL2HintAttr(), op.getL3HintAttr(),
        /*layout=*/nullptr, /*contiguity=*/nullptr);

    Value result = newOp->getResult(0);
    if (distResultTy1D != distResultTy)
      result = castValueTo(rewriter, cast<TypedValue<VectorType>>(result),
                           distResultTy);
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// This pattern distributes a subgroup-level vector.reduction op to
/// lane-level. This require shuffling the data across the lanes (using
/// gpu::ShuffleOp) and reducing in stages until all lanes have the final
/// result.
struct SgToLaneVectorReduction
    : public OpConversionPattern<vector::ReductionOp> {
  using OpConversionPattern<vector::ReductionOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::ReductionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto layout = xegpu::getDistributeLayoutAttr(op.getVector());

    // If no layout, nothing to do.
    if (!layout || !layout.isForSubgroup())
      return failure();

    VectorType srcVecType = op.getSourceVectorType();
    // Only rank 1 vectors supported.
    if (srcVecType.getRank() != 1)
      return rewriter.notifyMatchFailure(
          op, "Only rank 1 reductions can be distributed.");
    // Lane layout must have the same rank as the vector.
    if (layout.getRank() != srcVecType.getRank())
      return rewriter.notifyMatchFailure(
          op, "Layout rank does not match vector rank.");

    // Get the subgroup size from the layout.
    int64_t sgSize = layout.getEffectiveLaneLayoutAsInt()[0];
    const auto *uArch =
        xegpu::uArch::getUArch(xegpu::getChipStr(op).value_or(""));
    if (!uArch)
      return rewriter.notifyMatchFailure(
          op, "xegpu::ReductionOp require target attribute attached to "
              "determine subgroup size");

    // Only subgroup-sized vectors supported.
    if (sgSize != uArch->getSubgroupSize() ||
        srcVecType.getShape()[0] % sgSize != 0)
      return rewriter.notifyMatchFailure(op,
                                         "Invalid layout or reduction vector "
                                         "dimension must match subgroup size.");

    if (!op.getType().isIntOrFloat())
      return rewriter.notifyMatchFailure(
          op, "Reduction distribution currently only supports floats and "
              "integer types.");

    // Get the distributed vector (per lane portion).
    Value laneValVec = adaptor.getVector();

    // Distribute and reduce across lanes in the subgroup.
    Value fullReduce =
        xegpu::subgroupReduction(op.getLoc(), rewriter, laneValVec,
                                 op.getKind(), sgSize, /*laneStride=*/1,
                                 /*width=*/sgSize, op.getFastmathAttr());

    // If there's an accumulator, combine it with the reduced value.
    if (adaptor.getAcc())
      fullReduce = vector::makeArithReduction(
          rewriter, op.getLoc(), op.getKind(), fullReduce, adaptor.getAcc(),
          op.getFastmathAttr());

    rewriter.replaceOp(op, fullReduce);
    return success();
  }
};

/// This pattern distributes a subgroup-level vector.multi_reduction op to
/// lane-level only if the reduction is lane-local. This means that
/// reduction dimension is not distributed to lanes and each lane does its own
/// local reduction.
struct SgToLaneMultiDimReduction
    : public OpConversionPattern<vector::MultiDimReductionOp> {
  using OpConversionPattern<vector::MultiDimReductionOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::MultiDimReductionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value result;
    ArrayRef<int64_t> reductionDims = op.getReductionDims();
    assert(reductionDims.size() == 1 &&
           "Expecting single reduction dimension for subgroup multi "
           "reduction op");
    // For rank > 2, ensure leading dimensions are unit.
    VectorType sourceType = op.getSourceVectorType();
    int64_t rank = sourceType.getRank();
    if (rank > 2) {
      ArrayRef<int64_t> shape = sourceType.getShape();
      if (llvm::any_of(shape.take_front(rank - 2),
                       [](int64_t d) { return d != 1; }))
        return rewriter.notifyMatchFailure(
            op, "only unit leading dimensions are supported for "
                "multi_reduction with rank > 2");
    }
    int64_t reductionDim = reductionDims[0];
    int64_t reductionDimSize = sourceType.getShape()[reductionDim];
    // The shuffles run across the lanes holding the reduction dim, which is
    // fewer than its extent when lane_data > 1 there. Those lanes are
    // `laneStride` apart in the lane id, the product of the lane counts of the
    // dims that vary faster. Each shuffle spans all lanes of the layout.
    auto srcLayout = xegpu::getTemporaryLayout(op->getOpOperand(0));
    if (!srcLayout)
      return rewriter.notifyMatchFailure(op, "expected a source layout");
    SmallVector<int64_t> laneLayout = srcLayout.getEffectiveLaneLayoutAsInt();
    int64_t numReductionLanes = laneLayout[reductionDim];
    int64_t laneStride = 1;
    for (int64_t dim : srcLayout.getEffectiveOrderAsInt()) {
      if (dim == reductionDim)
        break;
      laneStride *= laneLayout[dim];
    }
    int64_t numLanes = computeProduct(laneLayout);
    // Handle scalar result: full reduction of a distributed vector to a
    // scalar. First do a local vector reduction, then cross-lane shuffles.
    if (op.getType().isIntOrFloat()) {
      // Local reduction to scalar, then cross-lane butterfly shuffles.
      result = xegpu::subgroupReduction(
          op.getLoc(), rewriter, adaptor.getSource(), op.getKind(),
          numReductionLanes, laneStride, numLanes, op.getFastmathAttr());
      // Combine with accumulator if present.
      if (adaptor.getAcc())
        result = vector::makeArithReduction(rewriter, op.getLoc(), op.getKind(),
                                            result, adaptor.getAcc(),
                                            op.getFastmathAttr());
    } else if (reductionDimSize == 1) {
      // A unit reduction dim reduces to an elementwise combine with the acc.
      Value acc = adaptor.getAcc();
      Value src = vector::ShapeCastOp::create(
          rewriter, op.getLoc(), acc.getType(), adaptor.getSource());
      result = vector::makeArithReduction(rewriter, op.getLoc(), op.getKind(),
                                          src, acc, op.getFastmathAttr());
    } else if (isReductionLaneLocal(op)) {
      // For lane-local reduction, lower to a sequence of vector.reduction ops
      // over 1D slices extracted from the distributed source vector. This is
      // required so we dont have 2D source vectors at xegpu-linearize.
      result = xegpu::lowerToVectorReductions(
          cast<TypedValue<VectorType>>(adaptor.getSource()),
          cast<TypedValue<VectorType>>(adaptor.getAcc()), op.getKind(),
          reductionDim, op.getLoc(), rewriter, op.getFastmathAttr());
    } else {
      result = xegpu::lowerCrossLaneReductionToShuffles(
          cast<TypedValue<VectorType>>(adaptor.getSource()),
          cast<TypedValue<VectorType>>(adaptor.getAcc()), op.getKind(),
          reductionDim, numReductionLanes, laneStride, numLanes, op.getLoc(),
          rewriter, op.getFastmathAttr());
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Helper to compute distributed coordinates for matrix ops.
/// When not using subgroup_block_io, each lane computes its own
/// coordinates based on the layout and lane ID.
static SmallVector<Value> computeDistributedCoordsForMatrixOp(
    ConversionPatternRewriter &rewriter, Location loc,
    xegpu::DistributeLayoutAttr layout, ArrayRef<int64_t> payloadShape,
    ValueRange origOffsets) {
  Value laneId = gpu::LaneIdOp::create(rewriter, loc, rewriter.getIndexType(),
                                       /*upperBound=*/mlir::IntegerAttr());
  auto maybeCoords =
      layout.computeDistributedCoords(rewriter, loc, laneId, payloadShape);
  if (failed(maybeCoords))
    return {};
  assert(maybeCoords.value().size() == 1 &&
         "Expected one set of distributed offsets");
  SmallVector<OpFoldResult> ofrVec = xegpu::addWithRightAligned(
      rewriter, loc, getAsOpFoldResult(maybeCoords.value()[0]),
      getAsOpFoldResult(origOffsets));
  return llvm::map_to_vector(ofrVec, llvm::CastTo<Value>);
}

/// This pattern distributes a subgroup-level LoadMatrix op to lane-level.
struct SgToLaneLoadMatrix : public OpConversionPattern<xegpu::LoadMatrixOp> {
  using OpConversionPattern<xegpu::LoadMatrixOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::LoadMatrixOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto layout = op.getLayoutAttr();
    // If no layout, nothing to do.
    if (!layout)
      return failure();

    VectorType sgPayloadTy = dyn_cast<VectorType>(op.getResult().getType());
    if (!sgPayloadTy)
      return rewriter.notifyMatchFailure(
          op, "the matrix op payload must be a vector type");

    auto loc = op.getLoc();
    auto offsets = op.getMixedOffsets();
    if (offsets.empty())
      return rewriter.notifyMatchFailure(op, "the load op must have offsets");

    FailureOr<VectorType> distPayloadTyOrFailure =
        getDistVecTypeBasedOnLaneLayout(layout, sgPayloadTy);
    if (failed(distPayloadTyOrFailure))
      return rewriter.notifyMatchFailure(
          op, "Failed to distribute matrix op payload based on layout.");

    SmallVector<Value> offsetsAsValues =
        vector::getAsValues(rewriter, loc, offsets);

    SmallVector<Value> newCoords = offsetsAsValues;
    if (!op.getSubgroupBlockIoAttr()) {
      newCoords = computeDistributedCoordsForMatrixOp(
          rewriter, loc, layout, sgPayloadTy.getShape(), offsetsAsValues);
      if (newCoords.empty())
        return rewriter.notifyMatchFailure(
            op, "Failed to compute distributed coordinates.");
    }

    SmallVector<int64_t> newConstOffsets(op.getConstOffsets().size(),
                                         ShapedType::kDynamic);
    DenseI64ArrayAttr newConstOffsetsAttr =
        rewriter.getDenseI64ArrayAttr(newConstOffsets);

    auto newOp = xegpu::LoadMatrixOp::create(
        rewriter, loc, *distPayloadTyOrFailure, adaptor.getMemDesc(),
        ValueRange(newCoords), newConstOffsetsAttr, op.getSubgroupBlockIoAttr(),
        xegpu::DistributeLayoutAttr{});
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

/// Distributes a subgroup-level vector.transpose op to lane-level.
struct SgToLaneVectorTranspose
    : public OpConversionPattern<vector::TransposeOp> {
  using OpConversionPattern<vector::TransposeOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr sourceLayout =
        xegpu::getTemporaryLayout(op->getOpOperand(0));
    xegpu::DistributeLayoutAttr resultLayout =
        xegpu::getTemporaryLayout(op->getOpResult(0));
    if (!sourceLayout || !resultLayout)
      return rewriter.notifyMatchFailure(
          op, "the source or result vector of the transpose op lacks layout "
              "attribute");
    ArrayRef<int64_t> perm = op.getPermutation();
    // Result layout must be a transpose of source layout.
    if (!resultLayout.isTransposeOf(sourceLayout, perm,
                                    xegpu::LayoutKind::Lane))
      return rewriter.notifyMatchFailure(
          op, "the source or result vector layouts must be transposes of "
              "each other");
    FailureOr<VectorType> distributedResultTypeOrFailure =
        getDistVecTypeBasedOnLaneLayout(resultLayout, op.getResultVectorType());
    if (failed(distributedResultTypeOrFailure))
      return rewriter.notifyMatchFailure(
          op, "Failed to distribute the result vector type in "
              "vector::Transpose op");
    auto newOp = vector::TransposeOp::create(rewriter, op.getLoc(),
                                             adaptor.getVector(), perm);
    rewriter.replaceOp(op, castValueTo(rewriter, newOp.getResult(),
                                       distributedResultTypeOrFailure.value()));
    return success();
  }
};

/// Distributes a subgroup-level vector.bitcast op to lane-level.
/// Bitcast only impacts the innermost dimension of the source/result vectors.
struct SgToLaneVectorBitcast : public OpConversionPattern<vector::BitCastOp> {
  using OpConversionPattern<vector::BitCastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::BitCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr resultLayout =
        xegpu::getTemporaryLayout(op->getOpResult(0));
    if (!resultLayout)
      return rewriter.notifyMatchFailure(
          op, "result vector of the bitcast op lacks layout attribute");
    FailureOr<VectorType> distributedResultTypeOrFailure =
        getDistVecTypeBasedOnLaneLayout(resultLayout, op.getResultVectorType());
    if (failed(distributedResultTypeOrFailure))
      return rewriter.notifyMatchFailure(
          op, "Failed to distribute the result vector type in "
              "vector::BitCast op");
    auto newOp = vector::BitCastOp::create(
        rewriter, op.getLoc(), distributedResultTypeOrFailure.value(),
        adaptor.getSource());
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

/// Distributes a subgroup-level vector.create_mask or vector.constant_mask op
/// to lane-level.
/// The pattern constructs a mask based on the following bounds check:
/// ```
///   for d in [0, ..., maskRank):
///     mask &= (staticOffset[d] < (bound[d] - base[d]))
/// ```
/// where
///   - `base` is the coordinate vector of the first distributed unit.
///   - `staticOffset` is the offsets vector per element.
///   - `bound` is the original mask bound for the corresponding dimension.
/// The mask vector contains *all* elements (i.e., non-unit `lane_data` is
/// flattened). For example,
/// ```
///   %mask = vector.create_mask %bound_0, %bound_1 {
///     lane_layout = [1, 16], lane_data = [2, 1]
///   }: vector<8x32xi1>
/// ```
/// Has 8 dist units (of shape [2, 1]) with offsets for lane 0:
///   {
///    [0, 0], [0, 16],
///    [2, 0], [2, 16],
///    [4, 0], [4, 16],
///    [6, 0], [6, 16]
///   }
/// We check the distance to the bound from the first dist. unit:
/// %base_0 = genCoords(gpu.lane_id, layout)[0][0]
/// %base_1 = genCoords(gpu.lane_id, layout)[0][1]
/// %baseDistanceToBound_0 = %bound_0 - %base_0
/// %baseDistanceToBound_1 = %bound_1 - %base_1
/// The pattern flattens the dimension d coordinates of each element:
///   %staticOffset_0 = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]
///   %staticOffset_1 = [0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16]
/// and compares each coordinate against the corresponding mask bound dim:
///   %mask_0 = arith.cmpi slt, %staticOffset_0, bcast(%baseDistanceToBound_0)
///   %mask_1 = arith.cmpi slt, %staticOffset_1, bcast(%baseDistanceToBound_1)
///   %mask = shape_cast(%mask_0 & %mask_1) : vector<16xi1> to vector<8x2xi1>
///
template <typename OpType,
          typename = std::enable_if_t<llvm::is_one_of<
              OpType, vector::CreateMaskOp, vector::ConstantMaskOp>::value>>
struct SgToLaneCreateMask : public OpConversionPattern<OpType> {
  using OpConversionPattern<OpType>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpType op, typename OpType::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr layout =
        xegpu::getTemporaryLayout(op->getOpResult(0));
    if (!layout || !layout.isForSubgroup())
      return rewriter.notifyMatchFailure(
          op, "operation result does not have subgroup distribute layout");

    VectorType origType = op.getType();
    FailureOr<VectorType> distTypeOrFailure =
        getDistVecTypeBasedOnLaneLayout(layout, origType);
    if (failed(distTypeOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute lane vector type from the layout");

    VectorType distType = distTypeOrFailure.value();
    Location loc = op.getLoc();

    // Materialize the original mask bounds as Values.
    SmallVector<Value> origBounds;
    if constexpr (std::is_same_v<OpType, vector::CreateMaskOp>) {
      origBounds.append(op.getOperands().begin(), op.getOperands().end());
    } else {
      auto dimSizes = op.getMaskDimSizesAttr().asArrayRef();
      for (auto dimSize : dimSizes)
        origBounds.push_back(
            arith::ConstantIndexOp::create(rewriter, loc, dimSize).getResult());
    }

    ArrayRef<int64_t> origShape = origType.getShape();

    // Use computeDistributedCoords to get the coordinates each WI owns.
    Value laneId = gpu::LaneIdOp::create(rewriter, loc, rewriter.getIndexType(),
                                         /*upperBound=*/mlir::IntegerAttr());
    auto maybeCoordsVec =
        layout.computeDistributedCoords(rewriter, loc, laneId, origShape);
    if (failed(maybeCoordsVec))
      return rewriter.notifyMatchFailure(
          op, "failed to compute distributed coordinates from layout");

    SmallVector<SmallVector<Value>> laneDataCoords = maybeCoordsVec.value();
    SmallVector<int64_t> laneData = layout.getEffectiveLaneDataAsInt();
    ArrayRef<int64_t> distShape = distType.getShape();
    int64_t rank = distType.getRank();
    int64_t numElements = distType.getNumElements();

    if (static_cast<int64_t>(laneData.size()) != rank ||
        !computeShapeRatio(distShape, laneData))
      return rewriter.notifyMatchFailure(
          op, "lane_data does not tile the distributed vector");

    SmallVector<int64_t> distStrides = computeStrides(distShape);
    assert(static_cast<int64_t>(laneDataCoords.size()) *
                   computeProduct(laneData) ==
               numElements &&
           "number of coordinate sets must match number of lane_data blocks");

    // Static offsets to be applied to a dynamic lane's dist units coordinates.
    SmallVector<SmallVector<int64_t>> staticLaneDataOffsetsOrig =
        layout.computeStaticDistributedCoords(/*linearId=*/0, origShape);
    if (staticLaneDataOffsetsOrig.empty() ||
        staticLaneDataOffsetsOrig.size() != laneDataCoords.size())
      return rewriter.notifyMatchFailure(
          op, "static and dynamic coordinates disagree on the distribution "
              "unit count");

    SmallVector<int64_t> unitTile(rank, 1);
    int64_t linearLaneDataIdx = 0;
    // Layout and shape information is static, compute static offset of lane's
    // elements in the source dimensions. Each dim is a flat vec of element
    // offsets. We store dim-major to have an easy materialization as one const
    // vector.
    SmallVector<SmallVector<int64_t>> staticElemOffset(
        rank, SmallVector<int64_t>(numElements));
    // For each lane_data block in the lane's dist shape
    for (SmallVector<int64_t> laneDataOffsetDist :
         StaticTileOffsetRange(distShape, laneData)) {
      ArrayRef<int64_t> staticLaneDataOffsetOrig =
          staticLaneDataOffsetsOrig[linearLaneDataIdx++];
      // For each element in the lane_data block
      for (SmallVector<int64_t> elemOffsetInLaneData :
           StaticTileOffsetRange(laneData, unitTile)) {
        // For each dim of indexing space
        SmallVector<int64_t> elementOffsetDist(rank);
        for (int64_t d = 0; d < rank; d++)
          elementOffsetDist[d] =
              laneDataOffsetDist[d] + elemOffsetInLaneData[d];
        int64_t elemLinearizedIdxDist =
            linearize(elementOffsetDist, distStrides);
        for (int64_t d = 0; d < rank; d++)
          staticElemOffset[d][elemLinearizedIdxDist] =
              staticLaneDataOffsetOrig[d] + elemOffsetInLaneData[d];
      }
    }

    // Check, whether ALL elements of the distributed mask are within the valid
    // extent of EACH source dimension.
    // Expressed as dyn_offset[d] + static_offset[d] < dyn_mask_bound[d],
    // or equivalently,
    // static_offset[d] < dyn_mask_bound[d] - dyn_offset[d]
    auto flatIndexType = VectorType::get(numElements, rewriter.getIndexType());
    Value inBounds;
    for (int64_t d = 0; d < rank; d++) {
      std::optional<int64_t> constBound = getConstantIntValue(origBounds[d]);
      if (constBound && *constBound >= origShape[d])
        continue;

      Value materializedStaticOffset = arith::ConstantOp::create(
          rewriter, loc, rewriter.getIndexVectorAttr(staticElemOffset[d]));
      // Consider only the first unit, all others are compile-time multiple
      // offsets of the first one and are already encoded in staticOffsets.
      Value validDimExtent = arith::SubIOp::create(rewriter, loc, origBounds[d],
                                                   laneDataCoords[0][d]);
      // Dim extent applies to all elements.
      Value validDimExtentPerElement = vector::BroadcastOp::create(
          rewriter, loc, flatIndexType, validDimExtent);
      Value elementMaskInDim = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::slt, materializedStaticOffset,
          validDimExtentPerElement);
      // An element is valid iff it is within the valid extent of ALL
      // dimensions.
      inBounds = inBounds ? arith::AndIOp::create(rewriter, loc, inBounds,
                                                  elementMaskInDim)
                                .getResult()
                          : elementMaskInDim;
    }
    // Every dim's bound saturates the mask extent, so no comparison was
    // emitted at all: every element of every lane is in bounds.
    if (!inBounds) {
      rewriter.replaceOp(op, arith::ConstantOp::create(
                                 rewriter, loc, distType,
                                 DenseElementsAttr::get(distType, true)));
      return success();
    }
    auto resMask =
        rewriter.createOrFold<vector::ShapeCastOp>(loc, distType, inBounds);
    rewriter.replaceOp(op, resMask);
    return success();
  }
};

/// This pattern distributes a subgroup-level StoreMatrix op to lane-level.
struct SgToLaneStoreMatrix : public OpConversionPattern<xegpu::StoreMatrixOp> {
  using OpConversionPattern<xegpu::StoreMatrixOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::StoreMatrixOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto layout = op.getLayoutAttr();
    // If no layout, nothing to do.
    if (!layout)
      return failure();

    VectorType sgPayloadTy = dyn_cast<VectorType>(op.getData().getType());
    if (!sgPayloadTy)
      return rewriter.notifyMatchFailure(
          op, "the matrix op payload must be a vector type");

    auto loc = op.getLoc();
    auto offsets = op.getMixedOffsets();
    if (offsets.empty())
      return rewriter.notifyMatchFailure(op, "the store op must have offsets");

    FailureOr<VectorType> distPayloadTyOrFailure =
        getDistVecTypeBasedOnLaneLayout(layout, sgPayloadTy);
    if (failed(distPayloadTyOrFailure))
      return rewriter.notifyMatchFailure(
          op, "Failed to distribute matrix op payload based on layout.");

    SmallVector<Value> offsetsAsValues =
        vector::getAsValues(rewriter, loc, offsets);

    SmallVector<Value> newCoords = offsetsAsValues;
    if (!op.getSubgroupBlockIoAttr()) {
      newCoords = computeDistributedCoordsForMatrixOp(
          rewriter, loc, layout, sgPayloadTy.getShape(), offsetsAsValues);
      if (newCoords.empty())
        return rewriter.notifyMatchFailure(
            op, "Failed to compute distributed coordinates.");
    }

    SmallVector<int64_t> newConstOffsets(op.getConstOffsets().size(),
                                         ShapedType::kDynamic);
    DenseI64ArrayAttr newConstOffsetsAttr =
        rewriter.getDenseI64ArrayAttr(newConstOffsets);

    xegpu::StoreMatrixOp::create(
        rewriter, loc, TypeRange{},
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getData()),
                    distPayloadTyOrFailure.value()),
        adaptor.getMemDesc(), ValueRange(newCoords), newConstOffsetsAttr,
        op.getSubgroupBlockIoAttr(), xegpu::DistributeLayoutAttr{});
    rewriter.eraseOp(op);
    return success();
  }
};

/// Distributes a subgroup-level StoreScatter (xegpu.store) op to
/// lane-level.
///
/// Example 1 (1D):
///   layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>
///   %mask = producer_op : vector<16xi1>
///   %offset = producer_op : vector<16xindex>
///   xegpu.store %payload, %src[%offset], %mask : vector<16xf16>,
///     memref<256xf16>, vector<16xindex>, vector<16xi1>
/// Distributed to:
///   %mask = producer_op : vector<1xi1>
///   %offset = producer_op : vector<1xindex>
///   xegpu.store %payload, %src[%offset], %mask : vector<1xf16>,
///     memref<256xf16>, vector<1xindex>, vector<1xi1>
///
/// Example 2 (3D with leading unit dims):
///   layout = #xegpu.layout<lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>
///   %mask = producer_op : vector<1x1x16xi1>
///   %offset = producer_op : vector<1x1x16xindex>
///   xegpu.store %payload, %src[%offset], %mask : vector<1x1x16xf16>,
///     memref<256xf16>, vector<1x1x16xindex>, vector<1x1x16xi1>
/// Distributed to:
///   %mask = producer_op : vector<1x1x1xi1>
///   %offset = producer_op : vector<1x1x1xindex>
///   xegpu.store %payload, %src[%offset], %mask : vector<1xf16>,
///     memref<256xf16>, vector<1xindex>, vector<1xi1>
struct SgToLaneStoreScatter
    : public OpConversionPattern<xegpu::StoreScatterOp> {
  using OpConversionPattern<xegpu::StoreScatterOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::StoreScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr layout = op.getAnchorLayout();
    if (!layout)
      return failure();

    VectorType origValueTy = op.getValueType();
    if (!origValueTy)
      return failure();

    // Check that all leading dimensions are unit dimensions.
    int effectiveVecRank = 1;
    ArrayRef<int64_t> shape = origValueTy.getShape();
    if (llvm::any_of(shape.take_front(origValueTy.getRank() - effectiveVecRank),
                     [](int64_t d) { return d != 1; }))
      return rewriter.notifyMatchFailure(
          op, "Only unit dimensions allowed for the leading "
              "dimensions of the store vector!");

    auto distValueTyOrFailure =
        xegpu::getDistVecTypeBasedOnLaneLayout(layout, origValueTy);
    if (failed(distValueTyOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute expected lane vector type from lane layout");

    VectorType distValueTy = distValueTyOrFailure.value();
    VectorType distValueTy1D = VectorType::get({distValueTy.getNumElements()},
                                               distValueTy.getElementType());

    Value distValue = adaptor.getValue();
    if (distValue.getType() != distValueTy1D)
      distValue = castValueTo(rewriter, cast<TypedValue<VectorType>>(distValue),
                              distValueTy1D);

    // Flatten offsets and mask to 1D to match the 1D value type.
    Value distOffsets = adaptor.getOffsets();
    auto distOffsetsTy = cast<VectorType>(distOffsets.getType());
    VectorType offsetsTy1D = VectorType::get({distOffsetsTy.getNumElements()},
                                             distOffsetsTy.getElementType());
    distOffsets = castValueTo(
        rewriter, cast<TypedValue<VectorType>>(distOffsets), offsetsTy1D);

    Value distMask = adaptor.getMask();
    auto distMaskTy = cast<VectorType>(distMask.getType());
    VectorType maskTy1D = VectorType::get({distMaskTy.getNumElements()},
                                          distMaskTy.getElementType());
    distMask =
        castValueTo(rewriter, cast<TypedValue<VectorType>>(distMask), maskTy1D);

    Value distDest = adaptor.getDest();
    xegpu::StoreScatterOp::create(rewriter, op.getLoc(), distValue, distDest,
                                  distOffsets, distMask, op.getL1HintAttr(),
                                  op.getL2HintAttr(), op.getL3HintAttr(),
                                  /*layout=*/nullptr,
                                  /*contiguity=*/nullptr);
    rewriter.eraseOp(op);
    return success();
  }
};

/// Distribute a vector::StepOp to lane-level.
/// The layout must have exactly 1 effective lane dimension.
/// We completely resolve the vector::StepOp by computing the lane_data-sized
/// subranges.
struct SgToLaneVectorStep : public OpConversionPattern<vector::StepOp> {
  using OpConversionPattern<vector::StepOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::StepOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr resultLayout =
        xegpu::getTemporaryLayout(op->getResult(0));
    if (!resultLayout || !resultLayout.isForSubgroup())
      return rewriter.notifyMatchFailure(
          op, "the result vector of the step op lacks subgroup layout");

    auto loc = op.getLoc();
    auto stepResultVecTy = op.getResult().getType();
    auto laneShapeOrFailure =
        xegpu::getDistVecTypeBasedOnLaneLayout(resultLayout, stepResultVecTy);
    if (failed(laneShapeOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute lane vector type from the layout");
    VectorType newVecTy = laneShapeOrFailure.value();

    Value laneId = gpu::LaneIdOp::create(rewriter, loc, rewriter.getIndexType(),
                                         /*upperBound=*/mlir::IntegerAttr());
    auto laneDataBlockCoords = resultLayout.computeDistributedCoords(
        rewriter, loc, laneId, stepResultVecTy.getShape());
    if (failed(laneDataBlockCoords))
      return rewriter.notifyMatchFailure(
          op, "failed to compute lane data block coordinates");

    auto laneDataBlockCoordsVec = laneDataBlockCoords.value();
    auto laneDataBlockLength = resultLayout.getEffectiveLaneDataAsInt()[0];
    assert(static_cast<int64_t>(laneDataBlockCoordsVec.size()) ==
           newVecTy.getNumElements() / laneDataBlockLength);
    SmallVector<Value> stepVals;
    // For each lane_data block, reconstruct its sub-range
    // from the range of SG-level vector.step.Example: vector.step
    // {slice<layout<lane_layout=[2,4,2], lane_data=[1,2,1]>, dims=[0,2]>} :
    // vector<16xindex>
    // Each logical lane holds 4 elements as 2 blocks of 2 elements each.
    // The blocks are round-robin distributed, so logical lane id 0
    // holds values [0,1, 8,9].
    for (auto &laneDataBlockCoords : laneDataBlockCoordsVec) {
      auto laneDataBlockStartCoord = laneDataBlockCoords[0];
      stepVals.push_back(laneDataBlockStartCoord);
      for (int i = 1; i < laneDataBlockLength; ++i) {
        auto offset = arith::ConstantIndexOp::create(rewriter, loc, i);
        stepVals.push_back(arith::AddIOp::create(
            rewriter, loc, laneDataBlockStartCoord, offset));
      }
    }
    assert(static_cast<int64_t>(stepVals.size()) == newVecTy.getNumElements() &&
           "Expecting the number of step values to match the number of "
           "elements in the vector");
    auto stepOpVal =
        vector::FromElementsOp::create(rewriter, loc, newVecTy, stepVals);
    rewriter.replaceOp(op, stepOpVal);
    return success();
  }
};

/// Distributes a subgroup-level vector.extract op to lane-level. Only
/// handles sub-vector extraction (result is VectorType, not scalar).
struct SgToLaneVectorExtract : public OpConversionPattern<vector::ExtractOp> {
  using OpConversionPattern<vector::ExtractOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::ExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Only handle vector results (not scalar extraction).
    auto resultType = dyn_cast<VectorType>(op.getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "scalar extract not supported");

    xegpu::DistributeLayoutAttr layout =
        xegpu::getTemporaryLayout(op->getOpResult(0));
    if (!layout || !layout.isForSubgroup())
      return failure();

    // This implementation assumes distribution only happens on the innermost
    // dimension. Verify that lane_layout[0...n-2] are all unit.
    auto laneLayout = layout.getEffectiveLaneLayoutAsInt();
    if (llvm::any_of(ArrayRef<int64_t>(laneLayout).drop_back(1),
                     [](int64_t v) { return v != 1; }))
      return rewriter.notifyMatchFailure(
          op, "only innermost dimension distribution is supported for "
              "vector.extract");

    auto newOp = vector::ExtractOp::create(
        rewriter, op.getLoc(), adaptor.getSource(), op.getMixedPosition());
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

/// This pattern distributes a subgroup-level ShapeCast op to lane-level.
struct SgToLaneVectorShapeCast
    : public OpConversionPattern<vector::ShapeCastOp> {
  using OpConversionPattern<vector::ShapeCastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::ShapeCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr resultLayout =
        xegpu::getTemporaryLayout(op->getOpResult(0));
    if (!resultLayout || !resultLayout.isForSubgroup())
      return rewriter.notifyMatchFailure(
          op, "the result vector of the shape_cast op lacks subgroup layout");

    auto resultDistTypeOrFailure = xegpu::getDistVecTypeBasedOnLaneLayout(
        resultLayout, op.getResultVectorType());
    if (failed(resultDistTypeOrFailure))
      return rewriter.notifyMatchFailure(
          op, "failed to get distributed vector type for result");

    Value source = adaptor.getSource();
    auto newShapeCast = vector::ShapeCastOp::create(
        rewriter, op.getLoc(), resultDistTypeOrFailure.value(), source);
    rewriter.replaceOp(op, newShapeCast);
    return success();
  }
};

/// Distributes a subgroup-level vector.extract_strided_slice op to
/// lane-level. If the result is distributed, the offsets and sizes are
/// adjusted to match the distributed types.
struct SgToLaneVectorExtractStridedSlice
    : public OpConversionPattern<vector::ExtractStridedSliceOp> {
  using OpConversionPattern<vector::ExtractStridedSliceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::ExtractStridedSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr resultLayout =
        xegpu::getTemporaryLayout(op->getOpResult(0));
    if (!resultLayout || !resultLayout.isForSubgroup())
      return failure();

    VectorType resultType = op.getType();
    auto distResultTyOrFailure =
        xegpu::getDistVecTypeBasedOnLaneLayout(resultLayout, resultType);
    if (failed(distResultTyOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute distributed vector type from lane layout");
    VectorType distResultTy = *distResultTyOrFailure;

    SmallVector<int64_t> distributedDims =
        getDistributedDims(resultType, distResultTy);

    // Collect updated sizes, offsets, strides. Pad to full source rank.
    int64_t sourceRank = op.getSourceVectorType().getRank();
    SmallVector<Attribute> updatedSizes =
        llvm::map_to_vector(op.getSizes(), [](Attribute attr) { return attr; });
    SmallVector<Attribute> updatedOffsets = llvm::map_to_vector(
        op.getOffsets(), [](Attribute attr) { return attr; });
    SmallVector<Attribute> updatedStrides = llvm::map_to_vector(
        op.getStrides(), [](Attribute attr) { return attr; });
    for (int64_t i = op.getSizes().size(); i < sourceRank; ++i) {
      updatedSizes.push_back(
          rewriter.getI64IntegerAttr(op.getSourceVectorType().getDimSize(i)));
      updatedOffsets.push_back(rewriter.getI64IntegerAttr(0));
      updatedStrides.push_back(rewriter.getI64IntegerAttr(1));
    }

    // Each distributed dim shrinks by its own lane count, so its size and
    // offset are rescaled by that count.
    if (!distributedDims.empty()) {
      auto sourceLayout = xegpu::getTemporaryLayout(op->getOpOperand(0));
      if (!sourceLayout || sourceLayout.getEffectiveLaneLayoutAsInt().empty())
        return rewriter.notifyMatchFailure(
            op, "source of extract_strided_slice lacks distribution layout");
      SmallVector<int64_t> laneLayout =
          sourceLayout.getEffectiveLaneLayoutAsInt();
      SmallVector<int64_t> laneData = sourceLayout.getEffectiveLaneDataAsInt();
      ArrayRef<int64_t> sourceShape = op.getSourceVectorType().getShape();
      for (int64_t distDim : distributedDims) {
        int64_t lanes = laneLayout[distDim];
        if (lanes == 0 || sourceShape[distDim] % lanes != 0)
          return rewriter.notifyMatchFailure(
              op, "source size along a distributed dim is not a multiple of "
                  "its lane count");
        int64_t distrDimOffset =
            cast<IntegerAttr>(updatedOffsets[distDim]).getInt();
        if (distrDimOffset % (lanes * laneData[distDim]) != 0)
          return rewriter.notifyMatchFailure(
              op, "offset along a distributed dim is not a multiple of its "
                  "lane tile");
        updatedSizes[distDim] =
            rewriter.getI64IntegerAttr(distResultTy.getDimSize(distDim));
        updatedOffsets[distDim] =
            rewriter.getI64IntegerAttr(distrDimOffset / lanes);
      }
    }

    auto newOp = vector::ExtractStridedSliceOp::create(
        rewriter, op.getLoc(), distResultTy, adaptor.getSource(),
        ArrayAttr::get(rewriter.getContext(), updatedOffsets),
        ArrayAttr::get(rewriter.getContext(), updatedSizes),
        ArrayAttr::get(rewriter.getContext(), updatedStrides));
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

/// This pattern distributes a subgroup-level `vector.broadcast` op to
/// lane-level. The pattern supports three cases:
///
/// 1) Broadcast a low-rank vector to high-rank vector: The low-rank input
///    vector must have a slice layout of the result. If the distributed source
///    and target vector types are identical, this lowers to a no-op; otherwise,
///    it remains a broadcast but operates on distributed vectors.
///
/// 2) Broadcast a same-rank vector with identical layouts for source and
///    target: The source vector must have unit dimensions, and lane_data must
///    be unit size for those unit dims. This always lowers to a no-op.
///
/// 3) Broadcast a scalar with no layout: This always lowers to a broadcast
///    from scalar to distributed result type.
///
/// Example 1 (low-rank to high-rank broadcast):
/// ```
///   %0 = "some_op"() {layout_result_0 =
///     #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
///     dims = [0]>} : () -> vector<16xf16>
///   %1 = vector.broadcast %0 {layout_result_0 =
///     #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}
///     : vector<16xf16> to vector<16x16xf16>
/// ```
/// is distributed to:
/// ```
///   %0 = "some_op"() : () -> vector<1xf16>
///   %1 = vector.broadcast %0 : vector<1xf16> to vector<16x1xf16>
/// ```
///
/// Example 2 (same-rank broadcast, no-op):
/// ```
///   %0 = "some_op"() {layout_result_0 =
///     #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}
///     : () -> vector<16x1xf16>
///   %1 = vector.broadcast %0 {layout_result_0 =
///     #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}
///     : vector<16x1xf16> to vector<16x16xf16>
/// ```
/// is distributed to (no-op, source already matches distributed result type):
/// ```
///   %0 = "some_op"() : () -> vector<16x1xf16>
///   // broadcast is eliminated, %0 is used directly
/// ```
///
/// Example 3 (scalar to vector broadcast):
/// ```
///   %0 = "some_op"() : () -> f16
///   %1 = vector.broadcast %0 {layout_result_0 =
///     #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}
///     : f16 to vector<16x16xf16>
/// ```
/// is distributed to:
/// ```
///   %0 = "some_op"() : f16
///   %1 = vector.broadcast %0 : f16 to vector<16x1xf16>
/// ```
struct SgToLaneBroadcast : public OpConversionPattern<vector::BroadcastOp> {
  using OpConversionPattern<vector::BroadcastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::BroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr resultLayout =
        xegpu::getTemporaryLayout(cast<OpResult>(op.getResult()));
    if (!resultLayout || !resultLayout.isForSubgroup())
      return rewriter.notifyMatchFailure(
          op, "result does not have subgroup distribute layout");

    VectorType destType = op.getResultVectorType();
    VectorType sourceType = dyn_cast<VectorType>(op.getSourceType());

    xegpu::DistributeLayoutAttr sourceLayout =
        xegpu::getTemporaryLayout(op->getOpOperand(0));

    if (sourceType) {
      int64_t rankDiff = destType.getRank() - sourceType.getRank();
      if (rankDiff > 0) {
        // Case 1: Low-rank to high-rank broadcast.
        if (!sourceLayout || !sourceLayout.isSliceOf(resultLayout))
          op.emitWarning(
              "broadcast source layout must be a slice of result layout");
      } else if (rankDiff == 0) {
        // Case 2: Same-rank broadcast.
        auto broadcastUnitDimsSet = op.computeBroadcastedUnitDims();
        SmallVector<int64_t> broadcastUnitDims(broadcastUnitDimsSet.begin(),
                                               broadcastUnitDimsSet.end());
        assert(sourceLayout.isEqualTo(
                   sourceLayout.setUnitDimData(broadcastUnitDims)) &&
               "The sg_data for unit dimensions should be set as 1");
        sourceLayout = sourceLayout.setUnitDimLayout(broadcastUnitDims);
      }
    } else {
      // Case 3: Scalar to vector broadcast.
      if (sourceLayout)
        return rewriter.notifyMatchFailure(
            op, "broadcast from scalar must not have a layout attribute");
    }

    auto destDistType =
        xegpu::getDistVecTypeBasedOnLaneLayout(resultLayout, destType);
    if (failed(destDistType))
      return rewriter.notifyMatchFailure(
          op, "failed to distribute the result vector type");

    Value source = adaptor.getSource();
    // If the adapted source already matches the dest dist type, it's a no-op.
    if (source.getType() == destDistType.value()) {
      rewriter.replaceOp(op, source);
      return success();
    }

    auto newOp = vector::BroadcastOp::create(rewriter, op.getLoc(),
                                             destDistType.value(), source);
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

/// Distributes a subgroup-level vector.insert_strided_slice op to
/// lane-level. If the dest is distributed, the offsets are adjusted to
/// match the distributed types.
struct SgToLaneVectorInsertStridedSlice
    : public OpConversionPattern<vector::InsertStridedSliceOp> {
  using OpConversionPattern<vector::InsertStridedSliceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::InsertStridedSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr resultLayout =
        xegpu::getTemporaryLayout(op->getOpResult(0));
    if (!resultLayout || !resultLayout.isForSubgroup())
      return failure();

    VectorType destType = op.getDestVectorType();
    auto distDestTyOrFailure =
        xegpu::getDistVecTypeBasedOnLaneLayout(resultLayout, destType);
    if (failed(distDestTyOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unable to compute distributed vector type from lane layout");
    VectorType distDestTy = *distDestTyOrFailure;

    SmallVector<int64_t> destDistributedDims =
        getDistributedDims(destType, distDestTy);

    SmallVector<Attribute> updatedOffsets = llvm::map_to_vector(
        op.getOffsets(), [](Attribute attr) { return attr; });

    if (!destDistributedDims.empty()) {
      if (destDistributedDims.size() != 1)
        return rewriter.notifyMatchFailure(
            op, "only single dimension distribution is supported");
      int64_t destDistDim = destDistributedDims[0];

      VectorType srcType = op.getSourceVectorType();
      // The distributed dim must be in the last k (source rank) dims of dest.
      int64_t sourceDistDim =
          destDistDim - (destType.getRank() - srcType.getRank());
      if (sourceDistDim < 0)
        return rewriter.notifyMatchFailure(
            op, "distributed dimension must be in the last k dims of dest");

      auto destLayout = xegpu::getTemporaryLayout(op->getOpOperand(1));
      auto sourceLayout = xegpu::getTemporaryLayout(op->getOpOperand(0));
      if (!destLayout || !sourceLayout ||
          destLayout.getEffectiveLaneLayoutAsInt().empty() ||
          sourceLayout.getEffectiveLaneLayoutAsInt().empty())
        return rewriter.notifyMatchFailure(
            op, "source or dest of insert_strided_slice lacks distribution "
                "layout");

      auto destLaneData = destLayout.getEffectiveLaneDataAsInt();
      auto sourceLaneData = sourceLayout.getEffectiveLaneDataAsInt();
      // Only check lane_data for the distributed dimension. Non-distributed
      // dimensions may have non-unit lane_data (e.g., packed layouts).
      if ((destDistDim < static_cast<int64_t>(destLaneData.size()) &&
           destLaneData[destDistDim] != 1) ||
          (sourceDistDim < static_cast<int64_t>(sourceLaneData.size()) &&
           sourceLaneData[sourceDistDim] != 1))
        return rewriter.notifyMatchFailure(
            op, "expecting unit lane data along the distributed dimension");

      // The distributed dimension may span only a subset of the subgroup, so
      // divide its size and offset by the lanes that actually cover it.
      auto destLaneLayout = destLayout.getEffectiveLaneLayoutAsInt();
      int64_t numLanesAlongDim =
          destDistDim < static_cast<int64_t>(destLaneLayout.size())
              ? destLaneLayout[destDistDim]
              : 1;

      int64_t srcDistrDimSize = srcType.getDimSize(sourceDistDim);
      if (srcDistrDimSize % numLanesAlongDim != 0)
        return rewriter.notifyMatchFailure(
            op, "source distributed dim size is not a multiple of "
                "the number of lanes along that dimension");

      int64_t destDistrDimOffset =
          cast<IntegerAttr>(op.getOffsets()[destDistDim]).getInt();
      if (destDistrDimOffset % numLanesAlongDim != 0)
        return rewriter.notifyMatchFailure(
            op, "offset along distributed dim is not a multiple of "
                "the number of lanes along that dimension");
      // Adjust offset for the distributed dimension.
      updatedOffsets[destDistDim] =
          rewriter.getI64IntegerAttr(destDistrDimOffset / numLanesAlongDim);
    }

    auto newOp = vector::InsertStridedSliceOp::create(
        rewriter, op.getLoc(), distDestTy, adaptor.getValueToStore(),
        adaptor.getDest(),
        ArrayAttr::get(rewriter.getContext(), updatedOffsets), op.getStrides());
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

/// Distributes a subgroup-level vector.insert op to lane-level. Only
/// handles sub-vector insertion (value to store is VectorType, not scalar).
struct SgToLaneVectorInsert : public OpConversionPattern<vector::InsertOp> {
  using OpConversionPattern<vector::InsertOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::InsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Only handle vector value-to-store (not scalar insertion).
    auto valueType = dyn_cast<VectorType>(op.getValueToStoreType());
    if (!valueType)
      return rewriter.notifyMatchFailure(op, "scalar insert not supported");

    xegpu::DistributeLayoutAttr layout =
        xegpu::getTemporaryLayout(op->getOpResult(0));
    if (!layout || !layout.isForSubgroup())
      return failure();

    // verify that the outer k dimensions (for offsets)
    // don't have non-unit lane_layout.
    auto laneLayout = layout.getEffectiveLaneLayoutAsInt();
    if (llvm::any_of(ArrayRef<int64_t>(laneLayout).drop_back(1),
                     [](int64_t v) { return v != 1; }))
      return rewriter.notifyMatchFailure(
          op, "only innermost dimension distribution is supported for "
              "vector.insert");

    auto newOp = vector::InsertOp::create(
        rewriter, op.getLoc(), adaptor.getValueToStore(), adaptor.getDest(),
        op.getMixedPosition());
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

/// Redistributes `src` for a `convert_layout` that changes only the
/// `lane_layout` along the outer (distributed) dimension, shrinking it from
/// `currentLaneNum` to `targetLaneNum` lanes (a partial-subgroup
/// distribution). Because the data is no longer replicated across all lanes,
/// each surviving lane must gather the values that previously lived in the
/// lanes that are dropped. The values are gathered with `gpu.shuffle` and
/// concatenated with the lane-local data using `vector.shuffle`, which doubles
/// the distributed outer dimension when the lane count is halved.
///
/// Only halving the lane count (a factor of two) is currently supported.
/// Returns the redistributed value on success, or failure if `src` cannot be
/// shuffled (e.g. it is not a rank-2 vector or its bit width is not a multiple
/// of 32).
static FailureOr<Value>
shuffleDataAsLaneLayoutChange(ConversionPatternRewriter &rewriter, Location loc,
                              Value src, int64_t currentLaneNum,
                              int64_t targetLaneNum) {
  VectorType srcTy = dyn_cast<VectorType>(src.getType());
  if (!srcTy || srcTy.getRank() != 2)
    return failure();
  // Only halving the lane count (factor of two) is supported for now.
  if (targetLaneNum <= 0 || currentLaneNum != targetLaneNum * 2)
    return failure();
  // gpu.shuffle operates on i32, so the data must be a multiple of 32 bits.
  int64_t vectorBitWidth =
      srcTy.getNumElements() * srcTy.getElementTypeBitWidth();
  if (vectorBitWidth % 32 != 0)
    return failure();

  // A vector cannot be shuffled across lanes directly:
  // -- cast the source to a 1D vector of i32
  // -- create a temp 1D vector of i32 initialized to zero
  // -- for each i32 element:
  // ---- extract it from the source bundle
  // ---- gpu.shuffle to gather the value from the partner lane
  // ---- insert it into the temp bundle
  // -- cast the temp back to the source vector type
  // -- vector.shuffle the source and temp to concatenate along the outer dim
  Type shuffleElemTy = rewriter.getI32Type();
  int64_t numShuffles = vectorBitWidth / 32;
  VectorType shuffleBundleTy = VectorType::get({numShuffles}, shuffleElemTy);
  // Initialize temp to zero.
  Value temp = arith::ConstantOp::create(
      rewriter, loc,
      DenseElementsAttr::get(shuffleBundleTy,
                             IntegerAttr::get(shuffleElemTy, 0)));
  VectorType flatSrcTy =
      VectorType::get({srcTy.getNumElements()}, srcTy.getElementType());
  Value flatSrc = vector::ShapeCastOp::create(rewriter, loc, flatSrcTy, src);
  Value shuffleBundle =
      vector::BitCastOp::create(rewriter, loc, shuffleBundleTy, flatSrc);
  for (int64_t i = 0; i < numShuffles; i++) {
    Value shuffleElem =
        vector::ExtractOp::create(rewriter, loc, shuffleBundle, i);
    shuffleElem = gpu::ShuffleOp::create(rewriter, loc, shuffleElem, 0,
                                         targetLaneNum, gpu::ShuffleMode::UP)
                      .getResult(0);
    temp = vector::InsertOp::create(rewriter, loc, shuffleElem, temp, i);
  }
  temp = vector::BitCastOp::create(rewriter, loc, flatSrcTy, temp);
  temp = vector::ShapeCastOp::create(rewriter, loc, srcTy, temp);

  // Concatenate the lane-local and gathered data along the outer dimension.
  SmallVector<int64_t> indices(srcTy.getShape()[0] * 2);
  std::iota(indices.begin(), indices.end(), 0);
  Value res = vector::ShuffleOp::create(rewriter, loc, src, temp, indices);
  return res;
}

/// Repacks `src`'s `lane_data` along `repackDim` between round-robin and
/// contiguous form with an `xegpu.lane_shuffle`, which moves each lane's run of
/// `k` elements across lanes while preserving the element type.
///
/// `inputData`/`targetData` are the `repackDim` `lane_data` of the input and
/// target layouts; exactly one must be 1 (round-robin) and the other `k`
/// (contiguous). Returns failure if that does not hold.
static FailureOr<Value> repackLaneData(ConversionPatternRewriter &rewriter,
                                       Location loc, Value src,
                                       int64_t repackDim, int64_t inputData,
                                       int64_t targetData) {
  auto srcTy = dyn_cast<VectorType>(src.getType());
  if (!srcTy)
    return failure();
  int64_t rank = srcTy.getRank();
  Type elemTy = srcTy.getElementType();
  int64_t k = srcTy.getShape()[repackDim];

  bool roundRobinToContig = inputData == 1 && targetData == k;
  bool contigToRoundRobin = inputData == k && targetData == 1;
  if (!roundRobinToContig && !contigToRoundRobin)
    return failure();

  // Round-robin -> contiguous gathers a lane's strided elements into
  // consecutive positions (pack); the reverse scatters them back (unpack).
  xegpu::LaneShuffleMode mode = roundRobinToContig
                                    ? xegpu::LaneShuffleMode::Pack
                                    : xegpu::LaneShuffleMode::Unpack;
  VectorType runTy = VectorType::get({k}, elemTy);

  // Common case: the lane fragment is a single run (every dimension other than
  // `repackDim` is unit), so collapse it to 1D, shuffle once, and restore it.
  if (srcTy.getNumElements() == k) {
    if (rank == 1)
      return Value(
          xegpu::LaneShuffleOp::create(rewriter, loc, runTy, src, mode));
    Value flat = vector::ShapeCastOp::create(rewriter, loc, runTy, src);
    Value shuffled =
        xegpu::LaneShuffleOp::create(rewriter, loc, runTy, flat, mode);
    return Value(vector::ShapeCastOp::create(rewriter, loc, srcTy, shuffled));
  }

  // When `repackDim` is innermost each run is a contiguous sub-vector, so it is
  // extracted and re-inserted as a whole.
  if (repackDim == rank - 1) {
    SmallVector<int64_t> outerShape(srcTy.getShape().drop_back());
    int64_t numRuns = computeProduct(outerShape);
    SmallVector<int64_t> outerStrides = computeStrides(outerShape);
    Value result = arith::ConstantOp::create(rewriter, loc, srcTy,
                                             rewriter.getZeroAttr(srcTy));
    for (int64_t i = 0; i < numRuns; ++i) {
      SmallVector<int64_t> pos = delinearize(i, outerStrides);
      Value run = vector::ExtractOp::create(rewriter, loc, src, pos);
      Value shuffled =
          xegpu::LaneShuffleOp::create(rewriter, loc, runTy, run, mode);
      result = vector::InsertOp::create(rewriter, loc, shuffled, result, pos);
    }
    return result;
  }

  // Otherwise each run is strided along `repackDim`: extract the `k`-long slice
  // (a sub-vector that is unit along every other dim), flatten it to 1D,
  // shuffle, and insert it back.
  SmallVector<int64_t> keptShape;
  SmallVector<int64_t> keptDims;
  for (int64_t d = 0; d < rank; ++d)
    if (d != repackDim) {
      keptShape.push_back(srcTy.getShape()[d]);
      keptDims.push_back(d);
    }
  int64_t numRuns = computeProduct(keptShape);
  SmallVector<int64_t> keptStrides = computeStrides(keptShape);
  SmallVector<int64_t> sliceSizes(rank, 1);
  sliceSizes[repackDim] = k;
  SmallVector<int64_t> sliceStrides(rank, 1);
  VectorType sliceTy = VectorType::get(sliceSizes, elemTy);
  Value result = arith::ConstantOp::create(rewriter, loc, srcTy,
                                           rewriter.getZeroAttr(srcTy));
  for (int64_t i = 0; i < numRuns; ++i) {
    SmallVector<int64_t> keptPos = delinearize(i, keptStrides);
    SmallVector<int64_t> offsets(rank, 0);
    for (auto [dim, coord] : llvm::zip_equal(keptDims, keptPos))
      offsets[dim] = coord;
    Value slice = vector::ExtractStridedSliceOp::create(
        rewriter, loc, src, offsets, sliceSizes, sliceStrides);
    Value run = vector::ShapeCastOp::create(rewriter, loc, runTy, slice);
    Value repacked =
        xegpu::LaneShuffleOp::create(rewriter, loc, runTy, run, mode);
    Value repackedSlice =
        vector::ShapeCastOp::create(rewriter, loc, sliceTy, repacked);
    result = vector::InsertStridedSliceOp::create(
        rewriter, loc, repackedSlice, result, offsets, sliceStrides);
  }
  return result;
}

/// Redistribute compact MX scale A from two adjacent bytes per SIMD16 lane
/// to four round-robin bytes per lane, replicated in both halves of SIMD16.
static FailureOr<Value>
redistributeCompactScaleA(ConversionPatternRewriter &rewriter, Location loc,
                          Value src, VectorType srcTy) {
  auto unpacked = repackLaneData(rewriter, loc, src, /*repackDim=*/1,
                                 /*inputData=*/2, /*targetData=*/1);
  if (failed(unpacked))
    return failure();

  Type elemTy = srcTy.getElementType();
  int64_t numBytes = srcTy.getNumElements();
  int64_t numWords = (numBytes + 3) / 4;
  int64_t paddedSize = numWords * 4;
  auto flatTy = VectorType::get({numBytes}, elemTy);
  auto paddedTy = VectorType::get({paddedSize}, elemTy);
  Value bytes = vector::ShapeCastOp::create(rewriter, loc, flatTy, *unpacked);
  bool needsPadding = numBytes != paddedSize;
  if (needsPadding) {
    Value padding = arith::ConstantOp::create(rewriter, loc, paddedTy,
                                              rewriter.getZeroAttr(paddedTy));
    bytes = vector::InsertStridedSliceOp::create(rewriter, loc, bytes, padding,
                                                 ArrayRef<int64_t>{0},
                                                 ArrayRef<int64_t>{1});
  }

  // After unpacking, lane l has columns l and l+16 in each row. Both target
  // replicas of lane r need those bytes from lanes r and r+8.
  Type i32 = rewriter.getI32Type();
  Value laneId = gpu::LaneIdOp::create(rewriter, loc, rewriter.getIndexType(),
                                       /*upperBound=*/IntegerAttr());
  Value lane = arith::IndexCastOp::create(rewriter, loc, i32, laneId);
  Value half = arith::ConstantIntOp::create(rewriter, loc, i32, 8);
  Value lowLane = arith::RemUIOp::create(rewriter, loc, lane, half);
  Value highLane = arith::AddIOp::create(rewriter, loc, lowLane, half);
  Value width = arith::ConstantIntOp::create(rewriter, loc, i32, 16);

  auto bundleTy = VectorType::get({numWords}, i32);
  Value bundle = vector::BitCastOp::create(rewriter, loc, bundleTy, bytes);
  Value zero = arith::ConstantOp::create(rewriter, loc, bundleTy,
                                         rewriter.getZeroAttr(bundleTy));
  Value lowBundle = zero, highBundle = zero;
  for (int64_t i = 0; i < numWords; ++i) {
    Value word = vector::ExtractOp::create(rewriter, loc, bundle, i);
    Value low = gpu::ShuffleOp::create(rewriter, loc, word, lowLane, width,
                                       gpu::ShuffleMode::IDX)
                    .getShuffleResult();
    Value high = gpu::ShuffleOp::create(rewriter, loc, word, highLane, width,
                                        gpu::ShuffleMode::IDX)
                     .getShuffleResult();
    lowBundle = vector::InsertOp::create(rewriter, loc, low, lowBundle, i);
    highBundle = vector::InsertOp::create(rewriter, loc, high, highBundle, i);
  }
  auto toBytes = [&](Value words) -> Value {
    Value flat = vector::BitCastOp::create(rewriter, loc, paddedTy, words);
    if (needsPadding)
      flat = vector::ExtractStridedSliceOp::create(
          rewriter, loc, flat, ArrayRef<int64_t>{0},
          ArrayRef<int64_t>{numBytes}, ArrayRef<int64_t>{1});
    return flat;
  };
  SmallVector<int64_t> indices;
  for (int64_t i = 0; i < numBytes; ++i) {
    indices.push_back(i);
    indices.push_back(numBytes + i);
  }
  Value scale = vector::ShuffleOp::create(rewriter, loc, toBytes(lowBundle),
                                          toBytes(highBundle), indices);
  auto resultTy = VectorType::get({srcTy.getDimSize(0), 4}, elemTy);
  return Value(vector::ShapeCastOp::create(rewriter, loc, resultTy, scale));
}

/// Folds a subgroup-level ConvertLayout op with compatible lane layouts.
struct SgToLaneConvertLayout
    : public OpConversionPattern<xegpu::ConvertLayoutOp> {
  using OpConversionPattern<xegpu::ConvertLayoutOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::ConvertLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputLayout = op.getEffectiveInputLayout();
    auto targetLayout = op.getTargetLayoutAttr();
    Type valType = op.getResult().getType();

    if (valType.isIntOrFloat()) {
      rewriter.replaceOp(op, op.getSource());
      return success();
    }

    auto resShape = cast<VectorType>(valType).getShape();
    SmallVector<int64_t> resShapeVec(resShape.begin(), resShape.end());

    // Equivalent layouts: the convert_layout is a no-op and folds to its
    // source.
    if (inputLayout.isCompatibleWith(targetLayout, resShapeVec,
                                     xegpu::LayoutKind::Lane)) {
      rewriter.replaceOp(op, adaptor.getSource());
      return success();
    }

    SmallVector<int64_t> inputIdStrides =
        inputLayout.getIdStrides(xegpu::LayoutKind::Lane);
    SmallVector<int64_t> targetIdStrides =
        targetLayout.getIdStrides(xegpu::LayoutKind::Lane);

    // Handle the special case where the conversion redistributes a value
    // across a fraction of the subgroup: the lane_layout shrinks along the
    // outer (distributed) dimension while lane_data stays the same. Only a
    // pure outer-dimension lane_layout change is supported, so the inner
    // lane_layout must be unit (making the outer dim the only distributed one)
    // and the outer lane_layout must be genuinely distributed (> 1), which
    // also rules out the degenerate [1, 1] layout.
    //
    // The lowering assumes lane `l` owns row `l % lane_layout[0]`, i.e. that
    // the outer dim has id stride 1 in both layouts.
    if (inputLayout.getRank() == 2 && targetLayout.getRank() == 2 &&
        inputIdStrides.size() == 2 && targetIdStrides.size() == 2 &&
        inputIdStrides[0] == 1 && targetIdStrides[0] == 1) {
      auto laneLayout = inputLayout.getEffectiveLaneLayoutAsInt();
      auto targetLaneLayout = targetLayout.getEffectiveLaneLayoutAsInt();
      auto laneData = inputLayout.getEffectiveLaneDataAsInt();
      auto targetLaneData = targetLayout.getEffectiveLaneDataAsInt();
      if (laneLayout.size() == 2 && targetLaneLayout.size() == 2 &&
          laneData == targetLaneData && laneLayout[1] == 1 &&
          targetLaneLayout[1] == 1 && laneLayout[0] > 1 &&
          laneLayout[0] != targetLaneLayout[0]) {
        FailureOr<Value> res = shuffleDataAsLaneLayoutChange(
            rewriter, op.getLoc(), adaptor.getSource(), laneLayout[0],
            targetLaneLayout[0]);
        if (succeeded(res)) {
          rewriter.replaceOp(op, *res);
          return success();
        }
      }
    }

    // Compact scale A combines a lane_data unpack and an inner-axis shrink.
    // This case needs both halves of SIMD16 to hold the redistributed scales.
    auto srcTy = dyn_cast<VectorType>(adaptor.getSource().getType());
    if (resShape.size() == 2 && resShape.back() == 32 && srcTy &&
        srcTy.getRank() == 2 && srcTy.getDimSize(1) == 2 &&
        isa<Float8E8M0FNUType>(srcTy.getElementType()) &&
        inputIdStrides.size() == 2 && targetIdStrides.size() == 2 &&
        inputIdStrides[1] == 1 && targetIdStrides[1] == 1 &&
        inputLayout.getEffectiveLaneLayoutAsInt() ==
            ArrayRef<int64_t>({1, 16}) &&
        inputLayout.getEffectiveLaneDataAsInt() == ArrayRef<int64_t>({1, 2}) &&
        targetLayout.getEffectiveLaneLayoutAsInt() ==
            ArrayRef<int64_t>({1, 8}) &&
        targetLayout.getEffectiveLaneDataAsInt() == ArrayRef<int64_t>({1, 1})) {
      const auto *arch =
          xegpu::uArch::getUArch(xegpu::getChipStr(op).value_or(""));
      if (arch && arch->getSubgroupSize() == 16) {
        auto result = redistributeCompactScaleA(rewriter, op.getLoc(),
                                                adaptor.getSource(), srcTy);
        if (succeeded(result)) {
          rewriter.replaceOp(op, *result);
          return success();
        }
      }
    }

    // Handle a pure `lane_data` repack: `lane_layout` and `order` are unchanged
    // and exactly one dimension's `lane_data` switches between round-robin
    // (lane_data 1) and contiguous (lane_data == run length). The elements per
    // lane are unchanged, but their assignment to lanes is not, so the data is
    // moved across lanes with `xegpu.lane_shuffle`. The changed dimension must
    // be one of the two innermost ones, since sg-to-lane distribution is 2D.
    // The lanes are assigned the same way in both layouts when their
    // lane_layout and id strides match.
    if (inputIdStrides == targetIdStrides &&
        inputLayout.getEffectiveLaneLayoutAsInt() ==
            targetLayout.getEffectiveLaneLayoutAsInt()) {
      auto laneLayout = inputLayout.getEffectiveLaneLayoutAsInt();
      auto laneData = inputLayout.getEffectiveLaneDataAsInt();
      auto targetLaneData = targetLayout.getEffectiveLaneDataAsInt();
      // Find the single dimension whose lane_data changed; bail out if more
      // than one differs.
      int64_t rank = laneData.size();
      int64_t repackDim = -1;
      bool multipleChanged = false;
      for (int64_t d = 0; d < rank; ++d)
        if (laneData[d] != targetLaneData[d]) {
          if (repackDim != -1)
            multipleChanged = true;
          repackDim = d;
        }

      // `repackDim` must be the distributed dim (lane_layout != 1) and the
      // other innermost dim non-distributed (lane_layout == 1).
      int64_t otherDim = repackDim == rank - 1 ? rank - 2 : rank - 1;
      bool laneLayoutOk = repackDim != -1 && laneLayout[repackDim] != 1 &&
                          (rank < 2 || laneLayout[otherDim] == 1);

      // Exactly one dimension must change, and it must be one of the two
      // innermost (>= rank - 2).
      if (repackDim != -1 && repackDim >= rank - 2 && !multipleChanged &&
          laneLayoutOk) {
        FailureOr<Value> res = repackLaneData(
            rewriter, op.getLoc(), adaptor.getSource(), repackDim,
            laneData[repackDim], targetLaneData[repackDim]);
        if (succeeded(res)) {
          rewriter.replaceOp(op, *res);
          return success();
        }
      }
    }

    return rewriter.notifyMatchFailure(
        op, "lowering incompatible convert_layout not yet supported");
  }
};

/// The offsets and shape of one `lane_data`-sized piece of a lane's fragment.
/// `computeDistributedCoords` returns one coordinate per distribution unit,
/// enumerated row major over `shape / (lane_layout * lane_data)`, and unit `u`
/// owns the piece of the fragment at `delinearize(u) * lane_data`.
struct LaneFragmentPiece {
  SmallVector<int64_t> offsets;
  SmallVector<int64_t> sizes;
};

static LaneFragmentPiece getLaneFragmentPiece(int64_t unit,
                                              ArrayRef<int64_t> shape,
                                              ArrayRef<int64_t> laneLayout,
                                              ArrayRef<int64_t> laneData) {
  int64_t rank = shape.size();
  SmallVector<int64_t> units(rank);
  for (int64_t d = 0; d < rank; ++d)
    units[d] = shape[d] / std::min(shape[d], laneLayout[d] * laneData[d]);
  SmallVector<int64_t> unitCoords = delinearize(unit, computeStrides(units));
  LaneFragmentPiece piece;
  for (int64_t d = 0; d < rank; ++d) {
    piece.offsets.push_back(unitCoords[d] * laneData[d]);
    piece.sizes.push_back(laneData[d]);
  }
  return piece;
}

/// Last-resort lowering for a `convert_layout` that none of the patterns above
/// handle: round-trip the value through shared local memory, writing each
/// lane's fragment to the coordinates `input_layout` gives it and reading it
/// back from the ones `target_layout` gives it. Any pair of layouts that can
/// both distribute the value works, at the cost of an SLM write and read.
///
/// The op is subgroup level, but every subgroup of the workgroup executes it on
/// its own data, so the scratch holds one tile per subgroup and each subgroup
/// addresses its own through a `gpu.subgroup_id` offset on the outermost
/// dimension. The subgroup count comes from the kernel's `known_block_size`.
///
/// A lane's fragment is one `lane_data`-sized piece per distribution unit, so
/// the transfer is one `store_matrix`/`load_matrix` per unit; layouts with
/// a single unit, which is the common case, give a single pair.
struct SgToLaneConvertLayoutViaSLM
    : public OpConversionPattern<xegpu::ConvertLayoutOp> {
  using OpConversionPattern<xegpu::ConvertLayoutOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::ConvertLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr inputLayout = op.getEffectiveInputLayout();
    xegpu::DistributeLayoutAttr targetLayout = op.getTargetLayoutAttr();
    if (!inputLayout || !targetLayout || !inputLayout.isForSubgroup() ||
        !targetLayout.isForSubgroup())
      return rewriter.notifyMatchFailure(op, "both layouts must be lane level");

    auto valueTy = dyn_cast<VectorType>(op.getResult().getType());
    if (!valueTy)
      return rewriter.notifyMatchFailure(op, "value type must be a vector");
    Type elemTy = valueTy.getElementType();
    // The scratch is sized in bytes, so sub-byte elements would not get a
    // well-defined address.
    if (!elemTy.isIntOrFloat() || elemTy.getIntOrFloatBitWidth() % 8 != 0)
      return rewriter.notifyMatchFailure(
          op, "element type must be a whole number of bytes");

    ArrayRef<int64_t> sgShape = valueTy.getShape();
    int64_t rank = sgShape.size();
    if (rank != inputLayout.getRank() || rank != targetLayout.getRank())
      return rewriter.notifyMatchFailure(
          op, "both layouts must have the rank of the value");

    FailureOr<VectorType> distInputTy =
        xegpu::getDistVecTypeBasedOnLaneLayout(inputLayout, valueTy);
    FailureOr<VectorType> distTargetTy =
        xegpu::getDistVecTypeBasedOnLaneLayout(targetLayout, valueTy);
    if (failed(distInputTy) || failed(distTargetTy))
      return rewriter.notifyMatchFailure(
          op, "value type must be distributable by both layouts");

    const auto *uArch =
        xegpu::uArch::getUArch(xegpu::getChipStr(op).value_or(""));
    if (!uArch)
      return rewriter.notifyMatchFailure(
          op, "target attribute is required to determine the subgroup size");
    FailureOr<int64_t> numSubgroups =
        xegpu::getNumSubgroupsFromBlockSize(op, uArch->getSubgroupSize());
    if (failed(numSubgroups))
      return rewriter.notifyMatchFailure(
          op, "the scratch holds one tile per subgroup, so @known_block_size "
              "must be attached to the kernel, with power-of-two dimensions "
              "covering at least one subgroup");

    Location loc = op.getLoc();

    // One tile per subgroup, stacked along the outermost dimension.
    SmallVector<int64_t> slmShape(sgShape);
    slmShape[0] *= *numSubgroups;
    int64_t slmBytes =
        computeProduct(slmShape) * elemTy.getIntOrFloatBitWidth() / 8;
    auto slmTy = MemRefType::get({slmBytes}, rewriter.getI8Type(), {}, 3);
    Value slm = memref::AllocaOp::create(rewriter, loc, slmTy);
    Value memDesc = xegpu::CreateMemDescOp::create(
        rewriter, loc,
        xegpu::MemDescType::get(rewriter.getContext(), slmShape, elemTy,
                                nullptr),
        slm);

    // This subgroup's tile starts at `subgroup_id` tiles into the scratch.
    Value sgId = gpu::SubgroupIdOp::create(rewriter, loc,
                                           rewriter.getIndexType(), nullptr);
    SmallVector<Value> base(rank);
    base[0] = arith::MulIOp::create(
        rewriter, loc, sgId,
        arith::ConstantIndexOp::create(rewriter, loc, sgShape[0]));
    for (int64_t d = 1; d < rank; ++d)
      base[d] = arith::ConstantIndexOp::create(rewriter, loc, 0);

    Value laneId = gpu::LaneIdOp::create(rewriter, loc, rewriter.getIndexType(),
                                         /*upperBound=*/mlir::IntegerAttr());
    auto dynamicOffsets = rewriter.getDenseI64ArrayAttr(
        SmallVector<int64_t>(rank, ShapedType::kDynamic));

    // Adds this subgroup's base to one distribution unit's coordinates.
    auto withBase = [&](ArrayRef<Value> coords) {
      SmallVector<Value> offsets;
      for (auto [coord, b] : llvm::zip_equal(coords, base))
        offsets.push_back(arith::AddIOp::create(rewriter, loc, coord, b));
      return offsets;
    };

    // Write phase: every lane stores the pieces `input_layout` gives it.
    auto storeCoords =
        inputLayout.computeDistributedCoords(rewriter, loc, laneId, sgShape);
    if (failed(storeCoords))
      return rewriter.notifyMatchFailure(
          op, "failed to compute the input_layout coordinates");
    SmallVector<int64_t> inputLaneLayout =
        inputLayout.getEffectiveLaneLayoutAsInt();
    SmallVector<int64_t> inputLaneData =
        inputLayout.getEffectiveLaneDataAsInt();
    Value fragment =
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getSource()),
                    *distInputTy);
    for (auto [unit, coords] : llvm::enumerate(*storeCoords)) {
      LaneFragmentPiece piece =
          getLaneFragmentPiece(unit, sgShape, inputLaneLayout, inputLaneData);
      Value data = fragment;
      if (piece.sizes != SmallVector<int64_t>(distInputTy->getShape()))
        data = vector::ExtractStridedSliceOp::create(
            rewriter, loc, fragment, piece.offsets, piece.sizes,
            SmallVector<int64_t>(rank, 1));
      xegpu::StoreMatrixOp::create(rewriter, loc, TypeRange{}, data, memDesc,
                                   ValueRange(withBase(coords)), dynamicOffsets,
                                   nullptr, xegpu::DistributeLayoutAttr{});
    }

    // The scratch is only exchanged between the lanes of one subgroup, which is
    // a single hardware thread, so ordering the write before the read is enough
    // and no workgroup barrier is needed.
    xegpu::FenceOp::create(rewriter, loc, xegpu::MemorySpace::SLM,
                           xegpu::FenceScope::Workgroup);

    // Read phase: every lane loads the pieces `target_layout` gives it.
    auto loadCoords =
        targetLayout.computeDistributedCoords(rewriter, loc, laneId, sgShape);
    if (failed(loadCoords))
      return rewriter.notifyMatchFailure(
          op, "failed to compute the target_layout coordinates");
    SmallVector<int64_t> targetLaneLayout =
        targetLayout.getEffectiveLaneLayoutAsInt();
    SmallVector<int64_t> targetLaneData =
        targetLayout.getEffectiveLaneDataAsInt();
    Value result;
    if (loadCoords->size() > 1)
      result = arith::ConstantOp::create(rewriter, loc, *distTargetTy,
                                         rewriter.getZeroAttr(*distTargetTy));
    for (auto [unit, coords] : llvm::enumerate(*loadCoords)) {
      LaneFragmentPiece piece =
          getLaneFragmentPiece(unit, sgShape, targetLaneLayout, targetLaneData);
      auto pieceTy = VectorType::get(piece.sizes, elemTy);
      Value loaded = xegpu::LoadMatrixOp::create(
          rewriter, loc, pieceTy, memDesc, ValueRange(withBase(coords)),
          dynamicOffsets, nullptr, xegpu::DistributeLayoutAttr{});
      if (!result) {
        result = loaded;
        break;
      }
      result = vector::InsertStridedSliceOp::create(
          rewriter, loc, loaded, result, piece.offsets,
          SmallVector<int64_t>(rank, 1));
    }

    rewriter.replaceOp(op, castValueTo(rewriter,
                                       cast<TypedValue<VectorType>>(result),
                                       *distTargetTy));
    return success();
  }
};

/// `getEffectiveLaneDataAsInt` is empty when `lane_data` is unset, so the unit
/// check also rejects layouts that are not lane level.
static bool hasDefaultOrderAndUnitLaneData(xegpu::DistributeLayoutAttr layout) {
  if (layout.getRank() != 2)
    return false;
  return layout.getEffectiveLaneDataAsInt() == SmallVector<int64_t>{1, 1} &&
         layout.getEffectiveOrderAsInt() == SmallVector<int64_t>{1, 0};
}

/// The quantities every element-to-lane redistribution needs, see
/// `matchElementLaneRedistribution`.
struct ElementLaneRedistribution {
  /// Subgroup-level type of the converted value.
  VectorType valueType;
  /// `valueType` as distributed by `input_layout` and by `target_layout`.
  VectorType distributedInput;
  VectorType distributedTarget;
  /// Effective `lane_layout` of `input_layout` and of `target_layout`. These
  /// always differ, otherwise the conversion would already have folded.
  SmallVector<int64_t> inputLaneLayout;
  SmallVector<int64_t> targetLaneLayout;
  int64_t subgroupSize;
};

/// Recognizes an `xegpu.convert_layout` that redistributes individual elements
/// between the lanes of a subgroup, which is the common condition the three
/// slice-attributed lowerings below have.
/// Both input and target layouts must satisfy `hasDefaultOrderAndUnitLaneData`
/// and must be able to distribute the value, the two can only differ in which
/// lane owns which element.
static FailureOr<ElementLaneRedistribution>
matchElementLaneRedistribution(xegpu::ConvertLayoutOp op,
                               ConversionPatternRewriter &rewriter) {
  xegpu::DistributeLayoutAttr inputLayout = op.getEffectiveInputLayout();
  xegpu::DistributeLayoutAttr targetLayout = op.getTargetLayoutAttr();
  if (!hasDefaultOrderAndUnitLaneData(inputLayout) ||
      !hasDefaultOrderAndUnitLaneData(targetLayout))
    return rewriter.notifyMatchFailure(
        op, "both layouts must be rank 2 with effective lane_data [1, 1] and "
            "effective order [1, 0]");

  auto valueType = dyn_cast<VectorType>(op.getResult().getType());
  if (!valueType)
    return rewriter.notifyMatchFailure(op, "value type must be a vector");

  FailureOr<VectorType> distributedInput =
      xegpu::getDistVecTypeBasedOnLaneLayout(inputLayout, valueType);
  FailureOr<VectorType> distributedTarget =
      xegpu::getDistVecTypeBasedOnLaneLayout(targetLayout, valueType);
  if (failed(distributedInput) || failed(distributedTarget))
    return rewriter.notifyMatchFailure(
        op, "value type must be distributable by both layouts");

  const auto *uArch =
      xegpu::uArch::getUArch(xegpu::getChipStr(op).value_or(""));
  if (!uArch)
    return rewriter.notifyMatchFailure(
        op, "target attribute is required to determine the subgroup size");

  ElementLaneRedistribution redistribution;
  redistribution.valueType = valueType;
  redistribution.distributedInput = *distributedInput;
  redistribution.distributedTarget = *distributedTarget;
  redistribution.inputLaneLayout = inputLayout.getEffectiveLaneLayoutAsInt();
  redistribution.targetLaneLayout = targetLayout.getEffectiveLaneLayoutAsInt();
  redistribution.subgroupSize = uArch->getSubgroupSize();
  return redistribution;
}

/// Returns the lane stride of the single distributed dimension of `slice`, i.e.
/// the distance in lane ids between two adjacent coordinates along that
/// dimension. `slice` must have exactly one non-sliced dimension whose parent
/// `lane_layout` extent is greater than one; the stride is the product of the
/// parent `lane_layout` extents that precede it in the parent `order`.
///
/// Example: for
///   #xegpu.slice<#xegpu.layout<lane_layout = [8, 1, 2], lane_data = [4, 1, 1],
///                              order = [0, 2, 1]>, dims = [0]>
/// the only such dimension is parent dim 2, of extent 2. `order` makes dim 0
/// the fastest varying, with extent 8, so lanes 0..7 hold coordinate 0 and
/// lanes 8..15 hold coordinate 1: the stride is 8.
static FailureOr<int64_t> getDistributedDimLaneStride(xegpu::SliceAttr slice) {
  xegpu::SliceAttr flattened = slice.flatten();
  auto parent = dyn_cast<xegpu::LayoutAttr>(flattened.getParent());
  if (!parent)
    return failure();

  SmallVector<int64_t> parentLaneLayout = parent.getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> parentOrder = parent.getEffectiveOrderAsInt();
  if (parentLaneLayout.size() != parentOrder.size())
    return failure();

  ArrayRef<int64_t> slicedDims = flattened.getDims().asArrayRef();
  std::optional<int64_t> distributedDim;
  for (int64_t dim = 0, rank = static_cast<int64_t>(parentLaneLayout.size());
       dim < rank; ++dim) {
    if (llvm::is_contained(slicedDims, dim) || parentLaneLayout[dim] == 1)
      continue;
    if (distributedDim)
      return failure();
    distributedDim = dim;
  }
  if (!distributedDim)
    return failure();

  int64_t stride = 1;
  for (int64_t dim : parentOrder) {
    if (dim == *distributedDim)
      return stride;
    stride *= parentLaneLayout[dim];
  }
  return failure();
}

/// Distributes the slice-attributed `xegpu.convert_layout` whose source is
/// fully broadcast, i.e. every lane holds the whole value, onto the rows of a
/// subset of the lanes. Each lane keeps a single element, so no data crosses
/// lanes and one `vector.extract` suffices.
///
/// The input layout has effective `lane_layout` [1, 1], so the distributed
/// source is the whole value; the target has [n, 1], so lane `l` keeps row
/// `l % n` and the distributed result is `vector<1x1>`.
///
/// The source is flattened first because `xegpu-vector-linearize` cannot
/// linearize a `vector.extract` with a dynamic position out of a rank-2 value.
struct SgToLaneConvertLayoutBroadcastExtract
    : public OpConversionPattern<xegpu::ConvertLayoutOp> {
  using OpConversionPattern<xegpu::ConvertLayoutOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::ConvertLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr inputLayout = op.getEffectiveInputLayout();
    xegpu::DistributeLayoutAttr targetLayout = op.getTargetLayoutAttr();

    if (!isa<xegpu::SliceAttr>(inputLayout))
      return rewriter.notifyMatchFailure(op,
                                         "input_layout must be #xegpu.slice");
    if (!isa<xegpu::LayoutAttr>(targetLayout))
      return rewriter.notifyMatchFailure(op,
                                         "target_layout must be #xegpu.layout");

    FailureOr<ElementLaneRedistribution> redistribution =
        matchElementLaneRedistribution(op, rewriter);
    if (failed(redistribution))
      return failure();

    if (redistribution->inputLaneLayout != SmallVector<int64_t>{1, 1})
      return rewriter.notifyMatchFailure(
          op, "input_layout effective lane_layout must be [1, 1]");
    SmallVector<int64_t> targetLaneLayout = redistribution->targetLaneLayout;
    if (targetLaneLayout[0] <= 1 || targetLaneLayout[1] != 1)
      return rewriter.notifyMatchFailure(
          op, "target_layout effective lane_layout must be [n, 1] with n > 1");
    if (redistribution->distributedInput != redistribution->valueType)
      return rewriter.notifyMatchFailure(
          op, "distributed input_layout type must equal the value type");
    if (redistribution->distributedTarget.getShape() != ArrayRef<int64_t>{1, 1})
      return rewriter.notifyMatchFailure(
          op, "distributed target_layout type must be vector<1x1>");
    if (targetLaneLayout[0] > redistribution->subgroupSize)
      return rewriter.notifyMatchFailure(
          op, "target_layout effective lane_layout[0] must not exceed the "
              "subgroup size");

    VectorType valueType = redistribution->valueType;
    Location loc = op.getLoc();
    Value src =
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getSource()),
                    redistribution->distributedInput);
    auto flatType = VectorType::get({valueType.getNumElements()},
                                    valueType.getElementType());
    Value flat = vector::ShapeCastOp::create(rewriter, loc, flatType, src);
    Value laneId = gpu::LaneIdOp::create(rewriter, loc, rewriter.getIndexType(),
                                         /*upperBound=*/mlir::IntegerAttr());
    Value rowCount =
        arith::ConstantIndexOp::create(rewriter, loc, targetLaneLayout[0]);
    Value row = arith::RemUIOp::create(rewriter, loc, laneId, rowCount);
    Value element = vector::ExtractOp::create(rewriter, loc, flat,
                                              ArrayRef<OpFoldResult>{row});
    rewriter.replaceOpWithNewOp<vector::FromElementsOp>(
        op, redistribution->distributedTarget, element);
    return success();
  }
};

/// Distributes the slice-attributed `xegpu.convert_layout` whose source is
/// broadcast over two lane groups onto the rows of a subset of the lanes.
/// Column `c` of row `r` is owned by lane `r + c * stride`, where `stride` is
/// the lane stride of the input's distributed dimension (see
/// `getDistributedDimLaneStride`), so each lane extracts its own element and
/// gathers the columns of its row with one `gpu.shuffle idx` per column.
///
/// The input layout has effective `lane_layout` [1, 2], so the distributed
/// source holds one column per lane group; the target has [n, 1], so lane `l`
/// keeps row `l % n` of both columns and the distributed result is
/// `vector<1x2>`.
///
///   xegpu.convert_layout %src
///     <{input_layout = #xegpu.slice<#xegpu.layout<lane_layout = [8, 1, 2],
///                                                 lane_data = [4, 1, 1],
///                                                 order = [0, 2, 1]>,
///                                   dims = [0]>,
///       target_layout = #xegpu.layout<lane_layout = [8, 1],
///                                     lane_data = [1, 1]>}>
///     : vector<8x2xf8E8M0FNU>
///
/// becomes, with lane `l` holding all 8 rows of column `l / 8`:
///
///   %flat   = vector.shape_cast %src : vector<8x1xf8E8M0FNU> to
///             vector<8xf8E8M0FNU>
///   %lane   = gpu.lane_id
///   %row    = arith.remui %lane, %c8 : index
///   %own    = vector.extract %flat[%row] : f8E8M0FNU from
///             vector<8xf8E8M0FNU>
///   %rowI32 = arith.index_cast %row : index to i32
///   %owner1 = arith.addi %rowI32, %c8_i32 : i32
///   %col0, %v0 = gpu.shuffle idx %own, %rowI32, %c16_i32 : f8E8M0FNU
///   %col1, %v1 = gpu.shuffle idx %own, %owner1, %c16_i32 : f8E8M0FNU
///   %res    = vector.from_elements %col0, %col1 : vector<1x2xf8E8M0FNU>
///
/// The source is flattened first because `xegpu-vector-linearize` cannot
/// linearize a `vector.extract` with a dynamic position out of a rank-2 value.
///
/// All lanes gather every column, including the one they already hold, so that
/// lanes outside the target `lane_layout` hold replicas as partial lane layouts
/// require.
struct SgToLaneConvertLayoutPartialBroadcastExtractShuffle
    : public OpConversionPattern<xegpu::ConvertLayoutOp> {
  using OpConversionPattern<xegpu::ConvertLayoutOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::ConvertLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr inputLayout = op.getEffectiveInputLayout();
    xegpu::DistributeLayoutAttr targetLayout = op.getTargetLayoutAttr();

    auto inputSlice = dyn_cast<xegpu::SliceAttr>(inputLayout);
    if (!inputSlice)
      return rewriter.notifyMatchFailure(op,
                                         "input_layout must be #xegpu.slice");
    if (!isa<xegpu::LayoutAttr>(targetLayout))
      return rewriter.notifyMatchFailure(op,
                                         "target_layout must be #xegpu.layout");

    FailureOr<ElementLaneRedistribution> redistribution =
        matchElementLaneRedistribution(op, rewriter);
    if (failed(redistribution))
      return failure();

    VectorType valueType = redistribution->valueType;
    Type elementType = valueType.getElementType();
    if (!elementType.isIntOrFloat() ||
        !llvm::is_contained({8u, 16u, 32u, 64u},
                            elementType.getIntOrFloatBitWidth()))
      return rewriter.notifyMatchFailure(
          op, "element type must be an int or float of bit width 8, 16, 32 or "
              "64 to be carried by gpu.shuffle");

    if (redistribution->inputLaneLayout != SmallVector<int64_t>{1, 2})
      return rewriter.notifyMatchFailure(
          op, "input_layout effective lane_layout must be [1, 2]");
    SmallVector<int64_t> targetLaneLayout = redistribution->targetLaneLayout;
    if (targetLaneLayout[0] <= 1 || targetLaneLayout[1] != 1)
      return rewriter.notifyMatchFailure(
          op, "target_layout effective lane_layout must be [n, 1] with n > 1");
    if (redistribution->distributedInput.getShape() !=
        ArrayRef<int64_t>{valueType.getDimSize(0), 1})
      return rewriter.notifyMatchFailure(
          op, "distributed input_layout type must be vector<shape[0]x1>");
    if (redistribution->distributedTarget.getShape() != ArrayRef<int64_t>{1, 2})
      return rewriter.notifyMatchFailure(
          op, "distributed target_layout type must be vector<1x2>");

    FailureOr<int64_t> stride = getDistributedDimLaneStride(inputSlice);
    if (failed(stride))
      return rewriter.notifyMatchFailure(
          op, "input_layout parent must have exactly one non-sliced dimension "
              "with lane_layout extent greater than one");
    // The two broadcast groups must together cover the whole subgroup, so that
    // lane `r + c * stride` is the lane holding column `c` of row `r`.
    if (*stride * redistribution->inputLaneLayout[1] !=
        redistribution->subgroupSize)
      return rewriter.notifyMatchFailure(
          op, "input_layout distributed dimension lane stride times its extent "
              "must equal the subgroup size");
    // Lane `r + c * stride` must hold row `r`, i.e. (r + stride) %
    // lane_layout[0] must be r, which requires the row count to divide the
    // stride.
    if (*stride % targetLaneLayout[0] != 0)
      return rewriter.notifyMatchFailure(
          op, "target_layout effective lane_layout[0] must divide the "
              "input_layout distributed dimension lane stride");

    Location loc = op.getLoc();
    Value src =
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getSource()),
                    redistribution->distributedInput);
    auto flatType =
        VectorType::get({redistribution->distributedInput.getNumElements()},
                        valueType.getElementType());
    Value flat = vector::ShapeCastOp::create(rewriter, loc, flatType, src);
    Value laneId = gpu::LaneIdOp::create(rewriter, loc, rewriter.getIndexType(),
                                         /*upperBound=*/mlir::IntegerAttr());
    Value rowCount =
        arith::ConstantIndexOp::create(rewriter, loc, targetLaneLayout[0]);
    Value row = arith::RemUIOp::create(rewriter, loc, laneId, rowCount);
    Value own = vector::ExtractOp::create(rewriter, loc, flat,
                                          ArrayRef<OpFoldResult>{row});
    // Gather column `c` of `row` from lane `row + c * stride`, which owns it.
    Type i32Type = rewriter.getI32Type();
    Value width = arith::ConstantIntOp::create(rewriter, loc, i32Type,
                                               redistribution->subgroupSize);
    Value rowI32 = arith::IndexCastOp::create(rewriter, loc, i32Type, row);
    Value strideI32 =
        arith::ConstantIntOp::create(rewriter, loc, i32Type, *stride);
    Value otherOwner = arith::AddIOp::create(rewriter, loc, rowI32, strideI32);
    Value column0 = gpu::ShuffleOp::create(rewriter, loc, own, rowI32, width,
                                           gpu::ShuffleMode::IDX)
                        .getShuffleResult();
    Value column1 = gpu::ShuffleOp::create(rewriter, loc, own, otherOwner,
                                           width, gpu::ShuffleMode::IDX)
                        .getShuffleResult();
    rewriter.replaceOpWithNewOp<vector::FromElementsOp>(
        op, redistribution->distributedTarget, ValueRange{column0, column1});
    return success();
  }
};

/// Distributes the slice-attributed `xegpu.convert_layout` whose source is
/// fully broadcast and whose target splits the two columns of the value over
/// two lane groups. Each lane keeps one whole column, which is a stride-2
/// subset of the row-major source, so the two columns are separated with one
/// `vector.deinterleave` and the lane's group selects between them.
///
/// The input layout has effective `lane_layout` [1, 1], so the distributed
/// source is the whole value; the target has [1, 2] and its two groups tile the
/// subgroup, so the first half of the lanes keeps column 0 and the second half
/// column 1, one column per lane.
struct SgToLaneConvertLayoutDeinterleaveSelect
    : public OpConversionPattern<xegpu::ConvertLayoutOp> {
  using OpConversionPattern<xegpu::ConvertLayoutOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::ConvertLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    xegpu::DistributeLayoutAttr inputLayout = op.getEffectiveInputLayout();
    xegpu::DistributeLayoutAttr targetLayout = op.getTargetLayoutAttr();

    if (!isa<xegpu::SliceAttr>(inputLayout))
      return rewriter.notifyMatchFailure(op,
                                         "input_layout must be #xegpu.slice");
    auto targetSlice = dyn_cast<xegpu::SliceAttr>(targetLayout);
    if (!targetSlice)
      return rewriter.notifyMatchFailure(op,
                                         "target_layout must be #xegpu.slice");

    FailureOr<ElementLaneRedistribution> redistribution =
        matchElementLaneRedistribution(op, rewriter);
    if (failed(redistribution))
      return failure();

    VectorType valueType = redistribution->valueType;
    if (redistribution->inputLaneLayout != SmallVector<int64_t>{1, 1})
      return rewriter.notifyMatchFailure(
          op, "input_layout effective lane_layout must be [1, 1]");
    SmallVector<int64_t> targetLaneLayout = redistribution->targetLaneLayout;
    if (targetLaneLayout != SmallVector<int64_t>{1, 2})
      return rewriter.notifyMatchFailure(
          op, "target_layout effective lane_layout must be [1, 2]");
    if (redistribution->distributedInput != valueType)
      return rewriter.notifyMatchFailure(
          op, "distributed input_layout type must equal the value type");
    if (redistribution->distributedTarget.getShape() !=
        ArrayRef<int64_t>{valueType.getDimSize(0), 1})
      return rewriter.notifyMatchFailure(
          op, "distributed target_layout type must be vector<shape[0]x1>");

    FailureOr<int64_t> stride = getDistributedDimLaneStride(targetSlice);
    if (failed(stride))
      return rewriter.notifyMatchFailure(
          op, "target_layout parent must have exactly one non-sliced dimension "
              "with lane_layout extent greater than one");
    // The two lane groups must together cover the whole subgroup, so that
    // `lane_id / stride` is the index of the column the lane keeps.
    if (*stride * targetLaneLayout[1] != redistribution->subgroupSize)
      return rewriter.notifyMatchFailure(
          op, "target_layout distributed dimension lane stride times its "
              "extent must equal the subgroup size");

    Location loc = op.getLoc();
    Value src =
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getSource()),
                    redistribution->distributedInput);
    auto flatType = VectorType::get({valueType.getNumElements()},
                                    valueType.getElementType());
    Value flat = vector::ShapeCastOp::create(rewriter, loc, flatType, src);
    auto deinterleaved = vector::DeinterleaveOp::create(rewriter, loc, flat);
    Value laneId = gpu::LaneIdOp::create(rewriter, loc, rewriter.getIndexType(),
                                         /*upperBound=*/mlir::IntegerAttr());
    Value strideVal = arith::ConstantIndexOp::create(rewriter, loc, *stride);
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value group = arith::DivUIOp::create(rewriter, loc, laneId, strideVal);
    Value isFirstGroup = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::eq, group, zero);
    Value selected = arith::SelectOp::create(rewriter, loc, isFirstGroup,
                                             deinterleaved.getResultEven(),
                                             deinterleaved.getResultOdd());
    rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(
        op, redistribution->distributedTarget, selected);
    return success();
  }
};

// Trivially distribute `vector.interleave`
struct SgToLaneVectorInterleave
    : public OpConversionPattern<vector::InterleaveOp> {
  using OpConversionPattern<vector::InterleaveOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::InterleaveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto newOp = vector::InterleaveOp::create(
        rewriter, op.getLoc(), adaptor.getLhs(), adaptor.getRhs());
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

// Trivially distribute `vector.deinterleave`
struct SgToLaneVectorDeinterleave
    : public OpConversionPattern<vector::DeinterleaveOp> {
  using OpConversionPattern<vector::DeinterleaveOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(vector::DeinterleaveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto newOp = vector::DeinterleaveOp::create(rewriter, op.getLoc(),
                                                adaptor.getSource());
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

struct SgToLaneDpasMx : public OpConversionPattern<xegpu::DpasMxOp> {
  using OpConversionPattern<xegpu::DpasMxOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(xegpu::DpasMxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const auto *uArch =
        xegpu::uArch::getUArch(xegpu::getChipStr(op).value_or(""));
    if (!uArch)
      return failure();
    if (!uArch->isSupportedInstruction(
            xegpu::uArch::InstructionKind::SubgroupScaledMatrixMultiplyAcc))
      return rewriter.notifyMatchFailure(
          op, "target uArch does not support scaled subgroup mma");
    // Check if the op has A, B and CD layouts attached.
    auto layoutA = cast<xegpu::LayoutAttr>(op.getLayoutAAttr());
    auto layoutB = cast<xegpu::LayoutAttr>(op.getLayoutBAttr());
    auto layoutCd = cast<xegpu::LayoutAttr>(op.getLayoutCdAttr());
    if (!layoutA || !layoutB || !layoutCd)
      return rewriter.notifyMatchFailure(
          op, "missing required layout attributes for DpasMxOp distribution");

    // Retrieve expected types, according to anchor layouts.
    auto expected1DTypeResult =
        xegpu::getDistributedVectorType(op.getType(), layoutCd);
    auto expected1DTypeA =
        xegpu::getDistributedVectorType(op.getA().getType(), layoutA);
    auto expected1DTypeB =
        xegpu::getDistributedVectorType(op.getB().getType(), layoutB);

    VectorType expected1DTypeScaleA, expected1DTypeScaleB;
    if (op.getScaleA()) {
      auto layoutScaleA = cast<xegpu::LayoutAttr>(op.getLayoutAScaleAttr());
      auto expected1DTypeScaleAOrFailure = xegpu::getDistributedVectorType(
          cast<VectorType>(op.getScaleA().getType()), layoutScaleA);
      if (failed(expected1DTypeScaleAOrFailure))
        return rewriter.notifyMatchFailure(
            op, "failed to calculate expected 1D vector type for scale A");
      expected1DTypeScaleA = expected1DTypeScaleAOrFailure.value();
    }
    if (op.getScaleB()) {
      auto layoutScaleB = cast<xegpu::LayoutAttr>(op.getLayoutBScaleAttr());
      auto expected1DTypeScaleBOrFailure = xegpu::getDistributedVectorType(
          cast<VectorType>(op.getScaleB().getType()), layoutScaleB);
      if (failed(expected1DTypeScaleBOrFailure))
        return rewriter.notifyMatchFailure(
            op, "failed to calculate expected 1D vector type for scale B");
      expected1DTypeScaleB = expected1DTypeScaleBOrFailure.value();
    }

    auto expectedNDTypeResult =
        xegpu::getDistVecTypeBasedOnLaneLayout(layoutCd, op.getType());
    if (failed(expected1DTypeResult) || failed(expected1DTypeA) ||
        failed(expected1DTypeB))
      return rewriter.notifyMatchFailure(
          op,
          "failed to calculate supported workitem 1D vector types for DpasOp "
          "from layouts");
    if (failed(expectedNDTypeResult))
      return rewriter.notifyMatchFailure(
          op, "unable to compute expected workitem vector type for DpasOp from "
              "lane layout");

    // Validate bit widths match uArch packed format requirements
    const auto *uArchInstruction = dyn_cast<
        xegpu::uArch::SubgroupScaledMatrixMultiplyAcc>(uArch->getInstruction(
        xegpu::uArch::InstructionKind::SubgroupScaledMatrixMultiplyAcc));
    assert(uArchInstruction);
    auto wiAType = expected1DTypeA.value();
    auto wiBType = expected1DTypeB.value();
    // Calculate total packed bit width = element bit width * vector size
    unsigned aPackedBitWidth =
        wiAType.getElementTypeBitWidth() * wiAType.getNumElements();
    unsigned bPackedBitWidth =
        wiBType.getElementTypeBitWidth() * wiBType.getNumElements();
    if (aPackedBitWidth % uArchInstruction->getPackedFormatBitSizeA())
      return rewriter.notifyMatchFailure(
          op, "A operand packed bit width must be a multiple of uArch packed "
              "format requirement");
    if (bPackedBitWidth % uArchInstruction->getPackedFormatBitSizeB())
      return rewriter.notifyMatchFailure(
          op, "B operand packed bit width must be a multiple of uArch packed "
              "format requirement");

    auto newOp = xegpu::DpasMxOp::create(
        rewriter, op->getLoc(), expected1DTypeResult.value(),
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getA()),
                    expected1DTypeA.value()),
        castValueTo(rewriter, cast<TypedValue<VectorType>>(adaptor.getB()),
                    expected1DTypeB.value()),
        op.getAcc()
            ? castValueTo(rewriter,
                          cast<TypedValue<VectorType>>(adaptor.getAcc()),
                          expected1DTypeResult.value())
            : nullptr,

        op.getScaleA()
            ? castValueTo(rewriter,
                          cast<TypedValue<VectorType>>(adaptor.getScaleA()),
                          expected1DTypeScaleA)
            : nullptr,
        op.getScaleB()
            ? castValueTo(rewriter,
                          cast<TypedValue<VectorType>>(adaptor.getScaleB()),
                          expected1DTypeScaleB)
            : nullptr,
        /** layoutA**/ nullptr,
        /** layoutB**/ nullptr, /** layoutCd**/ nullptr,
        /** layoutAScale**/ nullptr, /** layoutBScale**/ nullptr);
    // Explicitly set the new types to enable correct type materializations.
    rewriter.replaceOp(op, castValueTo(rewriter, newOp.getResult(),
                                       expectedNDTypeResult.value()));
    return success();
  }
};

struct XeGPUSgToLaneDistributePass
    : public xegpu::impl::XeGPUSgToLaneDistributeBase<
          XeGPUSgToLaneDistributePass> {
  void runOnOperation() override;
};

} // namespace

void XeGPUSgToLaneDistributePass::runOnOperation() {

  // Recover temporary operand layouts for usage in patterns.
  Operation *root = getOperation();
  if (!xegpu::recoverTemporaryLayouts(root)) {
    signalPassFailure();
    return;
  }

  // Collect existing UnrealizedConversionCastOps. These must be preserved.
  llvm::SmallSetVector<UnrealizedConversionCastOp, 8> existingCasts;
  root->walk(
      [&](UnrealizedConversionCastOp castOp) { existingCasts.insert(castOp); });
  // Perform a structural type conversion to convert structural ops to have WI
  // types. This will insert UnrealizedConversionCastOps to make the IR
  // valid.
  {
    ConversionTarget target(getContext());
    TypeConverter typeConverter;
    RewritePatternSet patterns(&getContext());
    // Source (N:1) and target (1:1) materializations using
    // UnrealizedConversionCastOp.
    auto materializeCast = [](OpBuilder &builder, Type type, ValueRange inputs,
                              Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
          .getResult(0);
    };
    typeConverter.addSourceMaterialization(materializeCast);
    typeConverter.addTargetMaterialization(materializeCast);
    xegpu::populateXeGPUSgToLaneDistributeTypeConversions(typeConverter, root);
    scf::populateSCFStructuralTypeConversionsAndLegality(typeConverter,
                                                         patterns, target);
    xegpu::populateXeGPUSgToLaneDistributeTypeConversionAndLegality(
        typeConverter, patterns, target, root);
    target.addLegalOp<UnrealizedConversionCastOp>();
    // Fold only after the patterns. A fold builds new ops without the
    // temporary layout attribute, so they are never distributed. For example,
    // an all-ones vector.constant_mask folds to an arith.constant that stays
    // at subgroup size behind an unrealized cast.
    ConversionConfig config;
    config.foldingMode = DialectConversionFoldingMode::AfterPatterns;
    if (failed(
            applyPartialConversion(root, target, std::move(patterns), config)))
      return signalPassFailure();
  }
  // Fold cancelling cast chains and erase dead casts.
  xegpu::cleanupUnrealizedConversionCasts(root, existingCasts);
  xegpu::removeTemporaryLayoutAttrs(getOperation());
}

void xegpu::populateXeGPUSgToLaneDistributeTypeConversions(
    TypeConverter &typeConverter, Operation *topLevelOp) {
  // Pass through any type by default; more specific conversions registered
  // below override this for TensorDescType and (distributing) VectorType.
  typeConverter.addConversion([](Type type) -> Type { return type; });
  // For TensorDescType, drop the layout attribute if any.
  typeConverter.addConversion([](TensorDescType type) -> Type {
    if (type.getLayoutAttr()) {
      return type.dropLayouts();
    }
    return type;
  });
  // For VectorType, distribute based on the lane layout (1:1 shape-changing
  // conversion). Uses xegpu::addVectorTypeConversion with a pre-computed
  // map for SCF loop block args (see precomputeLoopBlockArgTypes for the
  // rationale).
  auto getSubShapeAndCount = [](VectorType vecTy,
                                xegpu::DistributeLayoutAttr layout)
      -> std::pair<SmallVector<int64_t>, int> {
    auto distTyOrFailure = getDistVecTypeBasedOnLaneLayout(layout, vecTy);
    if (failed(distTyOrFailure))
      return {{}, 0};
    return {SmallVector<int64_t>(distTyOrFailure->getShape()), 1};
  };
  auto loopArgTypes =
      xegpu::precomputeLoopBlockArgTypes(topLevelOp, getSubShapeAndCount);
  xegpu::addVectorTypeConversion(typeConverter, getSubShapeAndCount,
                                 std::move(loopArgTypes));
}

void xegpu::populateXeGPUSgToLaneDistributeTypeConversionAndLegality(
    TypeConverter &typeConverter, RewritePatternSet &patterns,
    ConversionTarget &target, Operation *topLevelOp) {
  populateXeGPUSgToLaneDistributeTypeConversions(typeConverter, topLevelOp);
  // CreateNdDescOp is legal only if its result type has no layout attribute.
  target.addDynamicallyLegalOp<xegpu::CreateNdDescOp>(
      [&](xegpu::CreateNdDescOp op) { return !op.getType().getLayoutAttr(); });
  // Any anchor XeGPU op is legal only if it has no anchor layout.
  target.addDynamicallyLegalDialect<xegpu::XeGPUDialect>([](Operation *op) {
    if (isa<xegpu::ConvertLayoutOp>(op))
      return false;
    auto anchorOp = dyn_cast<AnchorLayoutInterface>(op);
    if (!anchorOp)
      return true;
    return !anchorOp.getAnchorLayout();
  });
  // Arith constants are legal only if they have no temporary layout attribute.
  target.addDynamicallyLegalOp<arith::ConstantOp>(
      [=](arith::ConstantOp op) -> bool {
        // If the result type is not a vector, it's legal.
        if (!isa<VectorType>(op.getResult().getType()))
          return true;
        return !xegpu::getTemporaryLayout(dyn_cast<OpResult>(op.getResult()));
      });
  // In math and arith dialects, only handle elementwise ops with a single
  // result and with a result layout attribute.
  target.addDynamicallyLegalDialect<math::MathDialect, arith::ArithDialect>(
      [=](Operation *op) -> std::optional<bool> {
        // Only handle elementwise mappable ops
        if (!OpTrait::hasElementwiseMappableTraits(op))
          return true;
        // Only handle ops with single vector result
        if (op->getNumResults() != 1)
          return true;

        VectorType resultType =
            dyn_cast<VectorType>(op->getResult(0).getType());
        if (!resultType)
          return true;

        // Check if all operands are vectors of the same shape
        for (Value operand : op->getOperands()) {
          VectorType operandType = dyn_cast<VectorType>(operand.getType());
          if (!operandType || operandType.getShape() != resultType.getShape()) {
            return true;
          }
        }
        return !xegpu::getTemporaryLayout(dyn_cast<OpResult>(op->getResult(0)));
      });
  // vector::ReductionOp is legal only if its source has no distribute layout
  // attribute.
  target.addDynamicallyLegalOp<vector::ReductionOp>(
      [=](vector::ReductionOp op) -> bool {
        auto layout = xegpu::getDistributeLayoutAttr(op.getVector());
        return !layout;
      });
  // vector::MultiDimReductionOp op legality.
  target.addDynamicallyLegalOp<vector::MultiDimReductionOp>(
      [=](vector::MultiDimReductionOp op) -> bool {
        return !isValidSubgroupMultiReductionOp(op);
      });
  target.addDynamicallyLegalOp<vector::CreateMaskOp, vector::ConstantMaskOp,
                               vector::TransposeOp, vector::BitCastOp,
                               vector::ShapeCastOp, vector::StepOp,
                               vector::BroadcastOp>([=](Operation *op) -> bool {
    return !xegpu::getTemporaryLayout(op->getOpResult(0));
  });
  target.addDynamicallyLegalOp<vector::ExtractOp>(
      [=](vector::ExtractOp op) -> bool {
        if (!isa<VectorType>(op.getType()))
          return true;
        return !xegpu::getTemporaryLayout(op->getOpResult(0));
      });
  target.addDynamicallyLegalOp<vector::InsertOp>(
      [=](vector::InsertOp op) -> bool {
        return !xegpu::getTemporaryLayout(op->getOpResult(0));
      });
  target.addDynamicallyLegalOp<vector::ExtractStridedSliceOp>(
      [=](vector::ExtractStridedSliceOp op) -> bool {
        return !xegpu::getTemporaryLayout(op->getOpResult(0));
      });
  target.addDynamicallyLegalOp<vector::InsertStridedSliceOp>(
      [=](vector::InsertStridedSliceOp op) -> bool {
        return !xegpu::getTemporaryLayout(op->getOpResult(0));
      });
  target.addDynamicallyLegalOp<vector::InterleaveOp, vector::DeinterleaveOp>(
      [=](Operation *op) -> bool {
        return !xegpu::getTemporaryLayout(op->getOpResult(0));
      });
  target.markUnknownOpDynamicallyLegal([](Operation *op) { return true; });
  patterns
      .add<SgToLaneCreateNdDesc, SgToLaneLoadNd, SgToLaneStoreNd, SgToLaneDpas,
           SgToLaneElementWise, SgToLaneArithConstant, SgToLanePrefetchNd,
           SgToLaneLoadGather, SgToLaneStoreScatter, SgToLaneVectorReduction,
           SgToLaneMultiDimReduction, SgToLaneVectorExtract,
           SgToLaneVectorInsert, SgToLaneVectorExtractStridedSlice,
           SgToLaneVectorInsertStridedSlice, SgToLaneLoadMatrix,
           SgToLaneStoreMatrix, SgToLaneConvertLayout, SgToLaneVectorTranspose,
           SgToLaneVectorBitcast, SgToLaneVectorStep, SgToLaneVectorShapeCast,
           SgToLaneBroadcast, SgToLaneCreateMask<vector::CreateMaskOp>,
           SgToLaneCreateMask<vector::ConstantMaskOp>,
           SgToLaneVectorDeinterleave, SgToLaneVectorInterleave, SgToLaneDpasMx,
           SgToLaneConvertLayoutBroadcastExtract,
           SgToLaneConvertLayoutPartialBroadcastExtractShuffle,
           SgToLaneConvertLayoutDeinterleaveSelect>(typeConverter,
                                                    patterns.getContext());
  // The SLM round-trip handles any pair of layouts but pays for a memory
  // round-trip, so it only runs when every pattern above has declined.
  patterns.add<SgToLaneConvertLayoutViaSLM>(typeConverter,
                                            patterns.getContext(),
                                            /*benefit=*/PatternBenefit(0));
}
