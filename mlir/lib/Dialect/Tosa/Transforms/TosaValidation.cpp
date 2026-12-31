//===- TosaValidation.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Validate if TOSA dialect input matches with the specification for given
// requirements.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tosa/IR/TargetEnv.h"
#include "mlir/Dialect/Tosa/IR/TosaProfileCompliance.h"
#include "mlir/Dialect/Tosa/Transforms/Passes.h"

#include <string>
#include <type_traits>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Dialect/Tosa/Utils/ConversionUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"

#define GEN_PASS_DEF_TOSAVALIDATION
#include "mlir/Dialect/Tosa/Transforms/Passes.h.inc"

using namespace mlir;
using namespace mlir::tosa;

namespace {

static LogicalResult
checkConstantOperands(Operation *op, ArrayRef<unsigned int> operandIndices) {
  for (const auto index : operandIndices) {
    Attribute attr;
    if (!matchPattern(op->getOperand(index), m_Constant(&attr))) {
      return op->emitOpError("expected compile time resolvable constant, but "
                             "got variable value for operand #")
             << index;
    }
  }
  return success();
}

static LogicalResult checkConstantOperandMul(Operation *op,
                                             const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) && isa<tosa::MulOp>(op)) {
    // Check 'shift'
    return checkConstantOperands(op, {2});
  }
  return success();
}

static LogicalResult checkConstantOperandTable(Operation *op,
                                               const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) && isa<tosa::TableOp>(op)) {
    // Check 'table'
    return checkConstantOperands(op, {1});
  }
  return success();
}

static LogicalResult checkConstantOperandPad(Operation *op,
                                             const TargetEnv &env) {
  if (auto padOp = dyn_cast<tosa::PadOp>(op)) {
    // Assume this op is zero-padding if padConst is not presented
    if (!env.allows(Extension::dynamic) && padOp.getPadConst())
      // Check 'pad_const'
      // Note: 'padding' (operand 1) is not checked as it is a tosa.shape type
      return checkConstantOperands(op, {2});
  }
  return success();
}

static LogicalResult checkConstantOperandRescale(Operation *op,
                                                 const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) && isa<tosa::RescaleOp>(op)) {
    // Check 'multiplier', 'shift', 'input_zp' and 'output_zp'
    return checkConstantOperands(op, {1, 2, 3, 4});
  }
  return success();
}

template <typename T>
static LogicalResult checkConstantOperandConvOps(Operation *op,
                                                 const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) && isa<T>(op)) {
    // Check 'input_zp' and 'weight_zp'
    return checkConstantOperands(op, {3, 4});
  }
  return success();
}

static LogicalResult checkConstantOperandMatMul(Operation *op,
                                                const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) &&
      isa<tosa::MatMulOp, tosa::MatMulTOp>(op)) {
    // Check 'A_zp' and 'B_zp'
    return checkConstantOperands(op, {2, 3});
  }
  return success();
}

static LogicalResult
checkConstantOperandRowGatherBlockScaled(Operation *op, const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) &&
      isa<tosa::RowGatherBlockScaledOp>(op)) {
    auto rowGatherOp = cast<tosa::RowGatherBlockScaledOp>(op);
    const unsigned rowCountIndex = rowGatherOp.getValues().size() + 1;
    return checkConstantOperands(op, {rowCountIndex});
  }
  return success();
}

static LogicalResult checkConstantOperandRowGather(Operation *op,
                                                   const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) && isa<tosa::RowGatherOp>(op)) {
    // Check 'row_count'
    return checkConstantOperands(op, {2});
  }
  return success();
}

static LogicalResult checkConstantOperandAvgPool2d(Operation *op,
                                                   const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) && isa<tosa::AvgPool2dOp>(op)) {
    // Check 'input_zp' and 'output_zp'
    return checkConstantOperands(op, {1, 2});
  }
  return success();
}

static LogicalResult
checkConstantOperandAvgPool2dAdaptive(Operation *op, const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) && isa<tosa::AvgPool2dAdaptiveOp>(op)) {
    // Check 'input_zp' and 'output_zp'.
    // Note: 'kernel', 'stride', and 'pad' (operands 3, 4, 5) are not checked
    // as they are tosa.shape types.
    return checkConstantOperands(op, {1, 2});
  }
  return success();
}

static LogicalResult checkConstantOperandNegate(Operation *op,
                                                const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) && isa<tosa::NegateOp>(op)) {
    // Check 'input1_zp' and 'output_zp'
    return checkConstantOperands(op, {1, 2});
  }
  return success();
}

static LogicalResult checkConstantOperandSilceShape(Operation *op,
                                                    const TargetEnv &env) {
  if (!env.allows(Extension::dynamic) && isa<tosa::SliceShapeOp>(op)) {
    // Check 'start' and 'size'
    return checkConstantOperands(op, {1, 2});
  }
  return success();
}

// MATMUL's data type availability predates variadic batch support, so the
// generated availability checks cannot distinguish its 1.0 and 1.1 shapes.
static LogicalResult checkSpecificationVersionConstraint(Operation *op,
                                                         const TargetEnv &env) {
  auto matmul = dyn_cast<tosa::MatMulOp>(op);
  if (!matmul ||
      env.getSpecVersion().isBackwardsCompatibleWith(
          TosaSpecificationVersion(SpecificationVersion::V_1_1_DRAFT)))
    return success();

  auto aType = dyn_cast<RankedTensorType>(matmul.getA().getType());
  auto bType = dyn_cast<RankedTensorType>(matmul.getB().getType());
  auto outputType = dyn_cast<RankedTensorType>(matmul.getOutput().getType());
  auto getBatchDimOrDynamic = [](RankedTensorType type) {
    return type ? type.getDimSize(0) : ShapedType::kDynamic;
  };
  if ((!aType || aType.getRank() == 3) && (!bType || bType.getRank() == 3) &&
      (!outputType || outputType.getRank() == 3) &&
      succeeded(verifyCompatibleDims({getBatchDimOrDynamic(aType),
                                      getBatchDimOrDynamic(bType),
                                      getBatchDimOrDynamic(outputType)})))
    return success();

  return op->emitOpError(
      "MATMUL ranks other than 3 or batch broadcasting require TOSA "
      "specification version 1.1.draft");
}

//===----------------------------------------------------------------------===//
// TOSA Validation Pass.
//===----------------------------------------------------------------------===//

struct TosaValidation : public tosa::impl::TosaValidationBase<TosaValidation> {
public:
  explicit TosaValidation() { populateConstantOperandChecks(); }

  explicit TosaValidation(const TosaValidationOptions &options)
      : TosaValidation() {
    this->strictOpSpecAlignment = options.strictOpSpecAlignment;
    this->allowInvalidOpDatatypeCombinations =
        options.allowInvalidOpDatatypeCombinations;
    this->validateFunctionSignature = options.validateFunctionSignature;
  }
  void runOnOperation() final;

  LogicalResult applyConstantOperandCheck(Operation *op) {
    for (auto &checker : constCheckers) {
      if (failed(checker(op, targetEnv)))
        return failure();
    }
    return success();
  }

  LogicalResult applyFunctionSignatureCheck(func::FuncOp op);
  LogicalResult applyLevelCheck(Operation *op);
  LogicalResult applyAttributeCheck(Operation *op);

  // check variable read/write data types against variable declarations
  LogicalResult applyVariableCheck(Operation *op);

  // check error if conditions
  LogicalResult applyErrorIfCheck(Operation *op);

private:
  void populateConstantOperandChecks() {
    constCheckers.emplace_back(checkConstantOperandMul);
    constCheckers.emplace_back(checkConstantOperandTable);
    constCheckers.emplace_back(checkConstantOperandPad);
    constCheckers.emplace_back(checkConstantOperandRescale);
    constCheckers.emplace_back(checkConstantOperandConvOps<tosa::Conv2DOp>);
    constCheckers.emplace_back(checkConstantOperandConvOps<tosa::Conv3DOp>);
    constCheckers.emplace_back(
        checkConstantOperandConvOps<tosa::DepthwiseConv2DOp>);
    constCheckers.emplace_back(
        checkConstantOperandConvOps<tosa::TransposeConv2DOp>);
    constCheckers.emplace_back(checkConstantOperandMatMul);
    constCheckers.emplace_back(checkConstantOperandRowGather);
    constCheckers.emplace_back(checkConstantOperandRowGatherBlockScaled);
    constCheckers.emplace_back(checkConstantOperandAvgPool2d);
    constCheckers.emplace_back(checkConstantOperandAvgPool2dAdaptive);
    constCheckers.emplace_back(checkConstantOperandNegate);
    constCheckers.emplace_back(checkConstantOperandSilceShape);
  }

  LogicalResult levelCheck(Operation *op, const int32_t calculatedValue,
                           const int32_t maxLevel, const StringRef inputName,
                           const StringRef levelName) {
    if (calculatedValue > maxLevel)
      return op->emitOpError()
             << "failed level check: " << inputName << " <= " << levelName
             << " (" << maxLevel << "), got " << calculatedValue;
    return success();
  }

  LogicalResult levelCheckKernel(Operation *op, int32_t v,
                                 const StringRef inputName) {
    return levelCheck(op, v, targetEnv.getLevel().MAX_KERNEL, inputName,
                      "MAX_KERNEL");
  }

  LogicalResult levelCheckStride(Operation *op, int32_t v,
                                 const StringRef inputName) {
    return levelCheck(op, v, targetEnv.getLevel().MAX_STRIDE, inputName,
                      "MAX_STRIDE");
  }

  LogicalResult levelCheckScale(Operation *op, int32_t v,
                                const StringRef inputName) {
    return levelCheck(op, v, targetEnv.getLevel().MAX_SCALE, inputName,
                      "MAX_SCALE");
  }

  LogicalResult levelCheckListSize(Operation *op, int32_t v,
                                   const StringRef inputName) {
    const std::string inputDesc =
        llvm::formatv("length(tensor_list_shape({0}))", inputName);
    return levelCheck(op, v, targetEnv.getLevel().MAX_TENSOR_LIST_SIZE,
                      inputDesc, "MAX_TENSOR_LIST_SIZE");
  }

  // Perform the Level Rank check on the tensor type.
  LogicalResult levelCheckRank(Operation *op, const Type typeToCheck,
                               const StringRef operandOrResult,
                               int32_t highest_rank) {
    if (ShapedType type = dyn_cast<ShapedType>(typeToCheck)) {
      if (!type.hasRank())
        return op->emitOpError() << "failed level check: unranked tensor";
      if (type.getRank() > highest_rank)
        return op->emitOpError() << "failed level check: " << operandOrResult
                                 << " rank(shape) <= MAX_RANK";
    }
    return success();
  }

  // Perform the Level Rank check on the tensor value.
  LogicalResult levelCheckRank(Operation *op, const Value &v,
                               const StringRef operandOrResult,
                               int32_t highest_rank) {
    return levelCheckRank(op, v.getType(), operandOrResult, highest_rank);
  }

  // Perform the Level tensor size check on the tensor type.
  LogicalResult levelCheckSize(Operation *op, const Type &typeToCheck,
                               const StringRef operandOrResult);

  // Perform the Level tensor size check on the tensor value.
  LogicalResult levelCheckSize(Operation *op, const Value &v,
                               const StringRef operandOrResult) {
    return levelCheckSize(op, v.getType(), operandOrResult);
  }

  // Perform the Level shape length check on a value.
  LogicalResult levelCheckShapeLength(Operation *op, const Type typeToCheck,
                                      const StringRef operandOrResult) {
    if (tosa::shapeType shapeType = dyn_cast<tosa::shapeType>(typeToCheck)) {
      if (shapeType.getRank() > targetEnv.getLevel().MAX_SHAPE_LEN)
        return op->emitOpError()
               << "failed shape type level check: " << typeToCheck
               << " exceeds MAX_SHAPE_LEN";
    }
    return success();
  }

  // Level check sizes of all operands and results of the operation.
  template <typename T>
  LogicalResult levelCheckSizes(T tosaOp) {
    auto op = tosaOp.getOperation();
    for (auto v : op->getOperands()) {
      if (failed(levelCheckSize(op, v, "operand")))
        return failure();
    }

    for (auto v : op->getResults()) {
      if (failed(levelCheckSize(op, v, "result")))
        return failure();
    }
    return success();
  }

  // Level check ranks of all operands, attribute and results of the operation.
  template <typename T>
  LogicalResult levelCheckRanks(T tosaOp) {
    auto op = tosaOp.getOperation();
    const TosaLevel tosaLevel = targetEnv.getLevel();
    for (auto v : op->getOperands()) {
      if (failed(levelCheckRank(op, v, "operand", tosaLevel.MAX_RANK)))
        return failure();
    }

    for (auto v : op->getResults()) {
      if (failed(levelCheckRank(op, v, "result", tosaLevel.MAX_RANK)))
        return failure();
    }
    return success();
  }
  // Level check shape lengths of all operands and results of an operation that
  // are tosa.shape type.
  template <typename T>
  LogicalResult levelCheckShapeLengths(T tosaOp) {
    for (const auto &v : tosaOp->getOperands()) {
      if (failed(levelCheckShapeLength(tosaOp, v.getType(), "operand")))
        return failure();
    }
    for (const auto &v : tosaOp->getResults()) {
      if (failed(levelCheckShapeLength(tosaOp, v.getType(), "result")))
        return failure();
    }

    return success();
  }

  // Level check ranks and sizes.
  LogicalResult levelCheckRanksAndSizes(Operation *op);

  // Pool Op: level check kernel/stride/pad values
  template <typename T>
  LogicalResult levelCheckPool(Operation *op) {
    if (auto poolOp = dyn_cast<T>(op)) {
      for (auto k : poolOp.getKernel()) {
        if (failed(levelCheckKernel(op, k, "kernel"))) {
          return failure();
        }
      }
      for (auto s : poolOp.getStride()) {
        if (failed(levelCheckStride(op, s, "stride"))) {
          return failure();
        }
      }
      for (auto p : poolOp.getPad()) {
        if (failed(levelCheckKernel(op, p, "pad"))) {
          return failure();
        }
      }
    }
    return success();
  }

  template <typename T>
  static constexpr bool IsSupportedAdaptivePoolOp =
      std::is_same_v<T, tosa::AvgPool2dAdaptiveOp> ||
      std::is_same_v<T, tosa::MaxPool2dAdaptiveOp>;

  template <typename T, typename std::enable_if<IsSupportedAdaptivePoolOp<T>,
                                                int>::type = 0>
  LogicalResult levelCheckAdaptivePool(Operation *op) {
    auto poolOp = dyn_cast<T>(op);
    if (!poolOp)
      return success();

    SmallVector<int64_t> kernelValues;
    if (tosa::getConstShapeValues(poolOp.getKernel().getDefiningOp(),
                                  kernelValues)) {
      for (const auto k : kernelValues)
        if (failed(levelCheckKernel(op, k, "kernel")))
          return failure();
    }

    SmallVector<int64_t> strideValues;
    if (tosa::getConstShapeValues(poolOp.getStride().getDefiningOp(),
                                  strideValues)) {
      for (const auto s : strideValues)
        if (failed(levelCheckStride(op, s, "stride")))
          return failure();
    }

    SmallVector<int64_t> padValues;
    if (tosa::getConstShapeValues(poolOp.getPad().getDefiningOp(), padValues)) {
      for (const auto p : padValues)
        if (failed(levelCheckKernel(op, p, "pad")))
          return failure();
    }

    return success();
  }

  // Conv Op: level check dilation/stride/pad values
  template <typename T>
  LogicalResult levelCheckConv(Operation *op) {
    if (auto convOp = dyn_cast<T>(op)) {

      for (auto k : convOp.getDilation()) {
        if (failed(levelCheckKernel(op, k, "dilation"))) {
          return failure();
        }
      }
      for (auto p : convOp.getPad()) {
        if (failed(levelCheckKernel(op, p, "pad"))) {
          return failure();
        }
      }
      for (auto s : convOp.getStride()) {
        if (failed(levelCheckStride(op, s, "stride"))) {
          return failure();
        }
      }
      auto dilation = convOp.getDilation();
      if (ShapedType weightType =
              dyn_cast<ShapedType>(op->getOperand(1).getType())) {
        auto shape = weightType.getShape();
        if (isa<tosa::Conv2DOp>(op)) {
          assert(shape.size() == 4);
          assert(dilation.size() == 2);
          if (failed(levelCheckKernel(op, dilation[0] * shape[1],
                                      "dilation_y * KH")) ||
              failed(levelCheckKernel(op, dilation[1] * shape[2],
                                      "dilation_x * KW")))
            return failure();
        } else if (isa<tosa::Conv3DOp>(op)) {
          assert(shape.size() == 5);
          assert(dilation.size() == 3);
          if (failed(levelCheckKernel(op, dilation[0] * shape[1],
                                      "dilation_d * KD")) ||
              failed(levelCheckKernel(op, dilation[1] * shape[2],
                                      "dilation_y * KH")) ||
              failed(levelCheckKernel(op, dilation[2] * shape[3],
                                      "dilation_x * KW")))
            return failure();
        } else if (isa<tosa::DepthwiseConv2DOp>(op)) {
          assert(shape.size() == 4);
          assert(dilation.size() == 2);
          if (failed(levelCheckKernel(op, dilation[0] * shape[0],
                                      "dilation_y * KH")) ||
              failed(levelCheckKernel(op, dilation[1] * shape[1],
                                      "dilation_x * KW")))
            return failure();
        }
      }
    }
    return success();
  }

  LogicalResult levelCheckConv2DBlockScaled(Operation *op) {
    auto convOp = dyn_cast<Conv2DBlockScaledOp>(op);
    if (!convOp)
      return success();

    SmallVector<int64_t> padValues;
    if (tosa::getConstShapeValues(convOp.getPad().getDefiningOp(), padValues)) {
      for (const auto p : padValues)
        if (failed(levelCheckKernel(op, p, "pad <= MAX_KERNEL")))
          return failure();
    }

    SmallVector<int64_t> strideValues;
    if (tosa::getConstShapeValues(convOp.getStride().getDefiningOp(),
                                  strideValues)) {
      for (const auto s : strideValues)
        if (failed(levelCheckKernel(op, s, "stride <= MAX_KERNEL")))
          return failure();
    }

    SmallVector<int64_t> dilationValues;
    if (tosa::getConstShapeValues(convOp.getDilation().getDefiningOp(),
                                  dilationValues)) {
      int64_t KH = ShapedType::kDynamic;
      int64_t KW = ShapedType::kDynamic;
      const ShapeAdaptor weightDataShape(convOp.getWeightData().getType());
      KH = weightDataShape.getDimSize(1);
      KW = weightDataShape.getDimSize(2);
      const ShapeAdaptor weightScaleShape(convOp.getWeightScale().getType());
      KH = ShapedType::isDynamic(KH) ? weightScaleShape.getDimSize(1) : KH;
      KW = ShapedType::isDynamic(KW) ? weightScaleShape.getDimSize(2) : KW;

      if (!ShapedType::isDynamic(KH) &&
          failed(levelCheckKernel(op, dilationValues[0] * KH,
                                  "dilation_y * KH <= MAX_KERNEL)")))
        return failure();

      if (!ShapedType::isDynamic(KW) &&
          failed(levelCheckKernel(op, dilationValues[1] * KW,
                                  "dilation_x * KW <= MAX_KERNEL)")))
        return failure();
    }

    return success();
  }

  // FFT op: level check H, W in input shape [N,H,W]
  template <typename T>
  LogicalResult levelCheckFFT(Operation *op) {
    if (isa<T>(op)) {
      for (auto v : op->getOperands()) {
        if (ShapedType type = dyn_cast<ShapedType>(v.getType())) {
          auto shape = type.getShape();
          assert(shape.size() == 3);
          if (failed(levelCheckKernel(op, shape[1], "H")) ||
              failed(levelCheckKernel(op, shape[2], "W"))) {
            return failure();
          }
        }
      }
    }
    return success();
  }

  // TransposeConv2d op: level check kH/kW, outpad, and stride
  LogicalResult levelCheckTransposeConv2d(Operation *op) {
    if (auto transpose = dyn_cast<tosa::TransposeConv2DOp>(op)) {
      if (ShapedType filterType =
              dyn_cast<ShapedType>(transpose.getWeight().getType())) {
        auto shape = filterType.getShape();
        assert(shape.size() == 4);
        // level check kernel sizes for kH and KW
        if (failed(levelCheckKernel(op, shape[1], "KH")) ||
            failed(levelCheckKernel(op, shape[2], "KW"))) {
          return failure();
        }
      }
      for (auto p : transpose.getOutPad()) {
        if (failed(levelCheckKernel(op, p, "pad"))) {
          return failure();
        }
      }
      for (auto s : transpose.getStride()) {
        if (failed(levelCheckStride(op, s, "stride"))) {
          return failure();
        }
      }
    }
    return success();
  }

  // Resize op: level check max scales
  LogicalResult levelCheckResize(Operation *op) {
    if (auto resize = dyn_cast<tosa::ResizeOp>(op)) {
      SmallVector<int64_t> scale;
      if (!tosa::getConstShapeValues(resize.getScale().getDefiningOp(),
                                     scale)) {
        return failure();
      }
      const int64_t scaleYN = scale[0];
      const int64_t scaleYD = scale[1];
      const int64_t scaleXN = scale[2];
      const int64_t scaleXD = scale[3];

      // Invalid (non-positive) scale values are reported by the ERROR_IF
      // check in applyErrorIfCheck(). Skip the level ratio check here to
      // avoid dividing by a non-positive value and reporting a misleading
      // level error for an already-invalid scale.
      if (llvm::any_of(scale, [](int64_t s) { return s <= 0; }))
        return success();

      if (failed(
              levelCheckScale(op, scaleYN / scaleYD, "scale_y_n/scale_y_d")) ||
          failed(
              levelCheckScale(op, scaleXN / scaleXD, "scale_x_n/scale_x_d"))) {
        return failure();
      }
    }
    return success();
  }

  // Recursively perform a bottom-up search to determine the maximum nesting
  // depth, starting from a specific operation and continuing up to the function
  // or module scope. Tosa nesting_depth starts at 0 and increments by one each
  // time a new nested `region` is encountered.
  static void getMaxNestedDepth(Operation *op, int32_t &depth) {
    if (isa<mlir::func::FuncOp>(op) || isa<ModuleOp>(op))
      return;

    op = op->getParentOp();
    if (!op)
      return;

    depth++;
    getMaxNestedDepth(op, depth);
  }

  LogicalResult levelCheckMaxNesting(Operation *op) {
    int32_t maxNestedDepth = 0;
    getMaxNestedDepth(op, maxNestedDepth);

    const int32_t maxNestingLevel = targetEnv.getLevel().MAX_NESTING;
    if (maxNestedDepth >= maxNestingLevel)
      return op->emitOpError()
             << "failed level check: tosa_nesting_depth < MAX_NESTING" << " ("
             << maxNestingLevel << "), got " << maxNestedDepth;
    return success();
  }

  LogicalResult levelCheckListSize(Operation *op) {
    if (auto concat = dyn_cast<tosa::ConcatOp>(op)) {
      return levelCheckListSize(op, concat.getInput1().size(), "input1");
    }
    if (auto custom = dyn_cast<tosa::CustomOp>(op)) {
      if (failed(levelCheckListSize(op, custom.getInputList().size(),
                                    "input_list")) ||
          failed(levelCheckListSize(op, custom.getOutputList().size(),
                                    "output_list"))) {
        return failure();
      }
    }
    if (auto condIf = dyn_cast<tosa::IfOp>(op)) {
      if (failed(
              levelCheckListSize(op, condIf.getInputList().size(), "inputs")) ||
          failed(levelCheckListSize(op, condIf.getOutputList().size(),
                                    "outputs"))) {
        return failure();
      }
    }
    if (auto w = dyn_cast<tosa::WhileOp>(op)) {
      if (failed(levelCheckListSize(op, w.getInputList().size(), "inputs")) ||
          failed(levelCheckListSize(op, w.getOutputList().size(), "outputs"))) {
        return failure();
      }
    }
    if (auto concat_shape = dyn_cast<tosa::ConcatShapeOp>(op))
      return levelCheckListSize(op, concat_shape.getInput().size(), "input");
    return success();
  }

  LogicalResult attributeCheckRescale(Operation *op) {
    if (auto rescale = dyn_cast<tosa::RescaleOp>(op)) {
      if (rescale.getRoundingMode() == RoundingMode::DOUBLE_ROUND &&
          !targetEnv.allows(Extension::doubleround)) {
        op->emitOpError()
            << "failed attribute check: rounding_mode = DOUBLE_ROUND "
            << "requires extension [doubleround]";
        return failure();
      }
      if (rescale.getRoundingMode() == RoundingMode::INEXACT_ROUND &&
          !targetEnv.allows(Extension::inexactround)) {
        op->emitOpError()
            << "failed attribute check: rounding_mode = INEXACT_ROUND "
            << "requires extension [inexactround]";
        return failure();
      }
    }
    return success();
  }

  LogicalResult attributeCheckCast(Operation *op) {
    if (auto cast = dyn_cast<tosa::CastOp>(op)) {
      const TosaSpecificationVersion targetVersion = targetEnv.getSpecVersion();
      const TosaSpecificationVersion minRequiredVersion(1, 1, true);
      if (cast.getInputUnsigned() &&
          !(targetVersion.isBackwardsCompatibleWith(minRequiredVersion)))
        return op->emitOpError()
               << "failed attribute check: CAST attribute input_unsigned "
               << "requires version 1.1.draft"
               << " (got " << stringifyVersion(targetVersion) << ") ";
    }
    return success();
  }

  LogicalResult CheckVariable(Operation *op);
  LogicalResult CheckVariableReadOrWrite(Operation *op);
  LogicalResult validateValidElementType(Operation *op, Type type,
                                         bool allowUnsigned = false);
  LogicalResult validateOperationElementTypes(TosaOp op,
                                              bool allowUnsigned = false);
  LogicalResult validateOperationElementTypes(func::FuncOp op,
                                              bool allowUnsigned = false);

  SmallVector<
      std::function<LogicalResult(Operation *, const tosa::TargetEnv &)>>
      constCheckers;
  DenseMap<StringAttr, mlir::Type> variablesMap;
  TosaProfileCompliance profileComp;
  tosa::TargetEnv targetEnv;
};

template <>
LogicalResult TosaValidation::levelCheckRanks(tosa::ArgMaxOp tosaOp) {
  auto *op = tosaOp.getOperation();
  if (failed(levelCheckRank(op, tosaOp.getInput(), "operand",
                            targetEnv.getLevel().MAX_RANK)))
    return failure();

  // rank(output) = rank(input) - 1
  if (failed(levelCheckRank(op, tosaOp.getOutput(), "result",
                            targetEnv.getLevel().MAX_RANK - 1)))
    return failure();

  return success();
}

template <>
LogicalResult TosaValidation::levelCheckRanks(tosa::ArgMinOp tosaOp) {
  auto *op = tosaOp.getOperation();
  if (failed(levelCheckRank(op, tosaOp.getInput(), "operand",
                            targetEnv.getLevel().MAX_RANK)))
    return failure();

  // rank(output) = rank(input) - 1
  if (failed(levelCheckRank(op, tosaOp.getOutput(), "result",
                            targetEnv.getLevel().MAX_RANK - 1)))
    return failure();

  return success();
}

template <>
LogicalResult TosaValidation::levelCheckRanks(tosa::IfOp tosaOp) {
  auto *op = tosaOp.getOperation();

  // Only the condition input has rank limitation.
  if (failed(levelCheckRank(op, tosaOp.getCondition(), "operand",
                            targetEnv.getLevel().MAX_RANK)))
    return failure();

  return success();
}

template <>
LogicalResult TosaValidation::levelCheckRanks(tosa::VariableOp tosaOp) {
  auto *op = tosaOp.getOperation();
  auto variableType = getVariableType(tosaOp);
  if (failed(levelCheckRank(op, variableType, "variable type",
                            targetEnv.getLevel().MAX_RANK)))
    return failure();

  return success();
}

template <>
LogicalResult TosaValidation::levelCheckSizes(tosa::VariableOp tosaOp) {
  auto *op = tosaOp.getOperation();
  auto variableType = getVariableType(tosaOp);
  if (failed(levelCheckSize(op, variableType, "variable type")))
    return failure();

  return success();
}

LogicalResult TosaValidation::levelCheckRanksAndSizes(Operation *op) {
#define CHECK_RANKS_AND_SIZES(tosaOp)                                          \
  if (isa<tosa::tosaOp##Op>(op)) {                                             \
    if (failed(levelCheckRanks(cast<tosa::tosaOp##Op>(op))))                   \
      return failure();                                                        \
    if (failed(levelCheckSizes(cast<tosa::tosaOp##Op>(op))))                   \
      return failure();                                                        \
  }

#define CHECK_SIZES(tosaOp)                                                    \
  if (isa<tosa::tosaOp##Op>(op)) {                                             \
    if (failed(levelCheckSizes(cast<tosa::tosaOp##Op>(op))))                   \
      return failure();                                                        \
  }

#define CHECK_SHAPE_LEN(tosaOp)                                                \
  if (isa<tosa::tosaOp##Op>(op)) {                                             \
    if (failed(levelCheckShapeLengths(cast<tosa::tosaOp##Op>(op))))            \
      return failure();                                                        \
  }

  // Tensor Operators
  CHECK_RANKS_AND_SIZES(ArgMax);
  CHECK_RANKS_AND_SIZES(ArgMin);
  // Activation Functions
  CHECK_RANKS_AND_SIZES(Clamp);
  CHECK_RANKS_AND_SIZES(Erf);
  CHECK_RANKS_AND_SIZES(Sigmoid);
  CHECK_RANKS_AND_SIZES(Tanh);
  // Elementwise Binary Operators
  CHECK_RANKS_AND_SIZES(Add);
  CHECK_RANKS_AND_SIZES(ArithmeticRightShift);
  CHECK_RANKS_AND_SIZES(BitwiseAnd);
  CHECK_RANKS_AND_SIZES(BitwiseOr);
  CHECK_RANKS_AND_SIZES(BitwiseXor);
  CHECK_RANKS_AND_SIZES(IntDiv);
  CHECK_RANKS_AND_SIZES(LogicalAnd);
  CHECK_RANKS_AND_SIZES(LogicalLeftShift);
  CHECK_RANKS_AND_SIZES(LogicalRightShift);
  CHECK_RANKS_AND_SIZES(LogicalOr);
  CHECK_RANKS_AND_SIZES(LogicalXor);
  CHECK_RANKS_AND_SIZES(Maximum);
  CHECK_RANKS_AND_SIZES(Minimum);
  CHECK_RANKS_AND_SIZES(Mul);
  CHECK_RANKS_AND_SIZES(Pow);
  CHECK_RANKS_AND_SIZES(Sub);
  CHECK_RANKS_AND_SIZES(Table);
  // Elementwise Unary Operators
  CHECK_RANKS_AND_SIZES(Abs);
  CHECK_RANKS_AND_SIZES(BitwiseNot);
  CHECK_RANKS_AND_SIZES(Ceil);
  CHECK_RANKS_AND_SIZES(Clz);
  CHECK_RANKS_AND_SIZES(Cos);
  CHECK_RANKS_AND_SIZES(Exp);
  CHECK_RANKS_AND_SIZES(Floor);
  CHECK_RANKS_AND_SIZES(Log);
  CHECK_RANKS_AND_SIZES(LogicalNot);
  CHECK_RANKS_AND_SIZES(Negate);
  CHECK_RANKS_AND_SIZES(Reciprocal);
  CHECK_RANKS_AND_SIZES(Rsqrt);
  CHECK_RANKS_AND_SIZES(Sin);
  // Elementwise Ternary Operators
  CHECK_RANKS_AND_SIZES(Select);
  // Comparison Operators
  CHECK_RANKS_AND_SIZES(Equal);
  CHECK_RANKS_AND_SIZES(Greater);
  CHECK_RANKS_AND_SIZES(GreaterEqual);
  // Reduction Operators
  CHECK_RANKS_AND_SIZES(ReduceAll);
  CHECK_RANKS_AND_SIZES(ReduceAny);
  CHECK_RANKS_AND_SIZES(ReduceMax);
  CHECK_RANKS_AND_SIZES(ReduceMin);
  CHECK_RANKS_AND_SIZES(ReduceProduct);
  CHECK_RANKS_AND_SIZES(ReduceSum);
  // Data Layout Operators
  CHECK_RANKS_AND_SIZES(Concat);
  CHECK_RANKS_AND_SIZES(Pad);
  CHECK_RANKS_AND_SIZES(Reshape);
  CHECK_RANKS_AND_SIZES(ReshapeBlockScaled);
  CHECK_RANKS_AND_SIZES(Reverse);
  CHECK_RANKS_AND_SIZES(Slice);
  CHECK_RANKS_AND_SIZES(Tile);
  CHECK_RANKS_AND_SIZES(Transpose);
  // Type Conversion
  CHECK_RANKS_AND_SIZES(Cast);
  CHECK_RANKS_AND_SIZES(CastFromBlockScaled);
  CHECK_RANKS_AND_SIZES(CastToBlockScaled);
  CHECK_RANKS_AND_SIZES(Rescale);
  // Data Nodes
  CHECK_RANKS_AND_SIZES(Const);
  CHECK_RANKS_AND_SIZES(Identity);
  // Control Flow Operators
  CHECK_RANKS_AND_SIZES(If);
  // Variable Operators
  CHECK_RANKS_AND_SIZES(Variable);
  CHECK_RANKS_AND_SIZES(VariableWrite);
  CHECK_RANKS_AND_SIZES(VariableRead);
  // Shape Operators
  CHECK_RANKS_AND_SIZES(Dim);

  // For the following operators, check whether the size of each tensor
  // operand is valid in a given Level.

  // Tensor Operators
  CHECK_SIZES(AvgPool2d);
  CHECK_SIZES(AvgPool2dAdaptive);
  CHECK_SIZES(Conv2D);
  CHECK_SIZES(Conv2DBlockScaled);
  CHECK_SIZES(Conv3D);
  CHECK_SIZES(DepthwiseConv2D);
  CHECK_SIZES(TransposeConv2D);
  CHECK_SIZES(FFT2d);
  CHECK_RANKS_AND_SIZES(MatMul);
  CHECK_RANKS_AND_SIZES(MatMulT);
  CHECK_SIZES(MatmulTBlockScaled);
  CHECK_SIZES(MaxPool2d);
  CHECK_SIZES(MaxPool2dAdaptive);
  CHECK_SIZES(RFFT2d);
  // Scatter/Gather Operators
  CHECK_SIZES(Gather);
  CHECK_SIZES(RowGather);
  CHECK_SIZES(Scatter);
  // Image Operators
  CHECK_SIZES(Resize);
  // Custom Operators
  CHECK_SIZES(Custom);
  // Control Flow Operators
  CHECK_SIZES(While);
  // Shape Operators
  CHECK_SIZES(ConstShape);

  // For the following operations, check whether the shape length of each
  // operand is valid given a level.

  // Shape Operators
  CHECK_SHAPE_LEN(AddShape);
  CHECK_SHAPE_LEN(AssertEqualShape);
  CHECK_SHAPE_LEN(ConcatShape);
  CHECK_SHAPE_LEN(DivCeilShape);
  CHECK_SHAPE_LEN(DivFloorShape);
  CHECK_SHAPE_LEN(Exp2Shape);
  CHECK_SHAPE_LEN(Log2CeilShape);
  CHECK_SHAPE_LEN(Log2FloorShape);
  CHECK_SHAPE_LEN(MaxShape);
  CHECK_SHAPE_LEN(MinShape);
  CHECK_SHAPE_LEN(ModShape);
  CHECK_SHAPE_LEN(MulShape);
  CHECK_SHAPE_LEN(SliceShape);
  CHECK_SHAPE_LEN(SubShape);

#undef CHECK_RANKS_AND_SIZES
#undef CHECK_SIZES
#undef CHECK_SHAPE_LEN
  return success();
}

// Perform the Level tensor size check on the tensor type.
LogicalResult TosaValidation::levelCheckSize(Operation *op,
                                             const Type &typeToCheck,
                                             const StringRef operandOrResult) {
  if (ShapedType type = dyn_cast<ShapedType>(typeToCheck)) {
    if (!type.hasRank())
      return op->emitOpError() << "failed level check: unranked tensor";
    auto shape = type.getShape();
    for (auto dim : shape) {
      const bool dimIsDynamic = mlir::ShapedType::isDynamic(dim);
      const TosaSpecificationVersion targetVersion = targetEnv.getSpecVersion();
      const TosaSpecificationVersion minRequiredVersion(1, 1, true);
      if (targetVersion.isBackwardsCompatibleWith(minRequiredVersion) &&
          dimIsDynamic)
        // TOSA 1.1 and above supports dynamic dimensions, however, they must be
        // resolved at backend compile time. Runtime dynamism is not currently
        // supported. Checking this requirement is met is delegated to backends.
        return success();

      // When targeting TOSA 1.0 or below, dynamic dims are not supported
      if (dimIsDynamic)
        return op->emitOpError() << "failed level check: " << operandOrResult
                                 << " shape dimension cannot be dynamic when"
                                 << " targeting TOSA specification version 1.0"
                                 << " or below";
    }

    int64_t elementBits = tosa::getBitWidth(getElementTypeOrSelf(type));
    int64_t elementBytes = std::max(INT64_C(1), elementBits / 8);
    int64_t size = elementBytes * type.getNumElements();

    // According to 1.11. Tensor Definitions of Tosa spec, the value of
    // tensor_size_t is 1 << MAX_LOG2_SIZE) - 1 where MAX_LOG2_SIZE is
    // defined in 1.7. Levels.
    // For each tensor, the number of tensor elements multiplied by the
    // element size in bytes must be representable as a tensor_size_t.
    const int64_t maxSize =
        (INT64_C(1) << targetEnv.getLevel().MAX_LOG2_SIZE) - 1;
    if (size > maxSize)
      return op->emitOpError()
             << "failed level check: " << operandOrResult
             << " tensor size (in bytes) <= (1 << MAX_LOG2_SIZE - 1)";
  }
  return success();
}

LogicalResult TosaValidation::applyLevelCheck(Operation *op) {
  if (targetEnv.getLevel() == TOSA_LEVEL_NONE) {
    // no need to do level checks
    return success();
  }

  // check rank and sizes early so later checks can assume shaped operands
  if (failed(levelCheckRanksAndSizes(op)))
    return failure();

  if (failed(levelCheckPool<tosa::AvgPool2dOp>(op)) ||
      failed(levelCheckAdaptivePool<tosa::AvgPool2dAdaptiveOp>(op)) ||
      failed(levelCheckConv<tosa::Conv2DOp>(op)) ||
      failed(levelCheckConv<tosa::Conv3DOp>(op)) ||
      failed(levelCheckConv<tosa::DepthwiseConv2DOp>(op)) ||
      failed(levelCheckFFT<tosa::FFT2dOp>(op)) ||
      failed(levelCheckPool<tosa::MaxPool2dOp>(op)) ||
      failed(levelCheckAdaptivePool<tosa::MaxPool2dAdaptiveOp>(op)) ||
      failed(levelCheckFFT<tosa::RFFT2dOp>(op)) ||
      failed(levelCheckTransposeConv2d(op)) || failed(levelCheckResize(op)) ||
      failed(levelCheckConv2DBlockScaled(op))) {
    return failure();
  }

  // level check MAX_TENSOR_LIST_SIZE
  if (failed(levelCheckListSize(op))) {
    return failure();
  }

  if (isa<tosa::IfOp>(op) || isa<tosa::WhileOp>(op)) {
    if (failed(levelCheckMaxNesting(op))) {
      return failure();
    }
  }

  return success();
}

LogicalResult TosaValidation::applyAttributeCheck(Operation *op) {
  if (failed(attributeCheckRescale(op)))
    return failure();
  if (failed(attributeCheckCast(op)))
    return failure();
  return success();
}

inline bool CompatibleTypes(const mlir::Type &type,
                            const mlir::Type &declaredType) {
  // for now, simply use type equality comparison
  return type == declaredType;
}

LogicalResult TosaValidation::CheckVariable(Operation *op) {
  if (auto variableOp = dyn_cast<mlir::tosa::VariableOp>(op)) {
    mlir::StringAttr nameAttr = variableOp.getNameAttr();

    if (variablesMap.count(nameAttr))
      return op->emitOpError() << "name has already been declared";

    auto elementType = variableOp.getType();
    DenseIntElementsAttr varShapeAttr = variableOp.getVarShape();
    SmallVector<int64_t> shape = to_vector(varShapeAttr.getValues<int64_t>());
    RankedTensorType variableType =
        RankedTensorType::get(ArrayRef<int64_t>(shape), elementType);

    variablesMap[nameAttr] = variableType;
  }

  return success();
}

LogicalResult TosaValidation::CheckVariableReadOrWrite(Operation *op) {
  if (isa<mlir::tosa::VariableReadOp>(op) ||
      isa<mlir::tosa::VariableWriteOp>(op)) {
    mlir::StringAttr nameAttr =
        TypeSwitch<Operation *, mlir::StringAttr>(op)
            .Case<mlir::tosa::VariableReadOp, mlir::tosa::VariableWriteOp>(
                [](auto variableOp) { return variableOp.getNameAttr(); });
    if (!variablesMap.count(nameAttr))
      return op->emitOpError() << "name has not been declared";

    auto varType = variablesMap[nameAttr];

    for (auto v : op->getOperands()) {
      auto type = v.getType();
      if (!CompatibleTypes(type, varType))
        return op->emitOpError() << "operand type does not equal variable type";
    }

    for (auto v : op->getResults()) {
      auto type = v.getType();
      if (!CompatibleTypes(type, varType))
        return op->emitOpError() << "result type does not equal variable type";
    }
  }

  return success();
}

LogicalResult TosaValidation::applyVariableCheck(Operation *op) {
  if (failed(CheckVariable(op)) || failed(CheckVariableReadOrWrite(op)))
    return failure();
  return success();
}

LogicalResult checkErrorIfResize(Operation *op,
                                 bool checkStrictSpecConformance) {
  auto resize = dyn_cast<tosa::ResizeOp>(op);
  if (!resize)
    return success();

  const Value input = resize.getInput();
  const Value output = resize.getOutput();
  const RankedTensorType inputType =
      llvm::dyn_cast<RankedTensorType>(input.getType());
  const RankedTensorType outputType =
      llvm::dyn_cast<RankedTensorType>(output.getType());

  if (!inputType || !outputType)
    return op->emitOpError("expect ranked input/output tensor");

  // Ensure the image size is supported by GPU APIs and that for integer
  // implementations, position * stride does not overflow int32_t.
  if (checkStrictSpecConformance && inputType.hasStaticShape() &&
      outputType.hasStaticShape()) {
    const SmallVector<int64_t, 4> sizes = {
        outputType.getDimSize(1), outputType.getDimSize(2),
        inputType.getDimSize(1), inputType.getDimSize(2)};
    const int64_t *maxDim = llvm::max_element(sizes);
    if (maxDim != sizes.end() && *maxDim >= 16384)
      return op->emitOpError(
                 "expect input/output height/width dims to be < 16384, ")
             << "got [OH, OW, IH, IW] = " << sizes;
  }

  SmallVector<int64_t> scale;
  if (!tosa::getConstShapeValues(resize.getScale().getDefiningOp(), scale))
    return failure();

  // ERROR_IF(scale <= 0)
  if (llvm::any_of(scale, [](int64_t s) { return s <= 0; }))
    return op->emitOpError("expect all scale values to be > 0, got ") << scale;

  const int64_t scaleYN = scale[0];
  const int64_t scaleYD = scale[1];
  const int64_t scaleXN = scale[2];
  const int64_t scaleXD = scale[3];

  // Ensure scale values don't overflow int32 accumulator
  if (scaleYN > (1 << 11) || scaleXN > (1 << 11))
    return op->emitOpError(
               "expect all scale numerator values to be <= (1 << 11), "
               "got scale_y_n=")
           << scaleYN << ", scale_x_n=" << scaleXN;

  if (scaleYD >= 16 * scaleYN || scaleXD >= 16 * scaleXN)
    return op->emitOpError("expect a downscale ratio larger than 1/16, got y=")
           << scaleYN << "/" << scaleYD << ", x=" << scaleXN << "/" << scaleXD;

  SmallVector<int64_t> offset;
  SmallVector<int64_t> border;
  if (!tosa::getConstShapeValues(resize.getOffset().getDefiningOp(), offset) ||
      !tosa::getConstShapeValues(resize.getBorder().getDefiningOp(), border))
    return failure();

  const int64_t offsetY = offset[0];
  const int64_t offsetX = offset[1];
  const int64_t borderY = border[0];
  const int64_t borderX = border[1];

  // Set a consistent lower limit of 1/16 downscale to simplify
  // implementations
  if (checkStrictSpecConformance) {
    if (offsetY < -scaleYN || offsetY >= 16 * scaleYN)
      return op->emitOpError("expect offsetY / scaleYNumerator to be in range "
                             "[-1, 16), got ")
             << offsetY << "/" << scaleYN;
    if (offsetX < -scaleXN || offsetX >= 16 * scaleXN)
      return op->emitOpError("expect offsetX / scaleXNumerator to be in range "
                             "[-1, 16), got ")
             << offsetX << "/" << scaleXN;

    if (borderY < -16 * scaleYN || borderY >= scaleYN)
      return op->emitOpError("expect borderY / scaleYNumerator to be in range "
                             "[-16, 1), got ")
             << borderY << "/" << scaleYN;
    if (borderX < -16 * scaleXN || borderX >= scaleXN)
      return op->emitOpError("expect borderX / scaleXNumerator to be in range "
                             "[-16, 1), got ")
             << borderX << "/" << scaleXN;
  }

  // In TOSA specification, we do not support broadcast behavior. Here is a
  // strict check to conform to the specification.
  auto idivCheck = [](const int64_t lhs,
                      const int64_t rhs) -> std::optional<int64_t> {
    if (lhs % rhs != 0)
      return std::nullopt;
    return lhs / rhs;
  };

  const int64_t oh = outputType.getDimSize(1);
  const int64_t ow = outputType.getDimSize(2);
  const int64_t ih = inputType.getDimSize(1);
  const int64_t iw = inputType.getDimSize(2);

  if (ih != ShapedType::kDynamic) {
    const std::optional<int64_t> calculatedOutHeightMinusOne =
        idivCheck((ih - 1) * scaleYN - offsetY + borderY, scaleYD);
    if (!calculatedOutHeightMinusOne.has_value())
      return op->emitOpError(
                 "expected (input_height - 1) * scale_y_n - offset_y + "
                 "border_y ")
             << "to be wholly divisible by scale_y_d, got ((" << ih
             << " - 1) * " << scaleYN << " - " << offsetY << " + " << borderY
             << ") / " << scaleYD;
    const int64_t calculatedOutHeight = calculatedOutHeightMinusOne.value() + 1;
    if (oh != ShapedType::kDynamic && calculatedOutHeight != oh)
      return op->emitOpError(
                 "calculated output height did not match expected: ")
             << "calculated=" << calculatedOutHeight << ", expected=" << oh;
  }

  if (iw != ShapedType::kDynamic) {
    const std::optional<int64_t> calculatedOutWidthMinusOne =
        idivCheck((iw - 1) * scaleXN - offsetX + borderX, scaleXD);
    if (!calculatedOutWidthMinusOne.has_value())
      return op->emitOpError(
                 "expected (input_width - 1) * scale_x_n - offset_x + "
                 "border_x ")
             << "to be wholly divisible by scale_x_d, got ((" << iw
             << " - 1) * " << scaleXN << " - " << offsetX << " + " << borderX
             << ") / " << scaleXD;
    const int64_t calculatedOutWidth = calculatedOutWidthMinusOne.value() + 1;
    if (ow != ShapedType::kDynamic && calculatedOutWidth != ow)
      return op->emitOpError("calculated output width did not match expected: ")
             << "calculated=" << calculatedOutWidth << ", expected=" << ow;
  }

  return success();
}

LogicalResult checkErrorIfMul(Operation *op) {
  auto mul = dyn_cast<tosa::MulOp>(op);
  if (!mul)
    return success();

  // REQUIRE(0 <= shift && shift <= 63);
  // REQUIRE(is_same<in_t,int32_t>() || shift == 0);
  ElementsAttr shift_elem;
  if (!matchPattern(mul.getShift(), m_Constant(&shift_elem)))
    return success();
  int32_t shift = shift_elem.getValues<IntegerAttr>()[0].getInt();
  auto inputElemType = getElementTypeOrSelf(mul.getInput1());
  if (inputElemType.isInteger(32)) {
    // 0 <= shift <= 63 for int32_t type
    if (shift < 0 || shift > 63)
      return op->emitOpError()
             << "requires 0 <= shift && shift <= 63, but got: " << shift;
  } else {
    // shift must be 0 for all other types
    if (shift != 0)
      return op->emitOpError()
             << "requires shift = 0 for all input data types that "
                "are not int32_t, but got: "
             << shift;
  }

  return success();
}

LogicalResult checkErrorIfTable(Operation *op) {
  auto table = dyn_cast<tosa::TableOp>(op);
  if (!table)
    return success();

  // REQUIRE(length(table) == TABLE_SIZE) where TABLE_SIZE is 256 or 513
  const auto inputElemType = getElementTypeOrSelf(table.getInput1().getType());
  const int tableSize = inputElemType.isInteger(8) ? 256 : 513;

  const ShapeAdaptor tableShape(table.getTable().getType());
  if (tableShape.hasStaticShape()) {
    const auto numElements = tableShape.getNumElements();
    if (numElements != tableSize)
      return op->emitOpError() << "requires table size of " << tableSize
                               << ", got " << numElements;
  }

  return success();
}

LogicalResult checkErrorIfRescale(Operation *op) {
  auto rescale = dyn_cast<tosa::RescaleOp>(op);
  if (!rescale)
    return success();

  auto inputType = llvm::dyn_cast<ShapedType>(rescale.getInput().getType());
  auto outputType = llvm::dyn_cast<ShapedType>(rescale.getOutput().getType());
  if (!inputType || !outputType || !inputType.getElementType().isInteger() ||
      !outputType.getElementType().isInteger())
    return success();

  auto inElemType = inputType.getElementType();
  auto outElemType = outputType.getElementType();
  auto inWidth = inElemType.getIntOrFloatBitWidth();
  auto outWidth = outElemType.getIntOrFloatBitWidth();

  bool inputUnsigned = rescale.getInputUnsigned();
  bool outputUnsigned = rescale.getOutputUnsigned();

  bool scale32 = rescale.getScale32();
  auto roundingMode = rescale.getRoundingMode();

  // ERROR_IF(scale32 && is_same<in_t,i48_t>())
  if (scale32 && inWidth == 48)
    return op->emitOpError() << "scale32 is not allowed with 48-bit input.";

  // ERROR_IF(!scale32 && (rounding_mode == DOUBLE_ROUND))
  if (!scale32 && roundingMode == RoundingMode::DOUBLE_ROUND)
    return op->emitOpError()
           << "DOUBLE_ROUND is only allowed with scale32=true.";

  // ERROR_IF(input_unsigned && output_unsigned)
  if (inputUnsigned && outputUnsigned)
    return op->emitOpError() << "input and output cannot be both unsigned.";

  // ERROR_IF(is_same<out_t,i32_t>() && input_unsigned)
  if (outWidth == 32 && inputUnsigned)
    return op->emitOpError()
           << "i32 output type is not allowed with unsigned input.";

  // ERROR_IF(is_same<in_t,i32_t>() && output_unsigned)
  if (inWidth == 32 && outputUnsigned)
    return op->emitOpError()
           << "i32 input type is not allowed with unsigned output.";

  // ERROR_IF(is_same<in_t,i48_t>() && output_unsigned)
  if (inWidth == 48 && outputUnsigned)
    return op->emitOpError()
           << "i48 input type is not allowed with unsigned output.";

  // ERROR_IF(is_same<in_t, i48_t> && input_unsigned)
  if (inWidth == 48 && inputUnsigned)
    return op->emitOpError() << "i48 input type cannot be unsigned.";

  // ERROR_IF(is_same<in_t, i32_t> && input_unsigned)
  if (inWidth == 32 && inputUnsigned)
    return op->emitOpError() << "i32 input type cannot be unsigned.";

  // ERROR_IF(is_same<out_t, i32_t> && output_unsigned)
  if (outWidth == 32 && outputUnsigned)
    return op->emitOpError() << "i32 output type cannot be unsigned.";

  // ERROR_IF(zp != 0 && !is_same<in_t, i8_t>)
  // ERROR_IF(zp != 0 && zp != 32768 && is_same<in_t, u16_t>)
  if (FailureOr<int64_t> maybeIZp = rescale.getInputZeroPoint();
      succeeded(maybeIZp) && rescale.verifyInputZeroPoint(*maybeIZp).failed())
    return failure();

  if (FailureOr<int64_t> maybeOZp = rescale.getOutputZeroPoint();
      succeeded(maybeOZp) && rescale.verifyOutputZeroPoint(*maybeOZp).failed())
    return failure();

  return success();
}

LogicalResult checkErrorIfPad(Operation *op) {
  auto pad = dyn_cast<tosa::PadOp>(op);
  if (!pad)
    return success();

  DenseIntElementsAttr paddingAttr;
  if (!matchPattern(pad.getPadding(), m_Constant(&paddingAttr)))
    // Pad verifier will catch this
    return success();

  for (const APInt &val : paddingAttr.getValues<APInt>()) {
    if (val.getSExtValue() < 0)
      return op->emitOpError() << "padding value must all be non-negative, got "
                               << val.getSExtValue();
  }

  return success();
}

LogicalResult checkErrorIfTile(Operation *op) {
  auto tileOp = dyn_cast<tosa::TileOp>(op);
  if (!tileOp)
    return success();

  SmallVector<int64_t> multiples;
  if (failed(tileOp.getConstantMultiples(multiples)))
    return success();

  if (llvm::any_of(multiples, [](int64_t v) { return v <= 0; }))
    return op->emitOpError("multiples values must be > 0, got [")
           << multiples << "]";

  return success();
}

LogicalResult checkErrorIfReshape(Operation *op) {
  auto reshapeOp = dyn_cast<tosa::ReshapeOp>(op);
  if (!reshapeOp)
    return success();

  SmallVector<int64_t> shapeValues;
  if (!tosa::getConstShapeValues(reshapeOp.getShape().getDefiningOp(),
                                 shapeValues))
    return success();

  // ERROR_IF(any(shape < 1)): shape dimensions must be positive. This also
  // rejects the legacy inferable dimension (-1) and zero-sized dimensions, and
  // makes the `ShapedType::kDynamic` sentinel (INT64_MIN) invalid. Dynamic
  // dimensions must be expressed with `tosa.dim`, not -1.
  for (int64_t dim : shapeValues)
    if (dim < 1)
      return op->emitOpError()
             << "new shape has invalid tensor dimension size " << dim;

  auto outputType = dyn_cast<RankedTensorType>(reshapeOp.getType());

  // ERROR_IF(shape disagrees with the statically known result shape)
  if (outputType &&
      outputType.getRank() == static_cast<int64_t>(shapeValues.size())) {
    for (auto [newShapeDim, outputShapeDim] :
         llvm::zip_equal(shapeValues, outputType.getShape())) {
      if (ShapedType::isDynamic(outputShapeDim))
        continue;
      if (newShapeDim != outputShapeDim)
        return op->emitOpError()
               << "new shape is inconsistent with result shape";
    }
  }

  // ERROR_IF(tensor_size(shape1) != tensor_size(shape));
  if (auto inputType =
          dyn_cast<RankedTensorType>(reshapeOp.getInput1().getType());
      inputType && inputType.hasStaticShape()) {
    int64_t inputElementsNum = inputType.getNumElements();
    int64_t newShapeElementsNum =
        llvm::accumulate(shapeValues, int64_t(1),
                         [](int64_t acc, int64_t dim) { return acc * dim; });
    if (inputElementsNum != newShapeElementsNum)
      return op->emitOpError() << "cannot reshape " << inputElementsNum
                               << " elements into " << newShapeElementsNum;
  }

  return success();
}

LogicalResult checkErrorIfSlice(Operation *op) {
  auto sliceOp = dyn_cast<tosa::SliceOp>(op);
  if (!sliceOp)
    return success();

  SmallVector<int64_t> startValues;
  SmallVector<int64_t> sizeValues;
  const bool hasStartValues = tosa::getConstShapeValues(
      sliceOp.getStart().getDefiningOp(), startValues);
  const bool hasSizeValues =
      tosa::getConstShapeValues(sliceOp.getSize().getDefiningOp(), sizeValues);

  if (hasStartValues && llvm::is_contained(startValues, kInferableDimSize))
    return op->emitOpError("start input contains inferable dimension (")
           << kInferableDimSize
           << ") which does not conform to the TOSA specification";
  if (hasSizeValues && llvm::is_contained(sizeValues, kInferableDimSize))
    return op->emitOpError("size input contains inferable dimension (")
           << kInferableDimSize
           << ") which "
              "does not conform to the TOSA specification";

  // ERROR_IF(any(start < 0))
  if (hasStartValues &&
      llvm::any_of(startValues, [](int64_t v) { return v < 0; }))
    return op->emitOpError("start values must be non-negative, got [")
           << startValues << "]";

  // ERROR_IF(any(size <= 0))
  if (hasSizeValues &&
      llvm::any_of(sizeValues, [](int64_t v) { return v <= 0; }))
    return op->emitOpError("size values must be > 0, got [")
           << sizeValues << "]";

  // MLIR-specific: output shape must match the size values.
  if (hasSizeValues) {
    const auto outputType = sliceOp.getOutput().getType();
    if (const auto rankedOutput = dyn_cast<RankedTensorType>(outputType)) {
      if (failed(verifyCompatibleShape(rankedOutput.getShape(), sizeValues)))
        return op->emitOpError(
                   "expected output shape to match size values, got ")
               << outputType << " vs [" << sizeValues << "]";
    }
  }

  // ERROR_IF(any(start + size > shape1))
  if (hasStartValues && hasSizeValues) {
    if (const auto inputType =
            dyn_cast<RankedTensorType>(sliceOp.getInput1().getType())) {
      for (const auto &[index, vals] : llvm::enumerate(llvm::zip_equal(
               startValues, sizeValues, inputType.getShape()))) {
        const auto &[start, size, inputDim] = vals;
        if (ShapedType::isDynamic(inputDim))
          continue;
        // Earlier checks already ensured that start and slice are non-negative.
        // Avoid overflowing start + size.
        if (start > inputDim || size > inputDim - start)
          return op->emitOpError(
                     "start + size must be less than or equal to input "
                     "dimension size, got start=")
                 << start << ", size=" << size
                 << " vs input dim size=" << inputDim << " at dimension "
                 << index;
      }
    }
  }

  // ERROR_IF(is_block_scale<in_out_t>() && start[rank(shape1) - 1] %
  // get_innermost_block_size<in_out_t>() != 0)
  if (hasStartValues && !startValues.empty()) {
    auto elemType = getElementTypeOrSelf(sliceOp.getInput1().getType());
    if (auto blockScaledType = dyn_cast<BlockScaledType>(elemType)) {
      const int64_t startBlock = startValues.back();
      const int64_t scaleBlock =
          BlockShapeAttr::getBlockShapeValue(blockScaledType.getBlockShape());
      if (startBlock % scaleBlock != 0)
        return op->emitOpError(
                   "expected start innermost block size to match data type "
                   "for block scaled input, got start block=")
               << startBlock << ", scale block=" << scaleBlock;
    }
  }

  return success();
}

static bool isOpIsolatedWithinRegion(Operation *op, Region *region) {
  return llvm::all_of(op->getOperands(), [&](auto operand) {
    Region *operandRegion = operand.getParentRegion();
    return operandRegion && region->isAncestor(operandRegion);
  });
}

static LogicalResult isRegionIsolatedFromAbove(Region &regionToCheck) {
  bool noLiveInValue = true;
  regionToCheck.walk([&noLiveInValue, &regionToCheck](Operation *op) {
    if (!isOpIsolatedWithinRegion(op, &regionToCheck)) {
      noLiveInValue = false;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return noLiveInValue ? success() : failure();
}

LogicalResult checkIsolatedRegion(Operation *op, Region &regionToCheck,
                                  StringRef regionName) {
  if (succeeded(isRegionIsolatedFromAbove(regionToCheck)))
    return success();
  return op->emitOpError()
         << "is not conformant to the TOSA specification. It requires the '"
         << regionName << "' region is isolated from above.\n";
}

LogicalResult checkErrorIfCondIf(Operation *op) {
  auto ifOp = dyn_cast<tosa::IfOp>(op);
  if (!ifOp)
    return success();

  // Currently the dialect supports declaring cond_if operations that
  // have then/else regions that reference values from outside these
  // regions. According to the specification, all values used by the
  // then/else regions must be explicitly declared within the regions.
  // Therefore we must check that the then/else regions are
  // "isolated from above", in order to be conformant to the
  // specification.
  //
  // Note: the dialect currently supports two styles of syntax for
  // declaring "cond_if" operations. We'll refer to these as follows:
  //
  // Generic:
  // %0 = "tosa.cond_if"(%arg0, %arg1, %arg2) ({
  //   ^bb0(%arg3, %arg4):
  //     tosa.yield %arg3
  // },  {
  //   ^bb0(%arg3, %arg4):
  //     tosa.yield %arg4
  // })
  //
  // Simplified:
  // %0 = tosa.cond_if %arg2 (%arg3 = %arg0, %arg4 = %arg1) {
  //   ^bb0(%arg3, %arg4):
  //   tosa.yield %arg3
  // } else {
  //   ^bb0(%arg3, %arg4):
  //   tosa.yield %arg4
  // }

  if (failed(checkIsolatedRegion(op, ifOp.getThenGraph(), "then")) ||
      failed(checkIsolatedRegion(op, ifOp.getElseGraph(), "else")))
    return failure();
  return success();
}

LogicalResult checkErrorIfWhileLoop(Operation *op) {
  auto whileOp = dyn_cast<tosa::WhileOp>(op);
  if (!whileOp)
    return success();

  if (failed(checkIsolatedRegion(op, whileOp.getCondGraph(), "cond")) ||
      failed(checkIsolatedRegion(op, whileOp.getBodyGraph(), "body")))
    return failure();
  return success();
}

LogicalResult checkErrorIfScatter(Operation *op) {
  auto scatterOp = dyn_cast<tosa::ScatterOp>(op);
  if (!scatterOp)
    return success();

  // for constant indices, check that there are no duplicate values
  DenseIntElementsAttr indicesAttr;
  if (!matchPattern(scatterOp.getIndices(), m_Constant(&indicesAttr)))
    return success();

  auto const indicesType =
      dyn_cast<ShapedType>(scatterOp.getIndices().getType());
  if (!indicesType || !indicesType.hasRank()) {
    op->emitOpError("expect ranked indices tensor");
    return failure();
  }

  if (!hasUniqueConstantScatterIndices(indicesType, indicesAttr)) {
    op->emitOpError("indices values contain duplicates");
    return failure();
  }

  return success();
}

LogicalResult checkErrorIfAvgPool2d(Operation *op) {
  auto avgPoolOp = dyn_cast<tosa::AvgPool2dOp>(op);
  if (!avgPoolOp)
    return success();

  if (FailureOr<int64_t> maybeIZp = avgPoolOp.getInputZeroPoint();
      succeeded(maybeIZp) && avgPoolOp.verifyInputZeroPoint(*maybeIZp).failed())
    return failure();

  if (FailureOr<int64_t> maybeOZp = avgPoolOp.getOutputZeroPoint();
      succeeded(maybeOZp) &&
      avgPoolOp.verifyOutputZeroPoint(*maybeOZp).failed())
    return failure();

  return success();
}

template <typename ConvOp>
static LogicalResult checkErrorIfConvOp(ConvOp convOp) {
  if (FailureOr<int64_t> maybeIZp = convOp.getInputZeroPoint();
      succeeded(maybeIZp) && convOp.verifyInputZeroPoint(*maybeIZp).failed())
    return failure();

  if (FailureOr<int64_t> maybeWZp = convOp.getWeightZeroPoint();
      succeeded(maybeWZp) && convOp.verifyWeightZeroPoint(*maybeWZp).failed())
    return failure();

  return success();
}

LogicalResult checkErrorIfConv(Operation *op) {
  if (auto conv2d = dyn_cast<tosa::Conv2DOp>(op))
    return checkErrorIfConvOp(conv2d);
  if (auto conv3d = dyn_cast<tosa::Conv3DOp>(op))
    return checkErrorIfConvOp(conv3d);
  if (auto depthwise = dyn_cast<tosa::DepthwiseConv2DOp>(op))
    return checkErrorIfConvOp(depthwise);
  if (auto transpose = dyn_cast<tosa::TransposeConv2DOp>(op))
    return checkErrorIfConvOp(transpose);
  return success();
}

LogicalResult TosaValidation::applyErrorIfCheck(Operation *op) {
  if (failed(checkErrorIfResize(op, strictOpSpecAlignment)) ||
      failed(checkErrorIfMul(op)) || failed(checkErrorIfTable(op)) ||
      failed(checkErrorIfRescale(op)) || failed(checkErrorIfPad(op)) ||
      failed(checkErrorIfTile(op)) || failed(checkErrorIfReshape(op)) ||
      failed(checkErrorIfSlice(op)) || failed(checkErrorIfCondIf(op)) ||
      failed(checkErrorIfWhileLoop(op)) || failed(checkErrorIfScatter(op)) ||
      failed(checkErrorIfAvgPool2d(op)) || failed(checkErrorIfConv(op)))
    return failure();
  return success();
}

LogicalResult TosaValidation::applyFunctionSignatureCheck(func::FuncOp op) {
  // Require tensor type parameters and results
  const auto isTensorType = [](Type type) { return isa<TensorType>(type); };
  if (!llvm::all_of(op.getArgumentTypes(), isTensorType))
    return op.emitOpError()
           << "Function argument types must be a tensor type to be TOSA "
              "compliant, got !tosa.shape type";
  if (!llvm::all_of(op.getResultTypes(), isTensorType))
    return op.emitOpError()
           << "Function return types must be a tensor type to be TOSA "
              "compliant, got !tosa.shape type";

  // Validate element types
  if (failed(validateOperationElementTypes(op, !strictOpSpecAlignment)))
    return failure();

  // Level check
  const TosaLevel tosaLevel = targetEnv.getLevel();
  for (const auto &[idx, argType] : llvm::enumerate(op.getArgumentTypes())) {
    const std::string inputDesc = llvm::formatv("input argument {0}", idx);
    if (failed(levelCheckRank(op, argType, inputDesc, tosaLevel.MAX_RANK)))
      return failure();
    if (failed(levelCheckSize(op, argType, inputDesc)))
      return failure();
  }
  for (const auto &[idx, resultType] : llvm::enumerate(op.getResultTypes())) {
    const std::string resultDesc = llvm::formatv("return value {0}", idx);
    if (failed(levelCheckRank(op, resultType, resultDesc, tosaLevel.MAX_RANK)))
      return failure();
    if (failed(levelCheckSize(op, resultType, resultDesc)))
      return failure();
  }

  // Explicitly check for no zero dimensions
  // Note: This check is not required for TOSA operations since it is mandated
  // on construction
  for (const Type &argType :
       llvm::concat<const Type>(op.getArgumentTypes(), op.getResultTypes())) {
    if (auto shapedType = dyn_cast<ShapedType>(argType)) {
      if (llvm::any_of(shapedType.getShape(),
                       [](int64_t dim) { return dim == 0; }))
        return op.emitOpError() << "Function argument or return types must not "
                                   "have zero dimensions";
    }
  }

  return success();
}

LogicalResult TosaValidation::validateValidElementType(Operation *op, Type type,
                                                       bool allowUnsigned) {
  if (isa<FloatType>(type)) {
    if (isa<Float32Type, Float16Type, BFloat16Type, Float8E4M3FNType,
            Float8E5M2Type, Float4E2M1FNType, Float6E2M3FNType,
            Float6E3M2FNType, Float8E8M0FNUType>(type))
      return success();
  } else if (auto intTy = dyn_cast<IntegerType>(type)) {
    if (intTy.isSignless()) {
      switch (intTy.getWidth()) {
      case 1:
      case 4:
      case 8:
      case 16:
      case 32:
      case 48:
      case 64:
        return success();
      }
    } else if (allowUnsigned && intTy.isUnsigned()) {
      switch (intTy.getWidth()) {
      case 8:
      case 16:
      case 32:
        return success();
      }
    }
  } else if (isa<tosa::shapeType>(type))
    return success();
  else if (isa<MXI8Type, tosa::mxint8Type, tosa::BlockScaledType>(type))
    return success();

  return op->emitOpError() << "is not profile-aligned: element type " << type
                           << " is not legal";
}

LogicalResult
TosaValidation::validateOperationElementTypes(TosaOp op, bool allowUnsigned) {
  for (Value operand : op->getOperands()) {
    Type elementTy = getElementTypeOrSelf(operand);
    if (failed(validateValidElementType(op, elementTy, allowUnsigned)))
      return failure();
  }

  for (Type resultTy : op->getResultTypes()) {
    Type elementTy = getElementTypeOrSelf(resultTy);
    if (failed(validateValidElementType(op, elementTy, allowUnsigned)))
      return failure();
  }

  if (auto variableOp = dyn_cast<tosa::VariableOp>(*op)) {
    if (failed(
            validateValidElementType(op, variableOp.getType(), allowUnsigned)))
      return failure();
  }
  return success();
}

LogicalResult
TosaValidation::validateOperationElementTypes(func::FuncOp op,
                                              bool allowUnsigned) {
  for (const Type &argType :
       llvm::concat<const Type>(op.getArgumentTypes(), op.getResultTypes())) {
    const Type elementTy = getElementTypeOrSelf(argType);
    if (failed(validateValidElementType(op, elementTy, allowUnsigned)))
      return failure();
  }

  return success();
}

void TosaValidation::runOnOperation() {
  ModuleOp modOp = getOperation();
  TosaDialect *tosaDialect = getContext().getLoadedDialect<TosaDialect>();
  if (!tosaDialect)
    return;

  const TargetEnvAttr targetEnvAttr = lookupTargetEnvOrDefault(modOp);
  const auto maybeTargetEnv =
      tosa::TargetEnv::createTargetEnvFromAttr(targetEnvAttr, modOp.getLoc());
  if (failed(maybeTargetEnv))
    return signalPassFailure();
  targetEnv = *maybeTargetEnv;

  const auto functions = modOp.getOps<func::FuncOp>();
  if (validateFunctionSignature &&
      llvm::any_of(functions, [&](func::FuncOp func) {
        return failed(applyFunctionSignatureCheck(func));
      }))
    return signalPassFailure();

  modOp.walk([&](TosaOp op) {
    // validate operator element types:
    // - rescale operator is allowed to have ui8/ui16/ui32
    //   operands/results when strictOpSpecAlignment is false
    // - perform valid element type check at the beginning to
    //   protect rest of code against quantized element types
    const bool allowUnsigned =
        !strictOpSpecAlignment && isa<tosa::RescaleOp>(op);
    if (failed(validateOperationElementTypes(op, allowUnsigned)))
      return signalPassFailure();

    if (strictOpSpecAlignment &&
        failed(profileComp.checkCompliance(op, targetEnv)))
      return signalPassFailure();

    if (strictOpSpecAlignment &&
        failed(checkSpecificationVersionConstraint(op, targetEnv)))
      return signalPassFailure();

    if (!allowInvalidOpDatatypeCombinations &&
        failed(profileComp.checkInvalid(op)))
      return signalPassFailure();

    // Some uses of TOSA rely on the constant operands of particular
    // operations.
    if (failed(applyConstantOperandCheck(op)))
      return signalPassFailure();

    // do level checks
    if (failed(applyLevelCheck(op)))
      return signalPassFailure();

    // check additional attribute restrictions
    if (failed(applyAttributeCheck(op)))
      return signalPassFailure();

    // do variable type checks
    if (failed(applyVariableCheck(op)))
      return signalPassFailure();

    // do error if checks
    if (failed(applyErrorIfCheck(op)))
      return signalPassFailure();
  });
}
} // namespace
