//===- ExpandPatterns.cpp - Code to expand various math operations. -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements expansion of various math operations.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

#define GEN_PASS_DEF_MATHEXPANDOPSPASS
#include "mlir/Dialect/Math/Transforms/Passes.h.inc"

/// Returns true if the type is an unranked shaped type (e.g., tensor<*xf32>).
/// Unranked types can't be expanded because tensor.splat requires ranked types.
static bool isUnrankedShaped(Type type) {
  auto shapedTy = dyn_cast<ShapedType>(type);
  return shapedTy && !shapedTy.hasRank();
}

/// Create a float constant. For dynamically-shaped tensors, creates a scalar
/// constant and uses tensor.dim + tensor.splat to broadcast to the target
/// shape. The optional `dynamicShapeRef` provides the runtime dimension sizes.
static Value createFloatConst(Location loc, Type type, APFloat value,
                              OpBuilder &b, Value dynamicShapeRef = Value()) {
  bool losesInfo = false;
  auto eltType = getElementTypeOrSelf(type);
  // Convert double to the given `FloatType` with round-to-nearest-ties-to-even.
  value.convert(cast<FloatType>(eltType).getFloatSemantics(),
                APFloat::rmNearestTiesToEven, &losesInfo);
  auto attr = b.getFloatAttr(eltType, value);
  if (auto shapedTy = dyn_cast<ShapedType>(type)) {
    if (shapedTy.hasStaticShape())
      return arith::ConstantOp::create(b, loc,
                                       DenseElementsAttr::get(shapedTy, attr));

    // Dynamic shape: create scalar constant and splat to the target shape.
    Value scalar = arith::ConstantOp::create(b, loc, eltType, attr);
    SmallVector<Value> dynamicSizes;
    for (int64_t i = 0; i < shapedTy.getRank(); ++i) {
      if (shapedTy.isDynamicDim(i))
        dynamicSizes.push_back(
            tensor::DimOp::create(b, loc, dynamicShapeRef, i));
    }
    return tensor::SplatOp::create(b, loc, type, scalar, dynamicSizes);
  }

  return arith::ConstantOp::create(b, loc, attr);
}

static Value createFloatConst(Location loc, Type type, double value,
                              OpBuilder &b, Value dynamicShapeRef = Value()) {
  return createFloatConst(loc, type, APFloat(value), b, dynamicShapeRef);
}

/// Create an integer constant. For dynamically-shaped tensors, creates a scalar
/// constant and uses tensor.dim + tensor.splat to broadcast to the target
/// shape. The optional `dynamicShapeRef` provides the runtime dimension sizes.
static Value createIntConst(Location loc, Type type, int64_t value,
                            OpBuilder &b, Value dynamicShapeRef = Value()) {
  auto eltType = getElementTypeOrSelf(type);
  auto attr = b.getIntegerAttr(eltType, value);
  if (auto shapedTy = dyn_cast<ShapedType>(type)) {
    if (shapedTy.hasStaticShape())
      return arith::ConstantOp::create(b, loc,
                                       DenseElementsAttr::get(shapedTy, attr));

    // Dynamic shape: create scalar constant and splat to the target shape.
    Value scalar = arith::ConstantOp::create(b, loc, eltType, attr);
    SmallVector<Value> dynamicSizes;
    for (int64_t i = 0; i < shapedTy.getRank(); ++i) {
      if (shapedTy.isDynamicDim(i))
        dynamicSizes.push_back(
            tensor::DimOp::create(b, loc, dynamicShapeRef, i));
    }
    return tensor::SplatOp::create(b, loc, type, scalar, dynamicSizes);
  }

  return arith::ConstantOp::create(b, loc, attr);
}

static Value createTruncatedFPValue(Value operand, ImplicitLocOpBuilder &b) {
  Type opType = operand.getType();
  Type i64Ty = b.getI64Type();
  if (auto shapedTy = dyn_cast<ShapedType>(opType))
    i64Ty = shapedTy.clone(i64Ty);
  Value fixedConvert = arith::FPToSIOp::create(b, i64Ty, operand);
  Value fpFixedConvert = arith::SIToFPOp::create(b, opType, fixedConvert);
  // The truncation does not preserve the sign when the truncated
  // value is -0. So here the sign is copied again.
  return math::CopySignOp::create(b, fpFixedConvert, operand);
}

// Evaluate sinh on the magnitude and restore the sign, including for -0.
static LogicalResult convertSinhOp(math::SinhOp op, PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operand = op.getOperand();
  Type opType = operand.getType();

  if (isUnrankedShaped(opType))
    return failure();

  // Evaluate in f32 to avoid accumulation of rounding errors in f16.
  Type resultType = opType;
  bool isHalf = getElementTypeOrSelf(opType).isF16();
  if (isHalf) {
    Type wideType = b.getF32Type();
    if (auto shaped = dyn_cast<ShapedType>(opType))
      wideType = shaped.clone(wideType);
    operand =
        arith::ExtFOp::create(b, wideType, operand, arith::FastMathFlagsAttr{});
    opType = wideType;
  }

  auto constant = [&](double c) {
    return createFloatConst(op.getLoc(), opType, c, rewriter, operand);
  };
  Value x = math::AbsFOp::create(b, operand);
  auto element = cast<FloatType>(getElementTypeOrSelf(opType));
  if (element.isF32() || element.isF64()) {
    bool single = element.isF32();
    Type intType = b.getIntegerType(element.getWidth());
    if (auto shaped = dyn_cast<ShapedType>(opType))
      intType = shaped.clone(intType);
    auto integer = [&](int64_t n) {
      return createIntConst(op.getLoc(), intType, n, rewriter, operand);
    };
    auto mul = [&](Value a, Value c) -> Value {
      return arith::MulFOp::create(b, a, c);
    };
    auto madd = [&](Value a, Value c, Value d) -> Value {
      auto flags = arith::FastMathFlags::contract;
      Value ac = arith::MulFOp::create(b, a, c, flags);
      return arith::AddFOp::create(b, ac, d, flags);
    };

    // With spacing one, the rounded sum encodes k in its low bits.
    // Include the exponent of 0.5 so shifting gives 2^(k-1) directly.
    int bias = single ? 126 : 1022;
    double offset = (single ? 0x1.8p23 : 0x1.8p52) + bias;
    Value magic = constant(offset);
    Value scaled = madd(x, constant(1.4426950408889634), magic);
    int maxK = isHalf ? 17 : (single ? 128 : 1024);
    Value limit = constant(offset + maxK);
    Value bounded = arith::MinNumFOp::create(b, scaled, limit);
    Value biasedK = arith::BitcastOp::create(b, intType, bounded);
    Value kf = arith::SubFOp::create(b, bounded, magic);
    Value r;
    if (isHalf) {
      // The f16 overflow threshold is near 17 ln(2). For k <= 17,
      // a single f32 constant suffices for the reduced argument.
      r = madd(kf, constant(-0.6931471805599453), x);
    } else {
      // Split ln(2) so k * hi is exact without contraction.
      Value hi = constant(single ? -0.69140625 : -0.6931471803691238);
      Value lo =
          constant(single ? -0.0017409305599453094 : -1.9082149292705877e-10);
      r = madd(kf, lo, madd(kf, hi, x));
    }
    Value z = mul(r, r);

    // Remez polynomials for (sinh(r)-r)/r^3 and (cosh(r)-1)/r^2
    // in z = r^2 on [0, 0.694^2], with the leading cosh coefficient
    // rounded to 1/2 for a cheaper immediate.
    constexpr double s32[] = {0.16666667637282373, 0.008332971117244967,
                              0.00020041415769497798};
    constexpr double c32[] = {0.5, 0.04166340143166229, 0.0014069232351461253};
    constexpr double s64[] = {0.16666666666666666,    0.008333333333334034,
                              0.00019841269839572577, 2.7557320726928637e-06,
                              2.505150694590375e-08,  1.6169914150429687e-10};
    constexpr double c64[] = {0.5,
                              0.04166666666667719,
                              0.0013888888886341097,
                              2.4801589557556903e-05,
                              2.7556416516174023e-07,
                              2.104313779074847e-09};
    auto eval = [&](const double *p) {
      auto pair = [&](unsigned i) {
        return madd(z, constant(p[i + 1]), constant(p[i]));
      };
      if (isHalf)
        return pair(0);
      if (single && !isa<VectorType>(opType))
        return madd(z, pair(1), constant(p[0]));
      Value z2 = mul(z, z);
      Value high = single ? constant(p[2]) : madd(z2, pair(4), pair(2));
      return madd(z2, high, pair(0));
    };
    Value odd = eval(single ? s32 : s64);
    Value cm1OverZ = eval(single ? c32 : c64);

    // Reconstruct with a = 2^(k-1) and b = 2^(-k-1). Once b falls
    // below the normal range it cannot affect a +/- b. Masking the
    // exponent maps the two negative values to 1 and 0.5, respectively,
    // which are also too small to affect either sum at these exponents.
    Value shift = integer(single ? 23 : 52);
    auto power = [&](Value exponent) {
      Value bits = arith::ShLIOp::create(b, exponent, shift);
      return arith::BitcastOp::create(b, opType, bits);
    };
    Value pos = power(biasedK);
    Value negExp = arith::SubIOp::create(b, integer(2 * bias), biasedK);
    if (!isHalf)
      negExp = arith::AndIOp::create(b, negExp, integer(single ? 127 : 1023));
    Value neg = power(negExp);
    Value a = arith::SubFOp::create(b, pos, neg);
    Value c = arith::AddFOp::create(b, pos, neg);
    // When r is negative the linear term cancels part of a. Combine
    // those terms before adding the smaller polynomial corrections.
    Value result;
    if (isHalf) {
      // Evaluate the reduced sinh and cosh in parallel with the powers.
      Value sh = madd(mul(r, z), odd, r);
      Value ch = madd(z, cm1OverZ, constant(1.0));
      result = madd(c, sh, mul(a, ch));
      result = math::CopySignOp::create(b, result, operand);
    } else if (isa<VectorType>(opType)) {
      // Factor out z to reduce the number of vector multiplies.
      Value cr = mul(c, r);
      Value linear = arith::AddFOp::create(b, a, cr);
      result = madd(z, madd(cr, odd, mul(a, cm1OverZ)), linear);
      result = math::CopySignOp::create(b, result, operand);
    } else {
      // Carry the input sign through both terms so the final sum
      // needs no sign correction. This also preserves negative zero.
      a = math::CopySignOp::create(b, a, operand);
      c = math::CopySignOp::create(b, c, operand);
      Value cr = mul(c, r);
      Value linear = arith::AddFOp::create(b, a, cr);
      Value oddPart = madd(mul(cr, z), odd, linear);
      Value evenPart = mul(mul(a, z), cm1OverZ);
      result = arith::AddFOp::create(b, oddPart, evenPart);
    }
    if (isHalf)
      result = arith::TruncFOp::create(b, resultType, result);
    rewriter.replaceOp(op, result);
    return success();
  }
  Value half = constant(0.5);

  // Scale before squaring so exp(x) need not be representable.
  // If y = exp(x) / 2, then sinh(x) = y - 1 / (4 * y).
  Value e = math::ExpOp::create(b, arith::MulFOp::create(b, x, half));
  Value y = arith::MulFOp::create(b, arith::MulFOp::create(b, e, half), e);
  Value large =
      arith::SubFOp::create(b, y, arith::DivFOp::create(b, constant(0.25), y));

  // Avoid cancellation near zero. Limit the polynomial input even on lanes
  // where the exponential result is selected.
  Value isSmall = arith::CmpFOp::create(b, arith::CmpFPredicate::OLT, x, half);
  Value t = arith::SelectOp::create(b, isSmall, x, half);
  Value t2 = arith::MulFOp::create(b, t, t);
  constexpr double coeffs[] = {1.0 / 6,      1.0 / 120,      1.0 / 5040,
                               1.0 / 362880, 1.0 / 39916800, 1.0 / 6227020800};
  unsigned precision =
      cast<FloatType>(getElementTypeOrSelf(opType)).getFPMantissaWidth();
  unsigned terms = precision <= 11 ? 2 : precision <= 24 ? 3 : 6;
  Value poly = constant(coeffs[terms - 1]);
  for (unsigned i = terms - 1; i > 0; --i)
    poly = arith::AddFOp::create(b, constant(coeffs[i - 1]),
                                 arith::MulFOp::create(b, t2, poly));
  Value correction = arith::MulFOp::create(b, t2, poly);
  Value smallResult =
      arith::AddFOp::create(b, t, arith::MulFOp::create(b, t, correction));
  Value result = arith::SelectOp::create(b, isSmall, smallResult, large);
  rewriter.replaceOpWithNewOp<math::CopySignOp>(op, result, operand);
  return success();
}

// coshf(float x) -> (exp(x) + exp(-x)) / 2
static LogicalResult convertCoshOp(math::CoshOp op, PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operand = op.getOperand();
  Type opType = operand.getType();

  if (isUnrankedShaped(opType))
    return failure();

  Value exp = math::ExpOp::create(b, operand);
  Value neg = arith::NegFOp::create(b, operand);
  Value nexp = math::ExpOp::create(b, neg);
  Value add = arith::AddFOp::create(b, exp, nexp);
  Value half = createFloatConst(op->getLoc(), opType, 0.5, rewriter, operand);
  Value res = arith::MulFOp::create(b, add, half);
  rewriter.replaceOp(op, res);
  return success();
}

/// Expands tanh op into
/// 1-exp^{-2x} / 1+exp^{-2x}
/// To avoid overflow we exploit the reflection symmetry `tanh(-x) = -tanh(x)`.
/// We compute a "signs" value which is -1 if input is negative and +1 if input
/// is positive.  Then multiply the input by this value, guaranteeing that the
/// result is positive, which also guarantees `exp^{-2x * sign(x)}` is in (0,
/// 1]. Expand the computation on the input `x * sign(x)`, then multiply the
/// result by `sign(x)` to retain sign of the real result.
static LogicalResult convertTanhOp(math::TanhOp op, PatternRewriter &rewriter) {
  Value operand = op.getOperand();
  auto floatType = operand.getType();

  if (isUnrankedShaped(floatType))
    return failure();

  Location loc = op.getLoc();
  Value zero = createFloatConst(loc, floatType, 0.0, rewriter, operand);
  Value one = createFloatConst(loc, floatType, 1.0, rewriter, operand);
  Value negTwo = createFloatConst(loc, floatType, -2.0, rewriter, operand);

  // Compute sign(x) = cast<float_type>(x < 0) * (-2) + 1
  Value isNegative = arith::CmpFOp::create(
      rewriter, loc, arith::CmpFPredicate::OLT, operand, zero);
  Value isNegativeFloat =
      arith::UIToFPOp::create(rewriter, loc, floatType, isNegative);
  Value isNegativeTimesNegTwo =
      arith::MulFOp::create(rewriter, loc, isNegativeFloat, negTwo);
  Value sign = arith::AddFOp::create(rewriter, loc, isNegativeTimesNegTwo, one);

  // Normalize input to positive value: y = sign(x) * x
  Value positiveX = arith::MulFOp::create(rewriter, loc, sign, operand);

  // Decompose on normalized input
  Value negDoubledX = arith::MulFOp::create(rewriter, loc, negTwo, positiveX);
  Value exp2x = math::ExpOp::create(rewriter, loc, negDoubledX);
  Value dividend = arith::SubFOp::create(rewriter, loc, one, exp2x);
  Value divisor = arith::AddFOp::create(rewriter, loc, one, exp2x);
  Value positiveRes = arith::DivFOp::create(rewriter, loc, dividend, divisor);

  // Multiply result by sign(x) to retain signs from negative inputs
  rewriter.replaceOpWithNewOp<arith::MulFOp>(op, sign, positiveRes);

  return success();
}

// Converts math.tan to math.sin, math.cos, and arith.divf.
static LogicalResult convertTanOp(math::TanOp op, PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operand = op.getOperand();
  Type type = operand.getType();
  Value sin = math::SinOp::create(b, type, operand);
  Value cos = math::CosOp::create(b, type, operand);
  Value div = arith::DivFOp::create(b, type, sin, cos);
  rewriter.replaceOp(op, div);
  return success();
}

// asinh(float x) -> log(x + sqrt(x**2 + 1))
static LogicalResult convertAsinhOp(math::AsinhOp op,
                                    PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operand = op.getOperand();
  Type opType = operand.getType();

  if (isUnrankedShaped(opType))
    return failure();

  Value one = createFloatConst(op->getLoc(), opType, 1.0, rewriter, operand);
  Value fma = math::FmaOp::create(b, operand, operand, one);
  Value sqrt = math::SqrtOp::create(b, fma);
  Value add = arith::AddFOp::create(b, operand, sqrt);
  Value res = math::LogOp::create(b, add);
  rewriter.replaceOp(op, res);
  return success();
}

// acosh(float x) -> log(x + sqrt(x**2 - 1))
static LogicalResult convertAcoshOp(math::AcoshOp op,
                                    PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operand = op.getOperand();
  Type opType = operand.getType();

  if (isUnrankedShaped(opType))
    return failure();

  Value negOne =
      createFloatConst(op->getLoc(), opType, -1.0, rewriter, operand);
  Value fma = math::FmaOp::create(b, operand, operand, negOne);
  Value sqrt = math::SqrtOp::create(b, fma);
  Value add = arith::AddFOp::create(b, operand, sqrt);
  Value res = math::LogOp::create(b, add);
  rewriter.replaceOp(op, res);
  return success();
}

// For z < 1 recover the low part of 1 + z using FastTwoSum. Adding
// the residual directly avoids another division and preserves tiny inputs.
static LogicalResult convertAtanhOp(math::AtanhOp op,
                                    PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operand = op.getOperand();
  Type opType = operand.getType();

  if (isUnrankedShaped(opType))
    return failure();

  Value one = createFloatConst(op->getLoc(), opType, 1.0, rewriter, operand);
  Value x = math::AbsFOp::create(b, operand);
  Value twiceX = arith::AddFOp::create(b, x, x);
  Value denom = arith::SubFOp::create(b, one, x);
  Value ratio = arith::DivFOp::create(b, twiceX, denom);
  Value u = arith::AddFOp::create(b, one, ratio);
  // Clamp both terms of the subtraction so the correction vanishes
  // for ratio >= 1, even at the poles where ratio is infinite.
  Value two = createFloatConst(op->getLoc(), opType, 2.0, rewriter, operand);
  Value small = arith::MinNumFOp::create(b, ratio, one);
  Value sum = arith::MinNumFOp::create(b, u, two);
  Value residual =
      arith::SubFOp::create(b, small, arith::SubFOp::create(b, sum, one));
  Value half = createFloatConst(op->getLoc(), opType, 0.5, rewriter, operand);
  Value scale = math::CopySignOp::create(b, half, operand);
  Value low = arith::MulFOp::create(b, residual, scale);
  Value log = math::LogOp::create(b, u);
  auto flags = arith::FastMathFlags::contract;
  Value high = arith::MulFOp::create(b, log, scale, flags);
  rewriter.replaceOpWithNewOp<arith::AddFOp>(op, high, low, flags);
  return success();
}

static LogicalResult convertFmaFOp(math::FmaOp op, PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operandA = op.getOperand(0);
  Value operandB = op.getOperand(1);
  Value operandC = op.getOperand(2);
  Type type = op.getType();
  Value mult = arith::MulFOp::create(b, type, operandA, operandB);
  Value add = arith::AddFOp::create(b, type, mult, operandC);
  rewriter.replaceOp(op, add);
  return success();
}

// Converts a ceilf() function to the following:
// ceilf(float x) ->
//      y = (float)(int) x
//      if (x > y) then incr = 1 else incr = 0
//      y = y + incr   <= replace this op with the ceilf op.
static LogicalResult convertCeilOp(math::CeilOp op, PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operand = op.getOperand();
  Type opType = operand.getType();

  if (isUnrankedShaped(opType))
    return failure();

  Type operandETy = getElementTypeOrSelf(opType);
  FloatType floatTy = llvm::dyn_cast<FloatType>(operandETy);
  const llvm::fltSemantics &semantics = floatTy.getFloatSemantics();

  unsigned bitWidth = floatTy.getWidth();
  unsigned mantissaWidth = floatTy.getFPMantissaWidth() - 1;
  const int bias = (&semantics == &APFloat::Float8E8M0FNU())
                       ? -semantics.minExponent
                       : -(semantics.minExponent - 1);
  bool hasNegativeZeroNaNEncoding =
      (semantics.nanEncoding == llvm::fltNanEncoding::NegativeZero);

  Type iTy = rewriter.getIntegerType(bitWidth);
  if (auto shapedTy = dyn_cast<ShapedType>(opType))
    iTy = shapedTy.clone(iTy);

  // For IEEE-like floating-point formats with an unbiased exponent ≥
  // `mantissaWidth` falls into one of these categories:
  //   - a large finite value (|x| ≥ 2^mantissaWidth), where all representable
  //     numbers are already integral, or
  //   - a special value (NaN or ±Inf), which also satisfies this exponent
  //     condition.
  // For all such cases, `ceilf(x)` is defined to return `x` directly.
  Value operandBitcast = arith::BitcastOp::create(b, iTy, operand);
  Value cMask = createIntConst(
      op->getLoc(), iTy, static_cast<int64_t>((1ull << (bitWidth - 1)) - 1), b,
      operand);
  Value unsignedBits = arith::AndIOp::create(b, operandBitcast, cMask);
  Value cThreshold = createIntConst(
      op->getLoc(), iTy,
      static_cast<int64_t>((uint64_t(bias + mantissaWidth)) << mantissaWidth),
      b, operand);
  Value isLargeExp = arith::CmpIOp::create(b, arith::CmpIPredicate::uge,
                                           unsignedBits, cThreshold);
  Value isSpecialValOrLargeVal = isLargeExp;

  // In FNUZ-suffixed floating point, NaN is represented by a sign bit of 1 and
  // all 0s in the exponent and mantissa, therefore requires an explicit check.
  if (hasNegativeZeroNaNEncoding) {
    Value cNegZeroBits = createIntConst(
        op->getLoc(), iTy, static_cast<int64_t>(1ull << (bitWidth - 1)), b,
        operand);
    Value isNegZeroEncoding = arith::CmpIOp::create(
        b, arith::CmpIPredicate::eq, operandBitcast, cNegZeroBits);
    isSpecialValOrLargeVal =
        arith::OrIOp::create(b, isLargeExp, isNegZeroEncoding);
  }

  Value fpFixedConvert = createTruncatedFPValue(operand, b);

  // Creating constants for later use.
  Value zero = createFloatConst(op->getLoc(), opType, 0.00, rewriter, operand);
  Value one = createFloatConst(op->getLoc(), opType, 1.00, rewriter, operand);

  Value gtCheck = arith::CmpFOp::create(b, arith::CmpFPredicate::OGT, operand,
                                        fpFixedConvert);
  Value incrValue =
      arith::SelectOp::create(b, op->getLoc(), gtCheck, one, zero);

  Value add = arith::AddFOp::create(b, opType, fpFixedConvert, incrValue);
  Value ret = arith::SelectOp::create(b, isSpecialValOrLargeVal, operand, add);
  rewriter.replaceOp(op, ret);
  return success();
}

// Convert `math.fpowi` to a series of `arith.mulf` operations.
// If the power is negative, we divide one by the result.
// If both the base and power are zero, the result is 1.
// In the case of non constant power, we convert the operation to `math.powf`.
static LogicalResult convertFPowIOp(math::FPowIOp op,
                                    PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value base = op.getOperand(0);
  Value power = op.getOperand(1);
  Type baseType = base.getType();

  auto convertFPowItoPowf = [&]() -> LogicalResult {
    Value castPowerToFp =
        arith::SIToFPOp::create(rewriter, op.getLoc(), baseType, power);
    Value res = math::PowFOp::create(rewriter, op.getLoc(), baseType, base,
                                     castPowerToFp);
    rewriter.replaceOp(op, res);
    return success();
  };

  Attribute cstAttr;
  if (!matchPattern(power, m_Constant(&cstAttr)))
    return convertFPowItoPowf();

  APInt value;
  if (!matchPattern(cstAttr, m_ConstantInt(&value)))
    return convertFPowItoPowf();

  int64_t powerInt = value.getSExtValue();
  bool isNegative = powerInt < 0;
  int64_t absPower = std::abs(powerInt);
  Value one = createFloatConst(op->getLoc(), baseType, 1.00, rewriter);
  Value res = createFloatConst(op->getLoc(), baseType, 1.00, rewriter);

  while (absPower > 0) {
    if (absPower & 1)
      res = arith::MulFOp::create(b, baseType, base, res);
    absPower >>= 1;
    base = arith::MulFOp::create(b, baseType, base, base);
  }

  // A zero `res` makes this a division by a signed zero, which yields the
  // correctly signed infinity.
  if (isNegative)
    res = arith::DivFOp::create(b, baseType, one, res);

  rewriter.replaceOp(op, res);
  return success();
}

// Converts Powf(float a, float b) (meaning a^b) to exp^(b * ln(a))
// Some special cases where b is constant are handled separately:
// when b == 0, or |b| == 0.5, 1.0, or 2.0.
static LogicalResult convertPowfOp(math::PowFOp op, PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operandA = op.getOperand(0);
  Value operandB = op.getOperand(1);
  auto typeA = operandA.getType();
  auto typeB = operandB.getType();

  auto &sem =
      cast<mlir::FloatType>(getElementTypeOrSelf(typeB)).getFloatSemantics();
  APFloat valueB(sem);
  auto mulf = [&](Value x, Value y) -> Value {
    return arith::MulFOp::create(b, x, y);
  };
  if (matchPattern(operandB, m_ConstantFloat(&valueB))) {
    if (valueB.isZero()) {
      // a^0 -> 1
      Value one = createFloatConst(op->getLoc(), typeA, 1.0, rewriter);
      rewriter.replaceOp(op, one);
      return success();
    }
    if (valueB.isExactlyValue(1.0)) {
      // a^1 -> a
      rewriter.replaceOp(op, operandA);
      return success();
    }
    if (valueB.isExactlyValue(-1.0)) {
      // a^(-1) -> 1 / a
      Value one = createFloatConst(op->getLoc(), typeA, 1.0, rewriter);
      Value div = arith::DivFOp::create(b, one, operandA);
      rewriter.replaceOp(op, div);
      return success();
    }
    if (valueB.isExactlyValue(0.5)) {
      // a^(1/2) -> sqrt(a)
      Value sqrt = math::SqrtOp::create(b, operandA);
      rewriter.replaceOp(op, sqrt);
      return success();
    }
    if (valueB.isExactlyValue(-0.5)) {
      // a^(-1/2) -> 1 / sqrt(a)
      Value rsqrt = math::RsqrtOp::create(b, operandA);
      rewriter.replaceOp(op, rsqrt);
      return success();
    }
    if (valueB.isExactlyValue(2.0)) {
      // a^2 -> a * a
      rewriter.replaceOp(op, mulf(operandA, operandA));
      return success();
    }
    if (valueB.isExactlyValue(-2.0)) {
      // a^(-2) -> 1 / (a * a)
      Value one =
          createFloatConst(op->getLoc(), operandA.getType(), 1.0, rewriter);
      Value div = arith::DivFOp::create(b, one, mulf(operandA, operandA));
      rewriter.replaceOp(op, div);
      return success();
    }
    if (valueB.isExactlyValue(3.0)) {
      rewriter.replaceOp(op, mulf(mulf(operandA, operandA), operandA));
      return success();
    }
  }

  Value logA = math::LogOp::create(b, operandA);
  Value mult = arith::MulFOp::create(b, operandB, logA);
  Value expResult = math::ExpOp::create(b, mult);
  rewriter.replaceOp(op, expResult);
  return success();
}

// exp2f(float x) -> exp(x * ln(2))
//   Proof: Let's say 2^x = y
//   ln(2^x) = ln(y)
//   x * ln(2) = ln(y) => e ^(x*ln(2)) = y
static LogicalResult convertExp2fOp(math::Exp2Op op,
                                    PatternRewriter &rewriter) {
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  Value operand = op.getOperand();
  Type opType = operand.getType();

  if (isUnrankedShaped(opType))
    return failure();

  Value ln2 =
      createFloatConst(op->getLoc(), opType, llvm::numbers::ln2, b, operand);
  Value mult = arith::MulFOp::create(b, opType, operand, ln2);
  Value exp = math::ExpOp::create(b, op->getLoc(), mult);
  rewriter.replaceOp(op, exp);
  return success();
}

static LogicalResult convertRoundF64Op(math::RoundOp op,
                                       PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  ImplicitLocOpBuilder b(loc, rewriter);
  Value operand = op.getOperand();
  Type opType = operand.getType();
  Type opEType = getElementTypeOrSelf(opType);

  if (!opEType.isF64() || isUnrankedShaped(opType))
    return failure();

  Type intType = b.getI64Type();
  if (auto shapedType = dyn_cast<ShapedType>(opType))
    intType = shapedType.clone(intType);

  auto intConst = [&](int64_t value) {
    return createIntConst(loc, intType, value, b, operand);
  };

  Value zero = intConst(0);
  Value one = intConst(1);
  Value allOnes = intConst(-1);
  Value cFractionBits = intConst(52);
  Value cBias = intConst(1023);
  Value cRoundShiftBase = intConst(51);
  Value cShiftMask = intConst(63);
  Value magnitudeMask = intConst(0x7fffffffffffffffLL);
  Value halfBits = intConst(0x3fe0000000000000LL);
  Value oneBits = intConst(0x3ff0000000000000LL);

  Value bits = arith::BitcastOp::create(b, intType, operand);
  Value magnitude = arith::AndIOp::create(b, bits, magnitudeMask);
  Value sign = arith::XOrIOp::create(b, bits, magnitude);
  Value exponentField = arith::ShRUIOp::create(b, magnitude, cFractionBits);
  Value exponent = arith::SubIOp::create(b, exponentField, cBias);
  Value roundShift = arith::SubIOp::create(b, cRoundShiftBase, exponent);
  roundShift = arith::AndIOp::create(b, roundShift, cShiftMask);
  Value roundBit = arith::ShLIOp::create(b, one, roundShift);
  Value mask =
      arith::SubIOp::create(b, arith::ShLIOp::create(b, roundBit, one), one);
  Value invertedMask = arith::XOrIOp::create(b, mask, allOnes);
  Value incremented = arith::AddIOp::create(b, magnitude, roundBit);
  Value roundedMagnitude = arith::AndIOp::create(b, incremented, invertedMask);
  Value atLeastHalf =
      arith::CmpIOp::create(b, arith::CmpIPredicate::uge, magnitude, halfBits);
  Value smallMagnitude = arith::SelectOp::create(b, atLeastHalf, oneBits, zero);
  Value isSmall =
      arith::CmpIOp::create(b, arith::CmpIPredicate::slt, exponent, zero);
  Value resultMagnitude =
      arith::SelectOp::create(b, isSmall, smallMagnitude, roundedMagnitude);
  Value isLarge = arith::CmpIOp::create(b, arith::CmpIPredicate::sge, exponent,
                                        cFractionBits);
  resultMagnitude =
      arith::SelectOp::create(b, isLarge, magnitude, resultMagnitude);
  Value resultBits = arith::OrIOp::create(b, resultMagnitude, sign);
  rewriter.replaceOp(op, arith::BitcastOp::create(b, opType, resultBits));
  return success();
}

static LogicalResult convertRoundOp(math::RoundOp op,
                                    PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  ImplicitLocOpBuilder b(loc, rewriter);
  Value operand = op.getOperand();
  Type opType = operand.getType();
  Type opEType = getElementTypeOrSelf(opType);

  if (isUnrankedShaped(opType))
    return failure();

  if (!opEType.isF32()) {
    return rewriter.notifyMatchFailure(op, "not a round of f32.");
  }

  Type i32Ty = b.getI32Type();
  if (auto shapedTy = dyn_cast<ShapedType>(opType))
    i32Ty = shapedTy.clone(i32Ty);

  Value half = createFloatConst(loc, opType, 0.5, b, operand);
  Value c23 = createIntConst(loc, i32Ty, 23, b, operand);
  Value c127 = createIntConst(loc, i32Ty, 127, b, operand);
  Value expMask = createIntConst(loc, i32Ty, (1 << 8) - 1, b, operand);

  Value incrValue = math::CopySignOp::create(b, half, operand);
  Value add = arith::AddFOp::create(b, opType, operand, incrValue);
  Value fpFixedConvert = createTruncatedFPValue(add, b);

  // There are three cases where adding 0.5 to the value and truncating by
  // converting to an i64 does not result in the correct behavior:
  //
  // 1. Special values: +-inf and +-nan
  //     Casting these special values to i64 has undefined behavior. To identify
  //     these values, we use the fact that these values are the only float
  //     values with the maximum possible biased exponent.
  //
  // 2. Large values: 2^23 <= |x| <= INT_64_MAX
  //     Adding 0.5 to a float larger than or equal to 2^23 results in precision
  //     errors that sometimes round the value up and sometimes round the value
  //     down. For example:
  //         8388608.0 + 0.5 = 8388608.0
  //         8388609.0 + 0.5 = 8388610.0
  //
  // 3. Very large values: |x| > INT_64_MAX
  //     Casting to i64 a value greater than the max i64 value will overflow the
  //     i64 leading to wrong outputs.
  //
  // All three cases satisfy the property `biasedExp >= 23`.
  Value operandBitcast = arith::BitcastOp::create(b, i32Ty, operand);
  Value operandExp = arith::AndIOp::create(
      b, arith::ShRUIOp::create(b, operandBitcast, c23), expMask);
  Value operandBiasedExp = arith::SubIOp::create(b, operandExp, c127);
  Value isSpecialValOrLargeVal = arith::CmpIOp::create(
      b, arith::CmpIPredicate::sge, operandBiasedExp, c23);

  Value result = arith::SelectOp::create(b, isSpecialValOrLargeVal, operand,
                                         fpFixedConvert);
  rewriter.replaceOp(op, result);
  return success();
}

// Converts math.ctlz to scf and arith operations. This is done
// by performing a binary search on the bits.
static LogicalResult convertCtlzOp(math::CountLeadingZerosOp op,
                                   PatternRewriter &rewriter) {
  auto operand = op.getOperand();
  auto operandTy = operand.getType();
  auto eTy = getElementTypeOrSelf(operandTy);
  Location loc = op.getLoc();

  if (isUnrankedShaped(operandTy))
    return failure();

  // Only expand for integer or float element types (index has no fixed bitwidth).
  if (!eTy.isIntOrFloat()) {
    return rewriter.notifyMatchFailure(op, "ctlz expansion only supports int or float types");
  }

  int32_t bitwidth = eTy.getIntOrFloatBitWidth();
  if (bitwidth > 64)
    return failure();

  uint64_t allbits = -1;
  if (bitwidth < 64) {
    allbits = allbits >> (64 - bitwidth);
  }

  Value x = operand;
  Value count = createIntConst(loc, operandTy, 0, rewriter, operand);
  for (int32_t bw = bitwidth; bw > 1; bw = llvm::divideCeil(bw, 2)) {
    auto half = bw / 2;
    auto bits = createIntConst(loc, operandTy, half, rewriter, operand);
    auto mask =
        createIntConst(loc, operandTy, allbits >> half, rewriter, operand);

    Value pred = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::ule,
                                       x, mask);
    Value add = arith::AddIOp::create(rewriter, loc, count, bits);
    Value shift = arith::ShLIOp::create(rewriter, loc, x, bits);

    x = arith::SelectOp::create(rewriter, loc, pred, shift, x);
    count = arith::SelectOp::create(rewriter, loc, pred, add, count);
  }

  Value zero = createIntConst(loc, operandTy, 0, rewriter, operand);
  Value pred = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                     operand, zero);

  Value bwval = createIntConst(loc, operandTy, bitwidth, rewriter, operand);
  Value sel = arith::SelectOp::create(rewriter, loc, pred, bwval, count);
  rewriter.replaceOp(op, sel);
  return success();
}

// Convert `math.roundeven` into `math.round` + arith ops
static LogicalResult convertRoundEvenOp(math::RoundEvenOp op,
                                        PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  ImplicitLocOpBuilder b(loc, rewriter);
  auto operand = op.getOperand();
  Type operandTy = operand.getType();
  Type resultTy = op.getType();
  Type operandETy = getElementTypeOrSelf(operandTy);
  Type resultETy = getElementTypeOrSelf(resultTy);

  if (isUnrankedShaped(operandTy))
    return failure();

  if (!isa<FloatType>(operandETy) || !isa<FloatType>(resultETy)) {
    return rewriter.notifyMatchFailure(op, "not a roundeven of f16 or f32.");
  }

  Type fTy = operandTy;
  Type iTy = rewriter.getIntegerType(operandETy.getIntOrFloatBitWidth());
  if (auto shapedTy = dyn_cast<ShapedType>(fTy)) {
    iTy = shapedTy.clone(iTy);
  }

  unsigned bitWidth = operandETy.getIntOrFloatBitWidth();
  // The width returned by getFPMantissaWidth includes the integer bit.
  unsigned mantissaWidth =
      llvm::cast<FloatType>(operandETy).getFPMantissaWidth() - 1;
  unsigned exponentWidth = bitWidth - mantissaWidth - 1;

  // The names of the variables correspond to f32.
  // f64: 1 bit sign | 11 bits exponent | 52 bits mantissa.
  // f32: 1 bit sign | 8 bits exponent  | 23 bits mantissa.
  // f16: 1 bit sign | 5 bits exponent  | 10 bits mantissa.
  Value c1Float = createFloatConst(loc, fTy, 1.0, b, operand);
  Value c0 = createIntConst(loc, iTy, 0, b, operand);
  Value c1 = createIntConst(loc, iTy, 1, b, operand);
  Value cNeg1 = createIntConst(loc, iTy, -1, b, operand);
  Value c23 = createIntConst(loc, iTy, mantissaWidth, b, operand);
  Value c31 = createIntConst(loc, iTy, bitWidth - 1, b, operand);
  Value c127 =
      createIntConst(loc, iTy, (1ull << (exponentWidth - 1)) - 1, b, operand);
  Value c2To22 =
      createIntConst(loc, iTy, 1ull << (mantissaWidth - 1), b, operand);
  Value c23Mask =
      createIntConst(loc, iTy, (1ull << mantissaWidth) - 1, b, operand);
  Value expMask =
      createIntConst(loc, iTy, (1ull << exponentWidth) - 1, b, operand);

  Value operandBitcast = arith::BitcastOp::create(b, iTy, operand);
  Value round = math::RoundOp::create(b, operand);
  Value roundBitcast = arith::BitcastOp::create(b, iTy, round);

  // Get biased exponents for operand and round(operand)
  Value operandExp = arith::AndIOp::create(
      b, arith::ShRUIOp::create(b, operandBitcast, c23), expMask);
  Value operandBiasedExp = arith::SubIOp::create(b, operandExp, c127);
  Value roundExp = arith::AndIOp::create(
      b, arith::ShRUIOp::create(b, roundBitcast, c23), expMask);
  Value roundBiasedExp = arith::SubIOp::create(b, roundExp, c127);

  auto safeShiftRight = [&](Value x, Value shift) -> Value {
    // Clamp shift to valid range [0, bitwidth - 1] to avoid undefined behavior
    Value clampedShift = arith::MaxSIOp::create(b, shift, c0);
    clampedShift = arith::MinSIOp::create(b, clampedShift, c31);
    return arith::ShRUIOp::create(b, x, clampedShift);
  };

  auto maskMantissa = [&](Value mantissa,
                          Value mantissaMaskRightShift) -> Value {
    Value shiftedMantissaMask = safeShiftRight(c23Mask, mantissaMaskRightShift);
    return arith::AndIOp::create(b, mantissa, shiftedMantissaMask);
  };

  // A whole number `x`, such that `|x| != 1`, is even if the mantissa, ignoring
  // the leftmost `clamp(biasedExp - 1, 0, 23)` bits, is zero. Large numbers
  // with `biasedExp > 23` (numbers where there is not enough precision to store
  // decimals) are always even, and they satisfy the even condition trivially
  // since the mantissa without all its bits is zero. The even condition
  // is also true for +-0, since they have `biasedExp = -127` and the entire
  // mantissa is zero. The case of +-1 has to be handled separately. Here
  // we identify these values by noting that +-1 are the only whole numbers with
  // `biasedExp == 0`.
  //
  // The special values +-inf and +-nan also satisfy the same property that
  // whole non-unit even numbers satisfy. In particular, the special values have
  // `biasedExp > 23`, so they get treated as large numbers with no room for
  // decimals, which are always even.
  Value roundBiasedExpEq0 =
      arith::CmpIOp::create(b, arith::CmpIPredicate::eq, roundBiasedExp, c0);
  Value roundBiasedExpMinus1 = arith::SubIOp::create(b, roundBiasedExp, c1);
  Value roundMaskedMantissa = maskMantissa(roundBitcast, roundBiasedExpMinus1);
  Value roundIsNotEvenOrSpecialVal = arith::CmpIOp::create(
      b, arith::CmpIPredicate::ne, roundMaskedMantissa, c0);
  roundIsNotEvenOrSpecialVal =
      arith::OrIOp::create(b, roundIsNotEvenOrSpecialVal, roundBiasedExpEq0);

  // A value `x` with `0 <= biasedExp < 23`, is halfway between two consecutive
  // integers if the bit at index `biasedExp` starting from the left in the
  // mantissa is 1 and all the bits to the right are zero. Values with
  // `biasedExp >= 23` don't have decimals, so they are never halfway. The
  // values +-0.5 are the only halfway values that have `biasedExp == -1 < 0`,
  // so these are handled separately. In particular, if `biasedExp == -1`, the
  // value is halfway if the entire mantissa is zero.
  Value operandBiasedExpEqNeg1 = arith::CmpIOp::create(
      b, arith::CmpIPredicate::eq, operandBiasedExp, cNeg1);
  Value expectedOperandMaskedMantissa = arith::SelectOp::create(
      b, operandBiasedExpEqNeg1, c0, safeShiftRight(c2To22, operandBiasedExp));
  Value operandMaskedMantissa = maskMantissa(operandBitcast, operandBiasedExp);
  Value operandIsHalfway =
      arith::CmpIOp::create(b, arith::CmpIPredicate::eq, operandMaskedMantissa,
                            expectedOperandMaskedMantissa);
  // Ensure `biasedExp` is in the valid range for half values.
  Value operandBiasedExpGeNeg1 = arith::CmpIOp::create(
      b, arith::CmpIPredicate::sge, operandBiasedExp, cNeg1);
  Value operandBiasedExpLt23 = arith::CmpIOp::create(
      b, arith::CmpIPredicate::slt, operandBiasedExp, c23);
  operandIsHalfway =
      arith::AndIOp::create(b, operandIsHalfway, operandBiasedExpLt23);
  operandIsHalfway =
      arith::AndIOp::create(b, operandIsHalfway, operandBiasedExpGeNeg1);

  // Adjust rounded operand with `round(operand) - sign(operand)` to correct the
  // case where `round` rounded in the opposite direction of `roundeven`.
  Value sign = math::CopySignOp::create(b, c1Float, operand);
  Value roundShifted = arith::SubFOp::create(b, round, sign);
  // If the rounded value is even or a special value, we default to the behavior
  // of `math.round`.
  Value needsShift =
      arith::AndIOp::create(b, roundIsNotEvenOrSpecialVal, operandIsHalfway);
  Value result = arith::SelectOp::create(b, needsShift, roundShifted, round);
  // The `x - sign` adjustment does not preserve the sign when we are adjusting
  // the value -1 to -0. So here the sign is copied again to ensure that -0.5 is
  // rounded to -0.0.
  result = math::CopySignOp::create(b, result, operand);
  rewriter.replaceOp(op, result);
  return success();
}

// Convert `math.rsqrt` into `arith.divf` + `math.sqrt`
static LogicalResult convertRsqrtOp(math::RsqrtOp op,
                                    PatternRewriter &rewriter) {
  auto operand = op.getOperand();
  auto operandTy = operand.getType();

  if (isUnrankedShaped(operandTy))
    return failure();

  auto eTy = getElementTypeOrSelf(operandTy);
  if (!isa<FloatType>(eTy))
    return failure();

  Location loc = op->getLoc();
  auto constOneFloat = createFloatConst(loc, operandTy, 1.0, rewriter, operand);
  auto sqrtOp = math::SqrtOp::create(rewriter, loc, operand);
  rewriter.replaceOpWithNewOp<arith::DivFOp>(op, constOneFloat, sqrtOp);
  return success();
}

// Convert `math.clampf` into `arith.minimumf` + `arith.maximumf`
static LogicalResult convertClampfOp(math::ClampFOp op,
                                     PatternRewriter &rewriter) {
  auto minOp = arith::MinimumFOp::create(rewriter, op.getLoc(), op.getValue(),
                                         op.getMax(), op.getFastmath());
  rewriter.replaceOpWithNewOp<arith::MaximumFOp>(op, minOp, op.getMin(),
                                                 op.getFastmath());
  return success();
}

void mlir::math::populateExpansionPatterns(RewritePatternSet &patterns,
                                           ArrayRef<StringRef> opMnemonics) {
  auto filter = [&](StringRef name) {
    // This should be a static assert and `consume_front` take a twine, but none
    // is currently possible. TODO: augment `StringRef::consume_front` and make
    // `getDialectNamespace` use `std::string_view`.
    assert("math" == MathDialect::getDialectNamespace());
    name.consume_front("math.");
    return opMnemonics.empty() || (llvm::count(opMnemonics, name) > 0);
  };
  if (filter(CountLeadingZerosOp::getOperationName()))
    patterns.add(convertCtlzOp);
  if (filter(SinhOp::getOperationName()))
    patterns.add(convertSinhOp);
  if (filter(CoshOp::getOperationName()))
    patterns.add(convertCoshOp);
  if (filter(TanOp::getOperationName()))
    patterns.add(convertTanOp);
  if (filter(TanhOp::getOperationName()))
    patterns.add(convertTanhOp);
  if (filter(AsinhOp::getOperationName()))
    patterns.add(convertAsinhOp);
  if (filter(AcoshOp::getOperationName()))
    patterns.add(convertAcoshOp);
  if (filter(AtanhOp::getOperationName()))
    patterns.add(convertAtanhOp);
  if (filter(FmaOp::getOperationName()))
    patterns.add(convertFmaFOp);
  if (filter(CeilOp::getOperationName()))
    patterns.add(convertCeilOp);
  if (filter(Exp2Op::getOperationName()))
    patterns.add(convertExp2fOp);
  if (filter(PowFOp::getOperationName()))
    patterns.add(convertPowfOp);
  if (filter(FPowIOp::getOperationName()))
    patterns.add(convertFPowIOp);
  if (filter(RoundOp::getOperationName()))
    patterns.add(convertRoundOp);
  if (filter(RoundEvenOp::getOperationName()))
    patterns.add(convertRoundEvenOp);
  if (filter(RsqrtOp::getOperationName()))
    patterns.add(convertRsqrtOp);
  if (filter(ClampFOp::getOperationName()))
    patterns.add(convertClampfOp);
}

//===----------------------------------------------------------------------===//
// MathExpandOpsPass pass
//===----------------------------------------------------------------------===//
namespace {
struct MathExpandOpsPass final
    : math::impl::MathExpandOpsPassBase<MathExpandOpsPass> {
  using MathExpandOpsPassBase::MathExpandOpsPassBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    SmallVector<StringRef> mnemonics =
        llvm::to_vector_of<StringRef>(opMnemonics);
    math::populateExpansionPatterns(patterns, mnemonics);
    if (expandRoundF64 &&
        (mnemonics.empty() || llvm::count(mnemonics, "round") > 0))
      patterns.add(convertRoundF64Op);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};
} // namespace
