//===- ArithOps.cpp - MLIR Arith dialect ops implementation -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cassert>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/CommonFolders.h"
#include "mlir/Dialect/UB/IR/UBMatchers.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::arith;

/// Default rounding mode according to default LLVM floating-point environment.
static constexpr llvm::RoundingMode kDefaultRoundingMode =
    llvm::RoundingMode::NearestTiesToEven;

//===----------------------------------------------------------------------===//
// Pattern helpers
//===----------------------------------------------------------------------===//

static IntegerAttr
applyToIntegerAttrs(PatternRewriter &builder, Value res, Attribute lhs,
                    Attribute rhs,
                    function_ref<APInt(const APInt &, const APInt &)> binFn) {
  const APInt &lhsVal = llvm::cast<IntegerAttr>(lhs).getValue();
  const APInt &rhsVal = llvm::cast<IntegerAttr>(rhs).getValue();
  APInt value = binFn(lhsVal, rhsVal);
  return IntegerAttr::get(res.getType(), value);
}

static IntegerAttr addIntegerAttrs(PatternRewriter &builder, Value res,
                                   Attribute lhs, Attribute rhs) {
  return applyToIntegerAttrs(builder, res, lhs, rhs, std::plus<APInt>());
}

static IntegerAttr subIntegerAttrs(PatternRewriter &builder, Value res,
                                   Attribute lhs, Attribute rhs) {
  return applyToIntegerAttrs(builder, res, lhs, rhs, std::minus<APInt>());
}

static IntegerAttr mulIntegerAttrs(PatternRewriter &builder, Value res,
                                   Attribute lhs, Attribute rhs) {
  return applyToIntegerAttrs(builder, res, lhs, rhs, std::multiplies<APInt>());
}

static IntegerAttr andIntegerAttrs(PatternRewriter &builder, Value res,
                                   Attribute lhs, Attribute rhs) {
  return applyToIntegerAttrs(builder, res, lhs, rhs, std::bit_and<APInt>());
}

static IntegerAttr orIntegerAttrs(PatternRewriter &builder, Value res,
                                  Attribute lhs, Attribute rhs) {
  return applyToIntegerAttrs(builder, res, lhs, rhs, std::bit_or<APInt>());
}

static IntegerAttr xorIntegerAttrs(PatternRewriter &builder, Value res,
                                   Attribute lhs, Attribute rhs) {
  return applyToIntegerAttrs(builder, res, lhs, rhs, std::bit_xor<APInt>());
}

// Intersect overflow flags. Callers must ensure the common flags remain valid
// after rewriting.
static IntegerOverflowFlagsAttr
mergeOverflowFlags(IntegerOverflowFlagsAttr val1,
                   IntegerOverflowFlagsAttr val2) {
  return IntegerOverflowFlagsAttr::get(val1.getContext(),
                                       val1.getValue() & val2.getValue());
}

using OverflowCheckedBinaryOp = APInt (APInt::*)(const APInt &, bool &) const;

// For fixed-width integers, if combining the constants does not overflow, the
// reassociated expression has the same mathematical result as the original
// expression. Common source flags then rule out overflow in the new operation.
static IntegerOverflowFlagsAttr mergeOverflowFlagsForReassociation(
    IntegerOverflowFlagsAttr val1, IntegerOverflowFlagsAttr val2, Attribute lhs,
    Attribute rhs, OverflowCheckedBinaryOp signedOp,
    OverflowCheckedBinaryOp unsignedOp) {
  IntegerOverflowFlags flags = val1.getValue() & val2.getValue();
  if (flags == IntegerOverflowFlags::none)
    return IntegerOverflowFlagsAttr::get(val1.getContext(), flags);

  auto lhsAttr = llvm::cast<IntegerAttr>(lhs);
  auto rhsAttr = llvm::cast<IntegerAttr>(rhs);
  // TODO: Handle index separately; its storage width is not its target width.
  if (isa<IndexType>(lhsAttr.getType()))
    return IntegerOverflowFlagsAttr::get(val1.getContext(), flags);

  const APInt &lhsValue = lhsAttr.getValue();
  const APInt &rhsValue = rhsAttr.getValue();
  bool overflow;
  if (bitEnumContainsAny(flags, IntegerOverflowFlags::nsw)) {
    (void)(lhsValue.*signedOp)(rhsValue, overflow);
    if (overflow)
      flags = bitEnumClear(flags, IntegerOverflowFlags::nsw);
  }
  if (bitEnumContainsAny(flags, IntegerOverflowFlags::nuw)) {
    (void)(lhsValue.*unsignedOp)(rhsValue, overflow);
    if (overflow)
      flags = bitEnumClear(flags, IntegerOverflowFlags::nuw);
  }
  return IntegerOverflowFlagsAttr::get(val1.getContext(), flags);
}

/// Invert an integer comparison predicate.
arith::CmpIPredicate arith::invertPredicate(arith::CmpIPredicate pred) {
  switch (pred) {
  case arith::CmpIPredicate::eq:
    return arith::CmpIPredicate::ne;
  case arith::CmpIPredicate::ne:
    return arith::CmpIPredicate::eq;
  case arith::CmpIPredicate::slt:
    return arith::CmpIPredicate::sge;
  case arith::CmpIPredicate::sle:
    return arith::CmpIPredicate::sgt;
  case arith::CmpIPredicate::sgt:
    return arith::CmpIPredicate::sle;
  case arith::CmpIPredicate::sge:
    return arith::CmpIPredicate::slt;
  case arith::CmpIPredicate::ult:
    return arith::CmpIPredicate::uge;
  case arith::CmpIPredicate::ule:
    return arith::CmpIPredicate::ugt;
  case arith::CmpIPredicate::ugt:
    return arith::CmpIPredicate::ule;
  case arith::CmpIPredicate::uge:
    return arith::CmpIPredicate::ult;
  }
  llvm_unreachable("unknown cmpi predicate kind");
}

/// Invert a floating-point comparison predicate.
arith::CmpFPredicate arith::invertPredicate(arith::CmpFPredicate pred) {
  switch (pred) {
  case arith::CmpFPredicate::AlwaysFalse:
    return arith::CmpFPredicate::AlwaysTrue;
  case arith::CmpFPredicate::OEQ:
    return arith::CmpFPredicate::UNE;
  case arith::CmpFPredicate::OGT:
    return arith::CmpFPredicate::ULE;
  case arith::CmpFPredicate::OGE:
    return arith::CmpFPredicate::ULT;
  case arith::CmpFPredicate::OLT:
    return arith::CmpFPredicate::UGE;
  case arith::CmpFPredicate::OLE:
    return arith::CmpFPredicate::UGT;
  case arith::CmpFPredicate::ONE:
    return arith::CmpFPredicate::UEQ;
  case arith::CmpFPredicate::ORD:
    return arith::CmpFPredicate::UNO;
  case arith::CmpFPredicate::UEQ:
    return arith::CmpFPredicate::ONE;
  case arith::CmpFPredicate::UGT:
    return arith::CmpFPredicate::OLE;
  case arith::CmpFPredicate::UGE:
    return arith::CmpFPredicate::OLT;
  case arith::CmpFPredicate::ULT:
    return arith::CmpFPredicate::OGE;
  case arith::CmpFPredicate::ULE:
    return arith::CmpFPredicate::OGT;
  case arith::CmpFPredicate::UNE:
    return arith::CmpFPredicate::OEQ;
  case arith::CmpFPredicate::UNO:
    return arith::CmpFPredicate::ORD;
  case arith::CmpFPredicate::AlwaysTrue:
    return arith::CmpFPredicate::AlwaysFalse;
  }
  llvm_unreachable("unknown cmpf predicate kind");
}

/// Equivalent to
/// convertRoundingModeToLLVM(convertArithRoundingModeToLLVM(roundingMode)).
///
/// Not possible to implement as chain of calls as this would introduce a
/// circular dependency with MLIRArithAttrToLLVMConversion and make arith depend
/// on the LLVM dialect and on translation to LLVM.
static llvm::RoundingMode
convertArithRoundingModeToLLVMIR(std::optional<RoundingMode> roundingMode) {
  if (!roundingMode)
    return kDefaultRoundingMode;
  switch (*roundingMode) {
  case RoundingMode::downward:
    return llvm::RoundingMode::TowardNegative;
  case RoundingMode::to_nearest_away:
    return llvm::RoundingMode::NearestTiesToAway;
  case RoundingMode::to_nearest_even:
    return llvm::RoundingMode::NearestTiesToEven;
  case RoundingMode::toward_zero:
    return llvm::RoundingMode::TowardZero;
  case RoundingMode::upward:
    return llvm::RoundingMode::TowardPositive;
  }
  llvm_unreachable("Unhandled rounding mode");
}

static arith::CmpIPredicateAttr invertPredicate(arith::CmpIPredicateAttr pred) {
  return arith::CmpIPredicateAttr::get(pred.getContext(),
                                       invertPredicate(pred.getValue()));
}

static arith::CmpFPredicateAttr invertPredicate(arith::CmpFPredicateAttr pred) {
  return arith::CmpFPredicateAttr::get(pred.getContext(),
                                       invertPredicate(pred.getValue()));
}

static int64_t getScalarOrElementWidth(Type type) {
  Type elemTy = getElementTypeOrSelf(type);
  if (elemTy.isIntOrFloat())
    return elemTy.getIntOrFloatBitWidth();

  return -1;
}

static int64_t getScalarOrElementWidth(Value value) {
  return getScalarOrElementWidth(value.getType());
}

/// Returns true if every value of `intValue`'s integer type converts exactly.
static bool isExactIntToFPCast(Value intValue, Value fpValue, bool isSigned) {
  auto fpTy = dyn_cast<FloatType>(getElementTypeOrSelf(fpValue.getType()));
  int64_t intWidth = getScalarOrElementWidth(intValue);
  if (!fpTy || intWidth <= 0)
    return false;
  const llvm::fltSemantics &semantics = fpTy.getFloatSemantics();
  // Zero and, for signed integers, negative values must be representable.
  if (!APFloat::semanticsHasZero(semantics) ||
      (isSigned && !APFloat::semanticsHasSignedRepr(semantics)))
    return false;
  // The magnitude bits must fit the mantissa and the exponent range.
  int64_t magnitudeBits = intWidth - (isSigned ? 1 : 0);
  return magnitudeBits <= fpTy.getFPMantissaWidth() &&
         intWidth - 1 <= APFloat::semanticsMaxExponent(semantics);
}

static FailureOr<APInt> getIntOrSplatIntValue(Attribute attr) {
  APInt value;
  if (matchPattern(attr, m_ConstantInt(&value)))
    return value;

  return failure();
}

static Attribute getBoolAttribute(Type type, bool value) {
  auto boolAttr = BoolAttr::get(type.getContext(), value);
  ShapedType shapedType = dyn_cast_or_null<ShapedType>(type);
  if (!shapedType)
    return boolAttr;
  // DenseElementsAttr requires a static shape.
  if (!shapedType.hasStaticShape())
    return {};
  return DenseElementsAttr::get(shapedType, boolAttr);
}

/// Return a scalar or splat integer attribute of `type` (an integer/index type
/// or a shaped type thereof) holding `value`. Returns a null attribute for
/// shaped types with a dynamic shape, so callers can bail out of folding.
static Attribute getIntegerAttrOfType(Type type, int64_t value) {
  auto scalarAttr = IntegerAttr::get(getElementTypeOrSelf(type), value);
  ShapedType shapedType = dyn_cast<ShapedType>(type);
  if (!shapedType)
    return scalarAttr;
  if (!shapedType.hasStaticShape())
    return {};
  return DenseElementsAttr::get(shapedType, scalarAttr);
}

//===----------------------------------------------------------------------===//
// TableGen'd canonicalization patterns
//===----------------------------------------------------------------------===//

namespace {
#include "ArithCanonicalization.inc"
} // namespace

//===----------------------------------------------------------------------===//
// Common helpers
//===----------------------------------------------------------------------===//

/// Return the type of the same shape (scalar, vector or tensor) containing i1.
static Type getI1SameShape(Type type) {
  auto i1Type = IntegerType::get(type.getContext(), 1);
  if (auto shapedType = dyn_cast<ShapedType>(type))
    return shapedType.cloneWith(std::nullopt, i1Type);
  if (llvm::isa<UnrankedTensorType>(type))
    return UnrankedTensorType::get(i1Type);
  return i1Type;
}

//===----------------------------------------------------------------------===//
// ConstantOp
//===----------------------------------------------------------------------===//

void arith::ConstantOp::getAsmResultNames(
    function_ref<void(Value, StringRef)> setNameFn) {
  auto type = getType();
  if (auto intCst = dyn_cast<IntegerAttr>(getValue())) {
    auto intType = dyn_cast<IntegerType>(type);

    // Sugar i1 constants with 'true' and 'false'.
    if (intType && intType.getWidth() == 1)
      return setNameFn(getResult(), (intCst.getInt() ? "true" : "false"));

    // Otherwise, build a complex name with the value and type.
    SmallString<32> specialNameBuffer;
    llvm::raw_svector_ostream specialName(specialNameBuffer);
    specialName << 'c' << intCst.getValue();
    if (intType)
      specialName << '_' << type;
    setNameFn(getResult(), specialName.str());
  } else {
    setNameFn(getResult(), "cst");
  }
}

/// TODO: disallow arith.constant to return anything other than signless integer
/// or float like.
LogicalResult arith::ConstantOp::verify() {
  auto type = getType();
  // Integer values must be signless.
  if (auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(type));
      intType && !intType.isSignless())
    return emitOpError("integer return type must be signless");
  // Any float or elements attribute are acceptable.
  if (!llvm::isa<IntegerAttr, FloatAttr, ElementsAttr>(getValue())) {
    return emitOpError(
        "value must be an integer, float, or elements attribute");
  }

  // Note, we could relax this for vectors with 1 scalable dim, e.g.:
  //  * arith.constant dense<[[3, 3], [1, 1]]> : vector<2 x [2] x i32>
  // However, this would most likely require updating the lowerings to LLVM.
  if (isa<ScalableVectorType>(type) && !isa<SplatElementsAttr>(getValue()))
    return emitOpError(
        "initializing scalable vectors with elements attribute is not supported"
        " unless it's a vector splat");
  return success();
}

bool arith::ConstantOp::isBuildableWith(Attribute value, Type type) {
  // The value's type must be the same as the provided type.
  auto typedAttr = dyn_cast<TypedAttr>(value);
  if (!typedAttr || typedAttr.getType() != type)
    return false;
  // Integer values must be signless.
  if (auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(type))) {
    if (!intType.isSignless())
      return false;
  }
  // Integer, float, and element attributes are buildable.
  return llvm::isa<IntegerAttr, FloatAttr, ElementsAttr>(value);
}

ConstantOp arith::ConstantOp::materialize(OpBuilder &builder, Attribute value,
                                          Type type, Location loc) {
  if (isBuildableWith(value, type))
    return arith::ConstantOp::create(builder, loc, cast<TypedAttr>(value));
  return nullptr;
}

OpFoldResult arith::ConstantOp::fold(FoldAdaptor adaptor) { return getValue(); }

void arith::ConstantIntOp::build(OpBuilder &builder, OperationState &result,
                                 int64_t value, unsigned width) {
  auto type = builder.getIntegerType(width);
  arith::ConstantOp::build(builder, result, type,
                           builder.getIntegerAttr(type, value));
}

arith::ConstantIntOp arith::ConstantIntOp::create(OpBuilder &builder,
                                                  Location location,
                                                  int64_t value,
                                                  unsigned width) {
  mlir::OperationState state(location, getOperationName());
  build(builder, state, value, width);
  auto result = dyn_cast<ConstantIntOp>(builder.create(state));
  assert(result && "builder didn't return the right type");
  return result;
}

arith::ConstantIntOp arith::ConstantIntOp::create(ImplicitLocOpBuilder &builder,
                                                  int64_t value,
                                                  unsigned width) {
  return create(builder, builder.getLoc(), value, width);
}

void arith::ConstantIntOp::build(OpBuilder &builder, OperationState &result,
                                 Type type, int64_t value) {
  arith::ConstantOp::build(builder, result, type,
                           builder.getIntegerAttr(type, value));
}

arith::ConstantIntOp arith::ConstantIntOp::create(OpBuilder &builder,
                                                  Location location, Type type,
                                                  int64_t value) {
  mlir::OperationState state(location, getOperationName());
  build(builder, state, type, value);
  auto result = dyn_cast<ConstantIntOp>(builder.create(state));
  assert(result && "builder didn't return the right type");
  return result;
}

arith::ConstantIntOp arith::ConstantIntOp::create(ImplicitLocOpBuilder &builder,
                                                  Type type, int64_t value) {
  return create(builder, builder.getLoc(), type, value);
}

void arith::ConstantIntOp::build(OpBuilder &builder, OperationState &result,
                                 Type type, const APInt &value) {
  arith::ConstantOp::build(builder, result, type,
                           builder.getIntegerAttr(type, value));
}

arith::ConstantIntOp arith::ConstantIntOp::create(OpBuilder &builder,
                                                  Location location, Type type,
                                                  const APInt &value) {
  mlir::OperationState state(location, getOperationName());
  build(builder, state, type, value);
  auto result = dyn_cast<ConstantIntOp>(builder.create(state));
  assert(result && "builder didn't return the right type");
  return result;
}

arith::ConstantIntOp arith::ConstantIntOp::create(ImplicitLocOpBuilder &builder,
                                                  Type type,
                                                  const APInt &value) {
  return create(builder, builder.getLoc(), type, value);
}

bool arith::ConstantIntOp::classof(Operation *op) {
  if (auto constOp = dyn_cast_or_null<arith::ConstantOp>(op))
    return constOp.getType().isSignlessInteger();
  return false;
}

void arith::ConstantFloatOp::build(OpBuilder &builder, OperationState &result,
                                   FloatType type, const APFloat &value) {
  arith::ConstantOp::build(builder, result, type,
                           builder.getFloatAttr(type, value));
}

arith::ConstantFloatOp arith::ConstantFloatOp::create(OpBuilder &builder,
                                                      Location location,
                                                      FloatType type,
                                                      const APFloat &value) {
  mlir::OperationState state(location, getOperationName());
  build(builder, state, type, value);
  auto result = dyn_cast<ConstantFloatOp>(builder.create(state));
  assert(result && "builder didn't return the right type");
  return result;
}

arith::ConstantFloatOp
arith::ConstantFloatOp::create(ImplicitLocOpBuilder &builder, FloatType type,
                               const APFloat &value) {
  return create(builder, builder.getLoc(), type, value);
}

bool arith::ConstantFloatOp::classof(Operation *op) {
  if (auto constOp = dyn_cast_or_null<arith::ConstantOp>(op))
    return llvm::isa<FloatType>(constOp.getType());
  return false;
}

void arith::ConstantIndexOp::build(OpBuilder &builder, OperationState &result,
                                   int64_t value) {
  arith::ConstantOp::build(builder, result, builder.getIndexType(),
                           builder.getIndexAttr(value));
}

arith::ConstantIndexOp arith::ConstantIndexOp::create(OpBuilder &builder,
                                                      Location location,
                                                      int64_t value) {
  mlir::OperationState state(location, getOperationName());
  build(builder, state, value);
  auto result = dyn_cast<ConstantIndexOp>(builder.create(state));
  assert(result && "builder didn't return the right type");
  return result;
}

arith::ConstantIndexOp
arith::ConstantIndexOp::create(ImplicitLocOpBuilder &builder, int64_t value) {
  return create(builder, builder.getLoc(), value);
}

bool arith::ConstantIndexOp::classof(Operation *op) {
  if (auto constOp = dyn_cast_or_null<arith::ConstantOp>(op))
    return constOp.getType().isIndex();
  return false;
}

Value mlir::arith::getZeroConstant(OpBuilder &builder, Location loc,
                                   Type type) {
  // TODO: Incorporate this check to `FloatAttr::get*`.
  assert(!isa<Float8E8M0FNUType>(getElementTypeOrSelf(type)) &&
         "type doesn't have a zero representation");
  TypedAttr zeroAttr = builder.getZeroAttr(type);
  assert(zeroAttr && "unsupported type for zero attribute");
  return arith::ConstantOp::create(builder, loc, zeroAttr);
}

//===----------------------------------------------------------------------===//
// AddIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::AddIOp::fold(FoldAdaptor adaptor) {
  // addi(x, 0) -> x
  if (matchPattern(adaptor.getRhs(), m_Zero()))
    return getLhs();

  // addi(subi(a, b), b) -> a
  if (auto sub = getLhs().getDefiningOp<SubIOp>())
    if (getRhs() == sub.getRhs())
      return sub.getLhs();

  // addi(b, subi(a, b)) -> a
  if (auto sub = getRhs().getDefiningOp<SubIOp>())
    if (getLhs() == sub.getRhs())
      return sub.getLhs();

  return constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(),
      [](APInt a, const APInt &b) { return std::move(a) + b; });
}

void arith::AddIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<AddIAddConstant, AddISubConstantRHS, AddISubConstantLHS,
               AddIMulNegativeOneRhs, AddIMulNegativeOneLhs>(context);
}

//===----------------------------------------------------------------------===//
// AddUIExtendedOp
//===----------------------------------------------------------------------===//

std::optional<SmallVector<int64_t, 4>>
arith::AddUIExtendedOp::getIterationShapeToUnroll() {
  if (auto vt = dyn_cast<VectorType>(getType(0)))
    return llvm::to_vector<4>(vt.getShape());
  return std::nullopt;
}

// Returns the overflow bit, assuming that `sum` is the result of unsigned
// addition of `operand` and another number.
static APInt calculateUnsignedOverflow(const APInt &sum, const APInt &operand) {
  return sum.ult(operand) ? APInt::getAllOnes(1) : APInt::getZero(1);
}

LogicalResult
arith::AddUIExtendedOp::fold(FoldAdaptor adaptor,
                             SmallVectorImpl<OpFoldResult> &results) {
  Type overflowTy = getOverflow().getType();
  // addui_extended(x, 0) -> x, false
  if (matchPattern(getRhs(), m_Zero())) {
    Builder builder(getContext());
    auto falseValue = builder.getZeroAttr(overflowTy);

    results.push_back(getLhs());
    results.push_back(falseValue);
    return success();
  }

  // addui_extended(constant_a, constant_b) -> constant_sum, constant_carry
  // Let the `constFoldBinaryOp` utility attempt to fold the sum of both
  // operands. If that succeeds, calculate the overflow bit based on the sum
  // and the first (constant) operand, `lhs`.
  if (Attribute sumAttr = constFoldBinaryOp<IntegerAttr>(
          adaptor.getOperands(),
          [](APInt a, const APInt &b) { return std::move(a) + b; })) {
    // If any operand is poison, propagate poison to both results.
    if (matchPattern(sumAttr, ub::m_Poison())) {
      results.push_back(sumAttr);
      results.push_back(sumAttr);
      return success();
    }
    Attribute overflowAttr = constFoldBinaryOp<IntegerAttr>(
        ArrayRef({sumAttr, adaptor.getLhs()}),
        getI1SameShape(llvm::cast<TypedAttr>(sumAttr).getType()),
        calculateUnsignedOverflow);
    if (!overflowAttr)
      return failure();

    results.push_back(sumAttr);
    results.push_back(overflowAttr);
    return success();
  }

  return failure();
}

void arith::AddUIExtendedOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<AddUIExtendedToAddI>(context);
}

//===----------------------------------------------------------------------===//
// SubUIExtendedOp
//===----------------------------------------------------------------------===//

std::optional<SmallVector<int64_t, 4>>
arith::SubUIExtendedOp::getIterationShapeToUnroll() {
  if (auto vt = dyn_cast<VectorType>(getType(0)))
    return llvm::to_vector<4>(vt.getShape());
  return std::nullopt;
}

// Returns the borrow bit, assuming `lhs` and `rhs` are operands of an unsigned
// subtraction whose mathematical result underflows iff `lhs < rhs`.
static APInt calculateUnsignedBorrow(const APInt &lhs, const APInt &rhs) {
  return lhs.ult(rhs) ? APInt::getAllOnes(1) : APInt::getZero(1);
}

LogicalResult
arith::SubUIExtendedOp::fold(FoldAdaptor adaptor,
                             SmallVectorImpl<OpFoldResult> &results) {
  Type borrowTy = getBorrow().getType();
  // subui_extended(x, 0) -> x, false
  if (matchPattern(getRhs(), m_Zero())) {
    Builder builder(getContext());
    auto falseValue = builder.getZeroAttr(borrowTy);

    results.push_back(getLhs());
    results.push_back(falseValue);
    return success();
  }

  // subui_extended(x, x) -> 0, false
  if (getLhs() == getRhs()) {
    // A dynamically-shaped result cannot be a constant; bail before
    // getZeroAttr, which would assert on a non-static shape.
    auto shapedType = dyn_cast<ShapedType>(getDiff().getType());
    if (shapedType && !shapedType.hasStaticShape())
      return failure();
    Builder builder(getContext());
    auto zeroDiff = builder.getZeroAttr(getDiff().getType());
    auto falseValue = builder.getZeroAttr(borrowTy);
    if (!zeroDiff)
      return failure();

    results.push_back(zeroDiff);
    results.push_back(falseValue);
    return success();
  }

  // subui_extended(constant_a, constant_b) -> constant_diff, constant_borrow
  if (Attribute diffAttr = constFoldBinaryOp<IntegerAttr>(
          adaptor.getOperands(),
          [](APInt a, const APInt &b) { return std::move(a) - b; })) {
    // If any operand is poison, propagate poison to both results.
    if (matchPattern(diffAttr, ub::m_Poison())) {
      results.push_back(diffAttr);
      results.push_back(diffAttr);
      return success();
    }
    Attribute borrowAttr = constFoldBinaryOp<IntegerAttr>(
        adaptor.getOperands(),
        getI1SameShape(llvm::cast<TypedAttr>(diffAttr).getType()),
        calculateUnsignedBorrow);
    if (!borrowAttr)
      return failure();

    results.push_back(diffAttr);
    results.push_back(borrowAttr);
    return success();
  }

  return failure();
}

void arith::SubUIExtendedOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<SubUIExtendedToSubI>(context);
}

//===----------------------------------------------------------------------===//
// SubIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::SubIOp::fold(FoldAdaptor adaptor) {
  // subi(x,x) -> 0
  if (getOperand(0) == getOperand(1)) {
    auto shapedType = dyn_cast<ShapedType>(getType());
    // We can't generate a constant with a dynamic shaped tensor.
    if (!shapedType || shapedType.hasStaticShape())
      return Builder(getContext()).getZeroAttr(getType());
  }
  // subi(x,0) -> x
  if (matchPattern(adaptor.getRhs(), m_Zero()))
    return getLhs();

  if (auto add = getLhs().getDefiningOp<AddIOp>()) {
    // subi(addi(a, b), b) -> a
    if (getRhs() == add.getRhs())
      return add.getLhs();
    // subi(addi(a, b), a) -> b
    if (getRhs() == add.getLhs())
      return add.getRhs();
  }

  // subi(a, subi(a, b)) -> b
  if (auto sub = getRhs().getDefiningOp<SubIOp>())
    if (getLhs() == sub.getLhs())
      return sub.getRhs();

  return constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(),
      [](APInt a, const APInt &b) { return std::move(a) - b; });
}

void arith::SubIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<SubIRHSAddConstant, SubILHSAddConstant, SubIRHSSubConstantRHS,
               SubIRHSSubConstantLHS, SubILHSSubConstantRHS,
               SubILHSSubConstantLHS, SubISubILHSRHSLHS>(context);
}

//===----------------------------------------------------------------------===//
// MulIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::MulIOp::fold(FoldAdaptor adaptor) {
  // muli(x, 0) -> 0
  if (matchPattern(adaptor.getRhs(), m_Zero()))
    return getRhs();
  // muli(x, 1) -> x
  if (matchPattern(adaptor.getRhs(), m_One()))
    return getLhs();
  // TODO: Handle the overflow case.

  // default folder
  return constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(),
      [](const APInt &a, const APInt &b) { return a * b; });
}

void arith::MulIOp::getAsmResultNames(
    function_ref<void(Value, StringRef)> setNameFn) {
  if (!isa<IndexType>(getType()))
    return;

  // Match vector.vscale by name to avoid depending on the vector dialect (which
  // is a circular dependency).
  auto isVscale = [](Operation *op) {
    return op && op->getName().getStringRef() == "vector.vscale";
  };

  IntegerAttr baseValue;
  auto isVscaleExpr = [&](Value a, Value b) {
    return matchPattern(a, m_Constant(&baseValue)) &&
           isVscale(b.getDefiningOp());
  };

  if (!isVscaleExpr(getLhs(), getRhs()) && !isVscaleExpr(getRhs(), getLhs()))
    return;

  // Name `base * vscale` or `vscale * base` as `c<base_value>_vscale`.
  SmallString<32> specialNameBuffer;
  llvm::raw_svector_ostream specialName(specialNameBuffer);
  specialName << 'c' << baseValue.getInt() << "_vscale";
  setNameFn(getResult(), specialName.str());
}

void arith::MulIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<MulIMulIConstant>(context);
}

//===----------------------------------------------------------------------===//
// MulSIExtendedOp
//===----------------------------------------------------------------------===//

std::optional<SmallVector<int64_t, 4>>
arith::MulSIExtendedOp::getIterationShapeToUnroll() {
  if (auto vt = dyn_cast<VectorType>(getType(0)))
    return llvm::to_vector<4>(vt.getShape());
  return std::nullopt;
}

LogicalResult
arith::MulSIExtendedOp::fold(FoldAdaptor adaptor,
                             SmallVectorImpl<OpFoldResult> &results) {
  // mulsi_extended(x, 0) -> 0, 0
  if (matchPattern(adaptor.getRhs(), m_Zero())) {
    Attribute zero = adaptor.getRhs();
    results.push_back(zero);
    results.push_back(zero);
    return success();
  }

  // mulsi_extended(cst_a, cst_b) -> cst_low, cst_high
  if (Attribute lowAttr = constFoldBinaryOp<IntegerAttr>(
          adaptor.getOperands(),
          [](const APInt &a, const APInt &b) { return a * b; })) {
    // Invoke the constant fold helper again to calculate the 'high' result.
    Attribute highAttr = constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(),
                                                        llvm::APIntOps::mulhs);
    assert(highAttr && "Unexpected constant-folding failure");

    results.push_back(lowAttr);
    results.push_back(highAttr);
    return success();
  }

  return failure();
}

void arith::MulSIExtendedOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<MulSIExtendedToMulI, MulSIExtendedRHSOne>(context);
}

//===----------------------------------------------------------------------===//
// MulUIExtendedOp
//===----------------------------------------------------------------------===//

std::optional<SmallVector<int64_t, 4>>
arith::MulUIExtendedOp::getIterationShapeToUnroll() {
  if (auto vt = dyn_cast<VectorType>(getType(0)))
    return llvm::to_vector<4>(vt.getShape());
  return std::nullopt;
}

LogicalResult
arith::MulUIExtendedOp::fold(FoldAdaptor adaptor,
                             SmallVectorImpl<OpFoldResult> &results) {
  // mului_extended(x, 0) -> 0, 0
  if (matchPattern(adaptor.getRhs(), m_Zero())) {
    Attribute zero = adaptor.getRhs();
    results.push_back(zero);
    results.push_back(zero);
    return success();
  }

  // mului_extended(x, 1) -> x, 0
  if (matchPattern(adaptor.getRhs(), m_One())) {
    Builder builder(getContext());
    Attribute zero = builder.getZeroAttr(getLhs().getType());
    results.push_back(getLhs());
    results.push_back(zero);
    return success();
  }

  // mului_extended(cst_a, cst_b) -> cst_low, cst_high
  if (Attribute lowAttr = constFoldBinaryOp<IntegerAttr>(
          adaptor.getOperands(),
          [](const APInt &a, const APInt &b) { return a * b; })) {
    // Invoke the constant fold helper again to calculate the 'high' result.
    Attribute highAttr = constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(),
                                                        llvm::APIntOps::mulhu);
    assert(highAttr && "Unexpected constant-folding failure");

    results.push_back(lowAttr);
    results.push_back(highAttr);
    return success();
  }

  return failure();
}

void arith::MulUIExtendedOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<MulUIExtendedToMulI>(context);
}

//===----------------------------------------------------------------------===//
// DivUIOp
//===----------------------------------------------------------------------===//

/// Fold `(a * b) / b -> a`
static Value foldDivMul(Value lhs, Value rhs,
                        arith::IntegerOverflowFlags ovfFlags) {
  auto mul = lhs.getDefiningOp<mlir::arith::MulIOp>();
  if (!mul || !bitEnumContainsAll(mul.getOverflowFlags(), ovfFlags))
    return {};

  if (mul.getLhs() == rhs)
    return mul.getRhs();

  if (mul.getRhs() == rhs)
    return mul.getLhs();

  return {};
}

OpFoldResult arith::DivUIOp::fold(FoldAdaptor adaptor) {
  // TODO: divui (x, 0) -> poison. Division by zero is undefined behaviour and
  // could fold to poison, but that would make the arith dialect depend on the
  // ub dialect to materialize ub.poison; left out for now.

  // divui (x, 1) -> x.
  if (matchPattern(adaptor.getRhs(), m_One()))
    return getLhs();

  // divui (0, x) -> 0. Division by zero is UB, so refining to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()))
    return getLhs();

  // divui (x, x) -> 1.
  if (getLhs() == getRhs())
    return getIntegerAttrOfType(getType(), 1);

  // (a * b) / b -> a
  if (Value val = foldDivMul(getLhs(), getRhs(), IntegerOverflowFlags::nuw))
    return val;

  // Don't fold if it would require a division by zero.
  bool div0 = false;
  auto result = constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(),
                                               [&](APInt a, const APInt &b) {
                                                 if (div0 || !b) {
                                                   div0 = true;
                                                   return a;
                                                 }
                                                 return a.udiv(b);
                                               });

  return div0 ? Attribute() : result;
}

/// Returns whether an unsigned division by `divisor` is speculatable.
static Speculation::Speculatability getDivUISpeculatability(Value divisor) {
  // X / 0 => UB
  if (matchPattern(divisor, m_IntRangeWithoutZeroU()))
    return Speculation::Speculatable;

  return Speculation::NotSpeculatable;
}

Speculation::Speculatability arith::DivUIOp::getSpeculatability() {
  return getDivUISpeculatability(getRhs());
}

//===----------------------------------------------------------------------===//
// DivSIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::DivSIOp::fold(FoldAdaptor adaptor) {
  // TODO: divsi (x, 0) -> poison. Division by zero is undefined behaviour and
  // could fold to poison, but that would make the arith dialect depend on the
  // ub dialect to materialize ub.poison; left out for now.

  // divsi (x, 1) -> x.
  if (matchPattern(adaptor.getRhs(), m_One()))
    return getLhs();

  // divsi (0, x) -> 0. Division by zero is UB, so refining to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()))
    return getLhs();

  // divsi (x, x) -> 1.
  if (getLhs() == getRhs())
    return getIntegerAttrOfType(getType(), 1);

  // (a * b) / b -> a
  if (Value val = foldDivMul(getLhs(), getRhs(), IntegerOverflowFlags::nsw))
    return val;

  // Don't fold if it would overflow or if it requires a division by zero.
  bool overflowOrDiv0 = false;
  auto result = constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(), [&](APInt a, const APInt &b) {
        if (overflowOrDiv0 || !b) {
          overflowOrDiv0 = true;
          return a;
        }
        return a.sdiv_ov(b, overflowOrDiv0);
      });

  return overflowOrDiv0 ? Attribute() : result;
}

/// Returns whether a signed division by `divisor` is speculatable. This
/// function conservatively assumes that all signed division by -1 are not
/// speculatable.
static Speculation::Speculatability getDivSISpeculatability(Value divisor) {
  // X / 0 => UB
  // INT_MIN / -1 => UB
  if (matchPattern(divisor, m_IntRangeWithoutZeroS()) &&
      matchPattern(divisor, m_IntRangeWithoutNegOneS()))
    return Speculation::Speculatable;

  return Speculation::NotSpeculatable;
}

Speculation::Speculatability arith::DivSIOp::getSpeculatability() {
  return getDivSISpeculatability(getRhs());
}

//===----------------------------------------------------------------------===//
// CeilDivUIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::CeilDivUIOp::fold(FoldAdaptor adaptor) {
  // TODO: ceildivui (x, 0) -> poison. Division by zero is undefined behaviour
  // and could fold to poison, but that would make the arith dialect depend on
  // the ub dialect to materialize ub.poison; left out for now.

  // ceildivui (x, 1) -> x.
  if (matchPattern(adaptor.getRhs(), m_One()))
    return getLhs();

  // ceildivui (0, x) -> 0. Division by zero is UB, so refining to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()))
    return getLhs();

  // ceildivui (x, x) -> 1.
  if (getLhs() == getRhs())
    return getIntegerAttrOfType(getType(), 1);

  bool overflowOrDiv0 = false;
  auto result = constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(), [&](APInt a, const APInt &b) {
        if (overflowOrDiv0 || !b) {
          overflowOrDiv0 = true;
          return a;
        }
        APInt quotient = a.udiv(b);
        if (!a.urem(b))
          return quotient;
        APInt one(a.getBitWidth(), 1, true);
        return quotient.uadd_ov(one, overflowOrDiv0);
      });

  return overflowOrDiv0 ? Attribute() : result;
}

Speculation::Speculatability arith::CeilDivUIOp::getSpeculatability() {
  return getDivUISpeculatability(getRhs());
}

//===----------------------------------------------------------------------===//
// CeilDivSIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::CeilDivSIOp::fold(FoldAdaptor adaptor) {
  // TODO: ceildivsi (x, 0) -> poison. Division by zero is undefined behaviour
  // and could fold to poison, but that would make the arith dialect depend on
  // the ub dialect to materialize ub.poison; left out for now.

  // ceildivsi (x, 1) -> x.
  if (matchPattern(adaptor.getRhs(), m_One()))
    return getLhs();

  // ceildivsi (0, x) -> 0. Division by zero is UB, so refining to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()))
    return getLhs();

  // ceildivsi (x, x) -> 1.
  if (getLhs() == getRhs())
    return getIntegerAttrOfType(getType(), 1);

  // Don't fold if it would overflow or if it requires a division by zero.
  bool overflowOrDiv0 = false;
  auto result = constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(), [&](const APInt &a, const APInt &b) {
        if (overflowOrDiv0 || !b) {
          overflowOrDiv0 = true;
          return a;
        }
        // Compute the ceiling without negating either operand, so that MININT
        // operands still fold whenever the result is representable.
        //
        // sdiv truncates towards zero, so it already rounds up whenever the
        // exact quotient is negative. When the exact quotient is positive, i.e.
        // when the operands have the same sign, an inexact division has to be
        // corrected by one. This mirrors the expansion in ExpandOps.cpp.
        bool overflowDiv = false;
        APInt quotient = a.sdiv_ov(b, overflowDiv);
        if (overflowDiv) {
          // MININT / -1. The exact result is -MININT, which is not
          // representable.
          overflowOrDiv0 = true;
          return a;
        }
        if (a.isNegative() != b.isNegative() || quotient * b == a)
          return quotient;

        // The correction cannot overflow: it only applies when the exact
        // quotient is positive and the division is inexact, which bounds the
        // quotient well below the maximum. Check anyway, at no cost.
        APInt one(a.getBitWidth(), 1, /*isSigned=*/true);
        return quotient.sadd_ov(one, overflowOrDiv0);
      });

  return overflowOrDiv0 ? Attribute() : result;
}

Speculation::Speculatability arith::CeilDivSIOp::getSpeculatability() {
  return getDivSISpeculatability(getRhs());
}

//===----------------------------------------------------------------------===//
// FloorDivSIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::FloorDivSIOp::fold(FoldAdaptor adaptor) {
  // TODO: floordivsi (x, 0) -> poison. Division by zero is undefined behaviour
  // and could fold to poison, but that would make the arith dialect depend on
  // the ub dialect to materialize ub.poison; left out for now.

  // floordivsi (x, 1) -> x.
  if (matchPattern(adaptor.getRhs(), m_One()))
    return getLhs();

  // floordivsi (0, x) -> 0. Division by zero is UB, so refining to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()))
    return getLhs();

  // floordivsi (x, x) -> 1.
  if (getLhs() == getRhs())
    return getIntegerAttrOfType(getType(), 1);

  // Don't fold if it would overflow or if it requires a division by zero.
  bool overflowOrDiv = false;
  auto result = constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(), [&](APInt a, const APInt &b) {
        if (b.isZero()) {
          overflowOrDiv = true;
          return a;
        }
        return a.sfloordiv_ov(b, overflowOrDiv);
      });

  return overflowOrDiv ? Attribute() : result;
}

Speculation::Speculatability FloorDivSIOp::getSpeculatability() {
  // Division by zero is UB.
  // Signed division overflow (INT_MIN / -1) is also UB.
  Value divisor = getRhs();
  if (matchPattern(divisor, m_IntRangeWithoutZeroS()) &&
      matchPattern(divisor, m_IntRangeWithoutNegOneS()))
    return Speculation::Speculatable;

  return Speculation::NotSpeculatable;
}

//===----------------------------------------------------------------------===//
// RemUIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::RemUIOp::fold(FoldAdaptor adaptor) {
  // TODO: remui (x, 0) -> poison. Remainder by zero is undefined behaviour and
  // could fold to poison, but that would make the arith dialect depend on the
  // ub dialect to materialize ub.poison; left out for now.

  // remui (x, 1) -> 0.
  if (matchPattern(adaptor.getRhs(), m_One()))
    return getIntegerAttrOfType(getType(), 0);

  // remui (0, x) -> 0 and remui (x, x) -> 0. Division by zero is UB, so
  // refining to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()) || getLhs() == getRhs())
    return getIntegerAttrOfType(getType(), 0);

  // Don't fold if it would require a division by zero.
  bool div0 = false;
  auto result = constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(),
                                               [&](APInt a, const APInt &b) {
                                                 if (div0 || b.isZero()) {
                                                   div0 = true;
                                                   return a;
                                                 }
                                                 return a.urem(b);
                                               });

  return div0 ? Attribute() : result;
}

Speculation::Speculatability arith::RemUIOp::getSpeculatability() {
  return getDivUISpeculatability(getRhs());
}

//===----------------------------------------------------------------------===//
// RemSIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::RemSIOp::fold(FoldAdaptor adaptor) {
  // TODO: remsi (x, 0) -> poison. Remainder by zero is undefined behaviour and
  // could fold to poison, but that would make the arith dialect depend on the
  // ub dialect to materialize ub.poison; left out for now.

  // remsi (x, 1) -> 0.
  if (matchPattern(adaptor.getRhs(), m_One()))
    return getIntegerAttrOfType(getType(), 0);

  // remsi (0, x) -> 0 and remsi (x, x) -> 0. Division by zero is UB, so
  // refining to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()) || getLhs() == getRhs())
    return getIntegerAttrOfType(getType(), 0);

  // Don't fold if it would require a division by zero.
  bool div0 = false;
  auto result = constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(),
                                               [&](APInt a, const APInt &b) {
                                                 if (div0 || b.isZero()) {
                                                   div0 = true;
                                                   return a;
                                                 }
                                                 return a.srem(b);
                                               });

  return div0 ? Attribute() : result;
}

Speculation::Speculatability arith::RemSIOp::getSpeculatability() {
  // X % 0 => UB
  // X % -1 is well-defined (always 0), unlike X / -1 which can overflow.
  if (matchPattern(getRhs(), m_IntRangeWithoutZeroS()))
    return Speculation::Speculatable;

  return Speculation::NotSpeculatable;
}

//===----------------------------------------------------------------------===//
// AndIOp
//===----------------------------------------------------------------------===//

/// Fold `op(a, op(a, b))` to `op(a, b)` for an associative, commutative and
/// idempotent `op` (e.g. `and`, `or`).
template <typename OpTy>
static Value foldIdempotentOfSameOp(OpTy op) {
  for (bool reversePrev : {false, true}) {
    auto prev = (reversePrev ? op.getRhs() : op.getLhs())
                    .template getDefiningOp<OpTy>();
    if (!prev)
      continue;

    Value other = (reversePrev ? op.getLhs() : op.getRhs());
    if (other != prev.getLhs() && other != prev.getRhs())
      continue;

    return prev.getResult();
  }
  return {};
}

OpFoldResult arith::AndIOp::fold(FoldAdaptor adaptor) {
  /// and(x, 0) -> 0
  if (matchPattern(adaptor.getRhs(), m_Zero()))
    return getRhs();
  /// and(x, allOnes) -> x
  APInt intValue;
  if (matchPattern(adaptor.getRhs(), m_ConstantInt(&intValue)) &&
      intValue.isAllOnes())
    return getLhs();
  /// and(x, not(x)) -> 0
  if (matchPattern(getRhs(), m_Op<XOrIOp>(matchers::m_Val(getLhs()),
                                          m_ConstantInt(&intValue))) &&
      intValue.isAllOnes())
    return Builder(getContext()).getZeroAttr(getType());
  /// and(not(x), x) -> 0
  if (matchPattern(getLhs(), m_Op<XOrIOp>(matchers::m_Val(getRhs()),
                                          m_ConstantInt(&intValue))) &&
      intValue.isAllOnes())
    return Builder(getContext()).getZeroAttr(getType());

  /// and(a, and(a, b)) -> and(a, b)
  if (Value result = foldIdempotentOfSameOp(*this))
    return result;

  return constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(),
      [](APInt a, const APInt &b) { return std::move(a) & b; });
}

//===----------------------------------------------------------------------===//
// OrIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::OrIOp::fold(FoldAdaptor adaptor) {
  if (APInt rhsVal; matchPattern(adaptor.getRhs(), m_ConstantInt(&rhsVal))) {
    /// or(x, 0) -> x
    if (rhsVal.isZero())
      return getLhs();
    /// or(x, <all ones>) -> <all ones>
    if (rhsVal.isAllOnes())
      return adaptor.getRhs();
  }

  APInt intValue;
  /// or(x, xor(x, 1)) -> 1
  if (matchPattern(getRhs(), m_Op<XOrIOp>(matchers::m_Val(getLhs()),
                                          m_ConstantInt(&intValue))) &&
      intValue.isAllOnes())
    return getRhs().getDefiningOp<XOrIOp>().getRhs();
  /// or(xor(x, 1), x) -> 1
  if (matchPattern(getLhs(), m_Op<XOrIOp>(matchers::m_Val(getRhs()),
                                          m_ConstantInt(&intValue))) &&
      intValue.isAllOnes())
    return getLhs().getDefiningOp<XOrIOp>().getRhs();

  /// or(a, or(a, b)) -> or(a, b)
  if (Value result = foldIdempotentOfSameOp(*this))
    return result;

  return constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(),
      [](APInt a, const APInt &b) { return std::move(a) | b; });
}

//===----------------------------------------------------------------------===//
// XOrIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::XOrIOp::fold(FoldAdaptor adaptor) {
  /// xor(x, 0) -> x
  if (matchPattern(adaptor.getRhs(), m_Zero()))
    return getLhs();
  /// xor(x, x) -> 0
  if (getLhs() == getRhs()) {
    // A dynamically-shaped result cannot be a constant; bail before
    // getZeroAttr, which would assert on a non-static shape.
    auto shapedType = dyn_cast<ShapedType>(getType());
    if (!shapedType || shapedType.hasStaticShape())
      return Builder(getContext()).getZeroAttr(getType());
  }
  /// xor(xor(x, a), a) -> x
  /// xor(xor(a, x), a) -> x
  if (arith::XOrIOp prev = getLhs().getDefiningOp<arith::XOrIOp>()) {
    if (prev.getRhs() == getRhs())
      return prev.getLhs();
    if (prev.getLhs() == getRhs())
      return prev.getRhs();
  }
  /// xor(a, xor(x, a)) -> x
  /// xor(a, xor(a, x)) -> x
  if (arith::XOrIOp prev = getRhs().getDefiningOp<arith::XOrIOp>()) {
    if (prev.getRhs() == getLhs())
      return prev.getLhs();
    if (prev.getLhs() == getLhs())
      return prev.getRhs();
  }

  return constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(),
      [](APInt a, const APInt &b) { return std::move(a) ^ b; });
}

void arith::XOrIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<XOrIXOrIConstant, XOrINotCmpI, XOrINotCmpF, XOrIOfExtUI,
               XOrIOfExtSI>(context);
}

//===----------------------------------------------------------------------===//
// NegFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::NegFOp::fold(FoldAdaptor adaptor) {
  /// negf(negf(x)) -> x
  if (auto op = this->getOperand().getDefiningOp<arith::NegFOp>())
    return op.getOperand();
  return constFoldUnaryOpConditional<FloatAttr>(
      adaptor.getOperands(), [](const APFloat &a) -> std::optional<APFloat> {
        if (!APFloat::semanticsHasSignedRepr(a.getSemantics()))
          return std::nullopt;
        return -a;
      });
}

//===----------------------------------------------------------------------===//
// FlushDenormalsOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::FlushDenormalsOp::fold(FoldAdaptor adaptor) {
  // TODO: Fold flush_denormals if the floating-point type does not support
  // denormals. There is currently no API to query this information from
  // APFloat.

  // flush_denormals(flush_denormals(x)) -> flush_denormals(x)
  if (auto op = this->getOperand().getDefiningOp<arith::FlushDenormalsOp>())
    return op.getResult();

  // Constant-fold flush_denormals if the operand is a constant.
  return constFoldUnaryOp<FloatAttr>(
      adaptor.getOperands(), [](const APFloat &a) {
        if (a.isDenormal())
          return APFloat::getZero(a.getSemantics(), a.isNegative());
        return a;
      });
}

//===----------------------------------------------------------------------===//
// AddFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::AddFOp::fold(FoldAdaptor adaptor) {
  auto rm = getRoundingmode();
  // Under downward rounding, +0 + -0 is -0.
  if (rm != RoundingMode::downward &&
      matchPattern(adaptor.getRhs(), m_NegZeroFloat()))
    return getLhs();
  if (bitEnumContainsAll(adaptor.getFastmath(), FastMathFlags::nsz) &&
      matchPattern(adaptor.getRhs(), m_AnyZeroFloat()))
    return getLhs();

  return constFoldBinaryOp<FloatAttr>(
      adaptor.getOperands(), [rm](const APFloat &a, const APFloat &b) {
        APFloat result(a);
        result.add(b, convertArithRoundingModeToLLVMIR(rm));
        return result;
      });
}

void arith::AddFOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<AddFOfNegFLhs, AddFOfNegFRhs>(context);
}

//===----------------------------------------------------------------------===//
// SubFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::SubFOp::fold(FoldAdaptor adaptor) {
  auto rm = getRoundingmode();
  // Under downward rounding, +0 - +0 is -0.
  if (rm != RoundingMode::downward &&
      matchPattern(adaptor.getRhs(), m_PosZeroFloat()))
    return getLhs();
  if (bitEnumContainsAll(adaptor.getFastmath(), FastMathFlags::nsz) &&
      matchPattern(adaptor.getRhs(), m_AnyZeroFloat()))
    return getLhs();

  return constFoldBinaryOpConditional<FloatAttr>(
      adaptor.getOperands(),
      [rm](const APFloat &a, const APFloat &b) -> std::optional<APFloat> {
        // A negative difference is not representable in types such as
        // f8E8M0FNU, and APFloat::subtract does not support computing it.
        if (!APFloat::semanticsHasSignedRepr(a.getSemantics()) &&
            a.compare(b) == APFloat::cmpLessThan)
          return std::nullopt;
        APFloat result(a);
        result.subtract(b, convertArithRoundingModeToLLVMIR(rm));
        return result;
      });
}

void arith::SubFOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<SubFOfNegZero>(context);
}

namespace {

/// Narrow an extremum whose operands were extended from the result type:
///
///   trunc(extremum(ext(lhs), ext(rhs))) -> extremum(lhs, rhs)
///
/// The concrete extension is part of the pattern so each extremum is only
/// registered with extensions that preserve its ordering.
/// For floating-point types, also require the extension to preserve every
/// source value relevant under the extremum's fast-math flags.
template <typename TruncOp, typename ExtOp, typename ExtremumOp>
struct NarrowExtremum final : OpRewritePattern<TruncOp> {
  using OpRewritePattern<TruncOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TruncOp truncOp,
                                PatternRewriter &rewriter) const override {
    auto extremumOp = truncOp.getIn().template getDefiningOp<ExtremumOp>();
    if (!extremumOp || !extremumOp->hasOneUse())
      return failure();

    auto lhsExt = extremumOp.getLhs().template getDefiningOp<ExtOp>();
    auto rhsExt = extremumOp.getRhs().template getDefiningOp<ExtOp>();
    if (!lhsExt || !rhsExt)
      return failure();

    Value lhs = lhsExt.getIn();
    Value rhs = rhsExt.getIn();
    Type narrowType = truncOp.getType();
    if (lhs.getType() != narrowType || rhs.getType() != narrowType)
      return failure();

    // A floating-point extension is not necessarily lossless between arbitrary
    // floating-point semantics, even when the destination has a larger bit
    // width. In particular, it may lose the sign of zero or quiet a signaling
    // NaN, either of which can change an extremum's result. `nnan` lets us
    // disregard NaN representation differences, but all other relevant source
    // values must be preserved.
    if (auto narrowFloatType =
            dyn_cast<FloatType>(getElementTypeOrSelf(narrowType))) {
      auto wideFloatType =
          dyn_cast<FloatType>(getElementTypeOrSelf(extremumOp.getType()));
      if (!wideFloatType)
        return failure();

      const llvm::fltSemantics &narrowSemantics =
          narrowFloatType.getFloatSemantics();
      const llvm::fltSemantics &wideSemantics =
          wideFloatType.getFloatSemantics();
      bool ignoreNaNs = false;
      if constexpr (std::is_same_v<TruncOp, TruncFOp>)
        ignoreNaNs =
            bitEnumContainsAll(extremumOp.getFastmath(), FastMathFlags::nnan);
      if (!llvm::APFloatBase::isLosslesslyConvertibleTo(
              narrowSemantics, wideSemantics, ignoreNaNs))
        return failure();
    }

    rewriter.replaceOpWithNewOp<ExtremumOp>(
        truncOp, TypeRange{narrowType}, ValueRange{lhs, rhs},
        extremumOp.getProperties(),
        extremumOp->getDiscardableAttrDictionary().getValue());
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// MaximumFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::MaximumFOp::fold(FoldAdaptor adaptor) {
  // maximumf(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  // maximumf(x, -inf) -> x
  if (matchPattern(adaptor.getRhs(), m_NegInfFloat()))
    return getLhs();

  return constFoldBinaryOp<FloatAttr>(adaptor.getOperands(), llvm::maximum);
}

//===----------------------------------------------------------------------===//
// MaxNumFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::MaxNumFOp::fold(FoldAdaptor adaptor) {
  // maxnumf(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  // maxnumf(x, NaN) -> x
  if (matchPattern(adaptor.getRhs(), m_NaNFloat()))
    return getLhs();

  return constFoldBinaryOp<FloatAttr>(adaptor.getOperands(), llvm::maxnum);
}

//===----------------------------------------------------------------------===//
// MaximumNumFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::MaximumNumFOp::fold(FoldAdaptor adaptor) {
  // maximumnumf(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  // maximumnumf(x, NaN) -> x
  if (matchPattern(adaptor.getRhs(), m_NaNFloat()))
    return getLhs();

  return constFoldBinaryOp<FloatAttr>(adaptor.getOperands(), llvm::maximumnum);
}

//===----------------------------------------------------------------------===//
// MaxSIOp
//===----------------------------------------------------------------------===//

OpFoldResult MaxSIOp::fold(FoldAdaptor adaptor) {
  // maxsi(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  if (APInt intValue;
      matchPattern(adaptor.getRhs(), m_ConstantInt(&intValue))) {
    // maxsi(x,MAX_INT) -> MAX_INT
    if (intValue.isMaxSignedValue())
      return getRhs();
    // maxsi(x, MIN_INT) -> x
    if (intValue.isMinSignedValue())
      return getLhs();
  }

  return constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(),
                                        llvm::APIntOps::smax);
}

//===----------------------------------------------------------------------===//
// MaxUIOp
//===----------------------------------------------------------------------===//

OpFoldResult MaxUIOp::fold(FoldAdaptor adaptor) {
  // maxui(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  if (APInt intValue;
      matchPattern(adaptor.getRhs(), m_ConstantInt(&intValue))) {
    // maxui(x,MAX_INT) -> MAX_INT
    if (intValue.isMaxValue())
      return getRhs();
    // maxui(x, MIN_INT) -> x
    if (intValue.isMinValue())
      return getLhs();
  }

  return constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(),
                                        llvm::APIntOps::umax);
}

//===----------------------------------------------------------------------===//
// MinimumFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::MinimumFOp::fold(FoldAdaptor adaptor) {
  // minimumf(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  // minimumf(x, +inf) -> x
  if (matchPattern(adaptor.getRhs(), m_PosInfFloat()))
    return getLhs();

  return constFoldBinaryOp<FloatAttr>(adaptor.getOperands(), llvm::minimum);
}

//===----------------------------------------------------------------------===//
// MinNumFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::MinNumFOp::fold(FoldAdaptor adaptor) {
  // minnumf(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  // minnumf(x, NaN) -> x
  if (matchPattern(adaptor.getRhs(), m_NaNFloat()))
    return getLhs();

  return constFoldBinaryOp<FloatAttr>(adaptor.getOperands(), llvm::minnum);
}

//===----------------------------------------------------------------------===//
// MinimumNumFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::MinimumNumFOp::fold(FoldAdaptor adaptor) {
  // minimumnumf(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  // minimumnumf(x, NaN) -> x
  if (matchPattern(adaptor.getRhs(), m_NaNFloat()))
    return getLhs();

  return constFoldBinaryOp<FloatAttr>(adaptor.getOperands(), llvm::minimumnum);
}

//===----------------------------------------------------------------------===//
// MinSIOp
//===----------------------------------------------------------------------===//

OpFoldResult MinSIOp::fold(FoldAdaptor adaptor) {
  // minsi(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  if (APInt intValue;
      matchPattern(adaptor.getRhs(), m_ConstantInt(&intValue))) {
    // minsi(x,MIN_INT) -> MIN_INT
    if (intValue.isMinSignedValue())
      return getRhs();
    // minsi(x, MAX_INT) -> x
    if (intValue.isMaxSignedValue())
      return getLhs();
  }

  return constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(),
                                        llvm::APIntOps::smin);
}

//===----------------------------------------------------------------------===//
// MinUIOp
//===----------------------------------------------------------------------===//

OpFoldResult MinUIOp::fold(FoldAdaptor adaptor) {
  // minui(x,x) -> x
  if (getLhs() == getRhs())
    return getRhs();

  if (APInt intValue;
      matchPattern(adaptor.getRhs(), m_ConstantInt(&intValue))) {
    // minui(x,MIN_INT) -> MIN_INT
    if (intValue.isMinValue())
      return getRhs();
    // minui(x, MAX_INT) -> x
    if (intValue.isMaxValue())
      return getLhs();
  }

  return constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(),
                                        llvm::APIntOps::umin);
}

//===----------------------------------------------------------------------===//
// MulFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::MulFOp::fold(FoldAdaptor adaptor) {
  // mulf(x, 1) -> x
  if (matchPattern(adaptor.getRhs(), m_OneFloat()))
    return getLhs();

  // Match LLVM InstSimplify: with nnan+nsz, X * 0 -> 0 for a non-constant X.
  // When both operands are constants, fall through to APFloat so IEEE signed
  // zeros are preserved (e.g. (-c) * +0.0 == -0.0).
  if (arith::bitEnumContainsAll(getFastmath(), arith::FastMathFlags::nnan |
                                                   arith::FastMathFlags::nsz) &&
      !(adaptor.getLhs() && adaptor.getRhs())) {
    // mulf(x, 0) -> 0
    if (matchPattern(adaptor.getRhs(), m_AnyZeroFloat()))
      return getRhs();
    if (matchPattern(adaptor.getLhs(), m_AnyZeroFloat()))
      return getLhs();
  }

  auto rm = getRoundingmode();
  return constFoldBinaryOp<FloatAttr>(
      adaptor.getOperands(), [rm](const APFloat &a, const APFloat &b) {
        APFloat result(a);
        result.multiply(b, convertArithRoundingModeToLLVMIR(rm));
        return result;
      });
}

void arith::MulFOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<MulFOfNegF>(context);
}

//===----------------------------------------------------------------------===//
// DivFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::DivFOp::fold(FoldAdaptor adaptor) {
  // divf(x, 1) -> x
  if (matchPattern(adaptor.getRhs(), m_OneFloat()))
    return getLhs();

  auto rm = getRoundingmode();
  return constFoldBinaryOp<FloatAttr>(
      adaptor.getOperands(), [rm](const APFloat &a, const APFloat &b) {
        APFloat result(a);
        result.divide(b, convertArithRoundingModeToLLVMIR(rm));
        return result;
      });
}

void arith::DivFOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<DivFOfNegF>(context);
}

//===----------------------------------------------------------------------===//
// RemFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::RemFOp::fold(FoldAdaptor adaptor) {
  return constFoldBinaryOp<FloatAttr>(adaptor.getOperands(),
                                      [](const APFloat &a, const APFloat &b) {
                                        APFloat result(a);
                                        // APFloat::mod() offers the remainder
                                        // behavior we want, i.e. the result has
                                        // the sign of LHS operand.
                                        (void)result.mod(b);
                                        return result;
                                      });
}

//===----------------------------------------------------------------------===//
// Utility functions for verifying cast ops
//===----------------------------------------------------------------------===//

template <typename... Types>
using type_list = std::tuple<Types...> *;

/// Returns a non-null type only if the provided type is one of the allowed
/// types or one of the allowed shaped types of the allowed types. Returns the
/// element type if a valid shaped type is provided.
template <typename... ShapedTypes, typename... ElementTypes>
static Type getUnderlyingType(Type type, type_list<ShapedTypes...>,
                              type_list<ElementTypes...>) {
  if (llvm::isa<ShapedType>(type) && !llvm::isa<ShapedTypes...>(type))
    return {};

  auto underlyingType = getElementTypeOrSelf(type);
  if (!llvm::isa<ElementTypes...>(underlyingType))
    return {};

  return underlyingType;
}

/// Get allowed underlying types for vectors and tensors.
template <typename... ElementTypes>
static Type getTypeIfLike(Type type) {
  return getUnderlyingType(type, type_list<VectorType, TensorType>(),
                           type_list<ElementTypes...>());
}

/// Get allowed underlying types for vectors, tensors, and memrefs.
template <typename... ElementTypes>
static Type getTypeIfLikeOrMemRef(Type type) {
  return getUnderlyingType(type,
                           type_list<VectorType, TensorType, MemRefType>(),
                           type_list<ElementTypes...>());
}

/// Return false if both types are ranked tensor with mismatching encoding.
static bool hasSameEncoding(Type typeA, Type typeB) {
  auto rankedTensorA = dyn_cast<RankedTensorType>(typeA);
  auto rankedTensorB = dyn_cast<RankedTensorType>(typeB);
  if (!rankedTensorA || !rankedTensorB)
    return true;
  return rankedTensorA.getEncoding() == rankedTensorB.getEncoding();
}

static bool areValidCastInputsAndOutputs(TypeRange inputs, TypeRange outputs) {
  if (inputs.size() != 1 || outputs.size() != 1)
    return false;
  if (!hasSameEncoding(inputs.front(), outputs.front()))
    return false;
  return succeeded(verifyCompatibleShapes(inputs.front(), outputs.front()));
}

//===----------------------------------------------------------------------===//
// Verifiers for integer and floating point extension/truncation ops
//===----------------------------------------------------------------------===//

// Extend ops can only extend to a wider type.
template <typename ValType, typename Op>
static LogicalResult verifyExtOp(Op op) {
  Type srcType = getElementTypeOrSelf(op.getIn().getType());
  Type dstType = getElementTypeOrSelf(op.getType());

  if (llvm::cast<ValType>(srcType).getWidth() >=
      llvm::cast<ValType>(dstType).getWidth())
    return op.emitError("result type ")
           << dstType << " must be wider than operand type " << srcType;

  return success();
}

// Truncate ops can only truncate to a shorter type.
template <typename ValType, typename Op>
static LogicalResult verifyTruncateOp(Op op) {
  Type srcType = getElementTypeOrSelf(op.getIn().getType());
  Type dstType = getElementTypeOrSelf(op.getType());

  if (llvm::cast<ValType>(srcType).getWidth() <=
      llvm::cast<ValType>(dstType).getWidth())
    return op.emitError("result type ")
           << dstType << " must be shorter than operand type " << srcType;

  return success();
}

/// Validate a cast that changes the width of a type.
template <template <typename> class WidthComparator, typename... ElementTypes>
static bool checkWidthChangeCast(TypeRange inputs, TypeRange outputs) {
  if (!areValidCastInputsAndOutputs(inputs, outputs))
    return false;

  auto srcType = getTypeIfLike<ElementTypes...>(inputs.front());
  auto dstType = getTypeIfLike<ElementTypes...>(outputs.front());
  if (!srcType || !dstType)
    return false;

  return WidthComparator<unsigned>()(dstType.getIntOrFloatBitWidth(),
                                     srcType.getIntOrFloatBitWidth());
}

/// Attempts to convert `sourceValue` to an APFloat value with
/// `targetSemantics` and `roundingMode`, without any information loss.
static FailureOr<APFloat>
convertFloatValue(APFloat sourceValue,
                  const llvm::fltSemantics &targetSemantics,
                  llvm::RoundingMode roundingMode = kDefaultRoundingMode) {
  // Reject special values that are not representable in the target type before
  // calling APFloat::convert, which would llvm_unreachable on them.
  using fltNonfiniteBehavior = llvm::fltNonfiniteBehavior;
  if (sourceValue.isInfinity() &&
      (targetSemantics.nonFiniteBehavior == fltNonfiniteBehavior::NanOnly ||
       targetSemantics.nonFiniteBehavior == fltNonfiniteBehavior::FiniteOnly))
    return failure();
  if (sourceValue.isNaN() &&
      targetSemantics.nonFiniteBehavior == fltNonfiniteBehavior::FiniteOnly)
    return failure();
  // A format without a sign (e.g. f8E8M0FNU) has no negative values, and
  // APFloat::convert reaches llvm_unreachable on a negative NaN or overflow.
  if (sourceValue.isNegative() &&
      !APFloat::semanticsHasSignedRepr(targetSemantics))
    return failure();

  bool losesInfo = false;
  auto status = sourceValue.convert(targetSemantics, roundingMode, &losesInfo);
  if (losesInfo || status != APFloat::opOK)
    return failure();

  return sourceValue;
}

//===----------------------------------------------------------------------===//
// ExtUIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::ExtUIOp::fold(FoldAdaptor adaptor) {
  if (auto lhs = getIn().getDefiningOp<ExtUIOp>()) {
    // Only the inner extension's nneg speaks about the surviving source; the
    // outer flag described the already-extended value.
    setNonNeg(lhs.getNonNeg());
    getInMutable().assign(lhs.getIn());
    return getResult();
  }

  Type resType = getElementTypeOrSelf(getType());
  unsigned bitWidth = llvm::cast<IntegerType>(resType).getWidth();
  return constFoldCastOp<IntegerAttr, IntegerAttr>(
      adaptor.getOperands(), getType(),
      [bitWidth](const APInt &a, bool &castStatus) {
        return a.zext(bitWidth);
      });
}

bool arith::ExtUIOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  return checkWidthChangeCast<std::greater, IntegerType>(inputs, outputs);
}

LogicalResult arith::ExtUIOp::verify() {
  return verifyExtOp<IntegerType>(*this);
}

//===----------------------------------------------------------------------===//
// ExtSIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::ExtSIOp::fold(FoldAdaptor adaptor) {
  if (auto lhs = getIn().getDefiningOp<ExtSIOp>()) {
    getInMutable().assign(lhs.getIn());
    return getResult();
  }

  Type resType = getElementTypeOrSelf(getType());
  unsigned bitWidth = llvm::cast<IntegerType>(resType).getWidth();
  return constFoldCastOp<IntegerAttr, IntegerAttr>(
      adaptor.getOperands(), getType(),
      [bitWidth](const APInt &a, bool &castStatus) {
        return a.sext(bitWidth);
      });
}

bool arith::ExtSIOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  return checkWidthChangeCast<std::greater, IntegerType>(inputs, outputs);
}

void arith::ExtSIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                 MLIRContext *context) {
  patterns.add<ExtSIOfExtUI>(context);
}

LogicalResult arith::ExtSIOp::verify() {
  return verifyExtOp<IntegerType>(*this);
}

//===----------------------------------------------------------------------===//
// ExtFOp
//===----------------------------------------------------------------------===//

/// Fold extension of float constants when there is no information loss due the
/// difference in fp semantics.
OpFoldResult arith::ExtFOp::fold(FoldAdaptor adaptor) {
  if (auto truncFOp = getOperand().getDefiningOp<TruncFOp>()) {
    if (truncFOp.getOperand().getType() == getType()) {
      arith::FastMathFlags truncFMF =
          truncFOp.getFastmath().value_or(arith::FastMathFlags::none);
      bool isTruncContract =
          bitEnumContainsAll(truncFMF, arith::FastMathFlags::contract);
      arith::FastMathFlags extFMF =
          getFastmath().value_or(arith::FastMathFlags::none);
      bool isExtContract =
          bitEnumContainsAll(extFMF, arith::FastMathFlags::contract);
      if (isTruncContract && isExtContract) {
        return truncFOp.getOperand();
      }
    }
  }

  auto resElemType = cast<FloatType>(getElementTypeOrSelf(getType()));
  const llvm::fltSemantics &targetSemantics = resElemType.getFloatSemantics();
  return constFoldCastOp<FloatAttr, FloatAttr>(
      adaptor.getOperands(), getType(),
      [&targetSemantics](const APFloat &a, bool &castStatus) {
        FailureOr<APFloat> result = convertFloatValue(a, targetSemantics);
        if (failed(result)) {
          castStatus = false;
          return a;
        }
        return *result;
      });
}

bool arith::ExtFOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  return checkWidthChangeCast<std::greater, FloatType>(inputs, outputs);
}

LogicalResult arith::ExtFOp::verify() { return verifyExtOp<FloatType>(*this); }

//===----------------------------------------------------------------------===//
// ScalingExtFOp
//===----------------------------------------------------------------------===//

/// Fold `calculate` element-wise over the operands of a scaling cast op. The
/// `constFoldBinaryOp` helpers cannot be used: they bail out unless both
/// operands have the same type, and `in` and `scale` never do.
static Attribute foldScalingCastOp(
    Attribute inAttr, Attribute scaleAttr, Type resultType,
    function_ref<std::optional<APFloat>(const APFloat &, const APFloat &)>
        calculate) {
  // Poison propagates, as it does in the generic constant folders.
  if (isa_and_nonnull<ub::PoisonAttr>(inAttr))
    return inAttr;
  if (isa_and_nonnull<ub::PoisonAttr>(scaleAttr))
    return scaleAttr;

  if (!inAttr || !scaleAttr || !resultType)
    return {};

  if (auto inFloat = dyn_cast<FloatAttr>(inAttr)) {
    auto scaleFloat = dyn_cast<FloatAttr>(scaleAttr);
    if (!scaleFloat)
      return {};
    std::optional<APFloat> result =
        calculate(inFloat.getValue(), scaleFloat.getValue());
    if (!result)
      return {};
    return FloatAttr::get(resultType, *result);
  }

  auto inElements = dyn_cast<DenseFPElementsAttr>(inAttr);
  auto scaleElements = dyn_cast<DenseFPElementsAttr>(scaleAttr);
  auto shapedResultType = dyn_cast<ShapedType>(resultType);
  if (!inElements || !scaleElements || !shapedResultType ||
      !shapedResultType.hasStaticShape() ||
      inElements.getNumElements() != scaleElements.getNumElements())
    return {};

  // Both operands are splats, so avoid expanding the elements out.
  if (inElements.isSplat() && scaleElements.isSplat()) {
    std::optional<APFloat> result =
        calculate(inElements.getSplatValue<APFloat>(),
                  scaleElements.getSplatValue<APFloat>());
    if (!result)
      return {};
    return DenseElementsAttr::get(shapedResultType, *result);
  }

  SmallVector<APFloat> results;
  results.reserve(inElements.getNumElements());
  for (const auto &[in, scale] : llvm::zip_equal(inElements, scaleElements)) {
    std::optional<APFloat> result = calculate(in, scale);
    if (!result)
      return {};
    results.push_back(*result);
  }
  return DenseElementsAttr::get(shapedResultType, results);
}

/// Only scales that already are f8E8M0FNU fold. What a wider scale means is
/// unsettled -- the tree does not say whether truncating one to f8E8M0FNU
/// rounds or takes its exponent -- so a folder should not settle it, see
/// https://github.com/llvm/llvm-project/issues/215295.
static bool isFoldableScalingScale(Value scale) {
  return isa<Float8E8M0FNUType>(getElementTypeOrSelf(scale.getType()));
}

OpFoldResult arith::ScalingExtFOp::fold(FoldAdaptor adaptor) {
  // scaling_extf(in, scale) -> mulf(extf(in), extf(scale)), matching the
  // expansion in ExpandOps.cpp. As in arith.extf, the widening steps only fold
  // when they are lossless.
  if (!isFoldableScalingScale(getScale()))
    return {};

  auto resElemType = cast<FloatType>(getElementTypeOrSelf(getType()));
  const llvm::fltSemantics &resSemantics = resElemType.getFloatSemantics();
  return foldScalingCastOp(
      adaptor.getIn(), adaptor.getScale(), getType(),
      [&resSemantics](const APFloat &in,
                      const APFloat &scale) -> std::optional<APFloat> {
        FailureOr<APFloat> inExt = convertFloatValue(in, resSemantics);
        FailureOr<APFloat> scaleExt = convertFloatValue(scale, resSemantics);
        if (failed(inExt) || failed(scaleExt))
          return std::nullopt;
        APFloat result(*inExt);
        result.multiply(*scaleExt, kDefaultRoundingMode);
        return result;
      });
}

bool arith::ScalingExtFOp::areCastCompatible(TypeRange inputs,
                                             TypeRange outputs) {
  return checkWidthChangeCast<std::greater, FloatType>(inputs.front(), outputs);
}

LogicalResult arith::ScalingExtFOp::verify() {
  return verifyExtOp<FloatType>(*this);
}

//===----------------------------------------------------------------------===//
// TruncIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::TruncIOp::fold(FoldAdaptor adaptor) {
  if (matchPattern(getOperand(), m_Op<arith::ExtUIOp>()) ||
      matchPattern(getOperand(), m_Op<arith::ExtSIOp>())) {
    Value src = getOperand().getDefiningOp()->getOperand(0);
    Type srcType = getElementTypeOrSelf(src.getType());
    Type dstType = getElementTypeOrSelf(getType());
    // trunci(zexti(a)) -> trunci(a)
    // trunci(sexti(a)) -> trunci(a)
    if (llvm::cast<IntegerType>(srcType).getWidth() >
        llvm::cast<IntegerType>(dstType).getWidth()) {
      setOperand(src);
      return getResult();
    }

    // trunci(zexti(a)) -> a
    // trunci(sexti(a)) -> a
    if (srcType == dstType)
      return src;
  }

  // trunci(trunci(a)) -> trunci(a)
  if (auto truncOp = getOperand().getDefiningOp<arith::TruncIOp>()) {
    // Preserve a flag only if both truncations are lossless in that signedness.
    setOverflowFlags(getOverflowFlags() & truncOp.getOverflowFlags());
    setOperand(truncOp.getIn());
    return getResult();
  }

  Type resType = getElementTypeOrSelf(getType());
  unsigned bitWidth = llvm::cast<IntegerType>(resType).getWidth();
  return constFoldCastOp<IntegerAttr, IntegerAttr>(
      adaptor.getOperands(), getType(),
      [bitWidth](const APInt &a, bool &castStatus) {
        return a.trunc(bitWidth);
      });
}

bool arith::TruncIOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  return checkWidthChangeCast<std::less, IntegerType>(inputs, outputs);
}

void arith::TruncIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                  MLIRContext *context) {
  patterns.add<NarrowExtremum<TruncIOp, ExtSIOp, MaxSIOp>,
               NarrowExtremum<TruncIOp, ExtSIOp, MinSIOp>,
               NarrowExtremum<TruncIOp, ExtUIOp, MaxUIOp>,
               NarrowExtremum<TruncIOp, ExtUIOp, MinUIOp>, TruncIExtSIToExtSI,
               TruncIExtUIToExtUI, TruncIShrSIToTrunciShrUI>(context);
}

LogicalResult arith::TruncIOp::verify() {
  return verifyTruncateOp<IntegerType>(*this);
}

//===----------------------------------------------------------------------===//
// TruncFOp
//===----------------------------------------------------------------------===//

/// Perform safe const propagation for truncf, i.e., only propagate if FP value
/// can be represented without precision loss.
OpFoldResult arith::TruncFOp::fold(FoldAdaptor adaptor) {
  auto resElemType = cast<FloatType>(getElementTypeOrSelf(getType()));
  if (auto extOp = getOperand().getDefiningOp<arith::ExtFOp>()) {
    Value src = extOp.getIn();
    auto srcType = cast<FloatType>(getElementTypeOrSelf(src.getType()));
    auto intermediateType =
        cast<FloatType>(getElementTypeOrSelf(extOp.getType()));
    // Check whether every source value round-trips through the intermediate
    // type, including signaling NaNs and signed zero.
    if (llvm::APFloatBase::isLosslesslyConvertibleTo(
            srcType.getFloatSemantics(),
            intermediateType.getFloatSemantics())) {
      // truncf(extf(a)) -> truncf(a)
      if (srcType.getWidth() > resElemType.getWidth()) {
        setOperand(src);
        return getResult();
      }

      // truncf(extf(a)) -> a
      if (srcType == resElemType)
        return src;
    }
  }

  const llvm::fltSemantics &targetSemantics = resElemType.getFloatSemantics();
  return constFoldCastOp<FloatAttr, FloatAttr>(
      adaptor.getOperands(), getType(),
      [this, &targetSemantics](const APFloat &a, bool &castStatus) {
        llvm::RoundingMode llvmRoundingMode =
            convertArithRoundingModeToLLVMIR(getRoundingmode());
        FailureOr<APFloat> result =
            convertFloatValue(a, targetSemantics, llvmRoundingMode);
        if (failed(result)) {
          castStatus = false;
          return a;
        }
        return *result;
      });
}

void arith::TruncFOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                  MLIRContext *context) {
  patterns.add<NarrowExtremum<TruncFOp, ExtFOp, MaximumFOp>,
               NarrowExtremum<TruncFOp, ExtFOp, MaxNumFOp>,
               NarrowExtremum<TruncFOp, ExtFOp, MaximumNumFOp>,
               NarrowExtremum<TruncFOp, ExtFOp, MinimumFOp>,
               NarrowExtremum<TruncFOp, ExtFOp, MinNumFOp>,
               NarrowExtremum<TruncFOp, ExtFOp, MinimumNumFOp>,
               TruncFSIToFPToSIToFP, TruncFUIToFPToUIToFP>(context);
}

bool arith::TruncFOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  return checkWidthChangeCast<std::less, FloatType>(inputs, outputs);
}

LogicalResult arith::TruncFOp::verify() {
  return verifyTruncateOp<FloatType>(*this);
}

//===----------------------------------------------------------------------===//
// ConvertFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::ConvertFOp::fold(FoldAdaptor adaptor) {
  auto resElemType = cast<FloatType>(getElementTypeOrSelf(getType()));
  const llvm::fltSemantics &targetSemantics = resElemType.getFloatSemantics();
  return constFoldCastOp<FloatAttr, FloatAttr>(
      adaptor.getOperands(), getType(),
      [this, &targetSemantics](const APFloat &a, bool &castStatus) {
        llvm::RoundingMode llvmRoundingMode =
            convertArithRoundingModeToLLVMIR(getRoundingmode());
        FailureOr<APFloat> result =
            convertFloatValue(a, targetSemantics, llvmRoundingMode);
        if (failed(result)) {
          castStatus = false;
          return a;
        }
        return *result;
      });
}

bool arith::ConvertFOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  if (!areValidCastInputsAndOutputs(inputs, outputs))
    return false;
  auto srcType = getTypeIfLike<FloatType>(inputs.front());
  auto dstType = getTypeIfLike<FloatType>(outputs.front());
  if (!srcType || !dstType)
    return false;
  return srcType != dstType &&
         srcType.getIntOrFloatBitWidth() == dstType.getIntOrFloatBitWidth();
}

LogicalResult arith::ConvertFOp::verify() {
  auto srcType = cast<FloatType>(getElementTypeOrSelf(getIn().getType()));
  auto dstType = cast<FloatType>(getElementTypeOrSelf(getType()));
  if (srcType == dstType)
    return emitError("result element type ")
           << dstType << " must be different from operand element type "
           << srcType;
  if (srcType.getWidth() != dstType.getWidth())
    return emitError("result element type ")
           << dstType << " must have the same bitwidth as operand element type "
           << srcType;
  return success();
}

//===----------------------------------------------------------------------===//
// ScalingTruncFOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::ScalingTruncFOp::fold(FoldAdaptor adaptor) {
  // scaling_truncf(in, scale) -> truncf(in / extf(scale)), matching the
  // expansion in ExpandOps.cpp. Unlike scaling_extf, the scale is widened to
  // the type of `in` rather than to the result type.
  if (!isFoldableScalingScale(getScale()))
    return {};

  auto inElemType = cast<FloatType>(getElementTypeOrSelf(getIn().getType()));
  auto resElemType = cast<FloatType>(getElementTypeOrSelf(getType()));
  const llvm::fltSemantics &inSemantics = inElemType.getFloatSemantics();
  const llvm::fltSemantics &resSemantics = resElemType.getFloatSemantics();
  llvm::RoundingMode roundingMode =
      convertArithRoundingModeToLLVMIR(getRoundingmode());
  return foldScalingCastOp(
      adaptor.getIn(), adaptor.getScale(), getType(),
      [&](const APFloat &in, const APFloat &scale) -> std::optional<APFloat> {
        FailureOr<APFloat> scaleExt = convertFloatValue(scale, inSemantics);
        if (failed(scaleExt))
          return std::nullopt;
        APFloat quotient(in);
        quotient.divide(*scaleExt, kDefaultRoundingMode);
        FailureOr<APFloat> result =
            convertFloatValue(quotient, resSemantics, roundingMode);
        if (failed(result))
          return std::nullopt;
        return *result;
      });
}

bool arith::ScalingTruncFOp::areCastCompatible(TypeRange inputs,
                                               TypeRange outputs) {
  return checkWidthChangeCast<std::less, FloatType>(inputs.front(), outputs);
}

LogicalResult arith::ScalingTruncFOp::verify() {
  return verifyTruncateOp<FloatType>(*this);
}

//===----------------------------------------------------------------------===//
// AndIOp
//===----------------------------------------------------------------------===//

void arith::AndIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<AndIAndIConstant, AndOfExtUI, AndOfExtSI>(context);
}

//===----------------------------------------------------------------------===//
// OrIOp
//===----------------------------------------------------------------------===//

void arith::OrIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                               MLIRContext *context) {
  patterns.add<OrIOrIConstant, OrOfExtUI, OrOfExtSI>(context);
}

//===----------------------------------------------------------------------===//
// Verifiers for casts between integers and floats.
//===----------------------------------------------------------------------===//

template <typename From, typename To>
static bool checkIntFloatCast(TypeRange inputs, TypeRange outputs) {
  if (!areValidCastInputsAndOutputs(inputs, outputs))
    return false;

  auto srcType = getTypeIfLike<From>(inputs.front());
  auto dstType = getTypeIfLike<To>(outputs.back());

  return srcType && dstType;
}

//===----------------------------------------------------------------------===//
// UIToFPOp
//===----------------------------------------------------------------------===//

bool arith::UIToFPOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  return checkIntFloatCast<IntegerType, FloatType>(inputs, outputs);
}

OpFoldResult arith::UIToFPOp::fold(FoldAdaptor adaptor) {
  Type resEleType = getElementTypeOrSelf(getType());
  return constFoldCastOp<IntegerAttr, FloatAttr>(
      adaptor.getOperands(), getType(),
      [&resEleType](const APInt &a, bool &castStatus) {
        FloatType floatTy = llvm::cast<FloatType>(resEleType);
        APFloat apf(floatTy.getFloatSemantics(),
                    APInt::getZero(floatTy.getWidth()));
        apf.convertFromAPInt(a, /*IsSigned=*/false,
                             APFloat::rmNearestTiesToEven);
        return apf;
      });
}

void arith::UIToFPOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                  MLIRContext *context) {
  patterns.add<UIToFPOfExtUI>(context);
}

//===----------------------------------------------------------------------===//
// SIToFPOp
//===----------------------------------------------------------------------===//

bool arith::SIToFPOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  return checkIntFloatCast<IntegerType, FloatType>(inputs, outputs);
}

OpFoldResult arith::SIToFPOp::fold(FoldAdaptor adaptor) {
  Type resEleType = getElementTypeOrSelf(getType());
  return constFoldCastOp<IntegerAttr, FloatAttr>(
      adaptor.getOperands(), getType(),
      [&resEleType](const APInt &a, bool &castStatus) {
        FloatType floatTy = llvm::cast<FloatType>(resEleType);
        APFloat apf(floatTy.getFloatSemantics(),
                    APInt::getZero(floatTy.getWidth()));
        if (a.isNegative() &&
            !APFloat::semanticsHasSignedRepr(floatTy.getFloatSemantics())) {
          castStatus = false;
          return apf;
        }
        apf.convertFromAPInt(a, /*IsSigned=*/true,
                             APFloat::rmNearestTiesToEven);
        return apf;
      });
}

void arith::SIToFPOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                  MLIRContext *context) {
  patterns.add<SIToFPOfExtSI, SIToFPOfExtUI>(context);
}

//===----------------------------------------------------------------------===//
// FPToUIOp
//===----------------------------------------------------------------------===//

bool arith::FPToUIOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  return checkIntFloatCast<FloatType, IntegerType>(inputs, outputs);
}

OpFoldResult arith::FPToUIOp::fold(FoldAdaptor adaptor) {
  Type resType = getElementTypeOrSelf(getType());
  unsigned bitWidth = llvm::cast<IntegerType>(resType).getWidth();
  return constFoldCastOp<FloatAttr, IntegerAttr>(
      adaptor.getOperands(), getType(),
      [&bitWidth](const APFloat &a, bool &castStatus) {
        bool ignored;
        APSInt api(bitWidth, /*isUnsigned=*/true);
        castStatus = APFloat::opInvalidOp !=
                     a.convertToInteger(api, APFloat::rmTowardZero, &ignored);
        return api;
      });
}

//===----------------------------------------------------------------------===//
// FPToSIOp
//===----------------------------------------------------------------------===//

bool arith::FPToSIOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  return checkIntFloatCast<FloatType, IntegerType>(inputs, outputs);
}

OpFoldResult arith::FPToSIOp::fold(FoldAdaptor adaptor) {
  Type resType = getElementTypeOrSelf(getType());
  unsigned bitWidth = llvm::cast<IntegerType>(resType).getWidth();
  return constFoldCastOp<FloatAttr, IntegerAttr>(
      adaptor.getOperands(), getType(),
      [&bitWidth](const APFloat &a, bool &castStatus) {
        bool ignored;
        APSInt api(bitWidth, /*isUnsigned=*/false);
        castStatus = APFloat::opInvalidOp !=
                     a.convertToInteger(api, APFloat::rmTowardZero, &ignored);
        return api;
      });
}

//===----------------------------------------------------------------------===//
// IndexCastOp
//===----------------------------------------------------------------------===//

/// Return the bit-width of \p t for the purpose of index_cast width checks.
/// For vector types use the element type; index maps to its internal storage
/// width (64 on all current targets).
static unsigned getIndexCastWidth(Type t) {
  if (auto intTy = dyn_cast<IntegerType>(getElementTypeOrSelf(t)))
    return intTy.getWidth();
  return IndexType::kInternalStorageBitWidth;
}

static bool areIndexCastCompatible(TypeRange inputs, TypeRange outputs) {
  if (!areValidCastInputsAndOutputs(inputs, outputs))
    return false;

  auto srcType = getTypeIfLikeOrMemRef<IntegerType, IndexType>(inputs.front());
  auto dstType = getTypeIfLikeOrMemRef<IntegerType, IndexType>(outputs.front());
  if (!srcType || !dstType)
    return false;

  return (srcType.isIndex() && dstType.isSignlessInteger()) ||
         (srcType.isSignlessInteger() && dstType.isIndex());
}

bool arith::IndexCastOp::areCastCompatible(TypeRange inputs,
                                           TypeRange outputs) {
  return areIndexCastCompatible(inputs, outputs);
}

OpFoldResult arith::IndexCastOp::fold(FoldAdaptor adaptor) {
  // index_cast(constant) -> constant
  unsigned resultBitwidth = 64; // Default for index integer attributes.
  if (auto intTy = dyn_cast<IntegerType>(getElementTypeOrSelf(getType())))
    resultBitwidth = intTy.getWidth();

  if (auto foldResult = constFoldCastOp<IntegerAttr, IntegerAttr>(
          adaptor.getOperands(), getType(),
          [resultBitwidth](const APInt &a, bool & /*castStatus*/) {
            return a.sextOrTrunc(resultBitwidth);
          }))
    return foldResult;

  // index_cast(index_cast(x : A) : B) : A -> x, but only when B is at least
  // as wide as A. If B is narrower, the inner cast truncates and the outer
  // cast sign-extends, so the round-trip is lossy.
  if (auto inner = getOperand().getDefiningOp<arith::IndexCastOp>()) {
    Value x = inner.getOperand();
    if (x.getType() == getType()) {
      if (getIndexCastWidth(inner.getType()) >= getIndexCastWidth(x.getType()))
        return x;
    }
  }
  return {};
}

void arith::IndexCastOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  struct WidenIndexCastOfTruncI final : OpRewritePattern<arith::IndexCastOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(arith::IndexCastOp indexCast,
                                  PatternRewriter &rewriter) const override {
      auto getWideTrunc = [](Value value) -> Value {
        if (auto trunc = value.getDefiningOp<arith::TruncIOp>();
            trunc && trunc.hasNoSignedWrap())
          return trunc.getIn();
        return {};
      };
      auto widenOperand = [&](Value value, Value wideTrunc,
                              Type wideType) -> Value {
        if (wideTrunc)
          return wideTrunc;
        return arith::ExtSIOp::create(rewriter, indexCast.getLoc(), wideType,
                                      value);
      };
      auto replaceWithWideIndexCast = [&](Value wideValue) {
        rewriter.replaceOpWithNewOp<arith::IndexCastOp>(
            indexCast, indexCast.getType(), wideValue);
      };

      if (Value wideValue = getWideTrunc(indexCast.getIn())) {
        replaceWithWideIndexCast(wideValue);
        return success();
      }

      if (auto add = indexCast.getIn().getDefiningOp<arith::AddIOp>()) {
        if (!add.hasNoSignedWrap())
          return failure();
        Value wideTruncLhs = getWideTrunc(add.getLhs());
        Value wideTruncRhs = getWideTrunc(add.getRhs());
        Value wideTrunc = wideTruncLhs ? wideTruncLhs : wideTruncRhs;
        if (!wideTrunc)
          return failure();
        Type wideType = wideTrunc.getType();
        Value wideLhs = widenOperand(add.getLhs(), wideTruncLhs, wideType);
        Value wideRhs = widenOperand(add.getRhs(), wideTruncRhs, wideType);
        Value wideAdd =
            arith::AddIOp::create(rewriter, indexCast.getLoc(), wideLhs,
                                  wideRhs, arith::IntegerOverflowFlags::nsw);
        replaceWithWideIndexCast(wideAdd);
        return success();
      }

      if (auto sub = indexCast.getIn().getDefiningOp<arith::SubIOp>()) {
        if (!sub.hasNoSignedWrap())
          return failure();
        Value wideLhs = getWideTrunc(sub.getLhs());
        if (!wideLhs)
          return failure();
        Value wideRhs = widenOperand(sub.getRhs(), getWideTrunc(sub.getRhs()),
                                     wideLhs.getType());
        Value wideSub =
            arith::SubIOp::create(rewriter, indexCast.getLoc(), wideLhs,
                                  wideRhs, arith::IntegerOverflowFlags::nsw);
        replaceWithWideIndexCast(wideSub);
        return success();
      }

      return failure();
    }
  };

  patterns.add<IndexCastOfExtSI, WidenIndexCastOfTruncI>(context);
}

//===----------------------------------------------------------------------===//
// IndexCastUIOp
//===----------------------------------------------------------------------===//

bool arith::IndexCastUIOp::areCastCompatible(TypeRange inputs,
                                             TypeRange outputs) {
  return areIndexCastCompatible(inputs, outputs);
}

OpFoldResult arith::IndexCastUIOp::fold(FoldAdaptor adaptor) {
  // index_castui(constant) -> constant
  unsigned resultBitwidth = 64; // Default for index integer attributes.
  if (auto intTy = dyn_cast<IntegerType>(getElementTypeOrSelf(getType())))
    resultBitwidth = intTy.getWidth();

  if (auto foldResult = constFoldCastOp<IntegerAttr, IntegerAttr>(
          adaptor.getOperands(), getType(),
          [resultBitwidth](const APInt &a, bool & /*castStatus*/) {
            return a.zextOrTrunc(resultBitwidth);
          }))
    return foldResult;

  // index_castui(index_castui(x : A) : B) : A -> x, but only when B is at
  // least as wide as A. If B is narrower, the inner cast truncates and the
  // outer cast zero-extends, so the round-trip is lossy.
  if (auto inner = getOperand().getDefiningOp<arith::IndexCastUIOp>()) {
    Value x = inner.getOperand();
    if (x.getType() == getType()) {
      if (getIndexCastWidth(inner.getType()) >= getIndexCastWidth(x.getType()))
        return x;
    }
  }
  return {};
}

void arith::IndexCastUIOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<IndexCastUIOfExtUI>(context);
}

//===----------------------------------------------------------------------===//
// BitcastOp
//===----------------------------------------------------------------------===//

bool arith::BitcastOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  if (!areValidCastInputsAndOutputs(inputs, outputs))
    return false;

  auto srcType = getTypeIfLikeOrMemRef<IntegerType, FloatType>(inputs.front());
  auto dstType = getTypeIfLikeOrMemRef<IntegerType, FloatType>(outputs.front());
  if (!srcType || !dstType)
    return false;

  return srcType.getIntOrFloatBitWidth() == dstType.getIntOrFloatBitWidth();
}

OpFoldResult arith::BitcastOp::fold(FoldAdaptor adaptor) {
  auto resType = getType();
  auto operand = adaptor.getIn();
  if (!operand)
    return {};

  /// Bitcast dense elements.
  if (auto denseAttr = dyn_cast_or_null<DenseElementsAttr>(operand))
    return denseAttr.bitcast(llvm::cast<ShapedType>(resType).getElementType());
  /// Other shaped types unhandled.
  if (llvm::isa<ShapedType>(resType))
    return {};

  /// Bitcast poison.
  if (matchPattern(operand, ub::m_Poison()))
    return ub::PoisonAttr::get(getContext());

  /// Bitcast integer or float to integer or float.
  if (!llvm::isa<FloatAttr, IntegerAttr>(operand))
    return {};

  APInt bits = llvm::isa<FloatAttr>(operand)
                   ? llvm::cast<FloatAttr>(operand).getValue().bitcastToAPInt()
                   : llvm::cast<IntegerAttr>(operand).getValue();
  assert(resType.getIntOrFloatBitWidth() == bits.getBitWidth() &&
         "trying to fold on broken IR: operands have incompatible types");

  if (auto resFloatType = dyn_cast<FloatType>(resType))
    return FloatAttr::get(resType,
                          APFloat(resFloatType.getFloatSemantics(), bits));
  return IntegerAttr::get(resType, bits);
}

void arith::BitcastOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                   MLIRContext *context) {
  patterns.add<BitcastOfBitcast>(context);
}

//===----------------------------------------------------------------------===//
// CmpIOp
//===----------------------------------------------------------------------===//

/// Compute `lhs` `pred` `rhs`, where `pred` is one of the known integer
/// comparison predicates.
bool mlir::arith::applyCmpPredicate(arith::CmpIPredicate predicate,
                                    const APInt &lhs, const APInt &rhs) {
  switch (predicate) {
  case arith::CmpIPredicate::eq:
    return lhs.eq(rhs);
  case arith::CmpIPredicate::ne:
    return lhs.ne(rhs);
  case arith::CmpIPredicate::slt:
    return lhs.slt(rhs);
  case arith::CmpIPredicate::sle:
    return lhs.sle(rhs);
  case arith::CmpIPredicate::sgt:
    return lhs.sgt(rhs);
  case arith::CmpIPredicate::sge:
    return lhs.sge(rhs);
  case arith::CmpIPredicate::ult:
    return lhs.ult(rhs);
  case arith::CmpIPredicate::ule:
    return lhs.ule(rhs);
  case arith::CmpIPredicate::ugt:
    return lhs.ugt(rhs);
  case arith::CmpIPredicate::uge:
    return lhs.uge(rhs);
  }
  llvm_unreachable("unknown cmpi predicate kind");
}

/// Returns true if the predicate is true for two equal operands.
static bool applyCmpPredicateToEqualOperands(arith::CmpIPredicate predicate) {
  switch (predicate) {
  case arith::CmpIPredicate::eq:
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::sge:
  case arith::CmpIPredicate::ule:
  case arith::CmpIPredicate::uge:
    return true;
  case arith::CmpIPredicate::ne:
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::ult:
  case arith::CmpIPredicate::ugt:
    return false;
  }
  llvm_unreachable("unknown cmpi predicate kind");
}

static std::optional<int64_t> getIntegerWidth(Type t) {
  if (auto intType = dyn_cast<IntegerType>(t)) {
    return intType.getWidth();
  }
  if (auto vectorIntType = dyn_cast<VectorType>(t)) {
    return llvm::cast<IntegerType>(vectorIntType.getElementType()).getWidth();
  }
  return std::nullopt;
}

OpFoldResult arith::CmpIOp::fold(FoldAdaptor adaptor) {
  // cmpi(pred, x, x)
  if (getLhs() == getRhs()) {
    auto val = applyCmpPredicateToEqualOperands(getPredicate());
    return getBoolAttribute(getType(), val);
  }

  if (matchPattern(adaptor.getRhs(), m_Zero())) {
    if (auto extOp = getLhs().getDefiningOp<ExtSIOp>()) {
      // extsi(%x : i1 -> iN) != 0  ->  %x
      std::optional<int64_t> integerWidth =
          getIntegerWidth(extOp.getOperand().getType());
      if (integerWidth && integerWidth.value() == 1 &&
          getPredicate() == arith::CmpIPredicate::ne)
        return extOp.getOperand();
    }
    if (auto extOp = getLhs().getDefiningOp<ExtUIOp>()) {
      // extui(%x : i1 -> iN) != 0  ->  %x
      std::optional<int64_t> integerWidth =
          getIntegerWidth(extOp.getOperand().getType());
      if (integerWidth && integerWidth.value() == 1 &&
          getPredicate() == arith::CmpIPredicate::ne)
        return extOp.getOperand();
    }

    // arith.cmpi ne, %val, %zero : i1 -> %val
    if (getElementTypeOrSelf(getLhs().getType()).isInteger(1) &&
        getPredicate() == arith::CmpIPredicate::ne)
      return getLhs();
  }

  if (matchPattern(adaptor.getRhs(), m_One())) {
    // arith.cmpi eq, %val, %one : i1 -> %val
    if (getElementTypeOrSelf(getLhs().getType()).isInteger(1) &&
        getPredicate() == arith::CmpIPredicate::eq)
      return getLhs();
  }

  // Move constant to the right side.
  if (adaptor.getLhs() && !adaptor.getRhs()) {
    // Do not use invertPredicate, as it will change eq to ne and vice versa.
    using Pred = CmpIPredicate;
    const std::pair<Pred, Pred> invPreds[] = {
        {Pred::slt, Pred::sgt}, {Pred::sgt, Pred::slt}, {Pred::sle, Pred::sge},
        {Pred::sge, Pred::sle}, {Pred::ult, Pred::ugt}, {Pred::ugt, Pred::ult},
        {Pred::ule, Pred::uge}, {Pred::uge, Pred::ule}, {Pred::eq, Pred::eq},
        {Pred::ne, Pred::ne},
    };
    Pred origPred = getPredicate();
    for (auto pred : invPreds) {
      if (origPred == pred.first) {
        setPredicate(pred.second);
        Value lhs = getLhs();
        Value rhs = getRhs();
        getLhsMutable().assign(rhs);
        getRhsMutable().assign(lhs);
        return getResult();
      }
    }
    llvm_unreachable("unknown cmpi predicate kind");
  }

  // We are moving constants to the right side; So if lhs is constant rhs is
  // guaranteed to be a constant.
  if (auto lhs = dyn_cast_if_present<TypedAttr>(adaptor.getLhs())) {
    return constFoldBinaryOp<IntegerAttr>(
        adaptor.getOperands(), getI1SameShape(lhs.getType()),
        [pred = getPredicate()](const APInt &lhs, const APInt &rhs) {
          return APInt(1,
                       static_cast<int64_t>(applyCmpPredicate(pred, lhs, rhs)));
        });
  }

  return {};
}

void arith::CmpIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.insert<CmpIExtSI, CmpIExtUI>(context);
}

//===----------------------------------------------------------------------===//
// CmpFOp
//===----------------------------------------------------------------------===//

/// Compute `lhs` `pred` `rhs`, where `pred` is one of the known floating point
/// comparison predicates.
bool mlir::arith::applyCmpPredicate(arith::CmpFPredicate predicate,
                                    const APFloat &lhs, const APFloat &rhs) {
  auto cmpResult = lhs.compare(rhs);
  switch (predicate) {
  case arith::CmpFPredicate::AlwaysFalse:
    return false;
  case arith::CmpFPredicate::OEQ:
    return cmpResult == APFloat::cmpEqual;
  case arith::CmpFPredicate::OGT:
    return cmpResult == APFloat::cmpGreaterThan;
  case arith::CmpFPredicate::OGE:
    return cmpResult == APFloat::cmpGreaterThan ||
           cmpResult == APFloat::cmpEqual;
  case arith::CmpFPredicate::OLT:
    return cmpResult == APFloat::cmpLessThan;
  case arith::CmpFPredicate::OLE:
    return cmpResult == APFloat::cmpLessThan || cmpResult == APFloat::cmpEqual;
  case arith::CmpFPredicate::ONE:
    return cmpResult != APFloat::cmpUnordered && cmpResult != APFloat::cmpEqual;
  case arith::CmpFPredicate::ORD:
    return cmpResult != APFloat::cmpUnordered;
  case arith::CmpFPredicate::UEQ:
    return cmpResult == APFloat::cmpUnordered || cmpResult == APFloat::cmpEqual;
  case arith::CmpFPredicate::UGT:
    return cmpResult == APFloat::cmpUnordered ||
           cmpResult == APFloat::cmpGreaterThan;
  case arith::CmpFPredicate::UGE:
    return cmpResult == APFloat::cmpUnordered ||
           cmpResult == APFloat::cmpGreaterThan ||
           cmpResult == APFloat::cmpEqual;
  case arith::CmpFPredicate::ULT:
    return cmpResult == APFloat::cmpUnordered ||
           cmpResult == APFloat::cmpLessThan;
  case arith::CmpFPredicate::ULE:
    return cmpResult == APFloat::cmpUnordered ||
           cmpResult == APFloat::cmpLessThan || cmpResult == APFloat::cmpEqual;
  case arith::CmpFPredicate::UNE:
    return cmpResult != APFloat::cmpEqual;
  case arith::CmpFPredicate::UNO:
    return cmpResult == APFloat::cmpUnordered;
  case arith::CmpFPredicate::AlwaysTrue:
    return true;
  }
  llvm_unreachable("unknown cmpf predicate kind");
}

/// Folds a comparison whose result is implied by its `nnan` and `ninf`
/// fast-math flags e.g. cmpf oeq, %x, %inf fastmath<ninf> -> false
static std::optional<bool> foldCmpFUsingFastMathFlags(CmpFPredicate predicate,
                                                      FastMathFlags fmf,
                                                      Attribute lhsAttr,
                                                      Attribute rhsAttr) {
  bool noNaNs = bitEnumContainsAll(fmf, FastMathFlags::nnan);
  bool noInfs = bitEnumContainsAll(fmf, FastMathFlags::ninf);

  // ord and uno only test whether either operand is NaN.
  if (noNaNs && predicate == CmpFPredicate::ORD)
    return true;
  if (noNaNs && predicate == CmpFPredicate::UNO)
    return false;

  if (!noInfs)
    return std::nullopt;

  // Look for a comparison against an infinity.
  APFloat inf(0.0);
  bool infIsRhs =
      matchPattern(rhsAttr, m_ConstantFloat(&inf)) && inf.isInfinity();
  if (!infIsRhs &&
      !(matchPattern(lhsAttr, m_ConstantFloat(&inf)) && inf.isInfinity()))
    return std::nullopt;

  // With ninf, the other operand is either finite or NaN.
  APFloat finite = APFloat::getZero(inf.getSemantics());
  bool finiteResult = infIsRhs ? applyCmpPredicate(predicate, finite, inf)
                               : applyCmpPredicate(predicate, inf, finite);
  if (noNaNs)
    return finiteResult;

  // Only fold if the result is the same for finite and NaN.
  APFloat nan = APFloat::getNaN(inf.getSemantics());
  if (applyCmpPredicate(predicate, nan, inf) != finiteResult)
    return std::nullopt;
  return finiteResult;
}

OpFoldResult arith::CmpFOp::fold(FoldAdaptor adaptor) {
  auto lhs = dyn_cast_if_present<FloatAttr>(adaptor.getLhs());
  auto rhs = dyn_cast_if_present<FloatAttr>(adaptor.getRhs());

  // If one operand is NaN, making them both NaN does not change the result.
  if (lhs && lhs.getValue().isNaN())
    rhs = lhs;
  if (rhs && rhs.getValue().isNaN())
    lhs = rhs;

  if (!lhs || !rhs) {
    if (std::optional<bool> val = foldCmpFUsingFastMathFlags(
            getPredicate(), getFastmath(), adaptor.getLhs(), adaptor.getRhs()))
      return getBoolAttribute(getType(), *val);
    return {};
  }

  auto val = applyCmpPredicate(getPredicate(), lhs.getValue(), rhs.getValue());
  return BoolAttr::get(getContext(), val);
}

namespace {
class CmpFIntToFPConst final : public OpRewritePattern<CmpFOp> {
public:
  using Base::Base;

  static CmpIPredicate convertToIntegerPredicate(CmpFPredicate pred,
                                                 bool isUnsigned) {
    using namespace arith;
    switch (pred) {
    case CmpFPredicate::UEQ:
    case CmpFPredicate::OEQ:
      return CmpIPredicate::eq;
    case CmpFPredicate::UGT:
    case CmpFPredicate::OGT:
      return isUnsigned ? CmpIPredicate::ugt : CmpIPredicate::sgt;
    case CmpFPredicate::UGE:
    case CmpFPredicate::OGE:
      return isUnsigned ? CmpIPredicate::uge : CmpIPredicate::sge;
    case CmpFPredicate::ULT:
    case CmpFPredicate::OLT:
      return isUnsigned ? CmpIPredicate::ult : CmpIPredicate::slt;
    case CmpFPredicate::ULE:
    case CmpFPredicate::OLE:
      return isUnsigned ? CmpIPredicate::ule : CmpIPredicate::sle;
    case CmpFPredicate::UNE:
    case CmpFPredicate::ONE:
      return CmpIPredicate::ne;
    default:
      llvm_unreachable("Unexpected predicate!");
    }
  }

  LogicalResult matchAndRewrite(CmpFOp op,
                                PatternRewriter &rewriter) const override {
    FloatAttr flt;
    if (!matchPattern(op.getRhs(), m_Constant(&flt)))
      return failure();

    const APFloat &rhs = flt.getValue();

    // Don't attempt to fold a nan.
    if (rhs.isNaN())
      return failure();

    // Get the width of the mantissa.  We don't want to hack on conversions that
    // might lose information from the integer, e.g. "i64 -> float"
    FloatType floatTy = llvm::cast<FloatType>(op.getRhs().getType());
    int mantissaWidth = floatTy.getFPMantissaWidth();
    if (mantissaWidth <= 0)
      return failure();

    bool isUnsigned;
    Value intVal;

    if (auto si = op.getLhs().getDefiningOp<SIToFPOp>()) {
      isUnsigned = false;
      intVal = si.getIn();
    } else if (auto ui = op.getLhs().getDefiningOp<UIToFPOp>()) {
      isUnsigned = true;
      intVal = ui.getIn();
    } else {
      return failure();
    }

    // Check to see that the input is converted from an integer type that is
    // small enough that preserves all bits.
    auto intTy = llvm::cast<IntegerType>(intVal.getType());
    auto intWidth = intTy.getWidth();

    // Number of bits representing values, as opposed to the sign
    auto valueBits = isUnsigned ? intWidth : (intWidth - 1);

    const llvm::fltSemantics &semantics = floatTy.getFloatSemantics();

    // Conservatively require an exact representation of integer zero. For
    // example, f8E8M0FNU converts zero to its smallest positive value.
    if (!APFloat::semanticsHasZero(semantics))
      return failure();

    // Signed inputs may be negative, which e.g. f8E5M3FNU cannot represent.
    // Do not try to convert the signed minimum below for such formats.
    if (!isUnsigned && !APFloat::semanticsHasSignedRepr(semantics))
      return failure();

    if (!APFloat::semanticsHasInf(semantics)) {
      // Overflow can produce NaN or saturate to a finite value:
      // - sitofp(1000 : i32) to f8E4M3FN is NaN, so cmpf ogt against 0.0
      //   is false, whereas cmpi sgt against integer zero would be true.
      // - uitofp(8 : i4) to f6E2M3FN saturates to 7.5. Equality against 7.5
      //   is true, but the fractional-constant logic below would fold it to
      //   false. Its four bits of precision do not prevent overflow.
      //
      // Conservatively require the enclosing 2^valueBits (and its negative
      // for signed inputs) to be representable, so rounding stays within
      // finite bounds. Equality at the exponent bound is safe.
      if (APFloat::semanticsMaxExponent(semantics) <
          static_cast<int>(valueBits))
        return failure();
    }

    // Following test does NOT adjust intWidth downwards for signed inputs,
    // because the most negative value still requires all the mantissa bits
    // to distinguish it from one less than that value.
    if ((int)intWidth > mantissaWidth) {
      // Conversion would lose accuracy. Check if loss can impact comparison.
      int exponent = ilogb(rhs);
      if (exponent == APFloat::IEK_Inf) {
        int maxExponent = ilogb(APFloat::getLargest(rhs.getSemantics()));
        if (maxExponent < static_cast<int>(valueBits)) {
          // Conversion could create infinity. For example, sitofp(65536 : i32)
          // to f16 is +inf, so equality against +inf can be true.
          return failure();
        }
      } else {
        // Note that if rhs is zero or NaN, then Exp is negative
        // and first condition is trivially false.
        if (mantissaWidth <= exponent && exponent <= (int)valueBits) {
          // Conversion could affect comparison.
          return failure();
        }
      }
    }

    // Convert to equivalent cmpi predicate
    CmpIPredicate pred;
    switch (op.getPredicate()) {
    case CmpFPredicate::AlwaysTrue:
    case CmpFPredicate::ORD:
      // Int to fp conversion doesn't create a nan (ord checks neither is a nan)
      rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/true,
                                                 /*width=*/1);
      return success();
    case CmpFPredicate::AlwaysFalse:
    case CmpFPredicate::UNO:
      // Int to fp conversion doesn't create a nan (uno checks either is a nan)
      rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/false,
                                                 /*width=*/1);
      return success();
    default:
      pred = convertToIntegerPredicate(op.getPredicate(), isUnsigned);
      break;
    }

    if (!isUnsigned) {
      // If the rhs value is > SignedMax, fold the comparison.  This handles
      // +INF and large values.
      APFloat signedMax(rhs.getSemantics());
      signedMax.convertFromAPInt(APInt::getSignedMaxValue(intWidth), true,
                                 APFloat::rmNearestTiesToEven);
      if (signedMax < rhs) { // smax < 13123.0
        if (pred == CmpIPredicate::ne || pred == CmpIPredicate::slt ||
            pred == CmpIPredicate::sle)
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/true,
                                                     /*width=*/1);
        else
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/false,
                                                     /*width=*/1);
        return success();
      }
    } else {
      // If the rhs value is > UnsignedMax, fold the comparison. This handles
      // +INF and large values.
      APFloat unsignedMax(rhs.getSemantics());
      unsignedMax.convertFromAPInt(APInt::getMaxValue(intWidth), false,
                                   APFloat::rmNearestTiesToEven);
      if (unsignedMax < rhs) { // umax < 13123.0
        if (pred == CmpIPredicate::ne || pred == CmpIPredicate::ult ||
            pred == CmpIPredicate::ule)
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/true,
                                                     /*width=*/1);
        else
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/false,
                                                     /*width=*/1);
        return success();
      }
    }

    if (!isUnsigned) {
      // See if the rhs value is < SignedMin.
      APFloat signedMin(rhs.getSemantics());
      signedMin.convertFromAPInt(APInt::getSignedMinValue(intWidth), true,
                                 APFloat::rmNearestTiesToEven);
      if (signedMin > rhs) { // smin > 12312.0
        if (pred == CmpIPredicate::ne || pred == CmpIPredicate::sgt ||
            pred == CmpIPredicate::sge)
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/true,
                                                     /*width=*/1);
        else
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/false,
                                                     /*width=*/1);
        return success();
      }
    } else {
      // See if the rhs value is < UnsignedMin.
      APFloat unsignedMin(rhs.getSemantics());
      unsignedMin.convertFromAPInt(APInt::getMinValue(intWidth), false,
                                   APFloat::rmNearestTiesToEven);
      if (unsignedMin > rhs) { // umin > 12312.0
        if (pred == CmpIPredicate::ne || pred == CmpIPredicate::ugt ||
            pred == CmpIPredicate::uge)
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/true,
                                                     /*width=*/1);
        else
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/false,
                                                     /*width=*/1);
        return success();
      }
    }

    // Okay, now we know that the FP constant fits in the range [SMIN, SMAX] or
    // [0, UMAX], but it may still be fractional.  See if it is fractional by
    // casting the FP value to the integer value and back, checking for
    // equality. Don't do this for zero, because -0.0 is not fractional.
    bool ignored;
    APSInt rhsInt(intWidth, isUnsigned);
    if (APFloat::opInvalidOp ==
        rhs.convertToInteger(rhsInt, APFloat::rmTowardZero, &ignored)) {
      // Undefined behavior invoked - the destination type can't represent
      // the input constant.
      return failure();
    }

    if (!rhs.isZero()) {
      APFloat apf(floatTy.getFloatSemantics(),
                  APInt::getZero(floatTy.getWidth()));
      apf.convertFromAPInt(rhsInt, !isUnsigned, APFloat::rmNearestTiesToEven);

      bool equal = apf == rhs;
      if (!equal) {
        // If we had a comparison against a fractional value, we have to adjust
        // the compare predicate and sometimes the value.  rhsInt is rounded
        // towards zero at this point.
        switch (pred) {
        case CmpIPredicate::ne: // (float)int != 4.4   --> true
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/true,
                                                     /*width=*/1);
          return success();
        case CmpIPredicate::eq: // (float)int == 4.4   --> false
          rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/false,
                                                     /*width=*/1);
          return success();
        case CmpIPredicate::ule:
          // (float)int <= 4.4   --> int <= 4
          // (float)int <= -4.4  --> false
          if (rhs.isNegative()) {
            rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/false,
                                                       /*width=*/1);
            return success();
          }
          break;
        case CmpIPredicate::sle:
          // (float)int <= 4.4   --> int <= 4
          // (float)int <= -4.4  --> int < -4
          if (rhs.isNegative())
            pred = CmpIPredicate::slt;
          break;
        case CmpIPredicate::ult:
          // (float)int < -4.4   --> false
          // (float)int < 4.4    --> int <= 4
          if (rhs.isNegative()) {
            rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/false,
                                                       /*width=*/1);
            return success();
          }
          pred = CmpIPredicate::ule;
          break;
        case CmpIPredicate::slt:
          // (float)int < -4.4   --> int < -4
          // (float)int < 4.4    --> int <= 4
          if (!rhs.isNegative())
            pred = CmpIPredicate::sle;
          break;
        case CmpIPredicate::ugt:
          // (float)int > 4.4    --> int > 4
          // (float)int > -4.4   --> true
          if (rhs.isNegative()) {
            rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/true,
                                                       /*width=*/1);
            return success();
          }
          break;
        case CmpIPredicate::sgt:
          // (float)int > 4.4    --> int > 4
          // (float)int > -4.4   --> int >= -4
          if (rhs.isNegative())
            pred = CmpIPredicate::sge;
          break;
        case CmpIPredicate::uge:
          // (float)int >= -4.4   --> true
          // (float)int >= 4.4    --> int > 4
          if (rhs.isNegative()) {
            rewriter.replaceOpWithNewOp<ConstantIntOp>(op, /*value=*/true,
                                                       /*width=*/1);
            return success();
          }
          pred = CmpIPredicate::ugt;
          break;
        case CmpIPredicate::sge:
          // (float)int >= -4.4   --> int >= -4
          // (float)int >= 4.4    --> int > 4
          if (!rhs.isNegative())
            pred = CmpIPredicate::sgt;
          break;
        }
      }
    }

    // Lower this FP comparison into an appropriate integer version of the
    // comparison.
    rewriter.replaceOpWithNewOp<CmpIOp>(
        op, pred, intVal,
        ConstantOp::create(rewriter, op.getLoc(), intVal.getType(),
                           rewriter.getIntegerAttr(intVal.getType(), rhsInt)));
    return success();
  }
};
} // namespace

void arith::CmpFOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.insert<CmpFIntToFPConst>(context);
}

//===----------------------------------------------------------------------===//
// SelectOp
//===----------------------------------------------------------------------===//

namespace {
//  select %arg, %c1, %c0 => extui %arg
struct SelectToExtUI : public OpRewritePattern<arith::SelectOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(arith::SelectOp op,
                                PatternRewriter &rewriter) const override {
    // Cannot extui i1 to i1, or i1 to f32
    if (!llvm::isa<IntegerType>(op.getType()) || op.getType().isInteger(1))
      return failure();

    // select %x, c1, %c0 => extui %arg
    if (matchPattern(op.getTrueValue(), m_One()) &&
        matchPattern(op.getFalseValue(), m_Zero())) {
      rewriter.replaceOpWithNewOp<arith::ExtUIOp>(op, op.getType(),
                                                  op.getCondition());
      return success();
    }

    // select %x, c0, %c1 => extui (xor %arg, true)
    if (matchPattern(op.getTrueValue(), m_Zero()) &&
        matchPattern(op.getFalseValue(), m_One())) {
      rewriter.replaceOpWithNewOp<arith::ExtUIOp>(
          op, op.getType(),
          arith::XOrIOp::create(
              rewriter, op.getLoc(), op.getCondition(),
              arith::ConstantIntOp::create(rewriter, op.getLoc(),
                                           op.getCondition().getType(), 1)));
      return success();
    }

    return failure();
  }
};
} // namespace

///   select(M, F(a0, a1, ..., a_n), F(b0, b1, ..., b_n))
///     -> F(select(M, a0, b0), select(M, a1, b1), ...) for pure and
///   elementwise F.
///
/// Correctness provement:
///
///   Let's discuss the cases ignoring poison first.
///
///   As F is elementwise, we have
///
///      F(a1, a2, ..., a_n)[p] = F(a1[p], a2[p], ..., a_n[p])
///
///   then for
///
///      L = select(M, F(a0, a1, ..., a_n), F(b0, b1, ..., b_n))
///      R = F(select(M, a0, b0), select(M, a1, b1), ....)
///
///   for any position p, we have:
///
///      if M[p] == true, then L[p] == F(a)[p] == F(a[p]) == F(select(true, a[p], b[p])) == R[p]
///      if M[p] == false, then L[p] == F(b)[p] == F(b[p]) == F(select(false, a[p], b[p])) == R[p]
///
///   And F is pure, so that we can move and reduce F.
///   So select(M, F(a0, a1, ..., a_n), F(b0, b1, ..., b_n)) is equal to
///   F(select(M, a0, b0), select(M, a1, b1), ...) ignoring poison.
///
///   Let's consider the poison value now. ArithBase.td says:
///
///       Unless otherwise stated, the operations within this dialect
///       propagate poison values, i.e., if any of its inputs are poison, then the
///       output is poison.
///
///   So most F, F(poison) = poison
///
///   Then for any position p, if a[p] is poison
///
///       if M[p] == true, L[p] == f(a[p]) == poison == F(select(true, a[p], b[p])) == R[p]
///       if M[p] == false, L[p] == f(b[p]) == F(select(false, a[p], b[p])) == R[p]
///       if M[p] == P, L[p] == poison == F(select(P, a, b)) == R[p]
///
///   Then the transformation doesn't change poison propagation.
///
///   For F which doesn't meet the assumption, this transformation may change the
///   poison propagation, but the language allows us to replace poison with a undef
///   or any value with the same type. So this is still valid transformation.
struct SelectCommonElementwiseOp : public OpRewritePattern<arith::SelectOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(arith::SelectOp op,
                                PatternRewriter &rewriter) const override {
    Operation *lhs = op.getTrueValue().getDefiningOp();
    Operation *rhs = op.getFalseValue().getDefiningOp();
    if (!lhs || !rhs || lhs == rhs)
      return failure();

    // Do not hoist a select through selects: rewriting
    // select(c, select(d, a, b), select(d, x, y)) into
    // select(d, select(c, a, x), select(c, b, y)) matches again with c and d
    // swapped, so the greedy rewriter never converges.
    if (isa<arith::SelectOp>(lhs))
      return failure();

    for (Operation *producer : {lhs, rhs}) {
      // Avoid sinking loop invariant code into the loop.
      //
      // TODO: handle the cases by introducing more CFG/Loop analysis.
      if (producer->getBlock() != op->getBlock())
        return failure();

      // `isEquivalentTo` doesn't catch all cases, so we conservatively match
      // the cases we know how to convert
      if (producer->getNumResults() != 1 || !producer->hasOneUse() ||
          producer->getNumRegions() != 0 || producer->getNumSuccessors() != 0 ||
          !producer->hasTrait<OpTrait::Elementwise>() || !isPure(producer))
        return failure();
    }

    // Check if the lhs and the rhs are the same kind of op, have the
    // same structure of inputs, types, and attributes.
    if (!OperationEquivalence::isEquivalentTo(
            lhs, rhs, OperationEquivalence::ignoreValueEquivalence, nullptr,
            OperationEquivalence::IgnoreLocations))
      return failure();

    DenseMap<std::pair<Value, Value>, Value> selected;
    SmallVector<Operation *> createdSelects;
    SmallVector<Value> operands;
    Type conditionType = op.getCondition().getType();
    for (auto [a, b] : llvm::zip(lhs->getOperands(), rhs->getOperands())) {
      // For select(c, F(a, k), F(b, k)), we should transform it into
      // F(select(c, a, b), k) instead of F(select(c, a, b), select(c, k, k))
      if (a == b) {
        operands.push_back(a);
        continue;
      }
      if (!conditionType.isSignlessInteger(1) &&
          (!isa<VectorType, TensorType>(a.getType()) ||
           cast<ShapedType>(a.getType()).clone(rewriter.getI1Type()) !=
               conditionType)) {

        for (Operation *created : llvm::reverse(createdSelects))
          rewriter.eraseOp(created);
        return failure();
      }

      // Always creating a new pair would not merging equivalent results.
      auto [it, inserted] = selected.try_emplace(std::make_pair(a, b));
      if (inserted) {
        auto select = arith::SelectOp::create(rewriter, op.getLoc(),
                                             op.getCondition(), a, b);
        it->second = select;
        createdSelects.push_back(select);
      }
      operands.push_back(it->second);
    }

    Operation *common = rewriter.clone(*lhs);
    common->setOperands(operands);
    rewriter.replaceOp(op, common->getResults());
    return success();
  }
};

void arith::SelectOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                  MLIRContext *context) {
  results.add<RedundantSelectFalse, RedundantSelectTrue, SelectNotCond,
              SelectI1ToNot, SelectCmpISgeToMaxSI, SelectCmpISgeToMinSI,
              SelectCmpISgtToMaxSI, SelectCmpISgtToMinSI, SelectCmpISleToMaxSI,
              SelectCmpISleToMinSI, SelectCmpISltToMaxSI, SelectCmpISltToMinSI,
              SelectCmpIUgeToMaxUI, SelectCmpIUgeToMinUI, SelectCmpIUgtToMaxUI,
              SelectCmpIUgtToMinUI, SelectCmpIUleToMaxUI, SelectCmpIUleToMinUI,
              SelectCmpIUltToMaxUI, SelectCmpIUltToMinUI, SelectToExtUI>(
      context);
  results.add<SelectCommonElementwiseOp>(context);
}

OpFoldResult arith::SelectOp::fold(FoldAdaptor adaptor) {
  Value trueVal = getTrueValue();
  Value falseVal = getFalseValue();
  if (trueVal == falseVal)
    return trueVal;

  Value condition = getCondition();

  // select true, %0, %1 => %0
  if (matchPattern(adaptor.getCondition(), m_One()))
    return trueVal;

  // select false, %0, %1 => %1
  if (matchPattern(adaptor.getCondition(), m_Zero()))
    return falseVal;

  // If either operand is fully poisoned, return the other.
  if (matchPattern(adaptor.getTrueValue(), ub::m_Poison()))
    return falseVal;

  if (matchPattern(adaptor.getFalseValue(), ub::m_Poison()))
    return trueVal;

  // select %x, true, false => %x
  if (getType().isSignlessInteger(1) &&
      matchPattern(adaptor.getTrueValue(), m_One()) &&
      matchPattern(adaptor.getFalseValue(), m_Zero()))
    return condition;

  if (auto cmp = condition.getDefiningOp<arith::CmpIOp>()) {
    auto pred = cmp.getPredicate();
    if (pred == arith::CmpIPredicate::eq || pred == arith::CmpIPredicate::ne) {
      auto cmpLhs = cmp.getLhs();
      auto cmpRhs = cmp.getRhs();

      // %0 = arith.cmpi eq, %arg0, %arg1
      // %1 = arith.select %0, %arg0, %arg1 => %arg1

      // %0 = arith.cmpi ne, %arg0, %arg1
      // %1 = arith.select %0, %arg0, %arg1 => %arg0

      if ((cmpLhs == trueVal && cmpRhs == falseVal) ||
          (cmpRhs == trueVal && cmpLhs == falseVal))
        return pred == arith::CmpIPredicate::ne ? trueVal : falseVal;
    }
  }

  // Constant-fold constant operands over non-splat constant condition.
  // select %cst_vec, %cst0, %cst1 => %cst2
  if (auto cond =
          dyn_cast_if_present<DenseElementsAttr>(adaptor.getCondition())) {
    // DenseElementsAttr by construction always has a static shape.
    assert(cond.getType().hasStaticShape() &&
           "DenseElementsAttr must have static shape");
    if (auto lhs =
            dyn_cast_if_present<DenseElementsAttr>(adaptor.getTrueValue())) {
      if (auto rhs =
              dyn_cast_if_present<DenseElementsAttr>(adaptor.getFalseValue())) {
        SmallVector<Attribute> results;
        results.reserve(static_cast<size_t>(cond.getNumElements()));
        auto condVals = llvm::make_range(cond.value_begin<BoolAttr>(),
                                         cond.value_end<BoolAttr>());
        auto lhsVals = llvm::make_range(lhs.value_begin<Attribute>(),
                                        lhs.value_end<Attribute>());
        auto rhsVals = llvm::make_range(rhs.value_begin<Attribute>(),
                                        rhs.value_end<Attribute>());

        for (auto [condVal, lhsVal, rhsVal] :
             llvm::zip_equal(condVals, lhsVals, rhsVals))
          results.push_back(condVal.getValue() ? lhsVal : rhsVal);

        return DenseElementsAttr::get(lhs.getType(), results);
      }
    }
  }

  return nullptr;
}

ParseResult SelectOp::parse(OpAsmParser &parser, OperationState &result) {
  Type conditionType, resultType;
  SmallVector<OpAsmParser::UnresolvedOperand, 3> operands;
  if (parser.parseOperandList(operands, /*requiredOperandCount=*/3) ||
      parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseColonType(resultType))
    return failure();

  // Check for the explicit condition type if this is a masked tensor or vector.
  if (succeeded(parser.parseOptionalComma())) {
    conditionType = resultType;
    if (parser.parseType(resultType))
      return failure();
  } else {
    conditionType = parser.getBuilder().getI1Type();
  }

  result.addTypes(resultType);
  return parser.resolveOperands(operands,
                                {conditionType, resultType, resultType},
                                parser.getNameLoc(), result.operands);
}

void arith::SelectOp::print(OpAsmPrinter &p) {
  p << " " << getOperands();
  p.printOptionalAttrDict((*this)->getDiscardableAttrDictionary().getValue());
  p << " : ";
  if (ShapedType condType = dyn_cast<ShapedType>(getCondition().getType()))
    p << condType << ", ";
  p << getType();
}

LogicalResult arith::SelectOp::verify() {
  Type conditionType = getCondition().getType();
  if (conditionType.isSignlessInteger(1))
    return success();

  // If the result type is a vector or tensor, the type can be a mask with the
  // same elements.
  Type resultType = getType();
  if (!llvm::isa<TensorType, VectorType>(resultType))
    return emitOpError() << "expected condition to be a signless i1, but got "
                         << conditionType;
  Type shapedConditionType = getI1SameShape(resultType);
  if (conditionType != shapedConditionType) {
    return emitOpError() << "expected condition type to have the same shape "
                            "as the result type, expected "
                         << shapedConditionType << ", but got "
                         << conditionType;
  }
  return success();
}
//===----------------------------------------------------------------------===//
// ShLIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::ShLIOp::fold(FoldAdaptor adaptor) {
  // TODO: shli(x, c) -> poison when c is out of range (c >= bit width). An
  // out-of-range shift amount is undefined behaviour and could fold to poison,
  // but that would make the arith dialect depend on the ub dialect to
  // materialize ub.poison; left out for now.

  // shli(x, 0) -> x
  if (matchPattern(adaptor.getRhs(), m_Zero()))
    return getLhs();
  // shli(0, x) -> 0. An out-of-range shift amount yields poison, so refining
  // it to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()))
    return getLhs();
  // Don't fold if shifting more or equal than the bit width.
  bool bounded = false;
  auto result = constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(), [&](const APInt &a, const APInt &b) {
        bounded = b.ult(b.getBitWidth());
        return a.shl(b);
      });
  return bounded ? result : Attribute();
}

//===----------------------------------------------------------------------===//
// ShRUIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::ShRUIOp::fold(FoldAdaptor adaptor) {
  // TODO: shrui(x, c) -> poison when c is out of range (c >= bit width). An
  // out-of-range shift amount is undefined behaviour and could fold to poison,
  // but that would make the arith dialect depend on the ub dialect to
  // materialize ub.poison; left out for now.

  // shrui(x, 0) -> x
  if (matchPattern(adaptor.getRhs(), m_Zero()))
    return getLhs();
  // shrui(0, x) -> 0. An out-of-range shift amount yields poison, so refining
  // it to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()))
    return getLhs();
  // shrui(x, x) -> 0. For any in-range shift amount v < bitwidth, v >> v == 0
  // (v < 2^v); out-of-range amounts yield poison, so 0 is a valid refinement.
  if (getLhs() == getRhs())
    return getIntegerAttrOfType(getType(), 0);
  // Don't fold if shifting more or equal than the bit width.
  bool bounded = false;
  auto result = constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(), [&](const APInt &a, const APInt &b) {
        bounded = b.ult(b.getBitWidth());
        return a.lshr(b);
      });
  return bounded ? result : Attribute();
}

//===----------------------------------------------------------------------===//
// ShRSIOp
//===----------------------------------------------------------------------===//

OpFoldResult arith::ShRSIOp::fold(FoldAdaptor adaptor) {
  // TODO: shrsi(x, c) -> poison when c is out of range (c >= bit width). An
  // out-of-range shift amount is undefined behaviour and could fold to poison,
  // but that would make the arith dialect depend on the ub dialect to
  // materialize ub.poison; left out for now.

  // shrsi(x, 0) -> x
  if (matchPattern(adaptor.getRhs(), m_Zero()))
    return getLhs();
  // shrsi(0, x) -> 0. An out-of-range shift amount yields poison, so refining
  // it to 0 is valid.
  if (matchPattern(adaptor.getLhs(), m_Zero()))
    return getLhs();
  // shrsi(x, x) -> 0. For any in-range shift amount v < bitwidth, v is a small
  // non-negative value and v >> v == 0; out-of-range amounts yield poison.
  if (getLhs() == getRhs())
    return getIntegerAttrOfType(getType(), 0);
  // shrsi(-1, x) -> -1. Arithmetic shift of all-ones is all-ones for any
  // in-range amount; out-of-range amounts yield poison.
  if (APInt val;
      matchPattern(adaptor.getLhs(), m_ConstantInt(&val)) && val.isAllOnes())
    return getLhs();
  // Don't fold if shifting more or equal than the bit width.
  bool bounded = false;
  auto result = constFoldBinaryOp<IntegerAttr>(
      adaptor.getOperands(), [&](const APInt &a, const APInt &b) {
        bounded = b.ult(b.getBitWidth());
        return a.ashr(b);
      });
  return bounded ? result : Attribute();
}

//===----------------------------------------------------------------------===//
// Atomic Enum
//===----------------------------------------------------------------------===//

/// Returns the float min/max reduction identity representable in `semantics`.
static APFloat getMinMaxReductionIdentity(const llvm::fltSemantics &semantics,
                                          bool isMax, bool ignoresNaN,
                                          bool useOnlyFiniteValue) {
  bool isSigned = APFloat::semanticsHasSignedRepr(semantics);
  // NaN is the identity of the kinds that ignore NaN operands.
  if (ignoresNaN && !useOnlyFiniteValue && APFloat::semanticsHasNaN(semantics))
    return APFloat::getNaN(semantics, /*Negative=*/isMax && isSigned);
  bool useInf = !useOnlyFiniteValue && APFloat::semanticsHasInf(semantics);
  if (!isMax)
    return useInf ? APFloat::getInf(semantics) : APFloat::getLargest(semantics);
  // The lowest value of an unsigned format is zero or its smallest value.
  if (!isSigned)
    return APFloat::semanticsHasZero(semantics)
               ? APFloat::getZero(semantics)
               : APFloat::getSmallest(semantics);
  return useInf ? APFloat::getInf(semantics, /*Negative=*/true)
                : APFloat::getLargest(semantics, /*Negative=*/true);
}

/// Returns the identity value attribute associated with an AtomicRMWKind op.
TypedAttr mlir::arith::getIdentityValueAttr(AtomicRMWKind kind, Type resultType,
                                            OpBuilder &builder, Location loc,
                                            bool useOnlyFiniteValue) {
  switch (kind) {
  case AtomicRMWKind::maximumf:
  case AtomicRMWKind::maxnumf:
  case AtomicRMWKind::minimumf:
  case AtomicRMWKind::minnumf: {
    const llvm::fltSemantics &semantics =
        llvm::cast<FloatType>(resultType).getFloatSemantics();
    bool isMax =
        kind == AtomicRMWKind::maximumf || kind == AtomicRMWKind::maxnumf;
    bool ignoresNaN =
        kind == AtomicRMWKind::maxnumf || kind == AtomicRMWKind::minnumf;
    return builder.getFloatAttr(
        resultType, getMinMaxReductionIdentity(semantics, isMax, ignoresNaN,
                                               useOnlyFiniteValue));
  }
  case AtomicRMWKind::addf:
  case AtomicRMWKind::addi:
  case AtomicRMWKind::maxu:
  case AtomicRMWKind::ori:
  case AtomicRMWKind::xori:
    return builder.getZeroAttr(resultType);
  case AtomicRMWKind::andi:
    return builder.getIntegerAttr(
        resultType,
        APInt::getAllOnes(llvm::cast<IntegerType>(resultType).getWidth()));
  case AtomicRMWKind::maxs:
    return builder.getIntegerAttr(
        resultType, APInt::getSignedMinValue(
                        llvm::cast<IntegerType>(resultType).getWidth()));
  case AtomicRMWKind::mins:
    return builder.getIntegerAttr(
        resultType, APInt::getSignedMaxValue(
                        llvm::cast<IntegerType>(resultType).getWidth()));
  case AtomicRMWKind::minu:
    return builder.getIntegerAttr(
        resultType,
        APInt::getMaxValue(llvm::cast<IntegerType>(resultType).getWidth()));
  case AtomicRMWKind::muli:
    return builder.getIntegerAttr(resultType, 1);
  case AtomicRMWKind::mulf:
    return builder.getFloatAttr(resultType, 1);
  // `assign` is not a reduction and has no identity element.
  case AtomicRMWKind::assign:
    break;
  }
  (void)emitOptionalError(loc, "Reduction operation type not supported");
  return nullptr;
}

/// Returns the identity numeric value of the given op.
std::optional<TypedAttr> mlir::arith::getNeutralElement(Operation *op) {
  std::optional<AtomicRMWKind> maybeKind =
      llvm::TypeSwitch<Operation *, std::optional<AtomicRMWKind>>(op)
          // Floating-point operations.
          .Case([](arith::AddFOp op) { return AtomicRMWKind::addf; })
          .Case([](arith::MulFOp op) { return AtomicRMWKind::mulf; })
          .Case([](arith::MaximumFOp op) { return AtomicRMWKind::maximumf; })
          .Case([](arith::MinimumFOp op) { return AtomicRMWKind::minimumf; })
          .Case([](arith::MaxNumFOp op) { return AtomicRMWKind::maxnumf; })
          .Case([](arith::MinNumFOp op) { return AtomicRMWKind::minnumf; })
          // Integer operations.
          .Case([](arith::AddIOp op) { return AtomicRMWKind::addi; })
          .Case([](arith::OrIOp op) { return AtomicRMWKind::ori; })
          .Case([](arith::XOrIOp op) { return AtomicRMWKind::xori; })
          .Case([](arith::AndIOp op) { return AtomicRMWKind::andi; })
          .Case([](arith::MaxUIOp op) { return AtomicRMWKind::maxu; })
          .Case([](arith::MinUIOp op) { return AtomicRMWKind::minu; })
          .Case([](arith::MaxSIOp op) { return AtomicRMWKind::maxs; })
          .Case([](arith::MinSIOp op) { return AtomicRMWKind::mins; })
          .Case([](arith::MulIOp op) { return AtomicRMWKind::muli; })
          .Default(std::nullopt);
  if (!maybeKind) {
    return std::nullopt;
  }

  bool useOnlyFiniteValue = false;
  auto fmfOpInterface = dyn_cast<ArithFastMathInterface>(op);
  if (fmfOpInterface) {
    arith::FastMathFlagsAttr fmfAttr = fmfOpInterface.getFastMathFlagsAttr();
    useOnlyFiniteValue =
        bitEnumContainsAny(fmfAttr.getValue(), arith::FastMathFlags::ninf);
    if (*maybeKind == AtomicRMWKind::maxnumf ||
        *maybeKind == AtomicRMWKind::minnumf) {
      if (bitEnumContainsAny(fmfAttr.getValue(), arith::FastMathFlags::nnan)) {
        *maybeKind = *maybeKind == AtomicRMWKind::maxnumf
                         ? AtomicRMWKind::maximumf
                         : AtomicRMWKind::minimumf;
      } else {
        useOnlyFiniteValue = false;
      }
    }
  }

  // Builder only used as helper for attribute creation.
  OpBuilder b(op->getContext());
  Type resultType = op->getResult(0).getType();

  return getIdentityValueAttr(*maybeKind, resultType, b, op->getLoc(),
                              useOnlyFiniteValue);
}

/// Returns the identity value associated with an AtomicRMWKind op.
Value mlir::arith::getIdentityValue(AtomicRMWKind op, Type resultType,
                                    OpBuilder &builder, Location loc,
                                    bool useOnlyFiniteValue) {
  if (auto attr = getIdentityValueAttr(op, resultType, builder, loc,
                                       useOnlyFiniteValue))
    return arith::ConstantOp::create(builder, loc, attr);
  return {};
}

/// Return the value obtained by applying the reduction operation kind
/// associated with a binary AtomicRMWKind op to `lhs` and `rhs`.
Value mlir::arith::getReductionOp(AtomicRMWKind op, OpBuilder &builder,
                                  Location loc, Value lhs, Value rhs) {
  switch (op) {
  case AtomicRMWKind::addf:
    return arith::AddFOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::addi:
    return arith::AddIOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::mulf:
    return arith::MulFOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::muli:
    return arith::MulIOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::maximumf:
    return arith::MaximumFOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::minimumf:
    return arith::MinimumFOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::maxnumf:
    return arith::MaxNumFOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::minnumf:
    return arith::MinNumFOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::maxs:
    return arith::MaxSIOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::mins:
    return arith::MinSIOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::maxu:
    return arith::MaxUIOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::minu:
    return arith::MinUIOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::ori:
    return arith::OrIOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::andi:
    return arith::AndIOp::create(builder, loc, lhs, rhs);
  case AtomicRMWKind::xori:
    return arith::XOrIOp::create(builder, loc, lhs, rhs);
  // `assign` is not a reduction and has no corresponding binary operation.
  case AtomicRMWKind::assign:
    break;
  }
  (void)emitOptionalError(loc, "Reduction operation type not supported");
  return nullptr;
}

//===----------------------------------------------------------------------===//
// TableGen'd op method definitions
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "mlir/Dialect/Arith/IR/ArithOps.cpp.inc"

//===----------------------------------------------------------------------===//
// TableGen'd enum attribute definitions
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/ArithOpsEnums.cpp.inc"
