//===- LLVMArithOps.cpp - LLVM dialect arithmetic ops ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the ops of op partition `Arith` of the LLVM dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/LLVMIR/LLVMArithOps.h"

#include "IR/LLVMOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConstantOps.h"
#include "mlir/Dialect/LLVMIR/LLVMMemoryOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/STLExtras.h"

#include <optional>

using namespace mlir;
using namespace mlir::LLVM;

/// Returns a boolean type that has the same shape as `type`. It supports both
/// fixed size vectors as well as scalable vectors.
Type mlir::LLVM::getI1SameShape(Type type) {
  Type i1Type = IntegerType::get(type.getContext(), 1);
  if (LLVM::isCompatibleVectorType(type))
    return LLVM::getVectorType(i1Type, LLVM::getVectorNumElements(type));
  return i1Type;
}

//===----------------------------------------------------------------------===//
// Printing, parsing, folding and builder for LLVM::CmpOp.
//===----------------------------------------------------------------------===//

template <typename PredicateAttr, typename Predicate>
static ParseResult parseCmpPredicateImpl(
    OpAsmParser &parser, PredicateAttr &predicate,
    function_ref<std::optional<Predicate>(StringRef)> symbolize) {
  std::string spelling;
  SMLoc loc = parser.getCurrentLocation();
  if (parser.parseString(&spelling))
    return failure();
  std::optional<Predicate> value = symbolize(spelling);
  if (!value)
    return parser.emitError(loc)
           << "'" << spelling
           << "' is an incorrect value of the 'predicate' attribute";
  predicate = PredicateAttr::get(parser.getContext(), *value);
  return success();
}

ParseResult mlir::LLVM::parseCmpPredicate(OpAsmParser &parser,
                                          ICmpPredicateAttr &predicate) {
  return parseCmpPredicateImpl<ICmpPredicateAttr, ICmpPredicate>(
      parser, predicate,
      [](StringRef spelling) { return symbolizeICmpPredicate(spelling); });
}

ParseResult mlir::LLVM::parseCmpPredicate(OpAsmParser &parser,
                                          FCmpPredicateAttr &predicate) {
  return parseCmpPredicateImpl<FCmpPredicateAttr, FCmpPredicate>(
      parser, predicate,
      [](StringRef spelling) { return symbolizeFCmpPredicate(spelling); });
}

void mlir::LLVM::printCmpPredicate(OpAsmPrinter &printer, Operation *,
                                   ICmpPredicateAttr predicate) {
  printer << '"' << stringifyICmpPredicate(predicate.getValue()) << '"';
}

void mlir::LLVM::printCmpPredicate(OpAsmPrinter &printer, Operation *,
                                   FCmpPredicateAttr predicate) {
  printer << '"' << stringifyFCmpPredicate(predicate.getValue()) << '"';
}

/// Returns a scalar or vector boolean attribute of the given type.
static Attribute getBoolAttribute(Type type, MLIRContext *ctx, bool value) {
  auto boolAttr = BoolAttr::get(ctx, value);
  ShapedType shapedType = dyn_cast<ShapedType>(type);
  if (!shapedType)
    return boolAttr;
  return DenseElementsAttr::get(shapedType, boolAttr);
}

//===----------------------------------------------------------------------===//
// AddOp
//===----------------------------------------------------------------------===//
OpFoldResult LLVM::AddOp::fold(FoldAdaptor adaptor) {
  // x + (y - x) = y
  Value y;
  if (matchPattern(getRhs(), m_Op<LLVM::SubOp>(matchers::m_Any(&y),
                                               matchers::m_Val(getLhs()))))
    return y;

  // (y - x) + x = y
  if (matchPattern(getLhs(), m_Op<LLVM::SubOp>(matchers::m_Any(&y),
                                               matchers::m_Val(getRhs()))))
    return y;

  return {};
}

//===----------------------------------------------------------------------===//
// SubOp
//===----------------------------------------------------------------------===//
OpFoldResult LLVM::SubOp::fold(FoldAdaptor adaptor) {
  // (x + y) - y = x
  Value x;
  if (matchPattern(getLhs(), m_Op<LLVM::AddOp>(matchers::m_Any(&x),
                                               matchers::m_Val(getRhs()))))
    return x;

  // (y + x) - y = x
  if (matchPattern(getLhs(), m_Op<LLVM::AddOp>(matchers::m_Val(getRhs()),
                                               matchers::m_Any(&x))))
    return x;

  return {};
}

OpFoldResult ICmpOp::fold(FoldAdaptor adaptor) {
  if (getPredicate() != ICmpPredicate::eq &&
      getPredicate() != ICmpPredicate::ne)
    return {};

  // cmpi(eq/ne, x, x) -> true/false
  if (getLhs() == getRhs())
    return getBoolAttribute(getType(), getContext(),
                            getPredicate() == ICmpPredicate::eq);

  // cmpi(eq/ne, alloca, null) -> false/true
  if (getLhs().getDefiningOp<AllocaOp>() && getRhs().getDefiningOp<ZeroOp>())
    return getBoolAttribute(getType(), getContext(),
                            getPredicate() == ICmpPredicate::ne);

  // cmpi(eq/ne, null, alloca) -> cmpi(eq/ne, alloca, null)
  if (getLhs().getDefiningOp<ZeroOp>() && getRhs().getDefiningOp<AllocaOp>()) {
    Value lhs = getLhs();
    Value rhs = getRhs();
    getLhsMutable().assign(rhs);
    getRhsMutable().assign(lhs);
    return getResult();
  }

  return {};
}

//===----------------------------------------------------------------------===//
// ShlOp
//===----------------------------------------------------------------------===//

OpFoldResult LLVM::ShlOp::fold(FoldAdaptor adaptor) {
  auto rhs = dyn_cast_or_null<IntegerAttr>(adaptor.getRhs());
  if (!rhs)
    return {};

  if (rhs.getValue().uge(getLhs().getType().getIntOrFloatBitWidth()))
    return LLVM::PoisonAttr::get(getContext());

  auto lhs = dyn_cast_or_null<IntegerAttr>(adaptor.getLhs());
  if (!lhs)
    return {};

  return IntegerAttr::get(getType(), lhs.getValue().shl(rhs.getValue()));
}

//===----------------------------------------------------------------------===//
// Bitwise identity folding helpers
//===----------------------------------------------------------------------===//

/// Returns true if `attr` is an integer constant (or splat) equal to zero.
static bool isZeroConstant(Attribute attr) {
  return attr && matchPattern(attr, m_Zero());
}

/// Returns true if `attr` is an integer constant (or splat) with all bits set.
static bool isAllOnesConstant(Attribute attr) {
  APInt value;
  return attr && matchPattern(attr, m_ConstantInt(&value)) && value.isAllOnes();
}

//===----------------------------------------------------------------------===//
// AndOp
//===----------------------------------------------------------------------===//

// AndOp, OrOp and XOrOp are Commutative, so constant operands are moved to the
// right-hand side before fold() runs. The folds below only check the RHS.

OpFoldResult LLVM::AndOp::fold(FoldAdaptor adaptor) {
  // and(x, 0) -> 0
  if (isZeroConstant(adaptor.getRhs()))
    return getRhs();

  // and(x, -1) -> x
  if (isAllOnesConstant(adaptor.getRhs()))
    return getLhs();

  return {};
}

//===----------------------------------------------------------------------===//
// OrOp
//===----------------------------------------------------------------------===//

OpFoldResult LLVM::OrOp::fold(FoldAdaptor adaptor) {
  auto lhs = dyn_cast_or_null<IntegerAttr>(adaptor.getLhs());
  auto rhs = dyn_cast_or_null<IntegerAttr>(adaptor.getRhs());
  if (lhs && rhs)
    return IntegerAttr::get(getType(), lhs.getValue() | rhs.getValue());

  // or(x, 0) -> x
  if (isZeroConstant(adaptor.getRhs()))
    return getLhs();

  // or(x, -1) -> -1
  // With the `disjoint` flag, a non-zero `x` makes the result poison, so
  // returning -1 is still a valid refinement.
  if (isAllOnesConstant(adaptor.getRhs()))
    return getRhs();

  return {};
}

//===----------------------------------------------------------------------===//
// XOrOp
//===----------------------------------------------------------------------===//

OpFoldResult LLVM::XOrOp::fold(FoldAdaptor adaptor) {
  // xor(x, 0) -> x
  if (isZeroConstant(adaptor.getRhs()))
    return getLhs();

  return {};
}

//===----------------------------------------------------------------------===//
// UDivOp
//===----------------------------------------------------------------------===//
Speculation::Speculatability UDivOp::getSpeculatability() {
  // X / 0 => UB
  Value divisor = getRhs();
  if (matchPattern(divisor, m_IntRangeWithoutZeroU()))
    return Speculation::Speculatable;

  return Speculation::NotSpeculatable;
}

//===----------------------------------------------------------------------===//
// SDivOp
//===----------------------------------------------------------------------===//
/// Shared by signed division and remainder. Both are undefined for a zero
/// divisor and for INT_MIN / -1.
static Speculation::Speculatability getSignedDivSpeculatability(Value dividend,
                                                                Value divisor) {
  // X / 0 => UB
  if (!matchPattern(divisor, m_IntRangeWithoutZeroS()))
    return Speculation::NotSpeculatable;

  // The divisor can never be -1, so INT_MIN / -1 cannot happen.
  if (matchPattern(divisor, m_IntRangeWithoutNegOneS()))
    return Speculation::Speculatable;

  // The divisor may be -1: safe only if the dividend is a known constant that
  // is not INT_MIN.
  APInt lhs;
  if (matchPattern(dividend, m_ConstantInt(&lhs)) && !lhs.isMinSignedValue())
    return Speculation::Speculatable;

  return Speculation::NotSpeculatable;
}

Speculation::Speculatability SDivOp::getSpeculatability() {
  return getSignedDivSpeculatability(getLhs(), getRhs());
}

//===----------------------------------------------------------------------===//
// URemOp
//===----------------------------------------------------------------------===//

Speculation::Speculatability URemOp::getSpeculatability() {
  // urem(x, 0) => UB
  Value divisor = getRhs();
  if (matchPattern(divisor, m_IntRangeWithoutZeroU()))
    return Speculation::Speculatable;

  return Speculation::NotSpeculatable;
}

//===----------------------------------------------------------------------===//
// SRemOp
//===----------------------------------------------------------------------===//

Speculation::Speculatability SRemOp::getSpeculatability() {
  return getSignedDivSpeculatability(getLhs(), getRhs());
}

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/LLVMArithOps.cpp.inc"
