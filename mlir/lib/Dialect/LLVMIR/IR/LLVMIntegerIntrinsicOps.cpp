//===- LLVMIntegerIntrinsicOps.cpp - LLVM dialect integer intrinsics ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the ops of op partition `IntegerIntrinsic` of the LLVM
// dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/LLVMIR/LLVMIntegerIntrinsicOps.h"

#include "IR/LLVMOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;
using namespace mlir::LLVM;

//===----------------------------------------------------------------------===//
// Saturating arithmetic intrinsics.
//===----------------------------------------------------------------------===//

/// Fold `sat(x + 0)` and `sat(0 + x)` to `x`.
static OpFoldResult foldSaturatingAdd(Value lhs, Attribute lhsAttr, Value rhs,
                                      Attribute rhsAttr) {
  if (matchPattern(rhsAttr, m_Zero()))
    return lhs;
  if (matchPattern(lhsAttr, m_Zero()))
    return rhs;
  return {};
}

/// Fold `sat(x - 0)` to `x`.
static OpFoldResult foldSaturatingSub(Value lhs, Attribute rhsAttr) {
  if (matchPattern(rhsAttr, m_Zero()))
    return lhs;
  return {};
}

OpFoldResult LLVM::SAddSat::fold(FoldAdaptor adaptor) {
  return foldSaturatingAdd(getA(), adaptor.getA(), getB(), adaptor.getB());
}

OpFoldResult LLVM::UAddSat::fold(FoldAdaptor adaptor) {
  return foldSaturatingAdd(getA(), adaptor.getA(), getB(), adaptor.getB());
}

OpFoldResult LLVM::SSubSat::fold(FoldAdaptor adaptor) {
  return foldSaturatingSub(getA(), adaptor.getB());
}

OpFoldResult LLVM::USubSat::fold(FoldAdaptor adaptor) {
  return foldSaturatingSub(getA(), adaptor.getB());
}

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/LLVMIntegerIntrinsicOps.cpp.inc"
