//===- ArmSVEDialect.cpp - MLIR ArmSVE dialect implementation -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the ArmSVE dialect and its operations.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/ArmSVE/IR/ArmSVEDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
using namespace mlir::arm_sve;

//===----------------------------------------------------------------------===//
// ScalableVector versions of general helpers for comparison ops
//===----------------------------------------------------------------------===//

/// Return the scalable vector of the same shape and containing i1.
static Type getI1SameShape(Type type) {
  auto i1Type = IntegerType::get(type.getContext(), 1);
  if (auto sVectorType = llvm::dyn_cast<VectorType>(type))
    return VectorType::get(sVectorType.getShape(), i1Type,
                           sVectorType.getScalableDims());
  return nullptr;
}

//===----------------------------------------------------------------------===//
// ScalableVector versions of general helpers for dot product ops
//===----------------------------------------------------------------------===//

/// Return the source vector type for the SDOT/UDOT accumulator type `type`,
/// or null if `type` is not a supported accumulator type. The only supported
/// pairings are vector<[4]xi32> with vector<[16]xi8> sources and
/// vector<[2]xi64> with vector<[8]xi16> sources.
static Type getDotProductSourceType(Type type) {
  auto vectorType = llvm::dyn_cast<VectorType>(type);
  if (!vectorType || vectorType.getRank() != 1 || !vectorType.isScalable())
    return nullptr;
  auto elementType = llvm::dyn_cast<IntegerType>(vectorType.getElementType());
  if (!elementType)
    return nullptr;
  int64_t numElements = vectorType.getNumElements();
  unsigned width = elementType.getWidth();
  if (!((numElements == 4 && width == 32) ||
        (numElements == 2 && width == 64)))
    return nullptr;
  return VectorType::get(4 * numElements,
                         IntegerType::get(type.getContext(), width / 4),
                         /*scalable=*/true);
}

//===----------------------------------------------------------------------===//
// Tablegen Definitions
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/ArmSVE/IR/ArmSVEDialect.cpp.inc"

#define GET_OP_CLASSES
#include "mlir/Dialect/ArmSVE/IR/ArmSVE.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "mlir/Dialect/ArmSVE/IR/ArmSVETypes.cpp.inc"
