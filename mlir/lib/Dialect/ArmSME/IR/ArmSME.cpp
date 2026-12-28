//===- ArmSMEDialect.cpp - MLIR ArmSME dialect implementation -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the ArmSME dialect and its operations.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/ArmSME/IR/ArmSME.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

using namespace mlir;
using namespace mlir::arm_sme;

namespace mlir::arm_sme::detail {
LogicalResult verifyArmSMETileOpInterface(Operation *op) {
  return verifyOperationHasValidTileId(op);
}
} // namespace mlir::arm_sme::detail

//===----------------------------------------------------------------------===//
// Tablegen Definitions
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/ArmSME/IR/ArmSMEDialect.cpp.inc"

#include "mlir/Dialect/ArmSME/IR/ArmSMEEnums.cpp.inc"

#include "mlir/Dialect/ArmSME/IR/ArmSMEOpInterfaces.cpp.inc"

#define GET_OP_CLASSES
#include "mlir/Dialect/ArmSME/IR/ArmSMEOps.cpp.inc"

#define GET_OP_CLASSES
#include "mlir/Dialect/ArmSME/IR/ArmSMEIntrinsicOps.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "mlir/Dialect/ArmSME/IR/ArmSMETypes.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "mlir/Dialect/ArmSME/IR/ArmSMEAttrDefs.cpp.inc"

//===----------------------------------------------------------------------===//
// TileLoadOp / TileStoreOp
//===----------------------------------------------------------------------===//

// The slice of memory loaded/stored by tile_load/tile_store is read/written
// one contiguous row (tile slice) at a time, along the memref's most minor
// dimension, so that dimension must have unit stride.
LogicalResult TileLoadOp::verify() {
  if (!getMemRefType().isLastDimUnitStride())
    return emitOpError("most minor dimension of memref must have unit stride");
  return success();
}

LogicalResult TileStoreOp::verify() {
  if (!getMemRefType().isLastDimUnitStride())
    return emitOpError("most minor dimension of memref must have unit stride");
  return success();
}

//===----------------------------------------------------------------------===//
// Intrinsic load/store predicate verification
//===----------------------------------------------------------------------===//

namespace {
/// Returns the expected number of predicate lanes per vscale for the given
/// intrinsic mnemonic. The mnemonic is in the form "ld1b.horiz", "st1w.vert",
/// etc. The size character (b/h/w/d/q) determines the lane count.
unsigned getExpectedPredicateLanes(StringRef name) {
  // The operation name is "intr.ld1b.horiz" or "intr.st1w.vert", etc.
  // Find the size character after "ld1" or "st1" in the name.
  if (name.contains("ld1") || name.contains("st1")) {
    // Find the position of "ld1" or "st1" in the name.
    size_t pos = name.find("ld1");
    if (pos == StringRef::npos)
      pos = name.find("st1");
    // The size character is right after "ld1" or "st1" (at pos + 3).
    if (pos != StringRef::npos && pos + 3 < name.size()) {
      char sizeChar = name[pos + 3];
      switch (sizeChar) {
      case 'b':
        return 16;
      case 'h':
        return 8;
      case 'w':
        return 4;
      case 'd':
        return 2;
      case 'q':
        return 1;
      }
    }
  }
  return 0; // Unknown operation.
}

/// Verifies that the predicate operand of an intr load/store op has the
/// correct number of lanes per vscale for the operation's access size.
LogicalResult verifyIntrLoadStoreOp(Operation *op, Value predicate) {
  auto vecTy = predicate.getType().dyn_cast<VectorType>();
  if (!vecTy)
    return success(); // SVEPredicate type constraint already handles non-vector.
  int64_t baseSize = vecTy.getShape()[0];
  unsigned expected = getExpectedPredicateLanes(op->getName().getStringRef());
  if (expected == 0)
    return success(); // Unknown operation, skip verification.
  // For scalable vectors, the shape stores the base size (the vscale factor
  // is implicit). The base size must match the expected lane count.
  if (baseSize != static_cast<int64_t>(expected))
    return op->emitOpError("predicate must have ")
           << expected << " lanes per vscale for this operation, got "
           << baseSize;
  return success();
}
} // namespace

// IntrLoadOp verifier.
LogicalResult LLVM_aarch64_sme_ld1b_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_ld1h_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_ld1w_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_ld1d_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_ld1q_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_ld1b_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_ld1h_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_ld1w_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_ld1d_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_ld1q_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}

// IntrStoreOp verifier.
LogicalResult LLVM_aarch64_sme_st1b_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_st1h_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_st1w_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_st1d_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_st1q_horizOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_st1b_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_st1h_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_st1w_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_st1d_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
LogicalResult LLVM_aarch64_sme_st1q_vertOp::verify() {
  return verifyIntrLoadStoreOp(*this, getPredicate());
}
