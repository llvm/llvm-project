//===- X86TransformOps.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/X86/TransformOps/X86TransformOps.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/X86/Transforms.h"
#include "mlir/Dialect/X86/X86Dialect.h"

#include "mlir/IR/RegionKindInterface.h"

using namespace mlir;
using namespace mlir::x86;
using namespace mlir::transform;

void mlir::transform::ApplyVectorContractToFMAPatternsOp::populatePatterns(
    RewritePatternSet &patterns) {
  x86::populateVectorContractToFMAPatterns(patterns);
}

void mlir::transform::ApplyVectorContractToPackedTypeDotProductPatternsOp::
    populatePatterns(RewritePatternSet &patterns) {
  x86::populateVectorContractToPackedTypeDotProductPatterns(patterns);
}

void mlir::transform::ApplyVectorContract16BitFPToFMAPatternsOp::
    populatePatterns(RewritePatternSet &patterns) {
  x86::populateVectorContract16BitFPToFMAPatterns(patterns, getFallback());
}

void mlir::transform::ApplySinkVectorProducerOpsPatternsOp::populatePatterns(
    RewritePatternSet &patterns) {
  x86::populateSinkVectorProducerOpsPatterns(patterns);
}

void mlir::transform::ApplyShuffleVectorFMAOpsPatternsOp::populatePatterns(
    RewritePatternSet &patterns) {
  x86::populateShuffleVectorFMAOpsPatterns(patterns);
}

void mlir::transform::ApplyVectorContractToAMXDotProductPatternsOp::
    populatePatterns(RewritePatternSet &patterns) {
  x86::populateVectorContractToAMXDotProductPatterns(patterns);
}

void mlir::transform::ApplyMoveAccumulatorForContractLoopPatternsOp::
    populatePatterns(RewritePatternSet &patterns) {
  x86::populateMoveAccumulatorForContractLoopPatterns(patterns);
}

void mlir::transform::ApplyPrepareVectorContractLoopsPatternsOp::
    populatePatterns(RewritePatternSet &patterns) {
  x86::populatePrepareVectorContractLoopsPatterns(patterns);
}

void mlir::transform::ApplyVectorContractMultiLevelUnrollForAMXPatternsOp::
    populatePatterns(RewritePatternSet &patterns) {
  x86::populateVectorContractMultiLevelUnrollForAMXPatterns(patterns);
}

void mlir::transform::ApplyMathRsqrtApproximationPatternsOp::populatePatterns(
    RewritePatternSet &patterns) {
  x86::populateMathRsqrtApproximationPatterns(patterns);
}

void mlir::transform::ApplyVectorContractToACEOuterProductPatternsOp::
    populatePatterns(RewritePatternSet &patterns) {
  x86::populateVectorContractToACEOuterProductPatterns(patterns);
}

//===----------------------------------------------------------------------===//
// Transform op registration
//===----------------------------------------------------------------------===//

namespace {
class X86TransformDialectExtension
    : public transform::TransformDialectExtension<
          X86TransformDialectExtension> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(X86TransformDialectExtension)

  X86TransformDialectExtension() {
    declareGeneratedDialect<affine::AffineDialect>();
    declareGeneratedDialect<arith::ArithDialect>();
    declareGeneratedDialect<math::MathDialect>();
    declareGeneratedDialect<memref::MemRefDialect>();
    declareGeneratedDialect<vector::VectorDialect>();
    declareGeneratedDialect<x86::X86Dialect>();
    declareGeneratedDialect<LLVM::LLVMDialect>();
    registerTransformOps<
#define GET_OP_LIST
#include "mlir/Dialect/X86/TransformOps/X86TransformOps.cpp.inc"
        >();
  }
};
} // namespace

#define GET_OP_CLASSES
#include "mlir/Dialect/X86/TransformOps/X86TransformOps.cpp.inc"

void mlir::x86::registerTransformDialectExtension(DialectRegistry &registry) {
  registry.addExtensions<X86TransformDialectExtension>();
}
