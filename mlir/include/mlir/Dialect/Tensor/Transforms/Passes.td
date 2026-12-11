//===-- Passes.td - pass definition file -------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_TENSOR_TRANSFORMS_PASSES
#define MLIR_DIALECT_TENSOR_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

class TensorPass<string passArg, string operation = "">
    : Pass<passArg, operation> {
  let cppNamespace = "::mlir::tensor";
}

def FoldTensorSubsetOpsPass : TensorPass<"fold-tensor-subset-ops"> {
  let summary = "Fold tensor subset ops into producer/consumer ops";
  let description = [{
    The pass folds tensor subset ops into producer/consumer ops.

    At the moment, the following foldings occur when possible:
      - tensor.extract_slice into vector.transfer_read
      - vector.transfer_write into tensor.insert_slice

  }];
  let dependentDialects = [
      "affine::AffineDialect", "vector::VectorDialect"
  ];
}

def ScalarizeSingleElementTensorReturnPass
    : TensorPass<"scalarize-single-element-tensor-return", "ModuleOp"> {
  let summary = "Scalarize private functions that return single-element tensor";
  let description = [{
    Rewrites private functions returning exactly one statically shaped ranked
    tensor of exactly one element into functions returning the tensor element
    type, provided all transitive users can be updated safely.
  }];
  let dependentDialects = [
      "arith::ArithDialect", "func::FuncDialect",
      "tensor::TensorDialect"
  ];
}

#endif // MLIR_DIALECT_TENSOR_TRANSFORMS_PASSES
