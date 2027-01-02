//===- EmptyTensorEliminationTest.cpp - Empty tensor elimination tests ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Transforms.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::bufferization;

// The first replacement consumes the "restrict" attribute. Make sure that a
// custom `subsetsExtractionFn` is not called for the second tensor.empty.
TEST(EmptyTensorEliminationTest, CustomExtractionFnRestrictConsumed) {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, BufferizationDialect, func::FuncDialect,
                  tensor::TensorDialect>();
  arith::registerBufferizableOpInterfaceExternalModels(registry);
  bufferization::registerBufferizableOpInterfaceExternalModels(registry);
  bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(
      registry);
  tensor::registerBufferizableOpInterfaceExternalModels(registry);
  MLIRContext context(registry);

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(R"mlir(
    func.func @f(%m: memref<4xf32>, %c: i1, %i: index, %v: f32, %v2: f32) {
      %0 = tensor.empty() : tensor<4xf32>
      %1 = tensor.insert %v into %0[%i] : tensor<4xf32>
      %2 = tensor.empty() : tensor<4xf32>
      %3 = tensor.insert %v2 into %2[%i] : tensor<4xf32>
      %4 = arith.select %c, %1, %3 : tensor<4xf32>
      bufferization.materialize_in_destination %4 in restrict writable %m
          : (tensor<4xf32>, memref<4xf32>) -> ()
      return
    }
  )mlir",
                                                             &context);
  ASSERT_TRUE(module);
  auto funcOp = *module->getOps<func::FuncOp>().begin();

  OneShotBufferizationOptions options;
  OneShotAnalysisState state(funcOp, options);
  ASSERT_TRUE(succeeded(analyzeOp(funcOp, state)));

  int64_t numCalls = 0;
  auto subsetsExtractionFn =
      [&](RewriterBase &rewriter, SubsetInsertionOpInterface op,
          tensor::EmptyOp emptyTensorOp, Operation *user) -> Value {
    ++numCalls;
    EXPECT_TRUE(op.canBuildSubsetExtraction());
    return buildSubsetExtraction(rewriter, op, emptyTensorOp, user);
  };
  IRRewriter rewriter(&context);
  ASSERT_TRUE(succeeded(
      eliminateEmptyTensors(rewriter, funcOp, state, subsetsExtractionFn)));
  EXPECT_EQ(numCalls, 1);
}

// Calling `buildSubsetExtraction` directly on an op for which
// `canBuildSubsetExtraction()` is false must return a null Value without moving
// any value definitions.
TEST(EmptyTensorEliminationTest, BuildSubsetExtractionWithoutRestrict) {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, BufferizationDialect, func::FuncDialect,
                  tensor::TensorDialect>();
  MLIRContext context(registry);

  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(R"mlir(
    func.func @f(%m1: memref<4xf32>, %m2: memref<4xf32>, %c: i1, %i: index, %v: f32) {
      %0 = tensor.empty() : tensor<4xf32>
      %1 = tensor.insert %v into %0[%i] : tensor<4xf32>
      %m = arith.select %c, %m1, %m2 : memref<4xf32>
      bufferization.materialize_in_destination %1 in writable %m
          : (tensor<4xf32>, memref<4xf32>) -> ()
      return
    }
  )mlir",
                                                             &context);
  ASSERT_TRUE(module);
  auto funcOp = *module->getOps<func::FuncOp>().begin();
  auto emptyOp = *funcOp.getOps<tensor::EmptyOp>().begin();
  auto insertOp = *funcOp.getOps<tensor::InsertOp>().begin();
  auto selectOp = *funcOp.getOps<arith::SelectOp>().begin();
  auto matOp = *funcOp.getOps<MaterializeInDestinationOp>().begin();
  ASSERT_TRUE(insertOp->isBeforeInBlock(selectOp));

  IRRewriter rewriter(&context);
  Value replacement = buildSubsetExtraction(rewriter, matOp, emptyOp, insertOp);
  EXPECT_FALSE(replacement);
  EXPECT_TRUE(insertOp->isBeforeInBlock(selectOp));
}
