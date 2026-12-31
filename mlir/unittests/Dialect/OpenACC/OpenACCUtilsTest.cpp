//===- OpenACCUtilsTest.cpp - Unit tests for OpenACC utilities -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/OpenACCUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/Extensions/AllExtensions.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::acc;

template <typename OpTy>
static OpTy createEmptyOp(OpBuilder &builder, Location loc) {
  typename OpTy::Properties properties{};
  OpTy::populateDefaultProperties(
      OperationName(OpTy::getOperationName(), builder.getContext()),
      properties);
  return OpTy::create(builder, loc, TypeRange{}, ValueRange{}, properties,
                      /*discardableAttributes=*/{});
}

//===----------------------------------------------------------------------===//
// Test Fixture
//===----------------------------------------------------------------------===//

class OpenACCUtilsTest : public ::testing::Test {
protected:
  OpenACCUtilsTest() : b(&context), loc(UnknownLoc::get(&context)) {
    DialectRegistry extensions;
    acc::registerAllExtensions(extensions);
    context.appendDialectRegistry(extensions);
    context
        .loadDialect<acc::OpenACCDialect, arith::ArithDialect, gpu::GPUDialect,
                     memref::MemRefDialect, func::FuncDialect>();
  }

  MLIRContext context;
  OpBuilder b;
  Location loc;
};

//===----------------------------------------------------------------------===//
// getEnclosingComputeOp Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, getEnclosingComputeOpParallel) {
  // Create a parallel op with a region
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  Region &parallelRegion = parallelOp->getRegion();
  parallelRegion.emplaceBlock();

  // Test that we can find the parallel op from its region
  Operation *enclosingOp = getEnclosingComputeOp(parallelRegion);
  EXPECT_EQ(enclosingOp, parallelOp.get());
}

TEST_F(OpenACCUtilsTest, getEnclosingComputeOpKernels) {
  // Create a kernels op with a region
  OwningOpRef<KernelsOp> kernelsOp = createEmptyOp<KernelsOp>(b, loc);
  Region &kernelsRegion = kernelsOp->getRegion();
  kernelsRegion.emplaceBlock();

  // Test that we can find the kernels op from its region
  Operation *enclosingOp = getEnclosingComputeOp(kernelsRegion);
  EXPECT_EQ(enclosingOp, kernelsOp.get());
}

TEST_F(OpenACCUtilsTest, getEnclosingComputeOpSerial) {
  // Create a serial op with a region
  OwningOpRef<SerialOp> serialOp = createEmptyOp<SerialOp>(b, loc);
  Region &serialRegion = serialOp->getRegion();
  serialRegion.emplaceBlock();

  // Test that we can find the serial op from its region
  Operation *enclosingOp = getEnclosingComputeOp(serialRegion);
  EXPECT_EQ(enclosingOp, serialOp.get());
}

TEST_F(OpenACCUtilsTest, getEnclosingComputeOpNested) {
  // Create nested ops: parallel containing a loop op
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  Region &parallelRegion = parallelOp->getRegion();
  Block *parallelBlock = &parallelRegion.emplaceBlock();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(parallelBlock);

  // Create a loop op inside the parallel region
  OwningOpRef<LoopOp> loopOp = createEmptyOp<LoopOp>(b, loc);
  Region &loopRegion = loopOp->getRegion();
  loopRegion.emplaceBlock();

  // Test that from the loop region, we find the parallel op (loop is not a
  // compute op)
  Operation *enclosingOp = getEnclosingComputeOp(loopRegion);
  EXPECT_EQ(enclosingOp, parallelOp.get());
}

TEST_F(OpenACCUtilsTest, getEnclosingComputeOpNone) {
  // Create a module with a region that's not inside a compute construct
  OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(loc);
  Region &moduleRegion = moduleOp->getBodyRegion();

  // Test that we get nullptr when there's no enclosing compute op
  Operation *enclosingOp = getEnclosingComputeOp(moduleRegion);
  EXPECT_EQ(enclosingOp, nullptr);
}

//===----------------------------------------------------------------------===//
// isOnlyUsedByPrivateClauses Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, isOnlyUsedByPrivateClausesTrue) {
  // Create a value (memref) outside the compute region
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a parallel op with a region
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  Region &parallelRegion = parallelOp->getRegion();
  Block *parallelBlock = &parallelRegion.emplaceBlock();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(parallelBlock);

  // Create a private op using the value
  OwningOpRef<PrivateOp> privateOp = PrivateOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);

  // Test that the value is only used by private clauses
  EXPECT_TRUE(isOnlyUsedByPrivateClauses(varPtr, parallelRegion));
}

TEST_F(OpenACCUtilsTest, isOnlyUsedByPrivateClausesFalse) {
  // Create a value (memref) outside the compute region
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a parallel op with a region
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  Region &parallelRegion = parallelOp->getRegion();
  Block *parallelBlock = &parallelRegion.emplaceBlock();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(parallelBlock);

  // Create a private op using the value
  OwningOpRef<PrivateOp> privateOp = PrivateOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);

  // Also use the value in a function call (escape)
  OwningOpRef<func::CallOp> callOp = func::CallOp::create(
      b, loc, "some_func", TypeRange{}, ValueRange{varPtr});

  // Test that the value is NOT only used by private clauses (it escapes via
  // call)
  EXPECT_FALSE(isOnlyUsedByPrivateClauses(varPtr, parallelRegion));
}

TEST_F(OpenACCUtilsTest, isOnlyUsedByPrivateClausesMultiple) {
  // Create a value (memref) outside the compute region
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a parallel op with a region
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  Region &parallelRegion = parallelOp->getRegion();
  Block *parallelBlock = &parallelRegion.emplaceBlock();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(parallelBlock);

  // Create multiple private ops using the value
  OwningOpRef<PrivateOp> privateOp1 = PrivateOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);
  OwningOpRef<PrivateOp> privateOp2 = PrivateOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);

  // Test that the value is only used by private clauses even with multiple uses
  EXPECT_TRUE(isOnlyUsedByPrivateClauses(varPtr, parallelRegion));
}

//===----------------------------------------------------------------------===//
// isOnlyUsedByReductionClauses Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, isOnlyUsedByReductionClausesTrue) {
  // Create a value (memref) outside the compute region
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a parallel op with a region
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  Region &parallelRegion = parallelOp->getRegion();
  Block *parallelBlock = &parallelRegion.emplaceBlock();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(parallelBlock);

  // Create a reduction op using the value
  OwningOpRef<ReductionOp> reductionOp = ReductionOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);

  // Test that the value is only used by reduction clauses
  EXPECT_TRUE(isOnlyUsedByReductionClauses(varPtr, parallelRegion));
}

TEST_F(OpenACCUtilsTest, isOnlyUsedByReductionClausesFalse) {
  // Create a value (memref) outside the compute region
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a parallel op with a region
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  Region &parallelRegion = parallelOp->getRegion();
  Block *parallelBlock = &parallelRegion.emplaceBlock();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(parallelBlock);

  // Create a reduction op using the value
  OwningOpRef<ReductionOp> reductionOp = ReductionOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);

  // Also use the value in a function call (escape)
  OwningOpRef<func::CallOp> callOp = func::CallOp::create(
      b, loc, "some_func", TypeRange{}, ValueRange{varPtr});

  // Test that the value is NOT only used by reduction clauses (it escapes via
  // call)
  EXPECT_FALSE(isOnlyUsedByReductionClauses(varPtr, parallelRegion));
}

TEST_F(OpenACCUtilsTest, isOnlyUsedByReductionClausesMultiple) {
  // Create a value (memref) outside the compute region
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a parallel op with a region
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  Region &parallelRegion = parallelOp->getRegion();
  Block *parallelBlock = &parallelRegion.emplaceBlock();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(parallelBlock);

  // Create multiple reduction ops using the value
  OwningOpRef<ReductionOp> reductionOp1 = ReductionOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);
  OwningOpRef<ReductionOp> reductionOp2 = ReductionOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);

  // Test that the value is only used by reduction clauses even with multiple
  // uses
  EXPECT_TRUE(isOnlyUsedByReductionClauses(varPtr, parallelRegion));
}

//===----------------------------------------------------------------------===//
// getDefaultAttr Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, getDefaultAttrOnParallel) {
  // Create a parallel op with a default attribute
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  parallelOp->setDefaultAttr(ClauseDefaultValue::None);

  // Test that we can retrieve the default attribute
  std::optional<ClauseDefaultValue> defaultAttr =
      getDefaultAttr(parallelOp.get());
  EXPECT_TRUE(defaultAttr.has_value());
  EXPECT_EQ(defaultAttr.value(), ClauseDefaultValue::None);
}

TEST_F(OpenACCUtilsTest, getDefaultAttrOnKernels) {
  // Create a kernels op with a default attribute
  OwningOpRef<KernelsOp> kernelsOp = createEmptyOp<KernelsOp>(b, loc);
  kernelsOp->setDefaultAttr(ClauseDefaultValue::Present);

  // Test that we can retrieve the default attribute
  std::optional<ClauseDefaultValue> defaultAttr =
      getDefaultAttr(kernelsOp.get());
  EXPECT_TRUE(defaultAttr.has_value());
  EXPECT_EQ(defaultAttr.value(), ClauseDefaultValue::Present);
}

TEST_F(OpenACCUtilsTest, getDefaultAttrOnSerial) {
  // Create a serial op with a default attribute
  OwningOpRef<SerialOp> serialOp = createEmptyOp<SerialOp>(b, loc);
  serialOp->setDefaultAttr(ClauseDefaultValue::None);

  // Test that we can retrieve the default attribute
  std::optional<ClauseDefaultValue> defaultAttr =
      getDefaultAttr(serialOp.get());
  EXPECT_TRUE(defaultAttr.has_value());
  EXPECT_EQ(defaultAttr.value(), ClauseDefaultValue::None);
}

TEST_F(OpenACCUtilsTest, getDefaultAttrOnData) {
  // Create a data op with a default attribute
  OwningOpRef<DataOp> dataOp = createEmptyOp<DataOp>(b, loc);
  dataOp->setDefaultAttr(ClauseDefaultValue::Present);

  // Test that we can retrieve the default attribute
  std::optional<ClauseDefaultValue> defaultAttr = getDefaultAttr(dataOp.get());
  EXPECT_TRUE(defaultAttr.has_value());
  EXPECT_EQ(defaultAttr.value(), ClauseDefaultValue::Present);
}

TEST_F(OpenACCUtilsTest, getDefaultAttrNone) {
  // Create a parallel op without setting a default attribute
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  // Do not set default attribute

  // Test that we get std::nullopt when there's no default attribute
  std::optional<ClauseDefaultValue> defaultAttr =
      getDefaultAttr(parallelOp.get());
  EXPECT_FALSE(defaultAttr.has_value());
}

TEST_F(OpenACCUtilsTest, getDefaultAttrNearest) {
  // Create a data op with a default attribute
  OwningOpRef<DataOp> dataOp = createEmptyOp<DataOp>(b, loc);
  dataOp->setDefaultAttr(ClauseDefaultValue::Present);

  Region &dataRegion = dataOp->getRegion();
  Block *dataBlock = &dataRegion.emplaceBlock();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(dataBlock);

  // Create a parallel op inside the data region with NO default attribute
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);
  // Do not set default attribute on parallel op

  Region &parallelRegion = parallelOp->getRegion();
  Block *parallelBlock = &parallelRegion.emplaceBlock();

  b.setInsertionPointToStart(parallelBlock);

  // Create a loop op inside the parallel region
  OwningOpRef<LoopOp> loopOp = createEmptyOp<LoopOp>(b, loc);

  // Test that from the loop op, we find the nearest default attribute (from
  // data op)
  std::optional<ClauseDefaultValue> defaultAttr = getDefaultAttr(loopOp.get());
  EXPECT_TRUE(defaultAttr.has_value());
  EXPECT_EQ(defaultAttr.value(), ClauseDefaultValue::Present);
}

//===----------------------------------------------------------------------===//
// getTypeCategory Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, getTypeCategoryScalar) {
  // Create a scalar memref (no dimensions)
  auto scalarMemrefTy = MemRefType::get({}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, scalarMemrefTy);
  Value varPtr = allocOp->getResult();

  // Test that a scalar memref returns scalar category
  VariableTypeCategory category = getTypeCategory(varPtr);
  EXPECT_EQ(category, VariableTypeCategory::scalar);
}

TEST_F(OpenACCUtilsTest, getTypeCategoryArray) {
  // Create an array memref (with dimensions)
  auto arrayMemrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, arrayMemrefTy);
  Value varPtr = allocOp->getResult();

  // Test that an array memref returns array category
  VariableTypeCategory category = getTypeCategory(varPtr);
  EXPECT_EQ(category, VariableTypeCategory::array);
}

//===----------------------------------------------------------------------===//
// getVariableName Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, getVariableNameDirect) {
  // Create a memref with acc.var_name attribute
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);

  // Set the acc.var_name attribute
  auto varNameAttr = VarNameAttr::get(&context, "my_variable");
  allocOp.get()->setDiscardableAttr(getVarNameAttrName(), varNameAttr);

  Value varPtr = allocOp->getResult();

  // Test that getVariableName returns the variable name
  std::string varName = getVariableName(varPtr);
  EXPECT_EQ(varName, "my_variable");
}

TEST_F(OpenACCUtilsTest, getVariableNameThroughCast) {
  // Create a 5x2 memref with acc.var_name attribute
  auto memrefTy = MemRefType::get({5, 2}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);

  // Set the acc.var_name attribute on the alloca
  auto varNameAttr = VarNameAttr::get(&context, "casted_variable");
  allocOp.get()->setDiscardableAttr(getVarNameAttrName(), varNameAttr);

  Value allocResult = allocOp->getResult();

  // Create a memref.cast operation to a flattened 10-element array
  auto castedMemrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::CastOp> castOp =
      memref::CastOp::create(b, loc, castedMemrefTy, allocResult);

  Value castedPtr = castOp->getResult();

  // Test that getVariableName walks through the cast to find the variable name
  std::string varName = getVariableName(castedPtr);
  EXPECT_EQ(varName, "casted_variable");
}

TEST_F(OpenACCUtilsTest, getVariableNameNotFound) {
  // Create a memref without acc.var_name attribute
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);

  Value varPtr = allocOp->getResult();

  // Test that getVariableName returns empty string when no name is found
  std::string varName = getVariableName(varPtr);
  EXPECT_EQ(varName, "");
}

TEST_F(OpenACCUtilsTest, getVariableNameFromCopyin) {
  // Create a memref
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);

  Value varPtr = allocOp->getResult();
  StringRef name = "data_array";
  OwningOpRef<CopyinOp> copyinOp =
      CopyinOp::create(b, loc, varPtr, /*structured=*/true, /*implicit=*/true,
                       /*name=*/name);

  // Test that getVariableName extracts the name from the copyin operation
  std::string varName = getVariableName(copyinOp->getAccVar());
  EXPECT_EQ(varName, name);
}

TEST_F(OpenACCUtilsTest, getVariableNameConstantInt) {
  // Create a constant integer value
  OwningOpRef<arith::ConstantOp> constOp =
      arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(42));

  Value constVal = constOp->getResult();

  // Test that getVariableName returns the constant value as a string
  std::string varName = getVariableName(constVal);
  EXPECT_EQ(varName, "42");
}

TEST_F(OpenACCUtilsTest, getVariableNameNegativeConstantInt) {
  // Create a negative constant integer value
  OwningOpRef<arith::ConstantOp> constOp =
      arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(-123));

  Value constVal = constOp->getResult();

  // Test that getVariableName returns the negative constant value as a string
  std::string varName = getVariableName(constVal);
  EXPECT_EQ(varName, "-123");
}

//===----------------------------------------------------------------------===//
// getRecipeName Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, getRecipeNamePrivateScalarMemref) {
  // Create a scalar memref type
  auto scalarMemrefTy = MemRefType::get({}, b.getI32Type());

  // Test private recipe with scalar memref
  std::string recipeName =
      getRecipeName(RecipeKind::private_recipe, scalarMemrefTy);
  EXPECT_EQ(recipeName, "privatization_memref_i32_");
}

TEST_F(OpenACCUtilsTest, getRecipeNameFirstprivateScalarMemref) {
  // Create a scalar memref type
  auto scalarMemrefTy = MemRefType::get({}, b.getF32Type());

  // Test firstprivate recipe with scalar memref
  std::string recipeName =
      getRecipeName(RecipeKind::firstprivate_recipe, scalarMemrefTy);
  EXPECT_EQ(recipeName, "firstprivatization_memref_f32_");
}

TEST_F(OpenACCUtilsTest, getRecipeNameReductionScalarMemref) {
  // Create a scalar memref type
  auto scalarMemrefTy = MemRefType::get({}, b.getI64Type());

  // Test reduction recipe with scalar memref
  std::string recipeName =
      getRecipeName(RecipeKind::reduction_recipe, scalarMemrefTy);
  EXPECT_EQ(recipeName, "reduction_memref_i64_");
}

TEST_F(OpenACCUtilsTest, getRecipeNamePrivate2DMemref) {
  // Create a 2D memref type
  auto memref2DTy = MemRefType::get({5, 10}, b.getF32Type());

  // Test private recipe with 2D memref
  std::string recipeName =
      getRecipeName(RecipeKind::private_recipe, memref2DTy);
  EXPECT_EQ(recipeName, "privatization_memref_5x10xf32_");
}

TEST_F(OpenACCUtilsTest, getRecipeNameFirstprivate2DMemref) {
  // Create a 2D memref type
  auto memref2DTy = MemRefType::get({8, 16}, b.getF64Type());

  // Test firstprivate recipe with 2D memref
  std::string recipeName =
      getRecipeName(RecipeKind::firstprivate_recipe, memref2DTy);
  EXPECT_EQ(recipeName, "firstprivatization_memref_8x16xf64_");
}

TEST_F(OpenACCUtilsTest, getRecipeNameReduction2DMemref) {
  // Create a 2D memref type
  auto memref2DTy = MemRefType::get({4, 8}, b.getI32Type());

  // Test reduction recipe with 2D memref
  std::string recipeName =
      getRecipeName(RecipeKind::reduction_recipe, memref2DTy);
  EXPECT_EQ(recipeName, "reduction_memref_4x8xi32_");
}

TEST_F(OpenACCUtilsTest, getRecipeNamePrivateDynamicMemref) {
  // Create a memref with dynamic dimensions
  auto dynamicMemrefTy =
      MemRefType::get({ShapedType::kDynamic, 10}, b.getI32Type());

  // Test private recipe with dynamic memref
  std::string recipeName =
      getRecipeName(RecipeKind::private_recipe, dynamicMemrefTy);
  EXPECT_EQ(recipeName, "privatization_memref_Ux10xi32_");
}

TEST_F(OpenACCUtilsTest, getRecipeNamePrivateUnrankedMemref) {
  // Create an unranked memref type
  auto unrankedMemrefTy = UnrankedMemRefType::get(b.getI32Type(), 0);

  // Test private recipe with unranked memref
  std::string recipeName =
      getRecipeName(RecipeKind::private_recipe, unrankedMemrefTy);
  EXPECT_EQ(recipeName, "privatization_memref_Zxi32_");
}

//===----------------------------------------------------------------------===//
// getBaseEntity Tests
//===----------------------------------------------------------------------===//

// Local implementation of PartialEntityAccessOpInterface for memref.subview.
// This is implemented locally in the test rather than officially because memref
// operations already have ViewLikeOpInterface, which serves a similar purpose
// for walking through views to the base entity. This test demonstrates how
// getBaseEntity() would work if the interface were attached to memref.subview.
namespace {
struct SubViewOpPartialEntityAccessOpInterface
    : public acc::PartialEntityAccessOpInterface::ExternalModel<
          SubViewOpPartialEntityAccessOpInterface, memref::SubViewOp> {
  Value getBaseEntity(Operation *op) const {
    auto subviewOp = cast<memref::SubViewOp>(op);
    return subviewOp.getSource();
  }

  bool isCompleteView(Operation *op) const {
    // For testing purposes, we'll consider it a partial view (return false).
    // The real implementation would need to look at the offsets.
    return false;
  }
};
} // namespace

TEST_F(OpenACCUtilsTest, getBaseEntityFromSubview) {
  // Register the local interface implementation for memref.subview
  memref::SubViewOp::attachInterface<SubViewOpPartialEntityAccessOpInterface>(
      context);

  // Create a base memref
  auto memrefTy = MemRefType::get({10, 20}, b.getF32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value baseMemref = allocOp->getResult();

  // Create a subview of the base memref with non-zero offsets
  // This creates a 5x10 view starting at [2, 3] in the original 10x20 memref
  SmallVector<OpFoldResult> offsets = {b.getIndexAttr(2), b.getIndexAttr(3)};
  SmallVector<OpFoldResult> sizes = {b.getIndexAttr(5), b.getIndexAttr(10)};
  SmallVector<OpFoldResult> strides = {b.getIndexAttr(1), b.getIndexAttr(1)};

  OwningOpRef<memref::SubViewOp> subviewOp =
      memref::SubViewOp::create(b, loc, baseMemref, offsets, sizes, strides);
  Value subview = subviewOp->getResult();

  // Test that getBaseEntity returns the base memref, not the subview
  Value baseEntity = getBaseEntity(subview);
  EXPECT_EQ(baseEntity, baseMemref);
}

TEST_F(OpenACCUtilsTest, getBaseEntityNoInterface) {
  // Create a memref without the interface
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value varPtr = allocOp->getResult();

  // Test that getBaseEntity returns the value itself when there's no interface
  Value baseEntity = getBaseEntity(varPtr);
  EXPECT_EQ(baseEntity, varPtr);
}

TEST_F(OpenACCUtilsTest, getBaseEntityChainedSubviews) {
  // Register the local interface implementation for memref.subview
  memref::SubViewOp::attachInterface<SubViewOpPartialEntityAccessOpInterface>(
      context);

  // Create a base memref
  auto memrefTy = MemRefType::get({100, 200}, b.getI64Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value baseMemref = allocOp->getResult();

  // Create first subview
  SmallVector<OpFoldResult> offsets1 = {b.getIndexAttr(10), b.getIndexAttr(20)};
  SmallVector<OpFoldResult> sizes1 = {b.getIndexAttr(50), b.getIndexAttr(80)};
  SmallVector<OpFoldResult> strides1 = {b.getIndexAttr(1), b.getIndexAttr(1)};

  OwningOpRef<memref::SubViewOp> subview1Op =
      memref::SubViewOp::create(b, loc, baseMemref, offsets1, sizes1, strides1);
  Value subview1 = subview1Op->getResult();

  // Create second subview (subview of subview)
  SmallVector<OpFoldResult> offsets2 = {b.getIndexAttr(5), b.getIndexAttr(10)};
  SmallVector<OpFoldResult> sizes2 = {b.getIndexAttr(20), b.getIndexAttr(30)};
  SmallVector<OpFoldResult> strides2 = {b.getIndexAttr(1), b.getIndexAttr(1)};

  OwningOpRef<memref::SubViewOp> subview2Op =
      memref::SubViewOp::create(b, loc, subview1, offsets2, sizes2, strides2);
  Value subview2 = subview2Op->getResult();

  // Test that getBaseEntity on the nested subview returns the first subview
  // (since our implementation returns the immediate source, not the ultimate
  // base)
  Value baseEntity = getBaseEntity(subview2);
  EXPECT_EQ(baseEntity, subview1);

  // Test that calling getBaseEntity again returns the original base
  Value ultimateBase = getBaseEntity(baseEntity);
  EXPECT_EQ(ultimateBase, baseMemref);
}

//===----------------------------------------------------------------------===//
// isValidSymbolUse Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, isValidSymbolUseNoDefiningOp) {
  // Create a memref.get_global that references a non-existent global
  auto memrefType = MemRefType::get({10}, b.getI32Type());
  llvm::StringRef globalName = "nonexistent_global";
  SymbolRefAttr nonExistentSymbol = SymbolRefAttr::get(&context, globalName);

  OwningOpRef<memref::GetGlobalOp> getGlobalOp =
      memref::GetGlobalOp::create(b, loc, memrefType, globalName);

  Operation *definingOp = nullptr;
  bool result =
      isValidSymbolUse(getGlobalOp.get(), nonExistentSymbol, &definingOp);

  EXPECT_FALSE(result);
  EXPECT_EQ(definingOp, nullptr);
}

TEST_F(OpenACCUtilsTest, isValidSymbolUseRecipe) {
  // Create a module to hold the recipe
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a private recipe (any recipe type would work)
  auto i32Type = b.getI32Type();
  llvm::StringRef recipeName = "test_recipe";
  OwningOpRef<PrivateRecipeOp> recipeOp =
      PrivateRecipeOp::create(b, loc, recipeName,
                              /*sym_visibility=*/nullptr, i32Type);

  // Create a value to privatize
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a private op as the user operation
  OwningOpRef<PrivateOp> privateOp = PrivateOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);

  // Create a symbol reference to the recipe
  SymbolRefAttr recipeSymbol = SymbolRefAttr::get(&context, recipeName);

  Operation *definingOp = nullptr;
  bool result = isValidSymbolUse(privateOp.get(), recipeSymbol, &definingOp);

  EXPECT_TRUE(result);
  EXPECT_EQ(definingOp, recipeOp.get());
}

TEST_F(OpenACCUtilsTest, isValidSymbolUseFunctionWithRoutineInfo) {
  // Create a module to hold the function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function with routine_info attribute
  auto funcType = b.getFunctionType({}, {});
  llvm::StringRef funcName = "routine_func";
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, funcName, funcType);

  // Add routine_info attribute with a reference to a routine
  SmallVector<SymbolRefAttr> routineRefs = {
      SymbolRefAttr::get(&context, "acc_routine")};
  funcOp.get()->setDiscardableAttr(getRoutineInfoAttrName(),
                                   RoutineInfoAttr::get(&context, routineRefs));

  // Create a call operation that uses the function symbol
  SymbolRefAttr funcSymbol = SymbolRefAttr::get(&context, funcName);
  OwningOpRef<func::CallOp> callOp = func::CallOp::create(
      b, loc, funcSymbol, funcType.getResults(), ValueRange{});

  Operation *definingOp = nullptr;
  bool result = isValidSymbolUse(callOp.get(), funcSymbol, &definingOp);

  EXPECT_TRUE(result);
  EXPECT_NE(definingOp, nullptr);
}

TEST_F(OpenACCUtilsTest, isValidSymbolUseGPUModuleFunction) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module->getBody());

  auto gpuModule = gpu::GPUModuleOp::create(b, loc, "device_module");
  b.setInsertionPointToStart(gpuModule.getBody());
  auto funcType = b.getFunctionType({}, {});
  auto gpuFunc = gpu::GPUFuncOp::create(b, loc, "device_callee", funcType,
                                        TypeRange{}, TypeRange{});

  b.setInsertionPointAfter(gpuModule);
  auto call =
      func::CallOp::create(b, loc, "device_callee", TypeRange{}, ValueRange{});
  Operation *definingOp = nullptr;
  EXPECT_TRUE(isValidSymbolUse(call.getOperation(),
                               SymbolRefAttr::get(&context, "device_callee"),
                               &definingOp));
  EXPECT_EQ(definingOp, gpuFunc.getOperation());
}

TEST_F(OpenACCUtilsTest, isValidSymbolUseLLVMIntrinsic) {
  // Create a module to hold the function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a private function with LLVM intrinsic name
  auto funcType = b.getFunctionType({b.getF32Type()}, {b.getF32Type()});
  llvm::StringRef intrinsicName = "llvm.sqrt.f32";
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, intrinsicName, funcType);

  // Set visibility to private (required for intrinsics)
  funcOp->setPrivate();

  // Create a call operation that uses the intrinsic
  SymbolRefAttr funcSymbol = SymbolRefAttr::get(&context, intrinsicName);
  OwningOpRef<func::CallOp> callOp = func::CallOp::create(
      b, loc, funcSymbol, funcType.getResults(), ValueRange{});

  Operation *definingOp = nullptr;
  bool result = isValidSymbolUse(callOp.get(), funcSymbol, &definingOp);

  EXPECT_TRUE(result);
  EXPECT_NE(definingOp, nullptr);
}

TEST_F(OpenACCUtilsTest, isValidSymbolUseFunctionNotIntrinsic) {
  // Create a module to hold the function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a private function that looks like intrinsic but isn't
  auto funcType = b.getFunctionType({}, {});
  llvm::StringRef funcName = "llvm.not_a_real_intrinsic";
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, funcName, funcType);
  funcOp->setPrivate();

  // Create a call operation that uses the function
  SymbolRefAttr funcSymbol = SymbolRefAttr::get(&context, funcName);
  OwningOpRef<func::CallOp> callOp = func::CallOp::create(
      b, loc, funcSymbol, funcType.getResults(), ValueRange{});

  Operation *definingOp = nullptr;
  bool result = isValidSymbolUse(callOp.get(), funcSymbol, &definingOp);

  // Should be false because it's not a valid intrinsic and has no
  // acc.routine_info attr
  EXPECT_FALSE(result);
  EXPECT_NE(definingOp, nullptr);
}

TEST_F(OpenACCUtilsTest, isValidSymbolUseWithDeclareAttr) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function with declare attribute
  auto funcType = b.getFunctionType({}, {});
  llvm::StringRef funcName = "declared_func";
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, funcName, funcType);

  // Add declare attribute
  funcOp.get()->setDiscardableAttr(
      getDeclareAttrName(),
      DeclareAttr::get(&context,
                       DataClauseAttr::get(&context, DataClause::acc_copy)));

  // Create a call operation that uses the function
  SymbolRefAttr funcSymbol = SymbolRefAttr::get(&context, funcName);
  OwningOpRef<func::CallOp> callOp = func::CallOp::create(
      b, loc, funcSymbol, funcType.getResults(), ValueRange{});

  Operation *definingOp = nullptr;
  bool result = isValidSymbolUse(callOp.get(), funcSymbol, &definingOp);

  EXPECT_TRUE(result);
  EXPECT_NE(definingOp, nullptr);
}

TEST_F(OpenACCUtilsTest, isValidSymbolUseWithoutValidAttributes) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function without any special attributes
  auto funcType = b.getFunctionType({}, {});
  llvm::StringRef funcName = "regular_func";
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, funcName, funcType);

  // Create a call operation that uses the function
  SymbolRefAttr funcSymbol = SymbolRefAttr::get(&context, funcName);
  OwningOpRef<func::CallOp> callOp = func::CallOp::create(
      b, loc, funcSymbol, funcType.getResults(), ValueRange{});

  Operation *definingOp = nullptr;
  bool result = isValidSymbolUse(callOp.get(), funcSymbol, &definingOp);

  // Should be false - no routine_info, not an intrinsic, no declare attribute
  EXPECT_FALSE(result);
  EXPECT_NE(definingOp, nullptr);
}

TEST_F(OpenACCUtilsTest, isValidSymbolUseNullDefiningOpPtr) {
  // Create a module to hold a recipe
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a private recipe
  auto i32Type = b.getI32Type();
  llvm::StringRef recipeName = "test_recipe";
  OwningOpRef<PrivateRecipeOp> recipeOp =
      PrivateRecipeOp::create(b, loc, recipeName,
                              /*sym_visibility=*/nullptr, i32Type);

  // Create a value to privatize
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a private op as the user operation
  OwningOpRef<PrivateOp> privateOp = PrivateOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);

  // Create a symbol reference to the recipe
  SymbolRefAttr recipeSymbol = SymbolRefAttr::get(&context, recipeName);

  // Call without definingOpPtr (nullptr)
  bool result = isValidSymbolUse(privateOp.get(), recipeSymbol, nullptr);

  EXPECT_TRUE(result);
}

//===----------------------------------------------------------------------===//
// getDominatingDataClauses Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, getDominatingDataClausesFromComputeConstruct) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *funcBlock = funcOp->addEntryBlock();

  b.setInsertionPointToStart(funcBlock);

  // Create a memref for the data clause
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a copyin op to represent a data clause
  OwningOpRef<CopyinOp> copyinOp =
      CopyinOp::create(b, loc, varPtr, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"test_var");

  // Create a parallel op
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);

  // Set the data clause operands
  parallelOp->getDataClauseOperandsMutable().append(copyinOp->getAccVar());

  // Create dominance info
  DominanceInfo domInfo(funcOp.get());
  PostDominanceInfo postDomInfo(funcOp.get());

  // Get dominating data clauses
  auto dataClauses =
      getDominatingDataClauses(parallelOp.get(), domInfo, postDomInfo);

  // Should contain the copyin from the parallel op
  EXPECT_EQ(dataClauses.size(), 1ul);
  EXPECT_EQ(dataClauses[0], copyinOp->getAccVar());
}

TEST_F(OpenACCUtilsTest, getDominatingDataClausesFromEnclosingDataOp) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *funcBlock = funcOp->addEntryBlock();

  b.setInsertionPointToStart(funcBlock);

  // Create a memref for the data clause
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a copyin op for the data construct
  OwningOpRef<CopyinOp> copyinOp =
      CopyinOp::create(b, loc, varPtr, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"test_var");

  // Create a data op
  OwningOpRef<DataOp> dataOp = createEmptyOp<DataOp>(b, loc);

  // Set the data clause operands
  dataOp->getDataClauseOperandsMutable().append(copyinOp->getAccVar());

  Region &dataRegion = dataOp->getRegion();
  Block *dataBlock = &dataRegion.emplaceBlock();

  b.setInsertionPointToStart(dataBlock);

  // Create a parallel op inside the data region (no data clauses on parallel)
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);

  // Create dominance info
  DominanceInfo domInfo(funcOp.get());
  PostDominanceInfo postDomInfo(funcOp.get());

  // Get dominating data clauses
  auto dataClauses =
      getDominatingDataClauses(parallelOp.get(), domInfo, postDomInfo);

  // Should contain the copyin from the enclosing data op
  EXPECT_EQ(dataClauses.size(), 1ul);
  EXPECT_EQ(dataClauses[0], copyinOp->getAccVar());
}

TEST_F(OpenACCUtilsTest, getDominatingDataClausesFromComputeAndEnclosingData) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *funcBlock = funcOp->addEntryBlock();

  b.setInsertionPointToStart(funcBlock);

  // Create two memrefs for different data clauses
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp1 =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr1 =
      cast<TypedValue<PointerLikeType>>(allocOp1->getResult());

  OwningOpRef<memref::AllocaOp> allocOp2 =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr2 =
      cast<TypedValue<PointerLikeType>>(allocOp2->getResult());

  // Create copyin ops
  OwningOpRef<CopyinOp> copyinOp1 =
      CopyinOp::create(b, loc, varPtr1, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"var1");
  OwningOpRef<CopyinOp> copyinOp2 =
      CopyinOp::create(b, loc, varPtr2, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"var2");

  // Create a data op
  OwningOpRef<DataOp> dataOp = createEmptyOp<DataOp>(b, loc);

  // Set the data clause operands for data op
  dataOp->getDataClauseOperandsMutable().append(copyinOp1->getAccVar());

  Region &dataRegion = dataOp->getRegion();
  Block *dataBlock = &dataRegion.emplaceBlock();

  b.setInsertionPointToStart(dataBlock);

  // Create a parallel op inside the data region
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);

  // Set the data clause operands for parallel op
  parallelOp->getDataClauseOperandsMutable().append(copyinOp2->getAccVar());

  // Create dominance info
  DominanceInfo domInfo(funcOp.get());
  PostDominanceInfo postDomInfo(funcOp.get());

  // Get dominating data clauses
  auto dataClauses =
      getDominatingDataClauses(parallelOp.get(), domInfo, postDomInfo);

  // Should contain both copyins (from data op and parallel op)
  EXPECT_EQ(dataClauses.size(), 2ul);
  // Note: Order might not be guaranteed, so check both are present
  EXPECT_TRUE(llvm::is_contained(dataClauses, copyinOp1->getAccVar()));
  EXPECT_TRUE(llvm::is_contained(dataClauses, copyinOp2->getAccVar()));
}

TEST_F(OpenACCUtilsTest, getDominatingDataClausesWithDeclareDirectives) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *funcBlock = funcOp->addEntryBlock();

  b.setInsertionPointToStart(funcBlock);

  // Create a memref for the declare directive
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a copyin op for declare
  OwningOpRef<CopyinOp> copyinOp =
      CopyinOp::create(b, loc, varPtr, /*structured=*/false, /*implicit=*/false,
                       /*name=*/"declare_var");

  // Create a declare_enter op
  OwningOpRef<DeclareEnterOp> declareEnterOp = DeclareEnterOp::create(
      b, loc, TypeRange{b.getType<acc::DeclareTokenType>()},
      ValueRange{copyinOp->getAccVar()});

  // Create a parallel op
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);

  // Create a declare_exit op that post-dominates the parallel
  OwningOpRef<DeclareExitOp> declareExitOp = DeclareExitOp::create(
      b, loc, declareEnterOp->getToken(), ValueRange{copyinOp->getAccVar()});

  // Add a return to complete the function
  OwningOpRef<func::ReturnOp> returnOp = func::ReturnOp::create(b, loc);

  // Create dominance info
  DominanceInfo domInfo(funcOp.get());
  PostDominanceInfo postDomInfo(funcOp.get());

  // Get dominating data clauses
  auto dataClauses =
      getDominatingDataClauses(parallelOp.get(), domInfo, postDomInfo);

  // Should contain the copyin from the declare directive
  EXPECT_EQ(dataClauses.size(), 1ul);
  EXPECT_EQ(dataClauses[0], copyinOp->getAccVar());
}

TEST_F(OpenACCUtilsTest, getDominatingDataClausesMultipleDataConstructs) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *funcBlock = funcOp->addEntryBlock();

  b.setInsertionPointToStart(funcBlock);

  // Create three memrefs
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp1 =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr1 =
      cast<TypedValue<PointerLikeType>>(allocOp1->getResult());

  OwningOpRef<memref::AllocaOp> allocOp2 =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr2 =
      cast<TypedValue<PointerLikeType>>(allocOp2->getResult());

  OwningOpRef<memref::AllocaOp> allocOp3 =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr3 =
      cast<TypedValue<PointerLikeType>>(allocOp3->getResult());

  // Create copyin ops
  OwningOpRef<CopyinOp> copyinOp1 =
      CopyinOp::create(b, loc, varPtr1, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"var1");
  OwningOpRef<CopyinOp> copyinOp2 =
      CopyinOp::create(b, loc, varPtr2, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"var2");
  OwningOpRef<CopyinOp> copyinOp3 =
      CopyinOp::create(b, loc, varPtr3, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"var3");

  // Create outer data op
  OwningOpRef<DataOp> outerDataOp = createEmptyOp<DataOp>(b, loc);

  // Set the data clause operands for outer data op
  outerDataOp->getDataClauseOperandsMutable().append(copyinOp1->getAccVar());

  Region &outerDataRegion = outerDataOp->getRegion();
  Block *outerDataBlock = &outerDataRegion.emplaceBlock();

  b.setInsertionPointToStart(outerDataBlock);

  // Create inner data op
  OwningOpRef<DataOp> innerDataOp = createEmptyOp<DataOp>(b, loc);

  // Set the data clause operands for inner data op
  innerDataOp->getDataClauseOperandsMutable().append(copyinOp2->getAccVar());

  Region &innerDataRegion = innerDataOp->getRegion();
  Block *innerDataBlock = &innerDataRegion.emplaceBlock();

  b.setInsertionPointToStart(innerDataBlock);

  // Create a parallel op
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);

  // Set the data clause operands for parallel op
  parallelOp->getDataClauseOperandsMutable().append(copyinOp3->getAccVar());

  // Create dominance info
  DominanceInfo domInfo(funcOp.get());
  PostDominanceInfo postDomInfo(funcOp.get());

  // Get dominating data clauses
  auto dataClauses =
      getDominatingDataClauses(parallelOp.get(), domInfo, postDomInfo);

  // Should contain all three copyins
  EXPECT_EQ(dataClauses.size(), 3ul);
  EXPECT_TRUE(llvm::is_contained(dataClauses, copyinOp1->getAccVar()));
  EXPECT_TRUE(llvm::is_contained(dataClauses, copyinOp2->getAccVar()));
  EXPECT_TRUE(llvm::is_contained(dataClauses, copyinOp3->getAccVar()));
}

TEST_F(OpenACCUtilsTest, getDominatingDataClausesKernelsOp) {
  // Test with KernelsOp instead of ParallelOp
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *funcBlock = funcOp->addEntryBlock();

  b.setInsertionPointToStart(funcBlock);

  // Create a memref
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a copyin op
  OwningOpRef<CopyinOp> copyinOp =
      CopyinOp::create(b, loc, varPtr, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"test_var");

  // Create a kernels op
  OwningOpRef<KernelsOp> kernelsOp = createEmptyOp<KernelsOp>(b, loc);

  // Set the data clause operands
  kernelsOp->getDataClauseOperandsMutable().append(copyinOp->getAccVar());

  // Create dominance info
  DominanceInfo domInfo(funcOp.get());
  PostDominanceInfo postDomInfo(funcOp.get());

  // Get dominating data clauses
  auto dataClauses =
      getDominatingDataClauses(kernelsOp.get(), domInfo, postDomInfo);

  // Should contain the copyin from the kernels op
  EXPECT_EQ(dataClauses.size(), 1ul);
  EXPECT_EQ(dataClauses[0], copyinOp->getAccVar());
}

TEST_F(OpenACCUtilsTest, getDominatingDataClausesSerialOp) {
  // Test with SerialOp
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *funcBlock = funcOp->addEntryBlock();

  b.setInsertionPointToStart(funcBlock);

  // Create a memref
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a copyin op
  OwningOpRef<CopyinOp> copyinOp =
      CopyinOp::create(b, loc, varPtr, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"test_var");

  // Create a serial op
  OwningOpRef<SerialOp> serialOp = createEmptyOp<SerialOp>(b, loc);

  // Set the data clause operands
  serialOp->getDataClauseOperandsMutable().append(copyinOp->getAccVar());

  // Create dominance info
  DominanceInfo domInfo(funcOp.get());
  PostDominanceInfo postDomInfo(funcOp.get());

  // Get dominating data clauses
  auto dataClauses =
      getDominatingDataClauses(serialOp.get(), domInfo, postDomInfo);

  // Should contain the copyin from the serial op
  EXPECT_EQ(dataClauses.size(), 1ul);
  EXPECT_EQ(dataClauses[0], copyinOp->getAccVar());
}

TEST_F(OpenACCUtilsTest, getDominatingDataClausesEmpty) {
  // Test with no data clauses at all
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *funcBlock = funcOp->addEntryBlock();

  b.setInsertionPointToStart(funcBlock);

  // Create a parallel op with no data clauses
  OwningOpRef<ParallelOp> parallelOp = createEmptyOp<ParallelOp>(b, loc);

  // Create dominance info
  DominanceInfo domInfo(funcOp.get());
  PostDominanceInfo postDomInfo(funcOp.get());

  // Get dominating data clauses
  auto dataClauses =
      getDominatingDataClauses(parallelOp.get(), domInfo, postDomInfo);

  // Should be empty
  EXPECT_EQ(dataClauses.size(), 0ul);
}

//===----------------------------------------------------------------------===//
// isDeviceAccessibleValue Tests
//===----------------------------------------------------------------------===//

namespace {
static Value memrefViewFromBlockArgWithDeclare(OpBuilder &builder, Location loc,
                                               MLIRContext *ctx,
                                               DataClause clause,
                                               ModuleOp module,
                                               StringRef funcName) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());

  auto i8BufTy = MemRefType::get({40}, builder.getI8Type());
  auto viewTy = MemRefType::get({10}, builder.getI32Type());
  auto funcType = builder.getFunctionType({i8BufTy}, {});
  func::FuncOp funcOp = func::FuncOp::create(builder, loc, funcName, funcType);
  Block *entry = funcOp.addEntryBlock();

  builder.setInsertionPointToStart(entry);
  Value buf = entry->getArgument(0);
  Value c0 = arith::ConstantIndexOp::create(builder, loc, 0);
  memref::ViewOp viewOp =
      memref::ViewOp::create(builder, loc, viewTy, buf, c0, ValueRange{});
  viewOp->setDiscardableAttr(
      getDeclareAttrName(),
      DeclareAttr::get(ctx, DataClauseAttr::get(ctx, clause)));
  func::ReturnOp::create(builder, loc);
  return viewOp.getResult();
}
} // namespace

TEST_F(OpenACCUtilsTest, isDeviceValueMemrefGlobalAddressSpace) {
  // Test that a memref with GPU global address space is considered device data
  auto gpuAddressSpace =
      gpu::AddressSpaceAttr::get(&context, gpu::AddressSpace::Global);
  auto memrefTy =
      MemRefType::get({10}, b.getI32Type(), AffineMap(), gpuAddressSpace);

  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value val = allocOp->getResult();

  // Should return true since memref has GPU global address space
  EXPECT_TRUE(isDeviceAccessibleValue(val));
}

TEST_F(OpenACCUtilsTest, isDeviceValueMemrefWorkgroupAddressSpace) {
  // Test that a memref with GPU workgroup address space is considered device
  // data
  auto gpuAddressSpace =
      gpu::AddressSpaceAttr::get(&context, gpu::AddressSpace::Workgroup);
  auto memrefTy =
      MemRefType::get({10}, b.getI32Type(), AffineMap(), gpuAddressSpace);

  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value val = allocOp->getResult();

  // Should return true since memref has GPU workgroup address space
  EXPECT_TRUE(isDeviceAccessibleValue(val));
}

TEST_F(OpenACCUtilsTest, isDeviceValueMemrefPrivateAddressSpace) {
  // Test that a memref with GPU private address space is considered device
  // data
  auto gpuAddressSpace =
      gpu::AddressSpaceAttr::get(&context, gpu::AddressSpace::Private);
  auto memrefTy =
      MemRefType::get({10}, b.getI32Type(), AffineMap(), gpuAddressSpace);

  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value val = allocOp->getResult();

  // Should return true since memref has GPU private address space
  EXPECT_TRUE(isDeviceAccessibleValue(val));
}

TEST_F(OpenACCUtilsTest, isDeviceValueMemrefNoAddressSpace) {
  // Test that a regular memref without GPU address space is not device data
  auto memrefTy = MemRefType::get({10}, b.getI32Type());

  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value val = allocOp->getResult();

  // Should return false since memref has no GPU address space
  EXPECT_FALSE(isDeviceAccessibleValue(val));
}

TEST_F(OpenACCUtilsTest, isDeviceValueNonMappableType) {
  // Test with a non-mappable type (i32 value)
  OwningOpRef<arith::ConstantOp> constOp =
      arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(42));
  Value val = constOp->getResult();

  // Should return false since i32 is not a MappableType or PointerLikeType
  EXPECT_FALSE(isDeviceAccessibleValue(val));
}

TEST_F(OpenACCUtilsTest, isDeviceValueGlobalWithGPUAddressSpace) {
  // Test that memref.get_global referencing a global with GPU address space
  // is considered device data
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a memref type with GPU global address space
  auto gpuAddressSpace =
      gpu::AddressSpaceAttr::get(&context, gpu::AddressSpace::Global);
  auto memrefTy =
      MemRefType::get({10}, b.getI32Type(), AffineMap(), gpuAddressSpace);

  // Create a global op with the GPU address space memref type
  llvm::StringRef globalName = "device_global";
  OwningOpRef<memref::GlobalOp> globalOp = memref::GlobalOp::create(
      b, loc, globalName, /*sym_visibility=*/b.getStringAttr("public"),
      /*type=*/memrefTy, /*initial_value=*/Attribute(),
      /*constant=*/false, /*alignment=*/IntegerAttr());

  // Create a get_global that references the device global
  OwningOpRef<memref::GetGlobalOp> getGlobalOp =
      memref::GetGlobalOp::create(b, loc, memrefTy, globalName);
  Value val = getGlobalOp->getResult();

  // Should return true since the global has GPU address space
  EXPECT_TRUE(isDeviceAccessibleValue(val));
}

TEST_F(OpenACCUtilsTest, isDeviceValueGlobalWithoutGPUAddressSpace) {
  // Test that memref.get_global referencing a regular global is not device data
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a regular memref type without GPU address space
  auto memrefTy = MemRefType::get({10}, b.getI32Type());

  // Create a global op without GPU address space
  llvm::StringRef globalName = "host_global";
  OwningOpRef<memref::GlobalOp> globalOp = memref::GlobalOp::create(
      b, loc, globalName, /*sym_visibility=*/b.getStringAttr("public"),
      /*type=*/memrefTy, /*initial_value=*/Attribute(),
      /*constant=*/false, /*alignment=*/IntegerAttr());

  // Create a get_global that references the host global
  OwningOpRef<memref::GetGlobalOp> getGlobalOp =
      memref::GetGlobalOp::create(b, loc, memrefTy, globalName);
  Value val = getGlobalOp->getResult();

  // Should return false since the global has no GPU address space
  EXPECT_FALSE(isDeviceAccessibleValue(val));
}

TEST_F(OpenACCUtilsTest, isDeviceValueAccDeclareDeviceptr) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module->getBody());
  Value val = memrefViewFromBlockArgWithDeclare(
      b, loc, &context, DataClause::acc_deviceptr, module.get(),
      "test_memref_view_declare_devptr");
  EXPECT_TRUE(isDeviceAccessibleValue(val));
}

TEST_F(OpenACCUtilsTest, isDeviceValueAccDeclareNonDeviceptr) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module->getBody());
  Value val = memrefViewFromBlockArgWithDeclare(
      b, loc, &context, DataClause::acc_copyin, module.get(),
      "test_memref_view_declare_copyin");
  EXPECT_FALSE(isDeviceAccessibleValue(val));
}

//===----------------------------------------------------------------------===//
// isInDeviceMemoryValue Tests
//===----------------------------------------------------------------------===//

// For types that only establish device accessibility (such as a memref in a
// GPU address space) and do not override isInDeviceMemory, the default mirrors
// isDeviceAccessible: purely device-side storage stays in device memory.
TEST_F(OpenACCUtilsTest, isInDeviceMemoryMemrefGlobalAddressSpace) {
  auto gpuAddressSpace =
      gpu::AddressSpaceAttr::get(&context, gpu::AddressSpace::Global);
  auto memrefTy =
      MemRefType::get({10}, b.getI32Type(), AffineMap(), gpuAddressSpace);

  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value val = allocOp->getResult();

  // Device-side memref is both accessible and in device memory.
  EXPECT_TRUE(isDeviceAccessibleValue(val));
  EXPECT_TRUE(isInDeviceMemoryValue(val));
}

TEST_F(OpenACCUtilsTest, isInDeviceMemoryMemrefNoAddressSpace) {
  auto memrefTy = MemRefType::get({10}, b.getI32Type());

  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value val = allocOp->getResult();

  // A host memref is neither accessible nor in device memory.
  EXPECT_FALSE(isDeviceAccessibleValue(val));
  EXPECT_FALSE(isInDeviceMemoryValue(val));
}

TEST_F(OpenACCUtilsTest, isInDeviceMemoryAccDeclareDeviceptr) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module->getBody());
  Value val = memrefViewFromBlockArgWithDeclare(
      b, loc, &context, DataClause::acc_deviceptr, module.get(),
      "test_memref_view_declare_devptr_in_device_memory");
  // `deviceptr`-declared storage is already in device memory.
  EXPECT_TRUE(isInDeviceMemoryValue(val));
}

namespace {
// Test-only pointer-like model for storage that is device-accessible but not
// physically in device memory. This mirrors how a type backed by host-shared,
// on-demand-migrating storage behaves: the current device can reach it, so it
// is accessible, but because it is physically shared with the host it may
// migrate and therefore may not be in device memory - it must still be
// mapped/attached rather than treated as deviceptr.
struct AccessibleNotInDeviceMemoryModel
    : public PointerLikeType::ExternalModel<AccessibleNotInDeviceMemoryModel,
                                            VectorType> {
  Type getElementType(Type pointer) const {
    return cast<VectorType>(pointer).getElementType();
  }
  bool isDeviceAccessible(Type pointer, Value var,
                          SymbolTableCollection *symbolTables) const {
    return true;
  }
  bool isInDeviceMemory(Type pointer, Value var,
                        SymbolTableCollection *symbolTables) const {
    return false;
  }
};
} // namespace

// The essential accessibility-vs-residence split: a value can be device
// accessible yet not in device memory, in which case it must be mapped rather
// than classified as deviceptr. No built-in MLIR type diverges here (their
// isInDeviceMemory defaults to isDeviceAccessible), so use a test-only model.
TEST_F(OpenACCUtilsTest, isInDeviceMemoryAccessibleButNotInDeviceMemory) {
  VectorType::attachInterface<AccessibleNotInDeviceMemoryModel>(context);

  auto vecTy = VectorType::get({4}, b.getI32Type());
  auto zeroAttr = cast<TypedAttr>(b.getZeroAttr(vecTy));
  OwningOpRef<arith::ConstantOp> constOp =
      arith::ConstantOp::create(b, loc, zeroAttr);
  Value val = constOp->getResult();

  // Accessible from the device, but physically host-shared: must be mapped.
  EXPECT_TRUE(isDeviceAccessibleValue(val));
  EXPECT_FALSE(isInDeviceMemoryValue(val));
}

TEST_F(OpenACCUtilsTest, isInDeviceMemoryAccDeviceOps) {
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> hostAlloca =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value hostVal = hostAlloca->getResult();

  OwningOpRef<acc::AllocOp> accAlloc =
      acc::AllocOp::create(b, loc, memrefTy, b.getI32Type(), ValueRange{},
                           Value{}, /*asyncOnly=*/false);
  EXPECT_TRUE(isDeviceAccessibleValue(accAlloc->getResult()));
  EXPECT_TRUE(isInDeviceMemoryValue(accAlloc->getResult()));

  OwningOpRef<acc::GetDevicePtrOp> getDevPtr = acc::GetDevicePtrOp::create(
      b, loc, hostVal, /*structured=*/true, /*implicit=*/false);
  EXPECT_TRUE(isDeviceAccessibleValue(getDevPtr->getResult()));
  EXPECT_TRUE(isInDeviceMemoryValue(getDevPtr->getResult()));

  OwningOpRef<acc::UseDeviceOp> useDevice = acc::UseDeviceOp::create(
      b, loc, hostVal, /*structured=*/true, /*implicit=*/false);
  EXPECT_TRUE(isDeviceAccessibleValue(useDevice->getResult()));
  EXPECT_TRUE(isInDeviceMemoryValue(useDevice->getResult()));

  OwningOpRef<acc::DevicePtrOp> devPtr = acc::DevicePtrOp::create(
      b, loc, hostVal, /*structured=*/true, /*implicit=*/false);
  EXPECT_TRUE(isDeviceAccessibleValue(devPtr->getResult()));
  EXPECT_TRUE(isInDeviceMemoryValue(devPtr->getResult()));

  // A deviceptr wrapping host-shared storage (device-accessible, not in device
  // memory) remains host-addressable.
  VectorType::attachInterface<AccessibleNotInDeviceMemoryModel>(context);
  auto vecTy = VectorType::get({4}, b.getI32Type());
  auto zeroAttr = cast<TypedAttr>(b.getZeroAttr(vecTy));
  OwningOpRef<arith::ConstantOp> sharedVal =
      arith::ConstantOp::create(b, loc, zeroAttr);
  OwningOpRef<acc::DevicePtrOp> sharedDevPtr = acc::DevicePtrOp::create(
      b, loc, sharedVal->getResult(), /*structured=*/true, /*implicit=*/false);
  EXPECT_TRUE(isDeviceAccessibleValue(sharedDevPtr->getResult()));
  EXPECT_FALSE(isInDeviceMemoryValue(sharedDevPtr->getResult()));
}

//===----------------------------------------------------------------------===//
// isValidValueUse Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, isValidValueUseFromDataEntryOp) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function with a serial region
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *entryBlock = funcOp->addEntryBlock();
  b.setInsertionPointToStart(entryBlock);

  // Create a memref and a copyin operation
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  OwningOpRef<CopyinOp> copyinOp =
      CopyinOp::create(b, loc, varPtr, /*structured=*/true, /*implicit=*/false,
                       /*name=*/"test_var");
  Value dataClauseResult = copyinOp->getAccVar();

  // Create a serial region
  OwningOpRef<SerialOp> serialOp = createEmptyOp<SerialOp>(b, loc);
  Region &serialRegion = serialOp->getRegion();

  // Value from data entry op should be valid
  EXPECT_TRUE(isValidValueUse(dataClauseResult, serialRegion));
}

TEST_F(OpenACCUtilsTest, isValidValueUseDeviceData) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *entryBlock = funcOp->addEntryBlock();
  b.setInsertionPointToStart(entryBlock);

  // Create a memref with GPU address space (device data)
  auto gpuAddressSpace =
      gpu::AddressSpaceAttr::get(&context, gpu::AddressSpace::Global);
  auto memrefTy =
      MemRefType::get({10}, b.getI32Type(), AffineMap(), gpuAddressSpace);
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value deviceVal = allocOp->getResult();

  // Create a serial region
  OwningOpRef<SerialOp> serialOp = createEmptyOp<SerialOp>(b, loc);
  Region &serialRegion = serialOp->getRegion();

  // Device data should be valid
  EXPECT_TRUE(isValidValueUse(deviceVal, serialRegion));
}

TEST_F(OpenACCUtilsTest, isValidValueUseOnlyUsedByPrivate) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *entryBlock = funcOp->addEntryBlock();
  b.setInsertionPointToStart(entryBlock);

  // Create a memref
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  TypedValue<PointerLikeType> varPtr =
      cast<TypedValue<PointerLikeType>>(allocOp->getResult());

  // Create a serial region with a private clause using the variable
  OwningOpRef<SerialOp> serialOp = createEmptyOp<SerialOp>(b, loc);
  Region &serialRegion = serialOp->getRegion();
  Block *serialBlock = b.createBlock(&serialRegion);
  b.setInsertionPointToStart(serialBlock);

  OwningOpRef<PrivateOp> privateOp = PrivateOp::create(
      b, loc, varPtr, /*structured=*/true, /*implicit=*/false);

  // Value only used by private clause should be valid
  EXPECT_TRUE(isValidValueUse(varPtr, serialRegion));
}

TEST_F(OpenACCUtilsTest, isValidValueUseRegularValue) {
  // Create a module to hold a function
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *moduleBlock = module->getBody();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleBlock);

  // Create a function
  auto funcType = b.getFunctionType({}, {});
  OwningOpRef<func::FuncOp> funcOp =
      func::FuncOp::create(b, loc, "test_func", funcType);
  Block *entryBlock = funcOp->addEntryBlock();
  b.setInsertionPointToStart(entryBlock);

  // Create a regular memref without GPU address space
  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  OwningOpRef<memref::AllocaOp> allocOp =
      memref::AllocaOp::create(b, loc, memrefTy);
  Value regularVal = allocOp->getResult();

  // Create a serial region with a non-private use of the value
  OwningOpRef<SerialOp> serialOp = createEmptyOp<SerialOp>(b, loc);
  Region &serialRegion = serialOp->getRegion();
  Block *serialBlock = b.createBlock(&serialRegion);
  b.setInsertionPointToStart(serialBlock);

  // Add a function call to create a synthetic use of the value inside the
  // region
  func::CallOp::create(b, loc, "some_func", TypeRange{},
                       ValueRange{regularVal});

  // Regular value (not device data, not from data op, not private) should be
  // invalid
  EXPECT_FALSE(isValidValueUse(regularVal, serialRegion));
}

TEST_F(OpenACCUtilsTest, isValidValueUseRoutineArgument) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module->getBody());

  auto memrefTy = MemRefType::get({10}, b.getI32Type());
  auto funcType = b.getFunctionType({memrefTy}, {});
  auto funcOp = func::FuncOp::create(b, loc, "routine_func", funcType);
  funcOp->setDiscardableAttr(
      getRoutineInfoAttrName(),
      RoutineInfoAttr::get(&context,
                           {SymbolRefAttr::get(&context, "acc_routine")}));
  Block *entryBlock = funcOp.addEntryBlock();
  b.setInsertionPointToStart(entryBlock);

  auto serialOp = createEmptyOp<SerialOp>(b, loc);
  Block *serialBlock = b.createBlock(&serialOp.getRegion());
  b.setInsertionPointToStart(serialBlock);
  func::CallOp::create(b, loc, "use_arg", TypeRange{},
                       ValueRange{entryBlock->getArgument(0)});

  EXPECT_TRUE(
      isValidValueUse(entryBlock->getArgument(0), serialOp.getRegion()));
}

//===----------------------------------------------------------------------===//
// getOrCreateFirstprivateRecipe Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsTest, getOrCreateFirstprivateRecipeReuses) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module->getBody());
  auto funcOp = func::FuncOp::create(b, loc, "f", b.getFunctionType({}, {}));
  Block *funcBlock = funcOp.addEntryBlock();
  b.setInsertionPointToStart(funcBlock);
  auto memTy = MemRefType::get({4}, b.getF32Type());
  Value alloca = memref::AllocaOp::create(b, loc, memTy);

  auto created =
      getOrCreateFirstprivateRecipe(b, loc, *module, "fp_memref", alloca, "v");
  ASSERT_TRUE(created);
  EXPECT_EQ(created->getSymName(), "fp_memref");
  EXPECT_FALSE(created->getInitRegion().empty());
  EXPECT_FALSE(created->getCopyRegion().empty());
  // Creation must not leave the builder inside the recipe.
  EXPECT_EQ(b.getInsertionBlock(), funcBlock);

  auto reused =
      getOrCreateFirstprivateRecipe(b, loc, *module, "fp_memref", alloca, "v");
  ASSERT_TRUE(reused);
  EXPECT_EQ(reused->getOperation(), created->getOperation());

  unsigned count = 0;
  module->walk([&](FirstprivateRecipeOp) { ++count; });
  EXPECT_EQ(count, 1u);
}

TEST_F(OpenACCUtilsTest, getOrCreateFirstprivateRecipeUnsupportedType) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module->getBody());
  Value value = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1));

  auto recipe = getOrCreateFirstprivateRecipe(b, loc, *module, "fp_i32", value);
  EXPECT_FALSE(recipe);
  unsigned count = 0;
  module->walk([&](FirstprivateRecipeOp) { ++count; });
  EXPECT_EQ(count, 0u);
}
