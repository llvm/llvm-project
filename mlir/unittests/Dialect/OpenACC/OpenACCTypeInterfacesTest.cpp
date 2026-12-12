//===- OpenACCTypeInterfacesTest.cpp - Tests for OpenACC type interfaces -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConstantOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConversionOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/Extensions/AllExtensions.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::acc;
using namespace mlir::LLVM;

namespace {
/// Test model that attaches ReducibleType to IntegerType for testing purposes.
/// This only implements a small subset of reduction operators to exercise the
/// interface - a real implementation would handle all valid operators.
struct TestReducibleIntegerModel
    : public ReducibleType::ExternalModel<TestReducibleIntegerModel,
                                          IntegerType> {
  std::optional<arith::AtomicRMWKind>
  getAtomicRMWKind(Type type, ReductionOperator redOp) const {
    switch (redOp) {
    case ReductionOperator::AccAdd:
      return arith::AtomicRMWKind::addi;
    default:
      return std::nullopt;
    }
  }
};

/// Test model that attaches ReducibleType to IndexType to exercise
/// acc.reduction_accumulate with a non-integer/float/complex ReducibleType.
struct TestReducibleIndexModel
    : public ReducibleType::ExternalModel<TestReducibleIndexModel, IndexType> {
  std::optional<arith::AtomicRMWKind>
  getAtomicRMWKind(Type type, ReductionOperator redOp) const {
    if (redOp == ReductionOperator::AccAdd)
      return arith::AtomicRMWKind::addi;
    return std::nullopt;
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Test Fixture
//===----------------------------------------------------------------------===//

class OpenACCTypeInterfacesTest : public ::testing::Test {
protected:
  OpenACCTypeInterfacesTest() : context() {
    // Register the test external model before loading dialects.
    DialectRegistry registry;
    registry.addExtension(+[](MLIRContext *ctx, BuiltinDialect *dialect) {
      IntegerType::attachInterface<TestReducibleIntegerModel>(*ctx);
      IndexType::attachInterface<TestReducibleIndexModel>(*ctx);
    });
    context.appendDialectRegistry(registry);
    DialectRegistry extensions;
    acc::registerAllExtensions(extensions);
    context.appendDialectRegistry(extensions);
    context
        .loadDialect<acc::OpenACCDialect, arith::ArithDialect,
                     memref::MemRefDialect, func::FuncDialect, LLVMDialect>();
  }

  MLIRContext context;
};

//===----------------------------------------------------------------------===//
// ReducibleType Interface Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCTypeInterfacesTest, ReducibleTypeGetAtomicRMWKindAdd) {
  Type i32Type = IntegerType::get(&context, 32);
  auto reducible = dyn_cast<ReducibleType>(i32Type);
  ASSERT_TRUE(reducible != nullptr);

  auto kind = reducible.getAtomicRMWKind(ReductionOperator::AccAdd);
  ASSERT_TRUE(kind.has_value());
  EXPECT_EQ(*kind, arith::AtomicRMWKind::addi);
}

TEST_F(OpenACCTypeInterfacesTest, ReducibleTypeGetAtomicRMWKindUnsupported) {
  // Test that unsupported reduction operators return nullopt.
  Type i32Type = IntegerType::get(&context, 32);
  auto reducible = dyn_cast<ReducibleType>(i32Type);
  ASSERT_TRUE(reducible != nullptr);

  // The test model only implements AccAdd, so other operators return nullopt.
  auto mulKind = reducible.getAtomicRMWKind(ReductionOperator::AccMul);
  EXPECT_FALSE(mulKind.has_value());

  auto noneKind = reducible.getAtomicRMWKind(ReductionOperator::AccNone);
  EXPECT_FALSE(noneKind.has_value());
}

TEST_F(OpenACCTypeInterfacesTest, ReducibleTypeGetReductionOperatorDefault) {
  // The test model does not override getReductionOperator, so the default
  // implementation returns nullopt.
  Type i32Type = IntegerType::get(&context, 32);
  auto reducible = dyn_cast<ReducibleType>(i32Type);
  ASSERT_TRUE(reducible != nullptr);

  OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(&context));
  EXPECT_FALSE(reducible.getReductionOperator(module.get()).has_value());
}

TEST_F(OpenACCTypeInterfacesTest, NonReducibleTypeReturnsNull) {
  // Test that a type without the interface attached returns nullptr.
  Type f32Type = Float32Type::get(&context);
  auto reducible = dyn_cast<ReducibleType>(f32Type);
  EXPECT_TRUE(reducible == nullptr);
}

TEST_F(OpenACCTypeInterfacesTest, ReductionAccumulateWithReducibleType) {
  Location loc = UnknownLoc::get(&context);
  Type idxType = IndexType::get(&context);
  Type i64Type = IntegerType::get(&context, 64);
  auto parDims = acc::GPUParallelDimsAttr::get(
      &context, {acc::GPUParallelDimAttr::threadXDim(&context)});
  auto redOp =
      acc::ReductionOperatorAttr::get(&context, acc::ReductionOperator::AccAdd);

  auto verifyAccumulate = [&](Type memElemTy) -> LogicalResult {
    OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
    OpBuilder builder(module->getBodyRegion());
    func::FuncOp fn = func::FuncOp::create(builder, loc, "test_accum",
                                           builder.getFunctionType({}, {}));
    Block *block = fn.addEntryBlock();
    builder.setInsertionPointToStart(block);

    Value val = arith::ConstantIndexOp::create(builder, loc, 1);
    Value mem =
        memref::AllocaOp::create(builder, loc, MemRefType::get({}, memElemTy));
    acc::ReductionAccumulateOp::create(builder, loc, val, mem, redOp, parDims);
    func::ReturnOp::create(builder, loc);
    return verify(module.get());
  };

  // Matching value and memref element type (index -> memref<index>) is valid.
  EXPECT_TRUE(succeeded(verifyAccumulate(idxType)));
  // Mismatched element type (index -> memref<i64>) is rejected.
  context.getDiagEngine().registerHandler(
      [](Diagnostic &) { return success(); });
  EXPECT_TRUE(failed(verifyAccumulate(i64Type)));
}

//===----------------------------------------------------------------------===//
// PointerLikeType::genCast tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGenCastMemrefIdentity) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(module->getBodyRegion());
  func::FuncOp fn = func::FuncOp::create(builder, loc, "cast_identity",
                                         builder.getFunctionType({}, {}));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);

  auto memTy = MemRefType::get({}, builder.getF32Type());
  memref::AllocaOp alloca = memref::AllocaOp::create(builder, loc, memTy);
  Value v = alloca.getResult();
  auto ptrLike = cast<PointerLikeType>(v.getType());
  Value out = ptrLike.genCast(builder, loc, v, memTy);
  ASSERT_TRUE(out);
  EXPECT_EQ(out, v);
}

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGenCastMemrefStaticToDynamic) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(module->getBodyRegion());
  func::FuncOp fn = func::FuncOp::create(builder, loc, "cast_memref",
                                         builder.getFunctionType({}, {}));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);

  auto srcTy = MemRefType::get({4}, builder.getF32Type());
  auto dstTy = MemRefType::get({ShapedType::kDynamic}, builder.getF32Type());
  memref::AllocaOp alloca = memref::AllocaOp::create(builder, loc, srcTy);
  Value v = alloca.getResult();
  auto ptrLike = cast<PointerLikeType>(v.getType());
  Value out = ptrLike.genCast(builder, loc, v, dstTy);
  ASSERT_TRUE(out);
  EXPECT_EQ(out.getType(), dstTy);
  ASSERT_TRUE(isa<memref::CastOp>(out.getDefiningOp()));
}

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGenCastMemrefMemorySpace) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(module->getBodyRegion());
  func::FuncOp fn = func::FuncOp::create(builder, loc, "cast_memref_memspace",
                                         builder.getFunctionType({}, {}));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);

  Attribute msHost = builder.getI32IntegerAttr(0);
  Attribute msDev = builder.getI32IntegerAttr(1);
  auto srcTy = MemRefType::get({4}, builder.getF32Type(), AffineMap(), msHost);
  auto dstTy = MemRefType::get({4}, builder.getF32Type(), AffineMap(), msDev);
  memref::AllocaOp alloca = memref::AllocaOp::create(builder, loc, srcTy);
  Value v = alloca.getResult();
  auto ptrLike = cast<PointerLikeType>(v.getType());
  Value out = ptrLike.genCast(builder, loc, v, dstTy);
  ASSERT_TRUE(out);
  EXPECT_EQ(out.getType(), dstTy);
  ASSERT_TRUE(isa<memref::MemorySpaceCastOp>(out.getDefiningOp()));
}

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGenCastLLVMPtrAddrSpace) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(module->getBodyRegion());
  func::FuncOp fn = func::FuncOp::create(builder, loc, "cast_llvm_addrspace",
                                         builder.getFunctionType({}, {}));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);

  Type ptrAs0 = LLVMPointerType::get(&context, 0);
  Type ptrAs3 = LLVMPointerType::get(&context, 3);
  Value v = UndefOp::create(builder, loc, ptrAs0);
  auto ptrLike = cast<PointerLikeType>(ptrAs0);
  Value out = ptrLike.genCast(builder, loc, v, ptrAs3);
  ASSERT_TRUE(out);
  EXPECT_EQ(out.getType(), ptrAs3);
  ASSERT_TRUE(isa<AddrSpaceCastOp>(out.getDefiningOp()));
}

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGenCastLLVMPtrSameAddrSpaceNoOp) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(module->getBodyRegion());
  func::FuncOp fn = func::FuncOp::create(builder, loc, "cast_llvm_same_as",
                                         builder.getFunctionType({}, {}));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);

  Type ptrTy = LLVMPointerType::get(&context, 2);
  Value v = UndefOp::create(builder, loc, ptrTy);
  auto ptrLike = cast<PointerLikeType>(ptrTy);
  Value out = ptrLike.genCast(builder, loc, v, ptrTy);
  ASSERT_TRUE(out);
  EXPECT_EQ(out, v);
}

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGenCastLLVMPtrToI64) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(module->getBodyRegion());
  func::FuncOp fn = func::FuncOp::create(builder, loc, "cast_llvm_ptrtoint",
                                         builder.getFunctionType({}, {}));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);

  Type ptrTy = LLVMPointerType::get(&context, 0);
  Type i64Ty = builder.getI64Type();
  Value v = UndefOp::create(builder, loc, ptrTy);
  auto ptrLike = cast<PointerLikeType>(ptrTy);
  Value out = ptrLike.genCast(builder, loc, v, i64Ty);
  ASSERT_TRUE(out);
  EXPECT_EQ(out.getType(), i64Ty);
  ASSERT_TRUE(isa<PtrToIntOp>(out.getDefiningOp()));
}

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGenCastLLVMIntToPtrFromI64) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(module->getBodyRegion());
  func::FuncOp fn = func::FuncOp::create(builder, loc, "cast_llvm_inttoptr",
                                         builder.getFunctionType({}, {}));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);

  Type ptrTy = LLVMPointerType::get(&context, 0);
  Value v = arith::ConstantIntOp::create(builder, loc, builder.getI64Type(), 0);
  auto ptrLike = cast<PointerLikeType>(ptrTy);
  Value out = ptrLike.genCast(builder, loc, v, ptrTy);
  ASSERT_TRUE(out);
  EXPECT_EQ(out.getType(), ptrTy);
  ASSERT_TRUE(isa<IntToPtrOp>(out.getDefiningOp()));
}

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGenCastLLVMIntToPtrFromIndex) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(module->getBodyRegion());
  func::FuncOp fn =
      func::FuncOp::create(builder, loc, "cast_llvm_index_inttoptr",
                           builder.getFunctionType({}, {}));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);

  Type ptrTy = LLVMPointerType::get(&context, 0);
  Value v = arith::ConstantIndexOp::create(builder, loc, 0);
  auto ptrLike = cast<PointerLikeType>(ptrTy);
  Value out = ptrLike.genCast(builder, loc, v, ptrTy);
  ASSERT_TRUE(out);
  EXPECT_EQ(out.getType(), ptrTy);
  auto intToPtr = dyn_cast<IntToPtrOp>(out.getDefiningOp());
  ASSERT_TRUE(intToPtr);
  EXPECT_TRUE(isa<arith::IndexCastUIOp>(intToPtr.getArg().getDefiningOp()));
}

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGenCastPrivateTypeToMemref) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(module->getBodyRegion());
  func::FuncOp fn = func::FuncOp::create(builder, loc, "cast_private_to_memref",
                                         builder.getFunctionType({}, {}));
  Block *block = fn.addEntryBlock();
  builder.setInsertionPointToStart(block);

  Type privateTy = PrivateType::get(&context, builder.getI8Type());
  Type memrefTy = MemRefType::get({ShapedType::kDynamic}, builder.getI8Type());
  Value handle = UndefOp::create(builder, loc, privateTy);
  auto ptrLike = cast<PointerLikeType>(privateTy);
  Value out = ptrLike.genCast(builder, loc, handle, memrefTy);
  ASSERT_TRUE(out);
  EXPECT_EQ(out.getType(), memrefTy);
  auto unwrap = dyn_cast<UnwrapPrivateOp>(out.getDefiningOp());
  ASSERT_TRUE(unwrap);
  EXPECT_EQ(unwrap.getHandle(), handle);
}

//===----------------------------------------------------------------------===//
// PointerLikeType::getAsMemRefType tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGetAsMemRefTypeRankedMemref) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);

  auto memTy = MemRefType::get({4, 8}, Float32Type::get(&context));
  auto ptrLike = cast<PointerLikeType>(memTy);
  EXPECT_EQ(ptrLike.getAsMemRefType(*module), memTy);
}

TEST_F(OpenACCTypeInterfacesTest, PointerLikeGetAsMemRefTypeUnrankedMemref) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);

  auto unrankedTy =
      UnrankedMemRefType::get(Float32Type::get(&context), /*memorySpace=*/0);
  auto ptrLike = cast<PointerLikeType>(unrankedTy);
  EXPECT_FALSE(ptrLike.getAsMemRefType(*module));
}

TEST_F(OpenACCTypeInterfacesTest,
       PointerLikeGetAsMemRefTypePrivateTypeMemrefBase) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);

  Type memrefTy = MemRefType::get({10}, IntegerType::get(&context, 64));
  Type privateTy = PrivateType::get(&context, memrefTy);
  auto ptrLike = cast<PointerLikeType>(privateTy);
  EXPECT_EQ(ptrLike.getAsMemRefType(*module), memrefTy);
}

TEST_F(OpenACCTypeInterfacesTest,
       PointerLikeGetAsMemRefTypePrivateTypeNonMemrefBase) {
  Location loc = UnknownLoc::get(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);

  Type privateTy = PrivateType::get(&context, IntegerType::get(&context, 8));
  auto ptrLike = cast<PointerLikeType>(privateTy);
  EXPECT_FALSE(ptrLike.getAsMemRefType(*module));
}
