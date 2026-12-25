//===- OpenACCUtilsPrivatizationTest.cpp - Privatization utility tests ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/OpenACCUtilsPrivatization.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/Extensions/AllExtensions.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::acc;

//===----------------------------------------------------------------------===//
// Test Fixture
//===----------------------------------------------------------------------===//

class OpenACCUtilsPrivatizationTest : public ::testing::Test {
protected:
  OpenACCUtilsPrivatizationTest()
      : b(&context), loc(UnknownLoc::get(&context)) {
    DialectRegistry extensions;
    acc::registerAllExtensions(extensions);
    context.appendDialectRegistry(extensions);
    context.loadDialect<acc::OpenACCDialect, arith::ArithDialect,
                        func::FuncDialect, memref::MemRefDialect>();
  }

  void SetUp() override {
    module = ModuleOp::create(b, loc);
    b.setInsertionPointToStart(module->getBody());
  }

  /// Creates a function with an entry block at the end of \p parent and sets
  /// the insertion point to the start of that block.
  func::FuncOp createFunc(ModuleOp parent, StringRef name) {
    b.setInsertionPointToEnd(parent.getBody());
    auto funcOp =
        func::FuncOp::create(b, loc, name, FunctionType::get(&context, {}, {}));
    b.setInsertionPointToStart(funcOp.addEntryBlock());
    return funcOp;
  }

  /// Creates a `memref.global` named \p name at the start of \p parent.
  memref::GlobalOp createGlobal(ModuleOp parent, StringRef name,
                                bool isPrivate) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(parent.getBody());
    return memref::GlobalOp::create(
        b, loc, name,
        /*sym_visibility=*/
        isPrivate ? b.getStringAttr("private") : StringAttr(),
        /*type=*/memTy, /*initial_value=*/b.getUnitAttr(),
        /*constant=*/false, /*alignment=*/IntegerAttr());
  }

  memref::GetGlobalOp createGetGlobal(StringRef name) {
    return memref::GetGlobalOp::create(b, loc, memTy, name);
  }

  MLIRContext context;
  OpBuilder b;
  Location loc;
  OwningOpRef<ModuleOp> module;
  MemRefType memTy = MemRefType::get({4}, Float32Type::get(&context));
};

//===----------------------------------------------------------------------===//
// collectPassThroughResults Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsPrivatizationTest, passThroughViewSource) {
  createFunc(*module, "f");
  Value alloca = memref::AllocaOp::create(b, loc, memTy);
  auto cast = memref::CastOp::create(
      b, loc, MemRefType::get({ShapedType::kDynamic}, b.getF32Type()), alloca);

  SmallVector<Value> results;
  EXPECT_TRUE(collectPassThroughResults(cast, alloca, results));
  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0], cast.getResult());
}

TEST_F(OpenACCUtilsPrivatizationTest, passThroughDataClause) {
  createFunc(*module, "f");
  Value alloca = memref::AllocaOp::create(b, loc, memTy);
  auto copyin = CopyinOp::create(b, loc, alloca, /*structured=*/true,
                                 /*implicit=*/false);

  SmallVector<Value> results;
  EXPECT_TRUE(collectPassThroughResults(copyin, alloca, results));
  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0], copyin.getAccVar());
}

TEST_F(OpenACCUtilsPrivatizationTest, passThroughReductionInitYield) {
  createFunc(*module, "f");
  Value var = memref::AllocaOp::create(b, loc, memTy);
  auto init = ReductionInitOp::create(b, loc, var, ReductionOperator::AccAdd);
  b.setInsertionPointToStart(&init.getRegion().emplaceBlock());
  Value priv = memref::AllocaOp::create(b, loc, memTy);
  auto yield = YieldOp::create(b, loc, ValueRange{priv});

  SmallVector<Value> results;
  EXPECT_TRUE(collectPassThroughResults(yield, priv, results));
  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0], init.getResult());
}

TEST_F(OpenACCUtilsPrivatizationTest, noPassThroughToNonPointerResult) {
  createFunc(*module, "f");
  Value alloca = memref::AllocaOp::create(b, loc, memTy);
  auto dim = memref::DimOp::create(b, loc, alloca, 0);

  SmallVector<Value> results;
  EXPECT_FALSE(collectPassThroughResults(dim, alloca, results));
  EXPECT_TRUE(results.empty());
}

//===----------------------------------------------------------------------===//
// findAllocationRoot Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsPrivatizationTest, rootThroughView) {
  createFunc(*module, "f");
  Value alloca = memref::AllocaOp::create(b, loc, memTy);
  Value cast = memref::CastOp::create(
      b, loc, MemRefType::get({ShapedType::kDynamic}, b.getF32Type()), alloca);

  EXPECT_EQ(findAllocationRoot(alloca), alloca);
  EXPECT_EQ(findAllocationRoot(cast), alloca);
}

TEST_F(OpenACCUtilsPrivatizationTest, rootThroughReductionInit) {
  createFunc(*module, "f");
  Value var = memref::AllocaOp::create(b, loc, memTy);
  auto init = ReductionInitOp::create(b, loc, var, ReductionOperator::AccAdd);
  b.setInsertionPointToStart(&init.getRegion().emplaceBlock());
  Value priv = memref::AllocaOp::create(b, loc, memTy);
  YieldOp::create(b, loc, ValueRange{priv});

  EXPECT_EQ(findAllocationRoot(init.getResult()), priv);
}

TEST_F(OpenACCUtilsPrivatizationTest, noRootForBlockArgument) {
  b.setInsertionPointToEnd(module->getBody());
  auto funcOp = func::FuncOp::create(b, loc, "f",
                                     FunctionType::get(&context, {memTy}, {}));
  Block *entry = funcOp.addEntryBlock();

  EXPECT_FALSE(findAllocationRoot(entry->getArgument(0)));
}

TEST_F(OpenACCUtilsPrivatizationTest, rootForPrivateGlobalInOneFunction) {
  createGlobal(*module, "g", /*isPrivate=*/true);
  createFunc(*module, "f");
  Value addr1 = createGetGlobal("g");
  Value addr2 = createGetGlobal("g");

  SymbolTable symTab(*module);
  SymbolTableCollection symbolTables;
  SymbolUserMap symbolUsers(symbolTables, *module);

  // Without a symbol table, an address-of-global is not a root.
  EXPECT_FALSE(findAllocationRoot(addr1));
  EXPECT_EQ(findAllocationRoot(addr1, &symTab), addr1);
  EXPECT_EQ(findAllocationRoot(addr2, &symTab, &symbolUsers), addr2);
}

TEST_F(OpenACCUtilsPrivatizationTest, noRootForPublicGlobal) {
  createGlobal(*module, "g", /*isPrivate=*/false);
  createFunc(*module, "f");
  Value addr = createGetGlobal("g");

  SymbolTable symTab(*module);
  EXPECT_FALSE(findAllocationRoot(addr, &symTab));
}

TEST_F(OpenACCUtilsPrivatizationTest, noRootForGlobalInTwoFunctions) {
  createGlobal(*module, "g", /*isPrivate=*/true);
  createFunc(*module, "f1");
  Value addr = createGetGlobal("g");
  createFunc(*module, "f2");
  createGetGlobal("g");

  SymbolTable symTab(*module);
  SymbolTableCollection symbolTables;
  SymbolUserMap symbolUsers(symbolTables, *module);

  EXPECT_FALSE(findAllocationRoot(addr, &symTab));
  EXPECT_FALSE(findAllocationRoot(addr, &symTab, &symbolUsers));
}

//===----------------------------------------------------------------------===//
// collectOtherAddressOfs Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsPrivatizationTest, otherAddressOfs) {
  createGlobal(*module, "g", /*isPrivate=*/true);
  createFunc(*module, "f");
  auto addr1 = createGetGlobal("g");
  auto addr2 = createGetGlobal("g");

  SymbolTable symTab(*module);
  SymbolTableCollection symbolTables;
  SymbolUserMap symbolUsers(symbolTables, *module);
  auto addrOfIface = cast<AddressOfGlobalOpInterface>(addr1.getOperation());

  SmallVector<AddressOfGlobalOpInterface> others;
  EXPECT_TRUE(collectOtherAddressOfs(addrOfIface, symTab,
                                     /*symbolUsers=*/nullptr, others));
  ASSERT_EQ(others.size(), 1u);
  EXPECT_EQ(others[0].getOperation(), addr2.getOperation());

  others.clear();
  EXPECT_TRUE(
      collectOtherAddressOfs(addrOfIface, symTab, &symbolUsers, others));
  ASSERT_EQ(others.size(), 1u);
  EXPECT_EQ(others[0].getOperation(), addr2.getOperation());
}

TEST_F(OpenACCUtilsPrivatizationTest, noOtherAddressOfsWithUnknownUsers) {
  context.allowUnregisteredDialects();
  createGlobal(*module, "g", /*isPrivate=*/true);
  createFunc(*module, "f");
  auto addr = createGetGlobal("g");

  // An unregistered operation with one region may be a symbol table that
  // references the global, so its uses cannot be determined.
  b.setInsertionPointToEnd(module->getBody());
  OperationState state(loc, "test.unknown_region");
  state.addRegion();
  b.create(state);

  SymbolTable symTab(*module);
  SymbolTableCollection symbolTables;
  SymbolUserMap symbolUsers(symbolTables, *module);
  auto addrOfIface = cast<AddressOfGlobalOpInterface>(addr.getOperation());

  SmallVector<AddressOfGlobalOpInterface> others;
  EXPECT_FALSE(collectOtherAddressOfs(addrOfIface, symTab,
                                      /*symbolUsers=*/nullptr, others));
  EXPECT_FALSE(
      collectOtherAddressOfs(addrOfIface, symTab, &symbolUsers, others));
}

TEST_F(OpenACCUtilsPrivatizationTest, otherAddressOfsIgnoreNestedSameName) {
  createGlobal(*module, "g", /*isPrivate=*/true);
  createFunc(*module, "f");
  auto addr = createGetGlobal("g");

  // A nested module with its own `@g` and a use of it.
  b.setInsertionPointToEnd(module->getBody());
  auto inner = ModuleOp::create(b, loc, StringRef("inner"));
  createGlobal(inner, "g", /*isPrivate=*/true);
  createFunc(inner, "f");
  createGetGlobal("g");

  SymbolTable symTab(*module);
  SymbolTableCollection symbolTables;
  SymbolUserMap symbolUsers(symbolTables, *module);
  auto addrOfIface = cast<AddressOfGlobalOpInterface>(addr.getOperation());

  SmallVector<AddressOfGlobalOpInterface> others;
  EXPECT_TRUE(
      collectOtherAddressOfs(addrOfIface, symTab, &symbolUsers, others));
  EXPECT_TRUE(others.empty());
}

//===----------------------------------------------------------------------===//
// getCanonicalBase Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsPrivatizationTest, canonicalBaseThroughViewAndDataClause) {
  createFunc(*module, "f");
  Value alloca = memref::AllocaOp::create(b, loc, memTy);
  Value cast = memref::CastOp::create(
      b, loc, MemRefType::get({ShapedType::kDynamic}, b.getF32Type()), alloca);
  auto copyin = CopyinOp::create(b, loc, cast, /*structured=*/true,
                                 /*implicit=*/false);

  EXPECT_EQ(getCanonicalBase(alloca, /*followCompleteView=*/false), alloca);
  EXPECT_EQ(getCanonicalBase(cast, /*followCompleteView=*/false), alloca);
  EXPECT_EQ(getCanonicalBase(copyin.getAccVar(), /*followCompleteView=*/false),
            alloca);
}

TEST_F(OpenACCUtilsPrivatizationTest, canonicalBaseOfBlockArgument) {
  b.setInsertionPointToEnd(module->getBody());
  auto funcOp = func::FuncOp::create(b, loc, "f",
                                     FunctionType::get(&context, {memTy}, {}));
  Value arg = funcOp.addEntryBlock()->getArgument(0);

  EXPECT_EQ(getCanonicalBase(arg, /*followCompleteView=*/true), arg);
}

//===----------------------------------------------------------------------===//
// getNonRecursiveModRef Tests
//===----------------------------------------------------------------------===//

TEST_F(OpenACCUtilsPrivatizationTest, nonRecursiveModRefLoadAndStore) {
  createFunc(*module, "f");
  auto scalarTy = MemRefType::get({}, b.getF32Type());
  Value a = memref::AllocaOp::create(b, loc, scalarTy);
  Value other = memref::AllocaOp::create(b, loc, scalarTy);
  auto load = memref::LoadOp::create(b, loc, a, ValueRange{});
  auto store = memref::StoreOp::create(b, loc, load, a, ValueRange{});

  AliasAnalysis aa(module->getOperation());
  EXPECT_EQ(getNonRecursiveModRef(aa, load, a), ModRefResult::getRef());
  EXPECT_EQ(getNonRecursiveModRef(aa, store, a), ModRefResult::getMod());
  EXPECT_EQ(getNonRecursiveModRef(aa, load, other),
            ModRefResult::getNoModRef());
  EXPECT_EQ(getNonRecursiveModRef(aa, store, other),
            ModRefResult::getNoModRef());
}

TEST_F(OpenACCUtilsPrivatizationTest, nonRecursiveModRefUnknownOp) {
  context.allowUnregisteredDialects();
  createFunc(*module, "f");
  Value a = memref::AllocaOp::create(b, loc, memTy);
  OperationState state(loc, "test.unknown");
  state.addOperands(a);
  Operation *unknown = b.create(state);

  AliasAnalysis aa(module->getOperation());
  EXPECT_EQ(getNonRecursiveModRef(aa, unknown, a),
            ModRefResult::getModAndRef());
}
