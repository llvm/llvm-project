//===- FIROpenACCPointerViewOpInterfaceTest.cpp - pointer view ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/OpenACC/Support/RegisterOpenACCExtensions.h"
#include "flang/Optimizer/Support/InitFIR.h"

using namespace mlir;

struct FIROpenACCPointerViewOpInterfaceTest : public testing::Test {
  void SetUp() override {
    DialectRegistry registry;
    fir::acc::registerOpenACCExtensions(registry);
    context.appendDialectRegistry(registry);
    fir::support::loadDialects(context);
    module = ModuleOp::create(UnknownLoc::get(&context));
  }

  Block *addFunc(StringRef name, TypeRange inputs) {
    OpBuilder builder(module->getBodyRegion());
    auto func = func::FuncOp::create(
        builder, module->getLoc(), name, builder.getFunctionType(inputs, {}));
    return func.addEntryBlock();
  }

  MLIRContext context;
  OwningOpRef<ModuleOp> module;
};

TEST_F(FIROpenACCPointerViewOpInterfaceTest, ConvertForwardsSource) {
  Type i32 = IntegerType::get(&context, 32);
  auto refTy = fir::ReferenceType::get(i32);
  Block *entry = addFunc("convert_view", {refTy});
  OpBuilder builder(entry, entry->begin());
  auto convert = fir::ConvertOp::create(
      builder, module->getLoc(), refTy, entry->getArgument(0));

  auto view = dyn_cast<acc::PointerViewOpInterface>(convert.getOperation());
  ASSERT_TRUE(view);
  EXPECT_EQ(view.getViewSource(convert->getResult(0)), entry->getArgument(0));
}

TEST_F(FIROpenACCPointerViewOpInterfaceTest, CoordinateForwardsBase) {
  Type i32 = IntegerType::get(&context, 32);
  auto refTy = fir::ReferenceType::get(i32);
  auto idxTy = IndexType::get(&context);
  Block *entry = addFunc("coordinate_view", {refTy, idxTy});
  OpBuilder builder(entry, entry->begin());
  Value base = entry->getArgument(0);
  auto coordinate = fir::CoordinateOp::create(
      builder, module->getLoc(), refTy, base, entry->getArgument(1));

  auto view = dyn_cast<acc::PointerViewOpInterface>(coordinate.getOperation());
  ASSERT_TRUE(view);
  EXPECT_EQ(view.getViewSource(coordinate->getResult(0)), base);
}

TEST_F(FIROpenACCPointerViewOpInterfaceTest, StoreIsNotAPointerView) {
  Type i32 = IntegerType::get(&context, 32);
  auto refTy = fir::ReferenceType::get(i32);
  Block *entry = addFunc("store_not_view", {i32, refTy});
  OpBuilder builder(entry, entry->begin());
  auto store = fir::StoreOp::create(
      builder, module->getLoc(), entry->getArgument(0), entry->getArgument(1));
  EXPECT_FALSE(isa<acc::PointerViewOpInterface>(store.getOperation()));
}
