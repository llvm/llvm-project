//===- FIROpenACCCallLikeOpInterfaceTest.cpp - call interface
//-----------------===//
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
#include "mlir/IR/SymbolTable.h"
#include "flang/Optimizer/Dialect/CUF/Attributes/CUFAttr.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIROpsSupport.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/OpenACC/Support/RegisterOpenACCExtensions.h"
#include "flang/Optimizer/Support/InitFIR.h"
#include "flang/Optimizer/Support/InternalNames.h"

using namespace mlir;

namespace {

struct FIROpenACCCallLikeOpInterfaceTest : public testing::Test {
  void SetUp() override {
    DialectRegistry registry;
    fir::acc::registerOpenACCExtensions(registry);
    context.appendDialectRegistry(registry);
    fir::support::loadDialects(context);
    module = ModuleOp::create(UnknownLoc::get(&context));
  }

  Value declare(OpBuilder &builder, Value memref, StringRef uniqName,
      fir::FortranVariableFlagsAttr attrs = {}) {
    return fir::DeclareOp::create(builder, memref.getLoc(), memref.getType(),
        memref, /*shape=*/Value{}, /*typeParams=*/ValueRange{},
        /*dummy_scope=*/nullptr, /*storage=*/nullptr, /*storage_offset=*/0,
        builder.getStringAttr(uniqName), attrs,
        /*data_attr=*/cuf::DataAttributeAttr{},
        /*dummy_arg_no=*/IntegerAttr{},
        /*scope=*/nullptr)
        .getResult();
  }

  /// A scalar local in its own function. The name is a Fortran variable.
  Value declareLocal(fir::FortranVariableFlagsAttr attrs = {}) {
    OpBuilder builder(&context);
    Location loc = builder.getUnknownLoc();
    builder.setInsertionPointToEnd(module->getBody());
    auto func = func::FuncOp::create(builder, loc,
        "fn" + std::to_string(nextFunc++), builder.getFunctionType({}, {}));
    builder.setInsertionPointToStart(func.addEntryBlock());
    Value addr = fir::AllocaOp::create(builder, loc, builder.getI32Type());
    return declare(
        builder, addr, fir::NameUniquer::doVariable({}, {}, 0, "x"), attrs);
  }

  fir::CallOp callDirect(Value arg, StringRef callee) {
    OpBuilder builder(arg.getContext());
    builder.setInsertionPointAfter(arg.getDefiningOp());
    return fir::CallOp::create(builder, arg.getLoc(),
        FlatSymbolRefAttr::get(arg.getContext(), callee),
        llvm::ArrayRef<Type>{}, ValueRange{arg});
  }

  MLIRContext context;
  OwningOpRef<ModuleOp> module;
  unsigned nextFunc = 0;
};

// fir.call @_QPcallee(%x): a source procedure receives the local.
TEST_F(FIROpenACCCallLikeOpInterfaceTest, UserProcedureArgument) {
  Value var = declareLocal();
  fir::CallOp call =
      callDirect(var, fir::NameUniquer::doProcedure({}, {}, "callee"));
  auto iface = dyn_cast<acc::CallLikeOpInterface>(call.getOperation());
  ASSERT_TRUE(iface);
  EXPECT_TRUE(iface.isAddressNotCaptured(var, var, /*symbolTable=*/nullptr));
}

// The same call, asked about a value it does not receive.
TEST_F(FIROpenACCCallLikeOpInterfaceTest, ValueThatIsNotAnArgument) {
  Value var = declareLocal();
  OpBuilder builder(var.getContext());
  builder.setInsertionPointAfter(var.getDefiningOp());
  auto call = fir::CallOp::create(builder, var.getLoc(),
      FlatSymbolRefAttr::get(
          &context, fir::NameUniquer::doProcedure({}, {}, "callee")),
      llvm::ArrayRef<Type>{}, ValueRange{});
  auto iface = dyn_cast<acc::CallLikeOpInterface>(call.getOperation());
  ASSERT_TRUE(iface);
  EXPECT_FALSE(iface.isAddressNotCaptured(var, var, /*symbolTable=*/nullptr));
}

// fir.call @_FortranAStopStatementText(%x): a runtime entry may keep it.
TEST_F(FIROpenACCCallLikeOpInterfaceTest, RuntimeCall) {
  Value var = declareLocal();
  fir::CallOp call = callDirect(var, "_FortranAStopStatementText");
  auto iface = dyn_cast<acc::CallLikeOpInterface>(call.getOperation());
  ASSERT_TRUE(iface);
  EXPECT_FALSE(iface.isAddressNotCaptured(var, var, /*symbolTable=*/nullptr));
}

// proc_attrs<bind_c> is still a source procedure, whatever the symbol spells.
TEST_F(FIROpenACCCallLikeOpInterfaceTest, BindCCall) {
  Value var = declareLocal();
  fir::CallOp call = callDirect(var, "c_callee");
  call.setProcedureAttrsAttr(fir::FortranProcedureFlagsEnumAttr::get(
      &context, fir::FortranProcedureFlagsEnum::bind_c));
  auto iface = dyn_cast<acc::CallLikeOpInterface>(call.getOperation());
  ASSERT_TRUE(iface);
  EXPECT_TRUE(iface.isAddressNotCaptured(var, var, /*symbolTable=*/nullptr));
}

// fir.call %fp(%x): the callee is a value, so the procedure is unknown.
TEST_F(FIROpenACCCallLikeOpInterfaceTest, IndirectCall) {
  OpBuilder builder(&context);
  Location loc = builder.getUnknownLoc();
  builder.setInsertionPointToEnd(module->getBody());
  Type refTy = fir::ReferenceType::get(builder.getI32Type());
  Type funcTy = builder.getFunctionType({refTy}, {});
  auto func = func::FuncOp::create(
      builder, loc, "indirect", builder.getFunctionType({funcTy}, {}));
  Block *entry = func.addEntryBlock();
  builder.setInsertionPointToStart(entry);
  Value var = declare(builder,
      fir::AllocaOp::create(builder, loc, builder.getI32Type()),
      fir::NameUniquer::doVariable({}, {}, 0, "x"));
  auto call = fir::CallOp::create(builder, loc, SymbolRefAttr(),
      llvm::ArrayRef<Type>{}, ValueRange{entry->getArgument(0), var});
  auto iface = dyn_cast<acc::CallLikeOpInterface>(call.getOperation());
  ASSERT_TRUE(iface);
  EXPECT_FALSE(iface.isAddressNotCaptured(var, var, /*symbolTable=*/nullptr));
}

// The symbol is not a procedure name. The func's fir.internal_name is.
TEST_F(FIROpenACCCallLikeOpInterfaceTest, InternalProcedureName) {
  Value var = declareLocal();
  OpBuilder builder(&context);
  Location loc = builder.getUnknownLoc();
  builder.setInsertionPointToEnd(module->getBody());
  auto callee = func::FuncOp::create(
      builder, loc, "renamed", builder.getFunctionType({}, {}));
  callee->setAttr(fir::getInternalFuncNameAttrName(),
      builder.getStringAttr(fir::NameUniquer::doProcedure({}, {}, "real")));
  auto call = fir::CallOp::create(builder, loc,
      FlatSymbolRefAttr::get(&context, "renamed"), llvm::ArrayRef<Type>{},
      ValueRange{var});
  auto iface = dyn_cast<acc::CallLikeOpInterface>(call.getOperation());
  ASSERT_TRUE(iface);
  EXPECT_TRUE(iface.isAddressNotCaptured(var, var, /*symbolTable=*/nullptr));
  SymbolTableCollection symbolTable;
  EXPECT_TRUE(iface.isAddressNotCaptured(var, var, &symbolTable));
}

// A TARGET or VOLATILE variable may be used after the call returns.
TEST_F(FIROpenACCCallLikeOpInterfaceTest, CapturingVariable) {
  std::string callee = fir::NameUniquer::doProcedure({}, {}, "callee");
  Value target = declareLocal(fir::FortranVariableFlagsAttr::get(
      &context, fir::FortranVariableFlagsEnum::target));
  Value volatileVar = declareLocal(fir::FortranVariableFlagsAttr::get(
      &context, fir::FortranVariableFlagsEnum::fortran_volatile));
  auto targetCall = dyn_cast<acc::CallLikeOpInterface>(
      callDirect(target, callee).getOperation());
  auto volatileCall = dyn_cast<acc::CallLikeOpInterface>(
      callDirect(volatileVar, callee).getOperation());
  ASSERT_TRUE(targetCall);
  ASSERT_TRUE(volatileCall);
  EXPECT_FALSE(
      targetCall.isAddressNotCaptured(target, target, /*symbolTable=*/nullptr));
  EXPECT_FALSE(volatileCall.isAddressNotCaptured(
      volatileVar, volatileVar, /*symbolTable=*/nullptr));
}

// fir.dispatch receives its object and its arguments. The method is a
// type-bound procedure.
TEST_F(FIROpenACCCallLikeOpInterfaceTest, Dispatch) {
  OpBuilder builder(&context);
  Location loc = builder.getUnknownLoc();
  builder.setInsertionPointToEnd(module->getBody());
  auto classTy = fir::ClassType::get(fir::RecordType::get(&context, "t"));
  auto func = func::FuncOp::create(
      builder, loc, "dispatch_fn", builder.getFunctionType({classTy}, {}));
  Block *entry = func.addEntryBlock();
  builder.setInsertionPointToStart(entry);
  Value obj = declare(builder, entry->getArgument(0),
      fir::NameUniquer::doVariable({}, {}, 0, "obj"));
  Value var = declare(builder,
      fir::AllocaOp::create(builder, loc, builder.getI32Type()),
      fir::NameUniquer::doVariable({}, {}, 0, "x"));
  Value unused = declare(builder,
      fir::AllocaOp::create(builder, loc, builder.getI32Type()),
      fir::NameUniquer::doVariable({}, {}, 0, "y"));
  auto dispatch = fir::DispatchOp::create(builder, loc, TypeRange{}, "method",
      obj, ValueRange{var}, /*pass_arg_pos=*/IntegerAttr{},
      /*arg_attrs=*/ArrayAttr{}, /*res_attrs=*/ArrayAttr{},
      /*procedure_attrs=*/fir::FortranProcedureFlagsEnumAttr{});
  auto iface = dyn_cast<acc::CallLikeOpInterface>(dispatch.getOperation());
  ASSERT_TRUE(iface);
  EXPECT_TRUE(iface.isAddressNotCaptured(var, var, /*symbolTable=*/nullptr));
  EXPECT_TRUE(iface.isAddressNotCaptured(obj, obj, /*symbolTable=*/nullptr));
  EXPECT_FALSE(
      iface.isAddressNotCaptured(unused, unused, /*symbolTable=*/nullptr));
}

// func.call has no model of this fact.
TEST_F(FIROpenACCCallLikeOpInterfaceTest, FuncCallHasNoInterface) {
  OpBuilder builder(&context);
  builder.setInsertionPointToEnd(module->getBody());
  auto call = func::CallOp::create(
      builder, builder.getUnknownLoc(), "f", TypeRange{}, ValueRange{});
  EXPECT_FALSE(isa<acc::CallLikeOpInterface>(call.getOperation()));
}

} // namespace
