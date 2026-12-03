//===- AliasAnalysisPublicationTest.cpp -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Unit tests for the walk of fir::AliasAnalysis that finds where the address
// of an allocation that is not declared as a variable may be stored. An
// operation may implement several of the interfaces that the walk queries.
// The tests attach external models to make operations that do.
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "flang/Optimizer/Analysis/AliasAnalysis.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Support/InitFIR.h"

namespace {

using SourceKind = fir::AliasAnalysis::SourceKind;

/// Makes fir.convert, which is a view, store its operand at an unknown place.
struct ConvertStoresValueModel
    : public fir::FortranObjectStoreOpInterface::ExternalModel<
          ConvertStoresValueModel, fir::ConvertOp> {
  void getStoredValues(mlir::Operation *op,
      llvm::SmallVectorImpl<fir::StoredValue> &stored) const {
    auto convert = mlir::cast<fir::ConvertOp>(op);
    stored.push_back(
        {{fir::StoredSourceKind::Operand, &convert.getValueMutable(), {}},
            {fir::StoreLocation{}}});
  }
};

/// Makes fir.convert, which is a view, store nothing.
struct ConvertStoresNothingModel
    : public fir::FortranObjectStoreOpInterface::ExternalModel<
          ConvertStoresNothingModel, fir::ConvertOp> {
  void getStoredValues(
      mlir::Operation *, llvm::SmallVectorImpl<fir::StoredValue> &) const {}
};

/// Makes arith.select, which selects one of its values, a view of its true
/// value.
struct SelectViewModel
    : public fir::FortranObjectViewOpInterface::ExternalModel<SelectViewModel,
          mlir::arith::SelectOp> {
  mlir::Value getViewSource(mlir::Operation *op, mlir::OpResult) const {
    return mlir::cast<mlir::arith::SelectOp>(op).getTrueValue();
  }
  std::optional<std::int64_t> getViewOffset(
      mlir::Operation *, mlir::OpResult) const {
    return 0;
  }
};

/// Makes memref.store, which writes memory, a view that has no results.
struct MemRefStoreViewModel
    : public fir::FortranObjectViewOpInterface::ExternalModel<
          MemRefStoreViewModel, mlir::memref::StoreOp> {
  mlir::Value getViewSource(mlir::Operation *, mlir::OpResult) const {
    return {};
  }
  std::optional<std::int64_t> getViewOffset(
      mlir::Operation *, mlir::OpResult) const {
    return std::nullopt;
  }
};

struct AliasAnalysisPublicationTest : public testing::Test {
  void SetUp() override {
    fir::support::loadDialects(context);
    context.loadDialect<mlir::memref::MemRefDialect>();
    builder = std::make_unique<mlir::OpBuilder>(&context);
    module = mlir::ModuleOp::create(*builder, getLoc());
    builder->setInsertionPointToStart(module->getBody());
    auto func = mlir::func::FuncOp::create(*builder, getLoc(),
        "alias_analysis_publication_tests", builder->getFunctionType({}, {}));
    builder->setInsertionPointToStart(func.addEntryBlock());
    allocation =
        fir::AllocaOp::create(*builder, getLoc(), builder->getF32Type());
  }

  mlir::Location getLoc() { return builder->getUnknownLoc(); }

  /// Converts the address of the allocation to an integer.
  mlir::Value convertAllocation() {
    return fir::ConvertOp::create(
        *builder, getLoc(), builder->getI64Type(), allocation);
  }

  /// The source of the allocation is Allocate unless its address may be
  /// stored, which makes it Indirect.
  SourceKind getSourceKind() {
    return fir::AliasAnalysis().getSource(allocation).kind;
  }

  mlir::MLIRContext context;
  std::unique_ptr<mlir::OpBuilder> builder;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  mlir::Value allocation;
};

// A view may state that it stores its source.
TEST_F(AliasAnalysisPublicationTest, ViewThatStores) {
  convertAllocation();
  EXPECT_EQ(getSourceKind(), SourceKind::Allocate);
  fir::ConvertOp::attachInterface<ConvertStoresValueModel>(context);
  EXPECT_EQ(getSourceKind(), SourceKind::Indirect);
}

// A view that stores nothing still passes the address on to its result.
TEST_F(AliasAnalysisPublicationTest, ViewThatStoresNothing) {
  fir::ConvertOp::attachInterface<ConvertStoresNothingModel>(context);
  mlir::Value address = convertAllocation();
  EXPECT_EQ(getSourceKind(), SourceKind::Allocate);
  mlir::Value slot =
      fir::AllocaOp::create(*builder, getLoc(), builder->getI64Type());
  fir::StoreOp::create(*builder, getLoc(), address, slot);
  EXPECT_EQ(getSourceKind(), SourceKind::Indirect);
}

// A view that writes memory may store any of its operands.
TEST_F(AliasAnalysisPublicationTest, ViewThatWritesMemory) {
  mlir::memref::StoreOp::attachInterface<MemRefStoreViewModel>(context);
  mlir::Value address = convertAllocation();
  mlir::Value slot = mlir::memref::AllocaOp::create(
      *builder, getLoc(), mlir::MemRefType::get({}, builder->getI64Type()));
  mlir::memref::StoreOp::create(*builder, getLoc(), address, slot);
  EXPECT_EQ(getSourceKind(), SourceKind::Indirect);
}

// What the interfaces of an operation describe adds up: a select that is a
// view of its true value still passes its false value on to its result.
TEST_F(AliasAnalysisPublicationTest, SelectThatIsAView) {
  mlir::arith::SelectOp::attachInterface<SelectViewModel>(context);
  mlir::Value address = convertAllocation();
  mlir::Value other = mlir::arith::ConstantOp::create(
      *builder, getLoc(), builder->getI64IntegerAttr(0));
  mlir::Value condition = mlir::arith::ConstantOp::create(
      *builder, getLoc(), builder->getIntegerAttr(builder->getI1Type(), 1));
  mlir::Value selected = mlir::arith::SelectOp::create(
      *builder, getLoc(), condition, other, address);
  EXPECT_EQ(getSourceKind(), SourceKind::Allocate);
  mlir::Value slot =
      fir::AllocaOp::create(*builder, getLoc(), builder->getI64Type());
  fir::StoreOp::create(*builder, getLoc(), selected, slot);
  EXPECT_EQ(getSourceKind(), SourceKind::Indirect);
}

} // namespace
