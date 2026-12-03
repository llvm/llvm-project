//===- SideEffectInterfacesTest.cpp - Unit tests for Resource hierarchy ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Analysis/AnalysisManager.h"
#include "mlir/Analysis/DataLayoutAnalysis.h"
#include "mlir/Analysis/SymbolTableAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/TypeID.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include <gtest/gtest.h>

using namespace mlir;
using namespace mlir::SideEffects;

namespace {

/// Custom resource hierarchy (root -> child -> grandchild) for testing.
struct TestRootResource : public Resource::Base<TestRootResource> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestRootResource)
  TestRootResource() = default;
  StringRef getName() const override { return "TestRoot"; }

protected:
  TestRootResource(TypeID id) : Base(id) {}
};

struct TestChildResource
    : public Resource::Base<TestChildResource, TestRootResource> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestChildResource)
  TestChildResource() = default;
  StringRef getName() const override { return "TestChild"; }
  Resource *getParent() const override { return TestRootResource::get(); }

protected:
  TestChildResource(TypeID id) : Base(id) {}
};

struct TestGrandchildResource
    : public Resource::Base<TestGrandchildResource, TestChildResource> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestGrandchildResource)
  StringRef getName() const override { return "TestGrandchild"; }
  Resource *getParent() const override { return TestChildResource::get(); }
};

} // namespace

TEST(SideEffectResourceTest, BuiltInHierarchyIsaCast) {
  EXPECT_TRUE(isa<DefaultResource>(DefaultResource::get()));
  EXPECT_TRUE(isa<DefaultResource>(AutomaticAllocationScopeResource::get()));
  EXPECT_FALSE(isa<AutomaticAllocationScopeResource>(DefaultResource::get()));

  // Each type has its own singleton; cast yields the child object as parent*
  EXPECT_NE(cast<DefaultResource>(AutomaticAllocationScopeResource::get()),
            nullptr);
  EXPECT_TRUE(isa<DefaultResource>(
      cast<DefaultResource>(AutomaticAllocationScopeResource::get())));

  EXPECT_NE(dyn_cast<DefaultResource>(AutomaticAllocationScopeResource::get()),
            nullptr);
  EXPECT_EQ(dyn_cast<AutomaticAllocationScopeResource>(DefaultResource::get()),
            nullptr);
}

TEST(SideEffectResourceTest, CustomHierarchyIsaCast) {
  // Root and child
  EXPECT_TRUE(isa<TestRootResource>(TestRootResource::get()));
  EXPECT_TRUE(isa<TestRootResource>(TestChildResource::get()));
  EXPECT_FALSE(isa<TestChildResource>(TestRootResource::get()));
  EXPECT_NE(cast<TestRootResource>(TestChildResource::get()), nullptr);

  // Grandchild isa root, child, and self
  EXPECT_TRUE(isa<TestRootResource>(TestGrandchildResource::get()));
  EXPECT_TRUE(isa<TestChildResource>(TestGrandchildResource::get()));
  EXPECT_TRUE(isa<TestGrandchildResource>(TestGrandchildResource::get()));

  // Root/child are not isa grandchild
  EXPECT_FALSE(isa<TestGrandchildResource>(TestRootResource::get()));
  EXPECT_FALSE(isa<TestGrandchildResource>(TestChildResource::get()));

  // Cast grandchild to root and child (each type has its own singleton)
  EXPECT_NE(cast<TestRootResource>(TestGrandchildResource::get()), nullptr);
  EXPECT_NE(cast<TestChildResource>(TestGrandchildResource::get()), nullptr);

  // dyn_cast
  EXPECT_EQ(dyn_cast<TestGrandchildResource>(TestRootResource::get()), nullptr);
  EXPECT_NE(dyn_cast<TestRootResource>(TestGrandchildResource::get()), nullptr);

  // getParent chain
  EXPECT_EQ(TestGrandchildResource::get()->getParent(),
            TestChildResource::get());
  EXPECT_EQ(TestChildResource::get()->getParent(), TestRootResource::get());
  EXPECT_EQ(TestRootResource::get()->getParent(), DefaultResource::get());
  EXPECT_EQ(DefaultResource::get()->getParent(), nullptr);

  // isSubresourceOf
  EXPECT_TRUE(
      TestGrandchildResource::get()->isSubresourceOf(TestRootResource::get()));
  EXPECT_TRUE(
      TestGrandchildResource::get()->isSubresourceOf(TestChildResource::get()));
  EXPECT_FALSE(
      TestRootResource::get()->isSubresourceOf(TestGrandchildResource::get()));

  // Custom hierarchy is a subresource of DefaultResource (the root).
  EXPECT_FALSE(TestRootResource::get()->isDisjointFrom(DefaultResource::get()));
  EXPECT_TRUE(TestRootResource::get()->isSubresourceOf(DefaultResource::get()));
  EXPECT_TRUE(
      TestGrandchildResource::get()->isSubresourceOf(DefaultResource::get()));
  EXPECT_FALSE(
      DefaultResource::get()->isSubresourceOf(TestRootResource::get()));
  EXPECT_FALSE(isa<TestRootResource>(DefaultResource::get()));
  EXPECT_EQ(dyn_cast<TestRootResource>(DefaultResource::get()), nullptr);
}

TEST(SideEffectResourceTest, DisjointnessAndGetParent) {
  EXPECT_EQ(DefaultResource::get()->getParent(), nullptr);
  EXPECT_EQ(AutomaticAllocationScopeResource::get()->getParent(),
            DefaultResource::get());
  // TestRootResource is a subresource of DefaultResource (the root),
  // so they are not disjoint.
  EXPECT_FALSE(DefaultResource::get()->isDisjointFrom(TestRootResource::get()));
  EXPECT_TRUE(TestRootResource::get()->isSubresourceOf(DefaultResource::get()));
  EXPECT_TRUE(
      TestChildResource::get()->isSubresourceOf(TestRootResource::get()));
  EXPECT_FALSE(
      TestRootResource::get()->isSubresourceOf(TestChildResource::get()));
}

namespace {
class ArithSpeculatabilityTest : public ::testing::Test {
protected:
  void SetUp() override {
    context.loadDialect<arith::ArithDialect, DLTIDialect>();
    module = parseSourceString<ModuleOp>(R"mlir(
      module attributes {dlti.dl_spec = #dlti.dl_spec<index = 64 : i32>} {
        %i = arith.constant 2 : i32
        %x = arith.constant 4294967296 : index
        %a = arith.divui %i, %i : i32
        %b = arith.divui %x, %x : index
      }
    )mlir",
                                         &context);
    ASSERT_TRUE(module);
    auto divs = module->getOps<arith::DivUIOp>();
    auto it = divs.begin();
    fixed = *it++;
    index = *it;
  }

  MLIRContext context;
  OwningOpRef<ModuleOp> module;
  arith::DivUIOp fixed, index;
};

TEST_F(ArithSpeculatabilityTest, SpeculationWithoutAnalysisManager) {
  auto fixedIface = cast<ConditionallySpeculatable>(fixed.getOperation());
  EXPECT_EQ(fixedIface.getSpeculatability(), Speculation::Speculatable);
  EXPECT_EQ(fixedIface.getSpeculatabilityWithAnalysis(nullptr),
            Speculation::Speculatable);
  EXPECT_TRUE(isPure(fixed));

  // The divisor can truncate to zero when the caller supplies no layout.
  auto indexIface = cast<ConditionallySpeculatable>(index.getOperation());
  EXPECT_EQ(indexIface.getSpeculatability(), Speculation::NotSpeculatable);
  EXPECT_EQ(indexIface.getSpeculatabilityWithAnalysis(nullptr),
            Speculation::NotSpeculatable);
  EXPECT_FALSE(isPure(index));
}

TEST_F(ArithSpeculatabilityTest, LazyDataLayoutAnalysis) {
  struct LayoutObserver : AnalysisInstrumentor {
    unsigned constructions = 0;
    void runBeforeAnalysis(StringRef, TypeID id, Operation *) override {
      if (id == TypeID::get<DataLayoutAnalysis>())
        ++constructions;
    }
    void runAfterAnalysis(StringRef, TypeID, Operation *) override {}
  } observer;
  ModuleAnalysisManager owner(*module, &observer);
  AnalysisManager am = owner;

  EXPECT_TRUE(isPure(fixed, &am));
  EXPECT_FALSE(am.getCachedAnalysis<DataLayoutAnalysis>());
  EXPECT_TRUE(isPure(index, &am));
  ASSERT_TRUE(am.getCachedAnalysis<DataLayoutAnalysis>());

  AnalysisManager samePass = owner;
  EXPECT_TRUE(isPure(index, &samePass));
  EXPECT_EQ(observer.constructions, 1u);
}
} // namespace

TEST(Speculatability, ExternalModelWithoutAnalysis) {
  struct RecursiveModel
      : ConditionallySpeculatable::ExternalModel<RecursiveModel, ModuleOp> {
    Speculation::Speculatability getSpeculatability(Operation *) const {
      return Speculation::RecursivelySpeculatable;
    }
  };

  MLIRContext context;
  ModuleOp::attachInterface<RecursiveModel>(context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(&context));
  ModuleAnalysisManager owner(*module);
  AnalysisManager am = owner;
  auto iface = cast<ConditionallySpeculatable>(module->getOperation());
  EXPECT_EQ(iface.getSpeculatability(), Speculation::RecursivelySpeculatable);
  EXPECT_EQ(iface.getSpeculatabilityWithAnalysis(&am),
            Speculation::RecursivelySpeculatable);
}

TEST(Speculatability, ExternalModelWithAnalysis) {
  struct CallModel
      : ConditionallySpeculatable::ExternalModel<CallModel, func::CallOp> {
    Speculation::Speculatability getSpeculatability(Operation *) const {
      return Speculation::NotSpeculatable;
    }

    Speculation::Speculatability
    getSpeculatabilityWithAnalysis(Operation *op, AnalysisManager *am) const {
      if (!am)
        return Speculation::NotSpeculatable;
      auto &tables = am->getAnalysis<SymbolTableAnalysis>().getSymbolTables();
      auto callee = tables.lookupNearestSymbolFrom<func::FuncOp>(
          op, cast<func::CallOp>(op).getCalleeAttr());
      // A call to a function that immediately returns is safe to speculate.
      if (callee && !callee.isExternal() &&
          isa<func::ReturnOp>(callee.front().front()))
        return Speculation::Speculatable;
      return Speculation::NotSpeculatable;
    }
  };

  MLIRContext context;
  context.loadDialect<func::FuncDialect>();
  func::CallOp::attachInterface<CallModel>(context);
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func private @external()
    func.func @noop() { return }
    func.func @caller() {
      func.call @noop() : () -> ()
      func.call @external() : () -> ()
      return
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto caller = module->lookupSymbol<func::FuncOp>("caller");
  auto calls = llvm::to_vector(caller.front().getOps<func::CallOp>());
  ASSERT_EQ(calls.size(), 2u);
  ModuleAnalysisManager owner(*module);
  AnalysisManager am = owner;

  EXPECT_FALSE(isSpeculatable(calls[0]));
  EXPECT_FALSE(am.getCachedAnalysis<SymbolTableAnalysis>());
  EXPECT_TRUE(isSpeculatable(calls[0], &am));
  EXPECT_TRUE(am.getCachedAnalysis<SymbolTableAnalysis>());
  EXPECT_FALSE(isSpeculatable(calls[1], &am));
}
