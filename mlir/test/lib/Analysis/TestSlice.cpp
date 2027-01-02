//===- TestSlice.cpp - Test slice related analisis ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/SliceWalk.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

static const StringLiteral kToSortMark = "test_to_sort";
static const StringLiteral kOrderIndex = "test_sort_index";

namespace {

struct TestTopologicalSortPass
    : public PassWrapper<TestTopologicalSortPass,
                         InterfacePass<SymbolOpInterface>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestTopologicalSortPass)

  StringRef getArgument() const final { return "test-print-topological-sort"; }
  StringRef getDescription() const final {
    return "Sorts operations topologically and attaches attributes with their "
           "corresponding index in the ordering to them";
  }
  void runOnOperation() override {
    SetVector<Operation *> toSort;
    getOperation().walk([&](Operation *op) {
      if (op->hasDiscardableAttrOfType<UnitAttr>(kToSortMark))
        toSort.insert(op);
    });

    auto i32Type = IntegerType::get(&getContext(), 32);
    SetVector<Operation *> sortedOps = topologicalSort(toSort);
    for (auto [index, op] : llvm::enumerate(sortedOps))
      op->setDiscardableAttr(kOrderIndex, IntegerAttr::get(i32Type, index));
  }
};

/// Pass to test getControlFlowPredecessors from SliceWalk.
struct TestControlFlowPredecessorsPass
    : public PassWrapper<TestControlFlowPredecessorsPass,
                         InterfacePass<FunctionOpInterface>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestControlFlowPredecessorsPass)

  StringRef getArgument() const final {
    return "test-control-flow-predecessors";
  }
  StringRef getDescription() const final {
    return "Test getControlFlowPredecessors from SliceWalk.";
  }

  void runOnOperation() override {
    FunctionOpInterface func = getOperation();
    llvm::errs() << "Control flow predecessors for '" << func.getNameAttr()
                 << "':\n";
    func->walk([](Operation *op) {
      if (!isa<RegionBranchOpInterface>(op))
        return;
      for (OpResult result : op->getResults()) {
        auto predecessors = mlir::getControlFlowPredecessors(result);
        llvm::errs() << "  '" << op->getName() << "': result #"
                     << result.getResultNumber() << ": ";
        if (!predecessors)
          llvm::errs() << "no predecessors\n";
        else
          llvm::errs() << predecessors->size() << " predecessor(s)\n";
      }
      for (Region &region : op->getRegions()) {
        if (region.empty())
          continue;
        for (BlockArgument arg : region.front().getArguments()) {
          auto predecessors = mlir::getControlFlowPredecessors(arg);
          llvm::errs() << "  '" << op->getName() << "': region #"
                       << region.getRegionNumber() << " block arg #"
                       << arg.getArgNumber() << ": ";
          if (!predecessors)
            llvm::errs() << "no predecessors\n";
          else
            llvm::errs() << predecessors->size() << " predecessor(s)\n";
        }
      }
    });
  }
};

/// Pass to test forward, backward, and combined static slicing utilities.
struct TestSlicingUtilsPass
    : public PassWrapper<TestSlicingUtilsPass,
                         InterfacePass<FunctionOpInterface>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestSlicingUtilsPass)

  TestSlicingUtilsPass() = default;
  TestSlicingUtilsPass(const TestSlicingUtilsPass &pass) : PassWrapper(pass) {}

  StringRef getArgument() const final { return "test-slicing-utils"; }
  StringRef getDescription() const final {
    return "Tests forward, backward, and combined static slicing utilities.";
  }

  Option<bool> forwardSlicing{
      *this, "forward-slicing",
      llvm::cl::desc("Enable testing forward static slicing")};
  Option<bool> backwardSlicing{
      *this, "backward-slicing",
      llvm::cl::desc("Enable testing backward static slicing")};
  Option<bool> combinedSlicing{
      *this, "slicing",
      llvm::cl::desc("Enable testing combined static slicing")};

  void runOnOperation() override {
    FunctionOpInterface func = getOperation();
    if (!llvm::hasSingleElement(func.getFunctionBody()))
      return;

    std::string str;
    llvm::raw_string_ostream outs(str);

    SmallVector<Operation *> matchedOps;
    func.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "slicing-test-op")
        matchedOps.push_back(op);
    });

    if (forwardSlicing) {
      outs << "\n" << func.getName();
      for (Operation *op : matchedOps) {
        SetVector<Operation *> forwardSlice;
        getForwardSlice(op, &forwardSlice);
        outs << "\nmatched: " << *op << " forward static slice: ";
        for (Operation *sliceOp : forwardSlice)
          outs << "\n" << *sliceOp;
      }
    }

    if (backwardSlicing) {
      outs << "\n" << func.getName();
      for (Operation *op : matchedOps) {
        SetVector<Operation *> backwardSlice;
        [[maybe_unused]] LogicalResult result =
            getBackwardSlice(op, &backwardSlice);
        assert(succeeded(result) && "expected a backward slice");
        outs << "\nmatched: " << *op << " backward static slice: ";
        for (Operation *sliceOp : backwardSlice)
          outs << "\n" << *sliceOp;
      }
    }

    if (combinedSlicing) {
      outs << "\n" << func.getName();
      for (Operation *op : matchedOps) {
        SetVector<Operation *> staticSlice = getSlice(op);
        outs << "\nmatched: " << *op << " static slice: ";
        for (Operation *sliceOp : staticSlice)
          outs << "\n" << *sliceOp;
      }
    }

    if (!outs.str().empty())
      emitRemark(UnknownLoc::get(&getContext()), outs.str());
  }
};

} // namespace

namespace mlir {
namespace test {
void registerTestSliceAnalysisPass() {
  PassRegistration<TestTopologicalSortPass>();
  PassRegistration<TestControlFlowPredecessorsPass>();
  PassRegistration<TestSlicingUtilsPass>();
}
} // namespace test
} // namespace mlir
