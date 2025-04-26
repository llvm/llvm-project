//===- TestRegionBranchOpInterface.cpp - RegionBranch test pass -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/RegionExitInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace {
/// Test pass that prints RegionBranchOpInterface successor information and
/// nested region-exit predecessors.
struct PrintRegionBranchOpInterfacePass
    : public PassWrapper<PrintRegionBranchOpInterfacePass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrintRegionBranchOpInterfacePass)

  StringRef getArgument() const final {
    return "print-region-branch-op-interface";
  }
  StringRef getDescription() const final {
    return "Print control-flow edges represented by "
           "mlir::RegionBranchOpInterface";
  }

  void runOnOperation() override {
    Operation *op = getOperation();
    op->walk<WalkOrder::PreOrder>([&](RegionBranchOpInterface branchOp) {
      llvm::outs() << "Found RegionBranchOpInterface operation: "
                   << OpWithFlags(
                          branchOp,
                          OpPrintingFlags().skipRegions().enableDebugInfo())
                   << "\n";
      llvm::outs() << " - Has loop: " << branchOp.hasLoop() << "\n";
      for (Region &region : branchOp->getRegions())
        llvm::outs() << " - Region #" << region.getRegionNumber()
                     << " is repetitive: "
                     << branchOp.isRepetitiveRegion(region.getRegionNumber())
                     << "\n";
      SmallVector<RegionSuccessor> regions;
      branchOp.getSuccessorRegions(RegionBranchPoint::parent(), regions);
      for (auto &successor : regions) {
        if (successor.isOperation()) {
          llvm::outs() << " - Successor is operation "
                       << successor.getSuccessorOp()->getName() << "\n";
        } else {
          llvm::outs() << " - Successor is region #"
                       << successor.getSuccessor()->getRegionNumber() << "\n";
        }
      }
      for (RegionBranchPoint point : branchOp.getAllRegionBranchPoints()) {
        if (point.isParent())
          continue;
        Operation *terminator = point.getTerminatorPredecessorOrNull();
        SmallVector<RegionSuccessor> successors;
        branchOp.getSuccessorRegions(point, successors);
        for (RegionSuccessor successor : successors)
          llvm::outs() << " - Terminator " << terminator->getName()
                       << " successor owner: "
                       << successor.getOwner()->getName() << " inputs: "
                       << branchOp.getSuccessorInputs(successor).size() << "\n";
      }
      if (auto receiver = dyn_cast<RegionExitReceiverOpInterface>(
              branchOp.getOperation())) {
        llvm::outs() << " - Collecting all nested predecessors\n";
        auto predecessors = getNestedRegionExitInfo(receiver).predecessors;
        llvm::outs() << " - Found " << predecessors.size()
                     << " predecessor(s)\n";
        SmallPtrSet<Operation *, 16> predecessorSet(predecessors.begin(),
                                                    predecessors.end());
        branchOp->walk([&](Operation *predecessor) {
          if (!predecessorSet.contains(predecessor))
            return;
          llvm::outs() << "  - Predecessor is "
                       << OpWithFlags(
                              predecessor,
                              OpPrintingFlags().skipRegions().enableDebugInfo())
                       << "\n";
        });
      }
    });
  }
};
} // namespace

namespace mlir {
void registerRegionBranchOpInterfaceTestPasses() {
  PassRegistration<PrintRegionBranchOpInterfacePass>();
}
} // namespace mlir
