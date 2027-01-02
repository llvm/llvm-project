//====- GotoSolver.cpp -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "clang/CIR/Dialect/Analysis/CIRBlockAddressAnalysis.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/TimeProfiler.h"
#include <memory>

using namespace mlir;
using namespace cir;

#define GEN_PASS_DEF_GOTOSOLVER
#include "clang/CIR/Dialect/Passes.h.inc"

namespace {

struct GotoSolverPass : public impl::GotoSolverBase<GotoSolverPass> {
  GotoSolverPass() = default;
  void runOnOperation() override;
};

/// `addrTakenLabels` are the labels of `func` whose address is taken, in the
/// order of the indirect branch's successors.
static void
process(cir::FuncOp func,
        const llvm::SmallSetVector<cir::LabelAttr, 4> &addrTakenLabels) {
  mlir::OpBuilder rewriter(func.getContext());
  llvm::DenseMap<cir::LabelAttr, Block *> labels;
  llvm::SmallVector<cir::GotoOp, 4> gotos;
  llvm::SmallVector<cir::IndirectGotoOp> indirectGotos;

  func.getBody().walk([&](mlir::Operation *op) {
    if (auto lab = dyn_cast<cir::LabelOp>(op)) {
      labels.try_emplace(lab.getLabel(), lab->getBlock());
    } else if (auto goTo = dyn_cast<cir::GotoOp>(op)) {
      gotos.push_back(goTo);
    } else if (auto indirect = dyn_cast<cir::IndirectGotoOp>(op)) {
      indirectGotos.push_back(indirect);
    }
  });

  // Drop LabelOps whose address is never taken; the rest may be indirect-branch
  // successors and must survive.
  for (auto [label, block] : labels) {
    if (!addrTakenLabels.contains(label)) {
      if (auto labelOp = dyn_cast<cir::LabelOp>(&block->front()))
        labelOp.erase();
    }
  }

  // Resolve regular symbolic gotos to direct branches.
  for (auto goTo : gotos) {
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(goTo);
    Block *dest = labels[goTo.getLabel()];
    cir::BrOp::create(rewriter, goTo.getLoc(), dest);
    goTo.erase();
  }

  // A label whose address is merely taken still emits its address constant; an
  // indirect branch is only needed when the function actually branches with a
  // `goto *expr`.
  if (indirectGotos.empty())
    return;

  // Resolve indirect gotos.  FlattenCFG has already merged the nested scopes
  // into one region, so the shared indirect-branch block and its successors all
  // live in func's body now -- the cross-region branch that broke a nested
  // `goto *` during CIRGen cannot arise here.
  // The shared block represents every `goto *expr` that funnels into it, so
  // fuse their locations.
  llvm::SmallVector<mlir::Location> gotoLocs;
  for (cir::IndirectGotoOp indirect : indirectGotos)
    gotoLocs.push_back(indirect.getLoc());
  mlir::Location loc = mlir::FusedLoc::get(func.getContext(), gotoLocs);
  mlir::Type addrType = indirectGotos.front().getAddr().getType();
  Block *indirectGotoBlock = rewriter.createBlock(
      &func.getBody(), func.getBody().end(), {addrType}, {loc});

  llvm::SmallVector<Block *> successors;
  llvm::SmallVector<mlir::ValueRange> succOperands;
  for (cir::LabelAttr name : addrTakenLabels) {
    Block *dest = labels[name];
    assert(dest && "address-taken label has no cir.label in this function");
    successors.push_back(dest);
    succOperands.push_back(dest->getArguments());
  }
  cir::IndirectBrOp::create(rewriter, loc, indirectGotoBlock->getArgument(0),
                            /*poison=*/false, succOperands, successors);

  for (auto indirect : indirectGotos) {
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(indirect);
    cir::BrOp::create(rewriter, indirect.getLoc(), indirectGotoBlock,
                      indirect.getAddr());
    indirect.erase();
  }
}

void GotoSolverPass::runOnOperation() {
  llvm::TimeTraceScope scope("Goto Solver");

  // Successors of the indirect branch: labels taken by globals first, then
  // those the function takes itself.
  auto &globalAddresses = getAnalysis<cir::GlobalBlockAddresses>();
  for (cir::FuncOp func : getOperation().getOps<cir::FuncOp>()) {
    llvm::SmallSetVector<cir::LabelAttr, 4> addrTakenLabels(
        llvm::from_range, globalAddresses.getLabels(func.getSymNameAttr()));
    addrTakenLabels.insert_range(
        getChildAnalysis<cir::FuncBlockAddresses>(func).getLabels());
    process(func, addrTakenLabels);
  }
}

} // namespace

std::unique_ptr<Pass> mlir::createGotoSolverPass() {
  return std::make_unique<GotoSolverPass>();
}
