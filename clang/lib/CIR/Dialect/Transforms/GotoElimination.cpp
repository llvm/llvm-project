//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that replaces symbolic `cir.goto` operations
// with control-flow edges, so that the CFG and the region-branch interfaces
// describe every way into a block.
//
// A goto whose label is in the same region becomes a `cir.br`.
//
// It is a module pass: whether a label's address is taken depends on
// `cir.global` and `cir.const` attributes anywhere in the module, which a
// function pass may not read. The functions are then processed in parallel.
//
//===----------------------------------------------------------------------===//

#include "PassDetail.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Threading.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;

#define GEN_PASS_DEF_GOTOELIMINATION
#include "clang/CIR/Dialect/Passes.h.inc"

namespace {

struct GotoEliminationPass
    : public impl::GotoEliminationBase<GotoEliminationPass> {
  using GotoEliminationBase::GotoEliminationBase;

  void runOnOperation() override;
  void runOnFunction(cir::FuncOp func, ArrayRef<StringAttr> attrLabels);
};

} // namespace

/// Returns the labels of `func` that a goto names or whose address is taken,
/// by a `cir.block_address` op in `func` or by an attribute naming one of
/// `attrLabels`. Only code under such a label can be reached other than by
/// falling into it.
static llvm::DenseSet<StringAttr>
collectNamedLabels(cir::FuncOp func, ArrayRef<StringAttr> attrLabels) {
  llvm::DenseSet<StringAttr> named(llvm::from_range, attrLabels);
  func.walk([&](Operation *op) {
    if (auto gotoOp = dyn_cast<cir::GotoOp>(op))
      named.insert(gotoOp.getLabelAttr());
    else if (auto blockAddr = dyn_cast<cir::BlockAddressOp>(op))
      named.insert(blockAddr.getBlockAddrInfo().getLabel());
  });
  return named;
}

/// Erases the labels in `routed`, which gotos named and whose blocks branches
/// now reach, unless a goto still names them or their address is taken. A
/// label that nothing names stays: it keeps the code after it, which classic
/// codegen emits even when nothing reaches it. Returns the number of labels
/// erased.
static unsigned eraseRoutedLabels(cir::FuncOp func, RewriterBase &rewriter,
                                  const llvm::DenseSet<StringAttr> &routed,
                                  ArrayRef<StringAttr> attrLabels) {
  llvm::DenseSet<StringAttr> named = collectNamedLabels(func, attrLabels);
  SmallVector<cir::LabelOp> erased;
  func.walk([&](cir::LabelOp label) {
    if (routed.contains(label.getLabelAttr()) &&
        !named.contains(label.getLabelAttr()))
      erased.push_back(label);
  });
  for (cir::LabelOp label : erased)
    rewriter.eraseOp(label);
  return erased.size();
}

/// The labels that block address attributes name, keyed by function name.
using AttrBlockAddressLabels =
    llvm::StringMap<llvm::SmallVector<StringAttr, 4>>;

/// Collects the labels that block address attributes of `cir.global` and
/// `cir.const` ops in `module` name. Such a label's address is taken although
/// no op in its function may refer to it; a `cir.block_address` op names its
/// label within the function itself.
static AttrBlockAddressLabels collectAttrBlockAddressLabels(ModuleOp module) {
  AttrBlockAddressLabels labels;
  module.walk([&](Operation *op) {
    if (isa<cir::BlockAddressOp>(op))
      return;
    cir::walkBlockAddressLabels(op, [&](StringAttr func, StringAttr label) {
      labels[func.getValue()].push_back(label);
    });
  });
  return labels;
}

void GotoEliminationPass::runOnOperation() {
  ModuleOp module = getOperation();
  AttrBlockAddressLabels attrLabels = collectAttrBlockAddressLabels(module);
  SmallVector<cir::FuncOp> funcs(module.getOps<cir::FuncOp>());
  parallelForEach(&getContext(), funcs, [&](cir::FuncOp func) {
    ArrayRef<StringAttr> funcAttrLabels;
    auto it = attrLabels.find(func.getSymName());
    if (it != attrLabels.end())
      funcAttrLabels = it->second;
    runOnFunction(func, funcAttrLabels);
  });
}

void GotoEliminationPass::runOnFunction(cir::FuncOp func,
                                        ArrayRef<StringAttr> attrLabels) {
  IRRewriter rewriter(func.getContext());

  llvm::DenseMap<StringAttr, cir::LabelOp> labels;
  func.walk([&](cir::LabelOp label) {
    labels.try_emplace(label.getLabelAttr(), label);
  });
  SmallVector<cir::GotoOp> gotos;
  func.walk([&](cir::GotoOp gotoOp) { gotos.push_back(gotoOp); });

  llvm::DenseSet<StringAttr> routed;
  for (cir::GotoOp gotoOp : gotos) {
    Block *dest = labels.lookup(gotoOp.getLabelAttr())->getBlock();
    // A goto into or out of a region is left for GotoSolver.
    if (dest->getParent() != gotoOp->getParentRegion())
      continue;
    routed.insert(gotoOp.getLabelAttr());
    rewriter.setInsertionPoint(gotoOp);
    rewriter.replaceOpWithNewOp<cir::BrOp>(gotoOp, dest);
    ++numSameRegionGotos;
  }

  if (!routed.empty())
    numErasedLabels += eraseRoutedLabels(func, rewriter, routed, attrLabels);
}

std::unique_ptr<Pass> mlir::createGotoEliminationPass() {
  return std::make_unique<GotoEliminationPass>();
}
