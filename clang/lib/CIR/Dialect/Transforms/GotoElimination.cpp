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
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;

#define GEN_PASS_DEF_GOTOELIMINATION
#include "clang/CIR/Dialect/Passes.h.inc"

namespace {

struct GotoEliminationPass
    : public impl::GotoEliminationBase<GotoEliminationPass> {
  using GotoEliminationBase::GotoEliminationBase;

  void runOnOperation() override;
  void runOnFunction(cir::FuncOp func, ArrayRef<StringRef> attrLabels);
};

} // namespace

/// Erases the labels of `func` that no goto names and whose address is not
/// taken, either by a `cir.block_address` op in `func` or by an attribute
/// naming one of `attrLabels`. Returns the number of labels erased.
static unsigned eraseUnusedLabels(cir::FuncOp func, RewriterBase &rewriter,
                                  ArrayRef<StringRef> attrLabels) {
  llvm::DenseSet<StringRef> used(llvm::from_range, attrLabels);
  func.walk([&](cir::GotoOp gotoOp) { used.insert(gotoOp.getLabel()); });
  func.walk([&](cir::BlockAddressOp blockAddr) {
    used.insert(blockAddr.getBlockAddrInfo().getLabel());
  });

  SmallVector<cir::LabelOp> unused;
  func.walk([&](cir::LabelOp label) {
    if (!used.contains(label.getLabel()))
      unused.push_back(label);
  });
  for (cir::LabelOp label : unused)
    rewriter.eraseOp(label);
  return unused.size();
}

/// The labels that block address attributes name, keyed by function name.
/// Each set is in walk order and names a label once.
using AttrBlockAddressLabels =
    llvm::StringMap<llvm::SmallSetVector<StringRef, 4>>;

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
      labels[func.getValue()].insert(label.getValue());
    });
  });
  return labels;
}

void GotoEliminationPass::runOnOperation() {
  ModuleOp module = getOperation();
  AttrBlockAddressLabels attrLabels = collectAttrBlockAddressLabels(module);
  SmallVector<cir::FuncOp> funcs(module.getOps<cir::FuncOp>());
  parallelForEach(&getContext(), funcs, [&](cir::FuncOp func) {
    ArrayRef<StringRef> funcAttrLabels;
    auto it = attrLabels.find(func.getSymName());
    if (it != attrLabels.end())
      funcAttrLabels = it->second.getArrayRef();
    runOnFunction(func, funcAttrLabels);
  });
}

void GotoEliminationPass::runOnFunction(cir::FuncOp func,
                                        ArrayRef<StringRef> attrLabels) {
  IRRewriter rewriter(func.getContext());

  llvm::DenseMap<StringAttr, cir::LabelOp> labels;
  func.walk([&](cir::LabelOp label) {
    labels.try_emplace(label.getLabelAttr(), label);
  });
  SmallVector<cir::GotoOp> gotos;
  func.walk([&](cir::GotoOp gotoOp) { gotos.push_back(gotoOp); });

  for (cir::GotoOp gotoOp : gotos) {
    Block *dest = labels.lookup(gotoOp.getLabelAttr())->getBlock();
    // A goto into or out of a region is left for GotoSolver.
    if (dest->getParent() != gotoOp->getParentRegion())
      continue;
    rewriter.setInsertionPoint(gotoOp);
    rewriter.replaceOpWithNewOp<cir::BrOp>(gotoOp, dest);
    ++numSameRegionGotos;
  }

  if (!labels.empty())
    numErasedLabels += eraseUnusedLabels(func, rewriter, attrLabels);
}

std::unique_ptr<Pass> mlir::createGotoEliminationPass() {
  return std::make_unique<GotoEliminationPass>();
}
