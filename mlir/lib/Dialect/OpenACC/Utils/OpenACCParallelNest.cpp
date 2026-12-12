//===- OpenACCParallelNest.cpp - OpenACC parallel loop nest ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/OpenACCParallelNest.h"

#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include <utility>

using namespace mlir;
using namespace mlir::acc;

void ParallelNest::visit(Operation *op, unsigned depth,
                         SmallVectorImpl<unsigned> &parentChildren) {
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &innerOp : block) {
        if (innerOp.hasTrait<OpTrait::IsIsolatedFromAbove>()) {
          SmallVector<unsigned> children;
          visit(&innerOp, 1, children);
          continue;
        }
        if (auto loop = dyn_cast<scf::ParallelOp>(innerOp)) {
          SmallVector<unsigned> children;
          visit(&innerOp, depth + 1, children);
          unsigned loopIndex = loops.size();
          Loop entry;
          entry.op = loop;
          entry.index = loopIndex;
          entry.depth = depth;
          entry.children = std::move(children);
          loops.push_back(std::move(entry));
          parentChildren.push_back(loopIndex);
        } else if (innerOp.getNumRegions() > 0) {
          visit(&innerOp, depth, parentChildren);
        }
      }
    }
  }
}

ParallelNest::ParallelNest(Operation *root) {
  SmallVector<unsigned> parentChildren;
  visit(root, 1, parentChildren);
  for (const Loop &loop : loops)
    for (unsigned childIndex : loop.children)
      loops[childIndex].parentIndex = loop.index;
}

const ParallelNest::Loop *ParallelNest::getLoop(scf::ParallelOp op) const {
  for (const Loop &loop : loops)
    if (loop.op == op)
      return &loop;
  return nullptr;
}

const ParallelNest::Loop *ParallelNest::getLoop(unsigned index) const {
  assert(index < loops.size() && "invalid loop index");
  return &loops[index];
}

static void collectLoopBranches(
    const ParallelNest &nest, const ParallelNest::Loop *node,
    SmallVector<const ParallelNest::Loop *> &currentPath,
    SmallVectorImpl<SmallVector<const ParallelNest::Loop *>> &branches) {
  currentPath.push_back(node);
  if (node->isInnermost()) {
    branches.emplace_back(currentPath.rbegin(), currentPath.rend());
  } else {
    for (unsigned childIndex : node->getChildrenIndices())
      collectLoopBranches(nest, nest.getLoop(childIndex), currentPath,
                          branches);
  }
  currentPath.pop_back();
}

void ParallelNest::collectBranches(
    const Loop *node,
    SmallVectorImpl<SmallVector<const Loop *>> &branches) const {
  SmallVector<const Loop *> currentPath;
  collectLoopBranches(*this, node, currentPath, branches);
}
