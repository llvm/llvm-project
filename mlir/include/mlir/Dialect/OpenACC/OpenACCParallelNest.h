//===- OpenACCParallelNest.h - OpenACC parallel loop nest -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Parent, child, and depth links for the scf.parallel loops under one
// operation, such as an acc.compute_region. Leaf-to-root branches are computed
// on request.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_OPENACCPARALLELNEST_H_
#define MLIR_DIALECT_OPENACC_OPENACCPARALLELNEST_H_

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include <climits>

namespace mlir {
namespace acc {
/// Nest of scf.parallel loops under one operation. Loop pointers returned by
/// this object stay valid for its lifetime; the nest is not mutated after
/// construction.
class ParallelNest {
public:
  struct Loop {
    scf::ParallelOp getOp() const { return op; }
    unsigned getLoopIndex() const { return index; }
    unsigned getDepth() const { return depth; }
    unsigned getParentIndex() const { return parentIndex; }
    ArrayRef<unsigned> getChildrenIndices() const { return children; }

    bool isInnermost() const { return children.empty(); }
    bool isOutermost() const { return parentIndex == UINT_MAX; }

  private:
    friend class ParallelNest;
    scf::ParallelOp op;
    unsigned index = 0;
    unsigned depth = 0;
    unsigned parentIndex = UINT_MAX;
    SmallVector<unsigned> children;
  };

  /// Collect the scf.parallel loops nested under \p root. Loops within an
  /// IsolatedFromAbove operation start a new nest at depth 1.
  explicit ParallelNest(Operation *root);

  const Loop *getLoop(scf::ParallelOp op) const;
  const Loop *getLoop(unsigned index) const;
  /// Loops are stored in post-order: children precede their parent, and
  /// top-level loops are in program order.
  ArrayRef<Loop> getLoops() const { return loops; }

  /// Leaf-to-root paths under \p node. Each path starts at an innermost loop.
  void
  collectBranches(const Loop *node,
                  SmallVectorImpl<SmallVector<const Loop *>> &branches) const;

private:
  SmallVector<Loop> loops;

  void visit(Operation *op, unsigned depth,
             SmallVectorImpl<unsigned> &parentChildren);
};
} // namespace acc
} // namespace mlir

#endif // MLIR_DIALECT_OPENACC_OPENACCPARALLELNEST_H_
