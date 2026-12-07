//===- ACCMarkBarrierFreeLoops.cpp - Vector loops that need no barrier ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The lanes of a row run the iterations of a vector loop, and a barrier after
// the loop orders what they access before it and after it. This pass marks
// the loops where that orders nothing: every access to shared storage around
// the loop is to an element that the accessing lane owns. `acc-cg-to-gpu`
// emits no barrier after a marked loop.
//
//===----------------------------------------------------------------------===//

#include "ACCBarrierAnalysis.h"
#include "mlir/Dialect/OpenACC/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir {
namespace acc {
#define GEN_PASS_DEF_ACCMARKBARRIERFREELOOPS
#include "mlir/Dialect/OpenACC/Transforms/Passes.h.inc"
} // namespace acc
} // namespace mlir

using namespace mlir;
using namespace mlir::acc::detail;

/// True when \p a and \p b are the same value, the induction variables of
/// parallel loops that spread their iterations alike, or the results of
/// equivalent side-effect-free ops on such values.
static bool isSameValue(Value a, Value b) {
  if (a == b)
    return true;
  auto argA = dyn_cast<BlockArgument>(a);
  auto argB = dyn_cast<BlockArgument>(b);
  if (argA && argB) {
    auto loopA = dyn_cast<scf::ParallelOp>(argA.getOwner()->getParentOp());
    auto loopB = dyn_cast<scf::ParallelOp>(argB.getOwner()->getParentOp());
    return loopA && loopB && loopA.getNumLoops() == 1 &&
           loopB.getNumLoops() == 1 &&
           mlir::acc::getParDimsAttr(loopA) ==
               mlir::acc::getParDimsAttr(loopB) &&
           isSameValue(loopA.getLowerBound()[0], loopB.getLowerBound()[0]) &&
           isSameValue(loopA.getStep()[0], loopB.getStep()[0]);
  }
  Operation *defA = a.getDefiningOp(), *defB = b.getDefiningOp();
  if (!defA || !defB || defA->getNumRegions() || !isMemoryEffectFree(defA) ||
      cast<OpResult>(a).getResultNumber() !=
          cast<OpResult>(b).getResultNumber())
    return false;
  return OperationEquivalence::isEquivalentTo(
      defA, defB, [](Value x, Value y) { return success(isSameValue(x, y)); },
      /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations);
}

/// True when all threads of a block see the same \p v at every visit: it is
/// computed without effects from values defined outside \p region, the
/// arguments of the region and the induction variables of gang loops.
static bool isBlockInvariant(Value v, Operation *region) {
  Operation *def = v.getDefiningOp();
  if (!def) {
    Operation *owner = cast<BlockArgument>(v).getOwner()->getParentOp();
    if (!region->isProperAncestor(owner))
      return true;
    auto loop = dyn_cast<scf::ParallelOp>(owner);
    mlir::acc::GPUParallelDimsAttr dims =
        loop ? mlir::acc::getParDimsAttr(loop) : nullptr;
    return dims && dims.hasOnlyBlockLevel();
  }
  if (!region->isProperAncestor(def))
    return true;
  return !def->getNumRegions() && isMemoryEffectFree(def) &&
         llvm::all_of(def->getOperands(), [&](Value operand) {
           return isBlockInvariant(operand, region);
         });
}

/// The block argument that \p v adds block-invariant values to or subtracts
/// them from, or null. Distinct values of the argument give distinct \p v.
static Value getOffsetBase(Value v, Operation *region) {
  while (Operation *def = v.getDefiningOp()) {
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def))
      return Value();
    auto isNeutral = [&](Value operand) {
      return isa<arith::MulIOp>(def) ? matchPattern(operand, m_One())
                                     : isBlockInvariant(operand, region);
    };
    if (isNeutral(def->getOperand(1)))
      v = def->getOperand(0);
    else if (isNeutral(def->getOperand(0)))
      v = def->getOperand(1);
    else
      return Value();
  }
  return v;
}

/// True when \p factor is one of the factors of the product \p v.
static bool hasFactor(Value v, Value factor) {
  if (v == factor)
    return true;
  auto mulOp = v.getDefiningOp<arith::MulIOp>();
  return mulOp && (hasFactor(mulOp.getLhs(), factor) ||
                   hasFactor(mulOp.getRhs(), factor));
}

/// True when \p loop is partitioned across the lanes of a row.
static bool isLaneLoop(scf::ParallelOp loop) {
  mlir::acc::GPUParallelDimsAttr dims = mlir::acc::getParDimsAttr(loop);
  return dims && dims.getArray().size() == 1 &&
         dims.getArray().front().isThreadX();
}

/// True when equal values of \p iv are seen by the same lane of a row: the
/// induction variable of a ThreadX loop (the lane id), or of a grid-stride
/// loop that starts at the lane id and steps by a multiple of the lane count.
static bool isLaneIV(Value iv, Operation *region) {
  auto getLoop = [](Value v) {
    auto arg = dyn_cast_if_present<BlockArgument>(v);
    auto loop = arg ? dyn_cast<scf::ParallelOp>(arg.getOwner()->getParentOp())
                    : nullptr;
    return loop && loop.getNumLoops() == 1 ? loop : nullptr;
  };
  scf::ParallelOp loop = getLoop(iv);
  if (!loop)
    return false;
  if (isLaneLoop(loop))
    return true;
  scf::ParallelOp lanes =
      getLoop(getOffsetBase(loop.getLowerBound()[0], region));
  return isRedundantSequentialLoop(loop) && lanes && isLaneLoop(lanes) &&
         matchPattern(lanes.getLowerBound()[0], m_Zero()) &&
         matchPattern(lanes.getStep()[0], m_One()) &&
         hasFactor(loop.getStep()[0], lanes.getUpperBound()[0]);
}

/// The operand number of the first index of the load or store \p access that
/// is a lane's induction variable plus or minus block-invariant values, or 0.
/// The memref must be block-invariant too: a view that moves between visits
/// maps the same index to the elements of other lanes.
static unsigned getOwnElementIndex(Operation *access, Operation *region) {
  if (!access || !region || !isa<memref::LoadOp, memref::StoreOp>(access))
    return 0;
  unsigned first = isa<memref::StoreOp>(access) ? 2 : 1;
  if (!isBlockInvariant(access->getOperand(first - 1), region))
    return 0;
  for (unsigned i = first, e = access->getNumOperands(); i < e; ++i)
    if (isLaneIV(getOffsetBase(access->getOperand(i), region), region))
      return i;
  return 0;
}

bool acc::detail::SharedStorage::isSameOwnElement(Operation *a,
                                                  Operation *b) const {
  unsigned indexA = getOwnElementIndex(a, region);
  unsigned indexB = getOwnElementIndex(b, region);
  if (!indexA || !indexB)
    return false;
  // A store has the stored value ahead of the memref.
  unsigned memrefA = isa<memref::StoreOp>(a) ? 1 : 0;
  unsigned memrefB = isa<memref::StoreOp>(b) ? 1 : 0;
  return indexA - memrefA == indexB - memrefB &&
         a->getOperand(memrefA) == b->getOperand(memrefB) &&
         isSameValue(a->getOperand(indexA), b->getOperand(indexB));
}

/// True when the barrier after the ThreadX loop \p loop orders nothing: each
/// two accesses to shared storage that run before and after it, one of them
/// a write, are to the same element, which their lane owns.
static bool hasOnlyOwnElementsAround(scf::ParallelOp loop,
                                     acc::ComputeRegionOp computeRegion) {
  // The caller of a routine runs code before and after it that is not seen.
  FunctionOpInterface funcOp = loop->getParentOfType<FunctionOpInterface>();
  if (!isLaneLoop(loop) || (funcOp && acc::isSpecializedAccRoutine(funcOp)))
    return false;
  // The ops that run before and after the point that follows the loop: the
  // earlier and later ops of every enclosing block, and the whole body of
  // every enclosing sequential loop, which is repeated.
  SmallVector<Operation *, 16> before{loop}, after;
  for (Operation *cur = loop; cur != computeRegion.getOperation();
       cur = cur->getParentOp()) {
    Operation *parent = cur->getParentOp();
    if (isa<scf::WhileOp>(parent))
      return false;
    bool repeats = isRedundantSequentialLoop(parent);
    for (Operation &op : *cur->getBlock()) {
      if (repeats || op.isBeforeInBlock(cur))
        before.push_back(&op);
      if (repeats || cur->isBeforeInBlock(&op))
        after.push_back(&op);
    }
  }
  SharedStorage written, touched;
  written.region = touched.region = computeRegion;
  for (Operation *op : before) {
    mayAccessSharedMemory(computeRegion, op, /*reads=*/false, /*writes=*/true,
                          /*workerLevel=*/false, /*localScope=*/op,
                          /*ignore=*/nullptr, &written);
    mayAccessSharedMemory(computeRegion, op, /*reads=*/true, /*writes=*/false,
                          /*workerLevel=*/false, /*localScope=*/op,
                          /*ignore=*/nullptr, &touched);
  }
  touched.insert(written);
  // A later read conflicts with an earlier write and a later write with any
  // earlier access, unless both are to the same own element.
  return llvm::none_of(after, [&](Operation *op) {
    return mayAccessSharedMemory(
               computeRegion, op, /*reads=*/true, /*writes=*/true,
               /*workerLevel=*/false, /*localScope=*/op,
               /*ignore=*/nullptr, /*collect=*/nullptr, &written) ||
           mayAccessSharedMemory(
               computeRegion, op, /*reads=*/false, /*writes=*/true,
               /*workerLevel=*/false, /*localScope=*/op,
               /*ignore=*/nullptr, /*collect=*/nullptr, &touched);
  });
}

namespace {
class ACCMarkBarrierFreeLoops
    : public acc::impl::ACCMarkBarrierFreeLoopsBase<ACCMarkBarrierFreeLoops> {
public:
  void runOnOperation() override {
    getOperation()->walk([](acc::ComputeRegionOp region) {
      region->walk([&](scf::ParallelOp loop) {
        if (hasOnlyOwnElementsAround(loop, region))
          loop->setAttr(noBarrierAfterAttrName,
                        UnitAttr::get(loop->getContext()));
      });
    });
  }
};
} // namespace
