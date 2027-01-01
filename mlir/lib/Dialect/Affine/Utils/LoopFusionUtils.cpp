//===- LoopFusionUtils.cpp ---- Utilities for loop fusion ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements loop fusion transformation utility functions.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/LoopFusionUtils.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>

#define DEBUG_TYPE "affine-fusion-utils"

using namespace mlir;
using namespace mlir::affine;

// Gathers all load and store memref accesses in 'opA' into 'values', where
// 'values[memref] == true' for each store operation.
static void getLoadAndStoreMemRefAccesses(Operation *opA,
                                          DenseMap<Value, bool> &values) {
  opA->walk([&](Operation *op) {
    if (auto loadOp = dyn_cast<AffineReadOpInterface>(op)) {
      if (values.count(loadOp.getMemRef()) == 0)
        values[loadOp.getMemRef()] = false;
    } else if (auto storeOp = dyn_cast<AffineWriteOpInterface>(op)) {
      values[storeOp.getMemRef()] = true;
    }
  });
}

/// Returns true if 'op' is a load or store operation which access a memref
/// accessed 'values' and at least one of the access is a store operation.
/// Returns false otherwise.
static bool isDependentLoadOrStoreOp(Operation *op,
                                     DenseMap<Value, bool> &values) {
  if (auto loadOp = dyn_cast<AffineReadOpInterface>(op))
    return values.count(loadOp.getMemRef()) > 0 && values[loadOp.getMemRef()];
  if (auto storeOp = dyn_cast<AffineWriteOpInterface>(op))
    return values.count(storeOp.getMemRef()) > 0;
  return false;
}

// Returns the first operation in range ('opA', 'opB') which has a data
// dependence on 'opA'. Returns 'nullptr' of no dependence exists.
static Operation *getFirstDependentOpInRange(Operation *opA, Operation *opB) {
  // Record memref values from all loads/store in loop nest rooted at 'opA'.
  // Map from memref value to bool which is true if store, false otherwise.
  DenseMap<Value, bool> values;
  getLoadAndStoreMemRefAccesses(opA, values);

  // For each 'opX' in block in range ('opA', 'opB'), check if there is a data
  // dependence from 'opA' to 'opX' ('opA' and 'opX' access the same memref
  // and at least one of the accesses is a store).
  Operation *firstDepOp = nullptr;
  for (Block::iterator it = std::next(Block::iterator(opA));
       it != Block::iterator(opB); ++it) {
    Operation *opX = &(*it);
    opX->walk([&](Operation *op) {
      if (!firstDepOp && isDependentLoadOrStoreOp(op, values))
        firstDepOp = opX;
    });
    if (firstDepOp)
      break;
  }
  return firstDepOp;
}

// Returns the last operation 'opX' in range ('opA', 'opB'), for which there
// exists a data dependence from 'opX' to 'opB'.
// Returns 'nullptr' of no dependence exists.
static Operation *getLastDependentOpInRange(Operation *opA, Operation *opB) {
  // Record memref values from all loads/store in loop nest rooted at 'opB'.
  // Map from memref value to bool which is true if store, false otherwise.
  DenseMap<Value, bool> values;
  getLoadAndStoreMemRefAccesses(opB, values);

  // For each 'opX' in block in range ('opA', 'opB') in reverse order,
  // check if there is a data dependence from 'opX' to 'opB':
  // *) 'opX' and 'opB' access the same memref and at least one of the accesses
  //    is a store.
  // *) 'opX' produces an SSA Value which is used by 'opB'.
  Operation *lastDepOp = nullptr;
  for (Block::reverse_iterator it = std::next(Block::reverse_iterator(opB));
       it != Block::reverse_iterator(opA); ++it) {
    Operation *opX = &(*it);
    opX->walk([&](Operation *op) {
      if (isa<AffineReadOpInterface, AffineWriteOpInterface>(op)) {
        if (isDependentLoadOrStoreOp(op, values)) {
          lastDepOp = opX;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      }
      for (Value value : op->getResults()) {
        for (Operation *user : value.getUsers()) {
          SmallVector<AffineForOp, 4> loops;
          // Check if any loop in loop nest surrounding 'user' is 'opB'.
          getAffineForIVs(*user, &loops);
          if (llvm::is_contained(loops, cast<AffineForOp>(opB))) {
            lastDepOp = opX;
            return WalkResult::interrupt();
          }
        }
      }
      return WalkResult::advance();
    });
    if (lastDepOp)
      break;
  }
  return lastDepOp;
}

// Computes and returns an insertion point operation, before which the
// the fused <srcForOp, dstForOp> loop nest can be inserted while preserving
// dependences. Returns nullptr if no such insertion point is found.
static Operation *getFusedLoopNestInsertionPoint(AffineForOp srcForOp,
                                                 AffineForOp dstForOp) {
  bool isSrcForOpBeforeDstForOp = srcForOp->isBeforeInBlock(dstForOp);
  auto forOpA = isSrcForOpBeforeDstForOp ? srcForOp : dstForOp;
  auto forOpB = isSrcForOpBeforeDstForOp ? dstForOp : srcForOp;

  Operation *firstDepOpA = getFirstDependentOpInRange(forOpA, forOpB);
  Operation *lastDepOpB = getLastDependentOpInRange(forOpA, forOpB);
  // Block:
  //      ...
  //  |-- opA
  //  |   ...
  //  |   lastDepOpB --|
  //  |   ...          |
  //  |-> firstDepOpA  |
  //      ...          |
  //      opB <---------
  //
  // Valid insertion point range: (lastDepOpB, firstDepOpA)
  //
  if (firstDepOpA) {
    if (lastDepOpB) {
      if (firstDepOpA->isBeforeInBlock(lastDepOpB) || firstDepOpA == lastDepOpB)
        // No valid insertion point exists which preserves dependences.
        return nullptr;
    }
    // Return insertion point in valid range closest to 'opB'.
    // TODO: Consider other insertion points in valid range.
    return firstDepOpA;
  }
  // No dependences from 'opA' to operation in range ('opA', 'opB'), return
  // 'opB' insertion point.
  return forOpB;
}

// Gathers all load and store ops in loop nest rooted at 'forOp' into
// 'loadAndStoreOps'.
static bool
gatherLoadsAndStores(AffineForOp forOp,
                     SmallVectorImpl<Operation *> &loadAndStoreOps) {
  bool hasIfOp = false;
  forOp.walk([&](Operation *op) {
    if (isa<AffineReadOpInterface, AffineWriteOpInterface>(op))
      loadAndStoreOps.push_back(op);
    else if (isa<AffineIfOp>(op))
      hasIfOp = true;
  });
  return !hasIfOp;
}

/// Returns the maximum loop depth at which we could fuse producer loop
/// 'srcForOp' into consumer loop 'dstForOp' without violating data dependences.
// TODO: Generalize this check for sibling and more generic fusion scenarios.
// TODO: Support forward slice fusion.
static unsigned getMaxLoopDepth(ArrayRef<Operation *> srcOps,
                                ArrayRef<Operation *> dstOps) {
  if (dstOps.empty())
    // Expected at least one memory operation.
    // TODO: Revisit this case with a specific example.
    return 0;

  // Filter out ops in 'dstOps' that do not use the producer-consumer memref so
  // that they are not considered for analysis.
  DenseSet<Value> producerConsumerMemrefs;
  gatherProducerConsumerMemrefs(srcOps, dstOps, producerConsumerMemrefs);
  SmallVector<Operation *, 4> targetDstOps;
  for (Operation *dstOp : dstOps) {
    auto loadOp = dyn_cast<AffineReadOpInterface>(dstOp);
    Value memref = loadOp ? loadOp.getMemRef()
                          : cast<AffineWriteOpInterface>(dstOp).getMemRef();
    if (producerConsumerMemrefs.count(memref) > 0)
      targetDstOps.push_back(dstOp);
  }

  assert(!targetDstOps.empty() &&
         "No dependences between 'srcForOp' and 'dstForOp'?");

  // Compute the innermost common loop depth for loads and stores.
  unsigned loopDepth = getInnermostCommonLoopDepth(targetDstOps);

  // Return common loop depth for loads if there are no store ops.
  if (all_of(targetDstOps, llvm::IsaPred<AffineReadOpInterface>))
    return loopDepth;

  // Check dependences on all pairs of ops in 'targetDstOps' and store the
  // minimum loop depth at which a dependence is satisfied.
  for (unsigned i = 0, e = targetDstOps.size(); i < e; ++i) {
    Operation *srcOpInst = targetDstOps[i];
    MemRefAccess srcAccess(srcOpInst);
    for (unsigned j = 0; j < e; ++j) {
      auto *dstOpInst = targetDstOps[j];
      MemRefAccess dstAccess(dstOpInst);

      unsigned numCommonLoops =
          getNumCommonSurroundingLoops(*srcOpInst, *dstOpInst);
      for (unsigned d = 1; d <= numCommonLoops + 1; ++d) {
        // TODO: Cache dependence analysis results, check cache here.
        DependenceResult result =
            checkMemrefAccessDependence(srcAccess, dstAccess, d);
        if (hasDependence(result)) {
          // Store minimum loop depth and break because we want the min 'd' at
          // which there is a dependence.
          loopDepth = std::min(loopDepth, d - 1);
          break;
        }
      }
    }
  }

  return loopDepth;
}

/// Computes in 'srcSlice' the sibling fusion slice from a single pair of loads
/// to 'memref' in 'opsA' and 'opsB', preferring a maximal one. Read-after-read
/// pairs don't constrain legality, so the slices of all pairs aren't unioned.
static FusionResult computeSiblingSlice(ArrayRef<Operation *> opsA,
                                        ArrayRef<Operation *> opsB,
                                        Value memref, unsigned dstLoopDepth,
                                        unsigned numCommonLoops,
                                        bool isBackwardSlice,
                                        ComputationSliceState *srcSlice) {
  auto isLoadFromMemRef = [&](Operation *op) {
    auto load = dyn_cast<AffineReadOpInterface>(op);
    return load && load.getMemRef() == memref;
  };

  std::optional<ComputationSliceState> validSlice;
  FusionResult failure = FusionResult::FailPrecondition;
  for (Operation *a : llvm::make_filter_range(opsA, isLoadFromMemRef)) {
    for (Operation *b : llvm::make_filter_range(opsB, isLoadFromMemRef)) {
      ComputationSliceState slice;
      SliceComputationResult result = affine::computeSliceUnion(
          a, b, dstLoopDepth, numCommonLoops, isBackwardSlice, &slice);
      if (result.value == SliceComputationResult::IncorrectSliceFailure) {
        failure = FusionResult::FailIncorrectSlice;
        continue;
      }
      if (result.value != SliceComputationResult::Success)
        continue;
      if (slice.isMaximal().value_or(false)) {
        *srcSlice = slice;
        return FusionResult::Success;
      }
      if (!validSlice)
        validSlice = slice;
    }
  }

  if (!validSlice) {
    LDBG() << "No valid sibling fusion slice";
    return failure;
  }
  *srcSlice = *validSlice;
  return FusionResult::Success;
}

/// Returns the ancestor of 'op' (or 'op' itself) that lies in 'block', or
/// nullptr if there is none.
static Operation *getAncestorInBlock(Operation *op, Block *block) {
  for (; op; op = op->getParentOp())
    if (op->getBlock() == block)
      return op;
  return nullptr;
}

/// Adds to 'cst' as symbols those of 'operands' it doesn't have yet. Returns
/// failure if one of them is a loop IV, which can't be treated as a symbol.
static LogicalResult addOperandsAsSymbols(ValueRange operands,
                                          FlatAffineValueConstraints &cst) {
  for (Value operand : operands) {
    unsigned pos;
    if (cst.findVar(operand, &pos))
      continue;
    if (isAffineInductionVar(operand))
      return failure();
    cst.appendSymbolVar(operand);
    if (std::optional<int64_t> constVal = getConstantIntValue(operand))
      cst.addBound(presburger::BoundType::EQ, operand, *constVal);
  }
  return success();
}

/// Adds to 'cst' the loops in 'loops' it doesn't have yet, as dimensions
/// ranging over the loops' own bounds.
static LogicalResult addLoopDomains(ArrayRef<AffineForOp> loops,
                                    FlatAffineValueConstraints &cst) {
  SmallVector<AffineForOp, 4> newLoops;
  for (AffineForOp loop : loops) {
    unsigned pos;
    if (cst.findVar(loop.getInductionVar(), &pos))
      continue;
    cst.appendDimVar(loop.getInductionVar());
    newLoops.push_back(loop);
  }
  for (AffineForOp loop : newLoops) {
    if (failed(addOperandsAsSymbols(loop.getLowerBoundOperands(), cst)) ||
        failed(addOperandsAsSymbols(loop.getUpperBoundOperands(), cst)) ||
        failed(cst.addAffineForOpDomain(loop)))
      return failure();
  }
  return success();
}

/// Returns true if fusing the slice 'srcSlice' of the source loop nest into
/// the destination loop nest is known to preserve the dependences from the
/// source's memory accesses 'srcOps' to the destination's stores in 'dstOps'.
///
/// The slice is placed at the start of the body of a destination loop, and it
/// executes once in every iteration of the loops surrounding it there. This
/// is what allows an iteration of the source to be replicated, and on its own
/// it is harmless: the source just recomputes what it had already computed.
/// It stops being harmless when an instance of a destination store reaches an
/// instance of the slice that executes after it: a source store in that
/// instance overwrites what the destination wrote (an output dependence from
/// the source to the destination is reversed), and a source load in it reads
/// what the destination wrote instead of the value from before the destination
/// nest (an anti dependence is reversed). Dependences from source stores to
/// destination loads need no check: the slice is computed to cover them, and
/// an instance of the slice that follows such a load only rewrites the value
/// unless one of the two cases above occurs.
///
/// The check is made on the accesses of the slice as they will be after
/// fusion, i.e., with the slice's loops nested in the destination loops and
/// bounded in terms of them.
static bool isSliceSafeFromDstStores(ArrayRef<Operation *> srcOps,
                                     ArrayRef<Operation *> dstOps,
                                     const ComputationSliceState &srcSlice) {
  auto isStore = llvm::IsaPred<AffineWriteOpInterface>;
  if (llvm::none_of(dstOps, isStore))
    return true;
  if (srcSlice.isEmpty())
    return false;

  // The iteration domain of the slice: the destination loops surrounding its
  // insertion point, followed by the slice's own loops with their new bounds.
  Operation *insertOp = &*srcSlice.insertPoint;
  SmallVector<Operation *, 4> enclosingOps;
  getEnclosingAffineOps(*insertOp, &enclosingOps);
  FlatAffineValueConstraints sliceCst;
  if (failed(getIndexSet(enclosingOps, &sliceCst)))
    return false;
  unsigned numDstDims = sliceCst.getNumDimVars();

  // Source loops that are also destination loops are common to both nests,
  // and aren't part of what gets fused.
  SmallVector<Value, 4> sliceIVs;
  SmallVector<AffineMap, 4> sliceLbs, sliceUbs;
  for (unsigned i = 0, e = srcSlice.ivs.size(); i < e; ++i) {
    unsigned pos;
    if (sliceCst.findVar(srcSlice.ivs[i], &pos))
      continue;
    sliceIVs.push_back(srcSlice.ivs[i]);
    sliceLbs.push_back(srcSlice.lbs[i]);
    sliceUbs.push_back(srcSlice.ubs[i]);
  }
  sliceCst.appendDimVar(sliceIVs);
  ArrayRef<Value> sliceOperands = srcSlice.lbOperands[0];
  if (failed(addOperandsAsSymbols(sliceOperands, sliceCst)))
    return false;
  for (Value iv : sliceIVs) {
    AffineForOp loop = getForInductionVarOwner(iv);
    if (failed(addOperandsAsSymbols(loop.getLowerBoundOperands(), sliceCst)) ||
        failed(addOperandsAsSymbols(loop.getUpperBoundOperands(), sliceCst)))
      return false;
  }
  if (failed(
          sliceCst.addSliceBounds(sliceIVs, sliceLbs, sliceUbs, sliceOperands)))
    return false;

  for (Operation *srcOp : srcOps) {
    MemRefAccess srcAccess(srcOp);
    if (llvm::none_of(dstOps, [&](Operation *dstOp) {
          return isStore(dstOp) &&
                 MemRefAccess(dstOp).memref == srcAccess.memref;
        }))
      continue;

    // The access relation of 'srcOp' in the slice. Loops around 'srcOp' that
    // the slice doesn't bound are fused with all of their iterations.
    FlatAffineValueConstraints srcOpCst(sliceCst);
    SmallVector<AffineForOp, 4> srcLoops;
    getAffineForIVs(*srcOp, &srcLoops);
    if (failed(addLoopDomains(srcLoops, srcOpCst)))
      return false;
    AffineValueMap srcAccessMap;
    srcAccess.getAccessMap(&srcAccessMap);
    presburger::IntegerRelation srcRel(
        presburger::PresburgerSpace::getRelationSpace());
    if (failed(getAccessRelation(srcAccessMap, srcOpCst, srcRel)))
      return false;

    for (Operation *dstOp : dstOps) {
      MemRefAccess dstAccess(dstOp);
      if (!isStore(dstOp) || dstAccess.memref != srcAccess.memref)
        continue;
      presburger::IntegerRelation dstRel(
          presburger::PresburgerSpace::getRelationSpace());
      if (failed(dstAccess.getAccessRelation(dstRel)))
        return false;

      // The destination loops that surround both the store and the slice.
      FlatAffineValueConstraints dstDomain(dstRel.getDomainSet());
      unsigned numCommonLoops = 0;
      while (numCommonLoops < std::min(numDstDims, dstDomain.getNumDimVars()) &&
             dstDomain.getValue(numCommonLoops) ==
                 sliceCst.getValue(numCommonLoops))
        ++numCommonLoops;

      // A store instance precedes a slice instance if it is in an earlier
      // iteration of a loop common to the two or, when in the same iteration
      // of all of those, if the store appears before the slice. The latter is
      // never the case for a store in the loop body the slice is inserted in,
      // since the slice is placed at the start of it.
      unsigned maxCheckDepth = numCommonLoops;
      Block *commonBlock = nullptr;
      for (Operation *op = dstOp; op && !commonBlock; op = op->getParentOp())
        if (getAncestorInBlock(insertOp, op->getBlock()))
          commonBlock = op->getBlock();
      if (!commonBlock)
        return false;
      Operation *dstAncestor = getAncestorInBlock(dstOp, commonBlock);
      Operation *sliceAncestor = getAncestorInBlock(insertOp, commonBlock);
      if (dstAncestor != sliceAncestor &&
          dstAncestor->isBeforeInBlock(sliceAncestor))
        ++maxCheckDepth;

      for (unsigned depth = 1; depth <= maxCheckDepth; ++depth) {
        DependenceResult result =
            checkAccessDependence(presburger::IntegerRelation(dstRel),
                                  presburger::IntegerRelation(srcRel), depth);
        if (!noDependence(result)) {
          LDBG() << "Destination store reaches a later instance of the slice "
                 << "at depth " << depth << ":\n  store: " << *dstOp
                 << "\n  slice access: " << *srcOp;
          return false;
        }
      }
    }
  }
  return true;
}

// TODO: This pass performs some computation that is the same for all the depths
// (e.g., getMaxLoopDepth). Implement a version of this utility that processes
// all the depths at once or only the legal maximal depth for maximal fusion.
FusionResult mlir::affine::canFuseLoops(AffineForOp srcForOp,
                                        AffineForOp dstForOp,
                                        unsigned dstLoopDepth,
                                        ComputationSliceState *srcSlice,
                                        FusionStrategy fusionStrategy) {
  // Return 'failure' if 'dstLoopDepth == 0'.
  if (dstLoopDepth == 0) {
    LDBG() << "Cannot fuse loop nests at depth 0";
    return FusionResult::FailPrecondition;
  }
  // Return 'failure' if 'srcForOp' and 'dstForOp' are not in the same block.
  auto *block = srcForOp->getBlock();
  if (block != dstForOp->getBlock()) {
    LDBG() << "Cannot fuse loop nests in different blocks";
    return FusionResult::FailPrecondition;
  }

  // Return 'failure' if no valid insertion point for fused loop nest in 'block'
  // exists which would preserve dependences.
  if (!getFusedLoopNestInsertionPoint(srcForOp, dstForOp)) {
    LDBG() << "Fusion would violate dependences in block";
    return FusionResult::FailBlockDependence;
  }

  // Check if 'srcForOp' precedes 'dstForOp' in 'block'.
  bool isSrcForOpBeforeDstForOp = srcForOp->isBeforeInBlock(dstForOp);
  // 'forOpA' executes before 'forOpB' in 'block'.
  auto forOpA = isSrcForOpBeforeDstForOp ? srcForOp : dstForOp;
  auto forOpB = isSrcForOpBeforeDstForOp ? dstForOp : srcForOp;

  // Gather all load and store from 'forOpA' which precedes 'forOpB' in 'block'.
  SmallVector<Operation *, 4> opsA;
  if (!gatherLoadsAndStores(forOpA, opsA)) {
    LDBG() << "Fusing loops with affine.if unsupported";
    return FusionResult::FailPrecondition;
  }

  // Gather all load and store from 'forOpB' which succeeds 'forOpA' in 'block'.
  SmallVector<Operation *, 4> opsB;
  if (!gatherLoadsAndStores(forOpB, opsB)) {
    LDBG() << "Fusing loops with affine.if unsupported";
    return FusionResult::FailPrecondition;
  }

  // Return 'failure' if fusing loops at depth 'dstLoopDepth' wouldn't preserve
  // loop dependences.
  // TODO: Enable this check for sibling and more generic loop fusion
  // strategies.
  if (fusionStrategy.getStrategy() == FusionStrategy::ProducerConsumer) {
    // TODO: 'getMaxLoopDepth' does not support forward slice fusion.
    assert(isSrcForOpBeforeDstForOp && "Unexpected forward slice fusion");
    if (getMaxLoopDepth(opsA, opsB) < dstLoopDepth) {
      LDBG() << "Fusion would violate loop dependences";
      return FusionResult::FailFusionDependence;
    }
  }

  // Calculate the number of common loops surrounding 'srcForOp' and 'dstForOp'.
  unsigned numCommonLoops =
      affine::getNumCommonSurroundingLoops(*srcForOp, *dstForOp);

  // Filter out ops in 'opsA' to compute the slice union based on the
  // assumptions made by the fusion strategy.
  SmallVector<Operation *, 4> strategyOpsA;
  switch (fusionStrategy.getStrategy()) {
  case FusionStrategy::Generic:
    // Generic fusion. Take into account all the memory operations to compute
    // the slice union.
    strategyOpsA.append(opsA.begin(), opsA.end());
    break;
  case FusionStrategy::ProducerConsumer:
    // Producer-consumer fusion (AffineLoopFusion pass) only takes into
    // account stores in 'srcForOp' to compute the slice union.
    for (Operation *op : opsA) {
      if (isa<AffineWriteOpInterface>(op))
        strategyOpsA.push_back(op);
    }
    break;
  case FusionStrategy::Sibling:
    // Sibling fusion (AffineLoopFusion pass) only takes into account the loads
    // to 'memref' to compute the slice.
    return computeSiblingSlice(
        opsA, opsB, fusionStrategy.getSiblingFusionMemRef(), dstLoopDepth,
        numCommonLoops, isSrcForOpBeforeDstForOp, srcSlice);
  }

  // Compute union of computation slices computed between all pairs of ops
  // from 'forOpA' and 'forOpB'.
  SliceComputationResult sliceComputationResult = affine::computeSliceUnion(
      strategyOpsA, opsB, dstLoopDepth, numCommonLoops,
      isSrcForOpBeforeDstForOp, srcSlice);
  if (sliceComputationResult.value == SliceComputationResult::GenericFailure) {
    LDBG() << "computeSliceUnion failed";
    return FusionResult::FailPrecondition;
  }
  if (sliceComputationResult.value ==
      SliceComputationResult::IncorrectSliceFailure) {
    LDBG() << "Incorrect slice computation";
    return FusionResult::FailIncorrectSlice;
  }

  // Return 'failure' if executing the slice in the destination loop nest
  // would overwrite or read what the destination's stores write.
  // TODO: Enable this check for the other fusion strategies as well.
  if (fusionStrategy.getStrategy() == FusionStrategy::ProducerConsumer &&
      !isSliceSafeFromDstStores(opsA, opsB, *srcSlice)) {
    LDBG() << "Slice would clobber or read destination stores";
    return FusionResult::FailFusionDependence;
  }

  return FusionResult::Success;
}

/// Patch the loop body of a forOp that is a single iteration reduction loop
/// into its containing block.
static LogicalResult promoteSingleIterReductionLoop(AffineForOp forOp,
                                                    bool siblingFusionUser) {
  // Check if the reduction loop is a single iteration loop.
  std::optional<APInt> tripCount = forOp.getStaticTripCount();
  if (!tripCount || *tripCount != 1)
    return failure();
  auto *parentOp = forOp->getParentOp();
  if (!isa<AffineForOp>(parentOp))
    return failure();
  SmallVector<Value> newOperands;
  llvm::append_range(newOperands,
                     forOp.getBody()->getTerminator()->getOperands());
  IRRewriter rewriter(parentOp->getContext());
  int64_t parentOpNumResults = parentOp->getNumResults();
  // Replace the parent loop and add iteroperands and results from the `forOp`.
  AffineForOp parentForOp = forOp->getParentOfType<AffineForOp>();
  AffineForOp newLoop =
      cast<AffineForOp>(*parentForOp.replaceWithAdditionalYields(
          rewriter, forOp.getInits(), /*replaceInitOperandUsesInLoop=*/false,
          [&](OpBuilder &b, Location loc, ArrayRef<BlockArgument> newBbArgs)
              -> SmallVector<Value> { return std::move(newOperands); }));

  // For sibling-fusion users, collect operations that use the results of the
  // `forOp` outside the new parent loop that has absorbed all its iter args
  // and operands. These operations will be moved later after the results
  // have been replaced.
  SetVector<Operation *> forwardSlice;
  if (siblingFusionUser) {
    for (unsigned i = 0, e = forOp.getNumResults(); i != e; ++i) {
      SetVector<Operation *> tmpForwardSlice;
      getForwardSlice(forOp.getResult(i), &tmpForwardSlice);
      forwardSlice.set_union(tmpForwardSlice);
    }
  }
  // Update the results of the `forOp` in the new loop.
  for (unsigned i = 0, e = forOp.getNumResults(); i != e; ++i) {
    forOp.getResult(i).replaceAllUsesWith(
        newLoop.getResult(i + parentOpNumResults));
  }
  // For sibling-fusion users, move operations that use the results of the
  // `forOp` outside the new parent loop
  if (siblingFusionUser) {
    topologicalSort(forwardSlice);
    for (Operation *op : llvm::reverse(forwardSlice))
      op->moveAfter(newLoop);
  }
  // Replace the induction variable.
  auto iv = forOp.getInductionVar();
  iv.replaceAllUsesWith(newLoop.getInductionVar());
  // Replace the iter args.
  auto forOpIterArgs = forOp.getRegionIterArgs();
  for (auto it : llvm::zip(forOpIterArgs, newLoop.getRegionIterArgs().take_back(
                                              forOpIterArgs.size()))) {
    std::get<0>(it).replaceAllUsesWith(std::get<1>(it));
  }
  // Move the loop body operations, except for its terminator, to the loop's
  // containing block.
  forOp.getBody()->back().erase();
  auto *parentBlock = forOp->getBlock();
  parentBlock->getOperations().splice(Block::iterator(forOp),
                                      forOp.getBody()->getOperations());
  forOp.erase();
  return success();
}

/// Fuses 'srcForOp' into 'dstForOp' with destination loop block insertion point
/// and source slice loop bounds specified in 'srcSlice'.
void mlir::affine::fuseLoops(AffineForOp srcForOp, AffineForOp dstForOp,
                             const ComputationSliceState &srcSlice,
                             bool isInnermostSiblingInsertion) {
  // Clone 'srcForOp' into 'dstForOp' at 'srcSlice->insertPoint'.
  OpBuilder b(srcSlice.insertPoint->getBlock(), srcSlice.insertPoint);
  IRMapping mapper;
  b.clone(*srcForOp, mapper);

  // Update 'sliceLoopNest' upper and lower bounds from computed 'srcSlice'.
  SmallVector<AffineForOp, 4> sliceLoops;
  for (unsigned i = 0, e = srcSlice.ivs.size(); i < e; ++i) {
    auto loopIV = mapper.lookupOrNull(srcSlice.ivs[i]);
    if (!loopIV)
      continue;
    auto forOp = getForInductionVarOwner(loopIV);
    sliceLoops.push_back(forOp);
    if (AffineMap lbMap = srcSlice.lbs[i]) {
      auto lbOperands = srcSlice.lbOperands[i];
      canonicalizeMapAndOperands(&lbMap, &lbOperands);
      forOp.setLowerBound(lbOperands, lbMap);
    }
    if (AffineMap ubMap = srcSlice.ubs[i]) {
      auto ubOperands = srcSlice.ubOperands[i];
      canonicalizeMapAndOperands(&ubMap, &ubOperands);
      forOp.setUpperBound(ubOperands, ubMap);
    }
  }

  llvm::SmallDenseMap<Operation *, uint64_t, 8> sliceTripCountMap;
  auto srcIsUnitSlice = [&]() {
    return (buildSliceTripCountMap(srcSlice, &sliceTripCountMap) &&
            (getSliceIterationCount(sliceTripCountMap) == 1));
  };
  // Fix up and if possible, eliminate single iteration loops.
  for (AffineForOp forOp : sliceLoops) {
    if (isLoopParallelAndContainsReduction(forOp) &&
        isInnermostSiblingInsertion && srcIsUnitSlice())
      // Patch reduction loop - only ones that are sibling-fused with the
      // destination loop - into the parent loop.
      (void)promoteSingleIterReductionLoop(forOp, true);
    else
      // Promote any single iteration slice loops.
      (void)promoteIfSingleIteration(forOp);
  }
}

/// Collect loop nest statistics (eg. loop trip count and operation count)
/// in 'stats' for loop nest rooted at 'forOp'. Returns true on success,
/// returns false otherwise.
bool mlir::affine::getLoopNestStats(AffineForOp forOpRoot,
                                    LoopNestStats *stats) {
  auto walkResult = forOpRoot.walk([&](AffineForOp forOp) {
    auto *childForOp = forOp.getOperation();
    auto *parentForOp = forOp->getParentOp();
    if (forOp != forOpRoot) {
      if (!isa<AffineForOp>(parentForOp)) {
        LDBG() << "Expected parent AffineForOp";
        return WalkResult::interrupt();
      }
      // Add mapping to 'forOp' from its parent AffineForOp.
      stats->loopMap[parentForOp].push_back(forOp);
    }

    // Record the number of op operations in the body of 'forOp'.
    unsigned count = 0;
    stats->opCountMap[childForOp] = 0;
    for (auto &op : *forOp.getBody()) {
      if (!isa<AffineForOp, AffineIfOp>(op))
        ++count;
    }
    stats->opCountMap[childForOp] = count;

    // Record trip count for 'forOp'. Set flag if trip count is not
    // constant.
    std::optional<APInt> maybeConstTripCount = forOp.getStaticTripCount();
    if (!maybeConstTripCount) {
      // Currently only constant trip count loop nests are supported.
      LDBG() << "Non-constant trip count unsupported";
      return WalkResult::interrupt();
    }

    stats->tripCountMap[childForOp] = maybeConstTripCount->getZExtValue();
    return WalkResult::advance();
  });
  return !walkResult.wasInterrupted();
}

// Computes the total cost of the loop nest rooted at 'forOp'.
// Currently, the total cost is computed by counting the total operation
// instance count (i.e. total number of operations in the loop bodyloop
// operation count * loop trip count) for the entire loop nest.
// If 'tripCountOverrideMap' is non-null, overrides the trip count for loops
// specified in the map when computing the total op instance count.
// NOTEs: 1) This is used to compute the cost of computation slices, which are
// sliced along the iteration dimension, and thus reduce the trip count.
// If 'computeCostMap' is non-null, the total op count for forOps specified
// in the map is increased (not overridden) by adding the op count from the
// map to the existing op count for the for loop. This is done before
// multiplying by the loop's trip count, and is used to model the cost of
// inserting a sliced loop nest of known cost into the loop's body.
// 2) This is also used to compute the cost of fusing a slice of some loop nest
// within another loop.
static int64_t getComputeCostHelper(
    Operation *forOp, LoopNestStats &stats,
    llvm::SmallDenseMap<Operation *, uint64_t, 8> *tripCountOverrideMap,
    DenseMap<Operation *, int64_t> *computeCostMap) {
  // 'opCount' is the total number operations in one iteration of 'forOp' body,
  // minus terminator op which is a no-op.
  int64_t opCount = stats.opCountMap[forOp] - 1;
  if (stats.loopMap.count(forOp) > 0) {
    for (auto childForOp : stats.loopMap[forOp]) {
      opCount += getComputeCostHelper(childForOp, stats, tripCountOverrideMap,
                                      computeCostMap);
    }
  }
  // Add in additional op instances from slice (if specified in map).
  if (computeCostMap) {
    auto it = computeCostMap->find(forOp);
    if (it != computeCostMap->end()) {
      opCount += it->second;
    }
  }
  // Override trip count (if specified in map).
  int64_t tripCount = stats.tripCountMap[forOp];
  if (tripCountOverrideMap) {
    auto it = tripCountOverrideMap->find(forOp);
    if (it != tripCountOverrideMap->end()) {
      tripCount = it->second;
    }
  }
  // Returns the total number of dynamic instances of operations in loop body.
  return tripCount * opCount;
}

/// Computes the total cost of the loop nest rooted at 'forOp' using 'stats'.
/// Currently, the total cost is computed by counting the total operation
/// instance count (i.e. total number of operations in the loop body * loop
/// trip count) for the entire loop nest.
int64_t mlir::affine::getComputeCost(AffineForOp forOp, LoopNestStats &stats) {
  return getComputeCostHelper(forOp, stats,
                              /*tripCountOverrideMap=*/nullptr,
                              /*computeCostMap=*/nullptr);
}

/// Computes and returns in 'computeCost', the total compute cost of fusing the
/// 'slice' of the loop nest rooted at 'srcForOp' into 'dstForOp'. Currently,
/// the total cost is computed by counting the total operation instance count
/// (i.e. total number of operations in the loop body * loop trip count) for
/// the entire loop nest.
bool mlir::affine::getFusionComputeCost(AffineForOp srcForOp,
                                        LoopNestStats &srcStats,
                                        AffineForOp dstForOp,
                                        LoopNestStats &dstStats,
                                        const ComputationSliceState &slice,
                                        int64_t *computeCost) {
  llvm::SmallDenseMap<Operation *, uint64_t, 8> sliceTripCountMap;
  DenseMap<Operation *, int64_t> computeCostMap;

  // Build trip count map for computation slice.
  if (!buildSliceTripCountMap(slice, &sliceTripCountMap))
    return false;
  // Checks whether a store to load forwarding will happen.
  uint64_t sliceIterationCount = getSliceIterationCount(sliceTripCountMap);
  // It's possible it's zero due to an overflow and a wraparound; being a cost
  // model, we fail.
  if (sliceIterationCount == 0)
    return false;
  bool storeLoadFwdGuaranteed = (sliceIterationCount == 1);
  auto *insertPointParent = slice.insertPoint->getParentOp();

  // The store and loads to this memref will disappear.
  if (storeLoadFwdGuaranteed) {
    // Subtract from operation count the loads/store we expect load/store
    // forwarding to remove.
    int64_t storeCount = 0;
    llvm::SmallDenseSet<Value, 4> storeMemrefs;
    srcForOp.walk([&](AffineWriteOpInterface storeOp) {
      storeMemrefs.insert(storeOp.getMemRef());
      ++storeCount;
    });
    // Subtract out any store ops in single-iteration src slice loop nest.
    if (storeCount > 0)
      computeCostMap[insertPointParent] = -storeCount;
    // Subtract out any load users of 'storeMemrefs' nested below
    // 'insertPointParent'.
    for (Value memref : storeMemrefs) {
      for (Operation *user : memref.getUsers()) {
        if (!isa<AffineReadOpInterface>(user))
          continue;
        SmallVector<AffineForOp, 4> loops;
        // Check if any loop in loop nest surrounding 'user' is
        // 'insertPointParent'.
        getAffineForIVs(*user, &loops);
        if (llvm::is_contained(loops, cast<AffineForOp>(insertPointParent))) {
          if (auto forOp = dyn_cast_or_null<AffineForOp>(user->getParentOp()))
            --computeCostMap[forOp];
        }
      }
    }
  }

  // Compute op instance count for the src loop nest with iteration slicing.
  int64_t sliceComputeCost = getComputeCostHelper(
      srcForOp, srcStats, &sliceTripCountMap, &computeCostMap);

  // Compute cost of fusion for this depth.
  computeCostMap[insertPointParent] = sliceComputeCost;

  *computeCost =
      getComputeCostHelper(dstForOp, dstStats,
                           /*tripCountOverrideMap=*/nullptr, &computeCostMap);
  return true;
}

/// Returns in 'producerConsumerMemrefs' the memrefs involved in a
/// producer-consumer dependence between write ops in 'srcOps' and read ops in
/// 'dstOps'.
void mlir::affine::gatherProducerConsumerMemrefs(
    ArrayRef<Operation *> srcOps, ArrayRef<Operation *> dstOps,
    DenseSet<Value> &producerConsumerMemrefs) {
  // Gather memrefs from stores in 'srcOps'.
  DenseSet<Value> srcStoreMemRefs;
  for (Operation *op : srcOps)
    if (auto storeOp = dyn_cast<AffineWriteOpInterface>(op))
      srcStoreMemRefs.insert(storeOp.getMemRef());

  // Compute the intersection between memrefs from stores in 'srcOps' and
  // memrefs from loads in 'dstOps'.
  for (Operation *op : dstOps)
    if (auto loadOp = dyn_cast<AffineReadOpInterface>(op))
      if (srcStoreMemRefs.count(loadOp.getMemRef()) > 0)
        producerConsumerMemrefs.insert(loadOp.getMemRef());
}
