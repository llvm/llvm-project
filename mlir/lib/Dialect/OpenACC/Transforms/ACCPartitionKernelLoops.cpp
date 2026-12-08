//===- ACCPartitionKernelLoops.cpp - Partition OpenACC parallel loops -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass strip-mines the parallel loops of an acc.compute_region so that
// each resulting loop carries a single GPU dimension.
//
// Overview:
// ---------
// An scf.parallel loop in an acc.compute_region lists the GPU dimensions it
// runs over in acc.par_dims, for example [block_x, thread_x] for a loop with
// gang and vector parallelism. GPU lowering expects each loop to carry one
// dimension, so this pass splits the loop accordingly. Each non-sequential
// dimension becomes an outer loop over the launch width of that dimension (the
// acc.par_width launch operand of the compute region). The original loop
// becomes sequential and walks the iterations of one lane, such that adjacent
// lanes of the innermost dimension execute adjacent iterations.
//
// Example:
//
//   acc.compute_region launch(%w = %pw_x) {
//     scf.parallel (%i) = (%lb) to (%ub) step (%s) {
//       ...
//     } {acc.par_dims = #acc<par_dims[thread_x]>}
//   }
//
// becomes
//
//   acc.compute_region launch(%w = %pw_x) {
//     scf.parallel (%t) = (%c0) to (%w) step (%c1) {
//       %off = arith.muli %t, %s
//       %lb2 = arith.addi %lb, %off
//       %s2 = arith.muli %s, %w
//       scf.parallel (%i) = (%lb2) to (%ub) step (%s2) {
//         ...
//       } {acc.par_dims = #acc<par_dims[sequential]>}
//       scf.reduce
//     } {acc.par_dims = #acc<par_dims[thread_x]>}
//   }
//
// Transformations:
// ----------------
// 1. Dimension strips: Each dimension in acc.par_dims, innermost first, adds
//    an outer loop as shown above. With [block_x, thread_x] the thread_x strip
//    is nested inside the block_x strip, so consecutive iterations go to
//    consecutive threads of a block and then to the next block.
//
// 2. Chunking: A block_x loop with gang(static:N) or a thread_x loop with
//    vector(static:N), and no reductions, gets an additional sequential loop
//    of width N, so gangs or vector lanes receive chunks of N consecutive
//    iterations in round-robin order. A vector chunk size takes precedence.
//
// 3. Vector unrolling: A thread_x loop with vector(unroll:N) keeps its
//    schedule, and the loop of a lane is annotated to be unrolled by N.
//
// 4. Fully covered loops: A thread_x loop whose trip count equals the thread_x
//    width runs its body at most once per lane.
//
// 5. Reductions: An explicit reduction, written as acc.reduction_accumulate
//    after the loop, moves together with the ops that compute its operands
//    into the innermost strip after the sequential loop. Each lane then
//    accumulates its own partial result.
//
// Requirements:
// -------------
// 1. Each scf.parallel to partition has one induction variable (see
//    acc-loop-collapse) and a non-empty acc.par_dims. Other loops are reported
//    as not yet implemented and the pass fails.
//
// 2. The acc.compute_region has a single block, and its launch operands are
//    acc.par_width values that give the width of each dimension.
//
// 3. The pass uses the OpenACCSupport analysis for NYI (not yet implemented)
//    emission. Custom implementations can be registered via setImplementation()
//    to provide pipeline-specific handling.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/Analysis/OpenACCSupport.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCUtils.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/Dialect/OpenACC/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Debug.h"

namespace mlir {
namespace acc {
#define GEN_PASS_DEF_ACCPARTITIONKERNELLOOPS
#include "mlir/Dialect/OpenACC/Transforms/Passes.h.inc"
} // namespace acc
} // namespace mlir

#define DEBUG_TYPE "acc-partition-kernel-loops"

using namespace mlir;
using namespace mlir::acc;

namespace {
static Operation *getOnlyUser(Value value) {
  assert(value.hasOneUse() && "expected a single use");
  return *value.getUsers().begin();
}

/// See through compute-region block arguments, acc.par_width, and index casts
/// to the value that was passed into the region.
static Value resolveRoot(Value value) {
  while (value) {
    value = stripIndexCasts(value);
    if (auto blockArg = dyn_cast<BlockArgument>(value)) {
      Value operand = getACCOperandForBlockArg(blockArg);
      if (!operand)
        break;
      value = operand;
      continue;
    }
    if (auto parWidth = value.getDefiningOp<ParWidthOp>()) {
      value = parWidth.getLaunchArg();
      continue;
    }
    break;
  }
  return value;
}

/// A normalized vector loop whose trip count equals its thread_x width runs
/// the body once per lane.
static bool loopFullyCoveredByThreadDim(scf::ParallelOp loop,
                                        ComputeRegionOp computeRegion,
                                        ArrayRef<GPUParallelDimAttr> parDims) {
  if (parDims.size() != 1 || !parDims[0].isThreadX())
    return false;
  if (!isConstantIntValue(stripIndexCasts(loop.getLowerBound()[0]), 0) ||
      !isConstantIntValue(stripIndexCasts(loop.getStep()[0]), 1))
    return false;
  Value width = computeRegion.parDimToWidth(parDims[0]);
  return isEqualConstantIntOrValue(resolveRoot(loop.getUpperBound()[0]),
                                   resolveRoot(width));
}

/// Bounds of one induction variable. `ub` is exclusive.
struct LoopRange {
  Value lb;
  Value ub;
  Value step;
};

static LoopRange outerCoalescedStrip(IRRewriter &rewriter, Location loc,
                                     LoopRange orig, Value stripIV,
                                     Value stripWidth) {
  Value step =
      getValueOrCreateConstantIndexOp(rewriter, stripIV.getLoc(), orig.step);
  Value lb =
      getValueOrCreateConstantIndexOp(rewriter, stripIV.getLoc(), orig.lb);
  Value newStep = arith::MulIOp::create(rewriter, loc, step, stripWidth);
  Value bigStep = arith::MulIOp::create(rewriter, loc, stripIV, step);
  Value newLB = arith::AddIOp::create(rewriter, loc, lb, bigStep);
  return {newLB, orig.ub, newStep};
}

/// Annotate the loop a lane runs. With a factor, the loop is unrolled by it.
/// Without one, runtime unrolling is turned off: it emits a trip-count division
/// and a remainder loop in every thread, which only pays off when a lane runs
/// many iterations.
static void setLaneLoopUnroll(Operation *loop, int64_t factor = 0) {
  // An annotation already on the loop states an intent, so leave it alone.
  if (loop->getDiscardableAttr(LLVM::getLoopAnnotationAttrName()))
    return;
  MLIRContext *ctx = loop->getContext();
  IntegerAttr count;
  BoolAttr runtimeDisable;
  if (factor > 1)
    count = IntegerAttr::get(IntegerType::get(ctx, 32), factor);
  else
    runtimeDisable = BoolAttr::get(ctx, true);
  auto unroll = LLVM::LoopUnrollAttr::get(
      ctx, /*disable=*/{}, count, runtimeDisable, /*full=*/{}, {}, {}, {});
  auto annotation = LLVM::LoopAnnotationAttr::get(
      ctx, /*id=*/{}, /*disableNonforced=*/{}, /*vectorize=*/{},
      /*interleave=*/{}, /*unroll=*/unroll, /*unrollAndJam=*/{}, /*licm=*/{},
      /*distribute=*/{}, /*pipeline=*/{}, /*peeled=*/{}, /*unswitch=*/{},
      /*mustProgress=*/{}, /*isVectorized=*/{}, /*align=*/{}, /*startLoc=*/{},
      /*endLoc=*/{}, /*parallelAccesses=*/{});
  loop->setDiscardableAttr(LLVM::getLoopAnnotationAttrName(), annotation);
}

static bool hasThreadX(ArrayRef<GPUParallelDimAttr> parDims) {
  return llvm::any_of(parDims,
                      [](GPUParallelDimAttr dim) { return dim.isThreadX(); });
}

/// Chunk size of a vector(static:N) or gang(static:N) loop, or 1 when the loop
/// is not chunked. A missing, zero, negative, or unit chunk means 1. A chunk
/// is what one vector lane executes, so a vector size takes precedence.
static int64_t getStaticChunkSize(scf::ParallelOp loop,
                                  ArrayRef<GPUParallelDimAttr> parDims) {
  std::optional<int64_t> chunk;
  if (hasThreadX(parDims))
    chunk = getVectorChunkSize(loop);
  if ((!chunk || *chunk <= 1) &&
      llvm::any_of(parDims,
                   [](GPUParallelDimAttr dim) { return dim.isBlockX(); }))
    chunk = getChunkSize(loop);
  if (!chunk || *chunk <= 1)
    return 1;

  // Chunking is not yet combined with reductions.
  bool hasReduction = loop->getNumResults() > 0;
  loop.getBody()->walk([&](Operation *op) {
    if (isa<ReductionAccumulateOp, ReductionCombineOp, ReductionInitOp>(op))
      hasReduction = true;
  });
  // Explicit reductions are accumulated by ops that follow the loop, up to the
  // next op with a region. Do not look past that, so a sibling loop's
  // reduction does not disable chunking for this loop.
  for (auto it = std::next(Block::iterator(loop));
       it != loop->getBlock()->end(); ++it) {
    if (it->getNumRegions() > 0)
      break;
    if (isa<ReductionAccumulateOp>(*it)) {
      hasReduction = true;
      break;
    }
  }
  if (hasReduction) {
    LLVM_DEBUG(llvm::dbgs() << "chunk size ignored: loop has reductions\n");
    return 1;
  }
  return *chunk;
}

class ACCPartitionKernelLoops
    : public acc::impl::ACCPartitionKernelLoopsBase<ACCPartitionKernelLoops> {
  using ACCPartitionKernelLoopsBase<
      ACCPartitionKernelLoops>::ACCPartitionKernelLoopsBase;

  static LoopRange getLoopRange(scf::ParallelOp parOp, int ivIdx) {
    return {parOp.getLowerBound()[ivIdx], parOp.getUpperBound()[ivIdx],
            parOp.getStep()[ivIdx]};
  }

  static void setLoopRange(IRRewriter &rewriter, scf::ParallelOp parLoop,
                           int ivIdx, LoopRange range) {
    rewriter.modifyOpInPlace(parLoop, [&]() {
      parLoop.getLowerBoundMutable()[ivIdx].assign(
          getValueOrCreateConstantIndexOp(rewriter, parLoop->getLoc(),
                                          range.lb));
      parLoop.getUpperBoundMutable()[ivIdx].assign(
          getValueOrCreateConstantIndexOp(rewriter, parLoop->getLoc(),
                                          range.ub));
      parLoop.getStepMutable()[ivIdx].assign(getValueOrCreateConstantIndexOp(
          rewriter, parLoop->getLoc(), range.step));
    });
  }

  LogicalResult partitionParallelOp(IRRewriter &rewriter,
                                    OpenACCSupport &accSupport,
                                    ComputeRegionOp computeRegion,
                                    scf::ParallelOp parallelOp);

  void runOnOperation() override;
};

LogicalResult ACCPartitionKernelLoops::partitionParallelOp(
    IRRewriter &rewriter, OpenACCSupport &accSupport,
    ComputeRegionOp computeRegion, scf::ParallelOp parallelOp) {
  GPUParallelDimsAttr parDimsAttr = getParDimsAttr(parallelOp);
  LLVM_DEBUG(llvm::dbgs() << "partitionParallelOp: " << parallelOp << "\n"
                          << "parDimsAttr: " << parDimsAttr << "\n");

  if (parallelOp.getInductionVars().size() != 1) {
    accSupport.emitNYI(parallelOp.getLoc(),
                       "partition of an uncollapsed parallel loop");
    return failure();
  }
  if (!parDimsAttr || parDimsAttr.getArray().empty()) {
    accSupport.emitNYI(parallelOp.getLoc(),
                       "partition of a loop with no parallel dimension");
    return failure();
  }
  ArrayRef<GPUParallelDimAttr> parDims = parDimsAttr.getArray();

  Block *parentBlock = parallelOp->getBlock();
  Block::iterator blockIter = std::next(Block::iterator(parallelOp));

  GPUParallelDimAttr innerParDim = GPUParallelDimAttr::seqDim(&getContext());
  scf::ParallelOp seqLoop = parallelOp;
  LoopRange newLoopRange = getLoopRange(seqLoop, 0);

  bool loopTCEqualToBlockWidth =
      loopFullyCoveredByThreadDim(parallelOp, computeRegion, parDims);
  bool isStridedLoop = false;
  // Grid sized from this loop's trip count: at most one iteration per lane
  // unless the grid cap binds at runtime. The launch planner writes the
  // marker only in that case.
  bool gridCoversTripCount = hasGridCoversTripCountAttr(seqLoop);
  removeGridCoversTripCountAttr(seqLoop);

  Location loc = parallelOp.getLoc();

  // gang(static:N), vector(static:N): iterations are divided into chunks of N,
  // assigned to gangs or vector lanes round-robin. The chunk loop is the first
  // strip, so it has stride 1.
  int64_t chunkSize = getStaticChunkSize(seqLoop, parDims);
  if (chunkSize > 1) {
    rewriter.setInsertionPoint(parallelOp);
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value chunkWidth = arith::ConstantIndexOp::create(rewriter, loc, chunkSize);
    scf::ParallelOp chunkLoop =
        scf::ParallelOp::create(rewriter, loc, ValueRange{zero},
                                ValueRange{chunkWidth}, ValueRange{one});
    rewriter.moveOpBefore(parallelOp, chunkLoop.getBody(),
                          chunkLoop.getBody()->begin());

    rewriter.setInsertionPoint(seqLoop);
    newLoopRange =
        outerCoalescedStrip(rewriter, loc, newLoopRange,
                            chunkLoop.getInductionVars()[0], chunkWidth);

    auto seqAttr = GPUParallelDimsAttr::get(&getContext(), {innerParDim});
    setParDimsAttr(chunkLoop, seqAttr);
    updateParDimsAttr(seqLoop, seqAttr);

    parallelOp = chunkLoop;
    isStridedLoop = true;
    gridCoversTripCount = false;
  }

  for (GPUParallelDimAttr parDim : llvm::reverse(parDims)) {
    if (parDim.isSeq())
      continue;

    rewriter.setInsertionPoint(parallelOp);
    Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);

    if (parDim.isThreadX() || parDim.isThreadY()) {
      bool hasNestedAccumulate = false;
      parallelOp.getBody()->walk([&](Operation *op) {
        if (auto accumulate = dyn_cast<ReductionAccumulateOp>(op)) {
          for (GPUParallelDimAttr dim : accumulate.getParDims().getArray()) {
            if (dim.isThreadX() || dim.isThreadY())
              hasNestedAccumulate = true;
          }
        }
        if (isa<ReductionCombineOp, ReductionInitOp>(op)) {
          for (Operation *ancestor = op->getParentOp(); ancestor;
               ancestor = ancestor->getParentOp()) {
            if (auto par = dyn_cast<scf::ParallelOp>(ancestor)) {
              if (GPUParallelDimsAttr pd = getParDimsAttr(par)) {
                for (GPUParallelDimAttr dim : pd.getArray()) {
                  if (dim.isThreadX() || dim.isThreadY()) {
                    hasNestedAccumulate = true;
                    return WalkResult::interrupt();
                  }
                }
              }
              break;
            }
          }
        }
        return hasNestedAccumulate ? WalkResult::interrupt()
                                   : WalkResult::advance();
      });
      if (hasNestedAccumulate) {
        Value ub = parallelOp.getUpperBound()[0];
        Value lb = parallelOp.getLowerBound()[0];
        if (auto ubConst = ub.getDefiningOp<arith::ConstantIndexOp>()) {
          if (auto lbConst = lb.getDefiningOp<arith::ConstantIndexOp>()) {
            int64_t tripCount = ubConst.value() - lbConst.value();
            for (Value launchArg : computeRegion.getLaunchArgs()) {
              auto parWidth = launchArg.getDefiningOp<ParWidthOp>();
              if (!parWidth || parWidth.getParDim() != parDim)
                continue;
              // Leave an explicit width of 1, such as num_workers(1), alone.
              if (std::optional<int64_t> width =
                      getConstantIntValue(parWidth.getLaunchArg())) {
                if (*width == 1)
                  continue;
              }
              rewriter.setInsertionPoint(parWidth);
              Value clamped = arith::ConstantIndexOp::create(
                  rewriter, parWidth.getLoc(), tripCount);
              rewriter.modifyOpInPlace(parWidth, [&]() {
                parWidth.getLaunchArgMutable().assign(clamped);
              });
              rewriter.setInsertionPoint(parallelOp);
              break;
            }
          }
        }
      }
    }

    Value width = computeRegion.parDimToWidth(parDim);
    scf::ParallelOp outerStripLoop = scf::ParallelOp::create(
        rewriter, loc, ValueRange{zero}, ValueRange{width}, ValueRange{one});
    isStridedLoop = true;
    rewriter.moveOpBefore(parallelOp, outerStripLoop.getBody(),
                          outerStripLoop.getBody()->begin());

    rewriter.setInsertionPoint(seqLoop);
    newLoopRange =
        outerCoalescedStrip(rewriter, loc, newLoopRange,
                            outerStripLoop.getInductionVars()[0], width);

    if (seqLoop->getNumResults()) {
      for (Value result : parallelOp.getResults()) {
        if (result.use_empty())
          continue;
        rewriter.moveOpBefore(getOnlyUser(result), parallelOp->getBlock(),
                              std::prev(parallelOp->getBlock()->end()));
      }
    } else {
      // Move accumulate ops that are not linked through a loop result.
      // The trailing ops are those after the loop, up to the next op with a
      // region, in block order.
      SmallVector<Operation *> trailing;
      while (blockIter != parentBlock->end()) {
        if (blockIter->getNumRegions() > 0)
          break;
        trailing.push_back(&*blockIter);
        blockIter = std::next(blockIter);
      }
      llvm::SmallPtrSet<Operation *, 16> trailingSet(trailing.begin(),
                                                     trailing.end());

      // An accumulate may read its value and memref through ops that also sit
      // after the loop, such as a cast or a load of the memref. Those ops must
      // move with the accumulate, or the moved ops would use values defined
      // after the loop.
      llvm::SmallPtrSet<Operation *, 16> opsToMove;
      SmallVector<Operation *> worklist;
      for (Operation *op : trailing) {
        if (isa<ReductionAccumulateOp>(op)) {
          opsToMove.insert(op);
          worklist.push_back(op);
        }
      }
      while (!worklist.empty()) {
        Operation *op = worklist.pop_back_val();
        for (Value operand : op->getOperands()) {
          Operation *def = operand.getDefiningOp();
          if (def && trailingSet.contains(def) && opsToMove.insert(def).second)
            worklist.push_back(def);
        }
      }
      // A moved op must have no user left behind after the loop, since that
      // user would then be dominated by a value that moved into the loop.
      for (Operation *op : opsToMove) {
        if (isa<ReductionAccumulateOp>(op))
          continue;
        for (Operation *user : op->getUsers()) {
          if (!opsToMove.contains(user)) {
            accSupport.emitNYI(op->getLoc(),
                               "reduction: accumulate operand is also used "
                               "after the loop");
            return failure();
          }
        }
      }
      // Move in block order so each op lands after its operands.
      for (Operation *op : trailing) {
        if (opsToMove.contains(op))
          rewriter.moveOpBefore(op, parallelOp->getBlock(),
                                std::prev(parallelOp->getBlock()->end()));
      }
    }

    setParDimsAttr(outerStripLoop,
                   GPUParallelDimsAttr::get(&getContext(), {parDim}));
    updateParDimsAttr(parallelOp,
                      GPUParallelDimsAttr::get(&getContext(), {innerParDim}));
    innerParDim = parDim;
    parallelOp = outerStripLoop;
  }

  rewriter.setInsertionPoint(seqLoop);
  // A fully covered loop steps by its upper bound, so it runs at most once
  // per lane.
  if (loopTCEqualToBlockWidth)
    newLoopRange.step = newLoopRange.ub;
  setLoopRange(rewriter, seqLoop, 0, newLoopRange);

  if (isStridedLoop && !loopTCEqualToBlockWidth) {
    // vector(unroll:N): a lane runs N of its iterations in each pass.
    int64_t unroll = getVectorUnroll(seqLoop).value_or(1);
    if (unroll > 1 && hasThreadX(parDims))
      setLaneLoopUnroll(seqLoop, unroll);
    else if (gridCoversTripCount)
      setLaneLoopUnroll(seqLoop);
  }

  LLVM_DEBUG(llvm::dbgs() << "partitioned-loop: " << parallelOp);
  return success();
}

void ACCPartitionKernelLoops::runOnOperation() {
  OpenACCSupport &accSupport = getAnalysis<OpenACCSupport>();
  IRRewriter rewriter(&getContext());
  getOperation()->walk([&](ComputeRegionOp computeRegion) {
    if (computeRegion.getRegion().getBlocks().size() > 1) {
      accSupport.emitNYI(computeRegion.getLoc(),
                         "multiple blocks in acc.compute_region");
      signalPassFailure();
      return;
    }
    bool fromKernels =
        computeRegion.getOrigin() == KernelsOp::getOperationName();
    for (Block &block : computeRegion.getRegion()) {
      SmallVector<scf::ParallelOp> worklist;
      block.walk([&](Operation *op) {
        if (auto parallelOp = dyn_cast<scf::ParallelOp>(op)) {
          worklist.push_back(parallelOp);
          return WalkResult::skip();
        }
        // An acc.kernels region keeps walking into nested regions. An
        // acc.parallel region stops at the first region-bearing op. The walk
        // is post-order, so loops already visited inside that op stay in the
        // worklist.
        return fromKernels ? WalkResult::advance() : WalkResult::skip();
      });
      for (scf::ParallelOp parallelOp : worklist) {
        if (failed(partitionParallelOp(rewriter, accSupport, computeRegion,
                                       parallelOp)))
          signalPassFailure();
      }
    }
  });
}
} // namespace
