//===- ACCLoopTiling.cpp - Tile ACC Loops ---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass implements the OpenACC loop tiling transformation for acc.loop
// operations that have the tile clause (OpenACC 3.4 spec, section 2.9.8).
//
// Overview:
// ---------
// The tile clause specifies that the iterations of the associated loops should
// be divided into tiles (rectangular blocks). This pass transforms an acc.loop
// with a tile clause into a "tile group" loop (iterating over tiles) containing
// an "element group" loop (iterating within a tile). Each of them carries all
// the induction variables of the original loop.
//
// The tile clause lists its sizes innermost loop first, so the first size
// applies to the last induction variable. For example, tiling a 2-level loop
// nest with tile(T1, T2) produces:
//
//   // Before tiling:
//   acc.loop tile(T1, T2) control(%i, %j) = (lb1, lb2) to (ub1, ub2)
//       step (s1, s2)
//
//   // After tiling:
//   acc.loop control(%i, %j) = (lb1, lb2) to (ub1, ub2)
//       step (s1*T2, s2*T1) {                               // tile group
//     acc.loop control(%ii, %jj) = (%i, %j)
//         to (min(ub1, %i+s1*T2), min(ub2, %j+s2*T1))
//         step (s1, s2) {                                   // element group
//       // loop body using %ii, %jj
//     }
//   }
//
// The example element loop bounds above assume ascending steps. For an
// acc.loop with negative steps, a descending dimension would use
// max(ub, %i+s*T) instead.
//
// Gang/worker/vector attributes are distributed as follows:
// - gang: applied to tile loops
// - vector: applied to element loops
// - worker: removed from inner loops
//
// Unknown Tile Sizes:
// -------------------
// The OpenACC tile(*) syntax indicates an implementation-defined tile size.
// In the IR, this is represented as -1. The pass resolves these to the
// default tile size (configurable via pass option).
//
// Requirements:
// -------------
// 1. The pass uses the OpenACCSupport analysis for remark and NYI (not yet
//    implemented) emission. Custom implementations can be registered via
//    setImplementation() to provide pipeline-specific handling.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/OpenACC/Analysis/OpenACCSupport.h"
#include "mlir/Dialect/OpenACC/Extensions/AllExtensions.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsTiling.h"
#include "mlir/Dialect/OpenACC/Transforms/Passes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Debug.h"

namespace mlir {
namespace acc {
#define GEN_PASS_DEF_ACCLOOPTILING
#include "mlir/Dialect/OpenACC/Transforms/Passes.h.inc"
} // namespace acc
} // namespace mlir

#define DEBUG_TYPE "acc-loop-tile"

namespace {
using namespace mlir;

struct ACCLoopTilingImpl : public OpRewritePattern<acc::LoopOp> {
  ACCLoopTilingImpl(MLIRContext *context, int32_t defaultTileSize,
                    acc::OpenACCSupport &accSupport)
      : OpRewritePattern<acc::LoopOp>(context),
        defaultTileSize(defaultTileSize), accSupport(accSupport) {}

  // Check that tile size types are not narrower than IV types.
  // We only check when both types are IntegerType. For IndexType, the width
  // is target-dependent and the casting utility will handle it correctly.
  // The tile sizes are in clause order, so the last one belongs to the
  // outermost IV.
  LogicalResult checkTileSizeTypes(acc::LoopOp loop,
                                   ArrayRef<Value> tileSizes) const {
    auto ivTypes = loop.getBody().getArgumentTypes();
    for (auto [tileSize, ivType] :
         llvm::zip(llvm::reverse(tileSizes), ivTypes)) {
      Type tileType = tileSize.getType();

      // Skip unknown tile sizes (will be created with correct type)
      auto constVal = getConstantIntValue(tileSize);
      if (constVal && *constVal < 0)
        continue;

      // Only compare when both are integer types (not index)
      auto tileIntType = dyn_cast<IntegerType>(tileType);
      auto ivIntType = dyn_cast<IntegerType>(ivType);
      if (tileIntType && ivIntType) {
        if (tileIntType.getWidth() > ivIntType.getWidth()) {
          accSupport.emitNYI(loop.getLoc(),
                             "tile size type (i" +
                                 std::to_string(tileIntType.getWidth()) +
                                 ") is wider than loop IV type (i" +
                                 std::to_string(ivIntType.getWidth()) + ")");
          return failure();
        }
      }
    }
    return success();
  }

  void emitTilingRemarks(acc::LoopOp loop, ArrayRef<Value> tileSizes) const {
    // Emit remarks for loop tiling
    accSupport.emitRemark(
        loop,
        [&]() {
          auto getTileSizeStr = [&](Value v) -> std::string {
            std::string name = accSupport.getVariableName(v);
            // Use "*" for unknown tile sizes (represented as -1 or empty)
            if (name.empty() || name == "-1")
              return "*";
            return name;
          };
          SmallVector<std::string> tileStrs;
          for (Value v : tileSizes)
            tileStrs.push_back(getTileSizeStr(v));
          return "Tiling " + std::to_string(tileSizes.size()) +
                 "-level loop nest with tile(" + llvm::join(tileStrs, ",") +
                 ")";
        },
        DEBUG_TYPE);

    // Emit remarks for unknown tile sizes that will be resolved to default
    // TODO: Need to base the default tile size on some heuristics.
    for (Value tileSize : tileSizes) {
      std::optional<int64_t> val = getConstantIntValue(tileSize);
      if (val && *val < 0) {
        accSupport.emitRemark(
            loop,
            [&]() {
              return "Picking default tile size " +
                     std::to_string(defaultTileSize) +
                     " for unknown tile size '*'";
            },
            DEBUG_TYPE);
      }
    }
  }

  static void clearTileOperands(acc::LoopOp loop, PatternRewriter &rewriter) {
    rewriter.modifyOpInPlace(loop, [&]() {
      loop.getTileOperandsMutable().clear();
      loop.removeTileOperandsSegmentsAttr();
      loop.removeTileOperandsDeviceTypeAttr();
    });
  }

  // A reduction whose private storage was materialized outside of a loop
  // that uses it, together with the op that combines the storage back.
  struct OuterReduction {
    acc::ReductionInitOp init;
    Operation *combine; // acc.reduction_combine_region or acc.reduction_combine
  };

  static Value getCombineSource(Operation *op) {
    if (auto region = dyn_cast<acc::ReductionCombineRegionOp>(op))
      return region.getSrcVar();
    if (auto combine = dyn_cast<acc::ReductionCombineOp>(op))
      return combine.getSrcMemref();
    return nullptr;
  }

  // Returns the reductions materialized outside of `loop` whose storage the
  // loop uses, or failure if one of them is used outside of the loop by
  // anything but its combine.
  static FailureOr<SmallVector<OuterReduction>>
  collectOuterReductions(acc::LoopOp loop) {
    llvm::SmallSetVector<acc::ReductionInitOp, 4> inits;
    loop.getRegion().walk([&](Operation *op) {
      for (Value operand : op->getOperands())
        if (auto init = operand.getDefiningOp<acc::ReductionInitOp>())
          if (!loop->isAncestor(init))
            inits.insert(init);
    });
    SmallVector<OuterReduction> reductions;
    for (acc::ReductionInitOp init : inits) {
      Operation *combine = nullptr;
      for (Operation *user : init->getUsers())
        if (getCombineSource(user) == init.getResult() &&
            user->getBlock() == loop->getBlock())
          combine = user;
      if (!combine)
        return failure();
      for (Operation *user : init->getUsers())
        if (!loop->isAncestor(user) && !combine->isAncestor(user))
          return failure();
      reductions.push_back({init, combine});
    }
    return reductions;
  }

  // Drops the parallel dimensions of a reduction init or combine op so that
  // they are assigned for the loop the op now belongs to.
  static void clearParDims(Operation *op) {
    if (auto combine = dyn_cast<acc::ReductionCombineOp>(op))
      combine.removeParDimsAttr();
    else
      op->removeDiscardableAttr(acc::GPUParallelDimsAttr::name);
  }

  static acc::LoopOp getElementLoop(acc::LoopOp tileLoop) {
    auto loops = tileLoop.getBody().getOps<acc::LoopOp>();
    assert(llvm::hasSingleElement(loops) &&
           "expected a single element loop in the tile loop");
    return *loops.begin();
  }

  // Gives the element loop its own private copy of `outer`'s storage,
  // combined into the tile loop's copy after the element loop.
  static void addElementLoopReduction(OuterReduction outer,
                                      acc::LoopOp elementLoop,
                                      RewriterBase &rewriter) {
    Value outerStorage = outer.init.getResult();
    rewriter.setInsertionPoint(elementLoop);
    IRMapping initMapping;
    initMapping.map(outer.init.getVar(), outerStorage);
    auto innerInit = cast<acc::ReductionInitOp>(
        rewriter.clone(*outer.init.getOperation(), initMapping));
    clearParDims(innerInit);
    Value innerStorage = innerInit.getResult();
    rewriter.replaceUsesWithIf(outerStorage, innerStorage, [&](OpOperand &use) {
      return elementLoop->isAncestor(use.getOwner());
    });
    rewriter.setInsertionPointAfter(elementLoop);
    IRMapping combineMapping;
    combineMapping.map(outer.init.getVar(), outerStorage);
    combineMapping.map(outerStorage, innerStorage);
    Operation *innerCombine = rewriter.clone(*outer.combine, combineMapping);
    innerCombine->walk([](Operation *op) {
      if (isa<acc::ReductionCombineRegionOp, acc::ReductionCombineOp>(op))
        clearParDims(op);
    });
  }

  LogicalResult matchAndRewrite(acc::LoopOp origLoop,
                                PatternRewriter &rewriter) const override {

    if (origLoop.getTileValues().empty())
      return failure();

    // The iterations of an unstructured loop are implemented by the control
    // flow in its body, and it has no induction variables to tile. The tile
    // clause does not require tiling, so drop it and keep the loop as is.
    if (origLoop.getUnstructured()) {
      clearTileOperands(origLoop, rewriter);
      return success();
    }

    SmallVector<Value> tileSizes(origLoop.getTileValues().begin(),
                                 origLoop.getTileValues().end());

    // A tile clause and a collapse clause on the same loop are not supported:
    // they give conflicting descriptions of how many loops the construct
    // associates.
    if (origLoop.getCollapseAttr()) {
      accSupport.emitNYI(origLoop.getLoc(),
                         "a tile clause combined with a collapse clause on the "
                         "same loop");
      return failure();
    }

    // Sanity check tile size types
    if (failed(checkTileSizeTypes(origLoop, tileSizes)))
      return failure();

    FailureOr<SmallVector<OuterReduction>> reductions =
        collectOuterReductions(origLoop);
    if (failed(reductions)) {
      mlir::emitWarning(origLoop.getLoc())
          << "tile clause ignored: unsupported reduction on the tiled loop";
      clearTileOperands(origLoop, rewriter);
      return success();
    }

    // Emit remarks for loop tiling. This is emitted before the original loop
    // is modified. However, it assumes that tiling will not fail.
    emitTilingRemarks(origLoop, tileSizes);

    LLVM_DEBUG(llvm::dbgs() << "\nBefore tiling:\n" << *origLoop << "\n");

    clearTileOperands(origLoop, rewriter);

    // Tile the single fused loop in place: the tile iterations become one
    // multi-IV "tile group" loop wrapping one multi-IV "element group" loop.
    // The utility handles unknown tile sizes (*) by using `defaultTileSize`.
    acc::tileACCLoops(origLoop, tileSizes, defaultTileSize, rewriter);

    acc::LoopOp elementLoop = getElementLoop(origLoop);
    if (!elementLoop.hasSeq())
      for (const OuterReduction &reduction : *reductions)
        addElementLoopReduction(reduction, elementLoop, rewriter);

    LLVM_DEBUG(llvm::dbgs() << "\nAfter tiling:\n " << *origLoop << "\n");
    return success();
  }

private:
  int32_t defaultTileSize;
  acc::OpenACCSupport &accSupport;
};

class ACCLoopTiling : public acc::impl::ACCLoopTilingBase<ACCLoopTiling> {
public:
  using ACCLoopTilingBase<ACCLoopTiling>::ACCLoopTilingBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    ACCLoopTilingBase<ACCLoopTiling>::getDependentDialects(registry);
    acc::registerAllExtensions(registry);
  }

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *context = funcOp.getContext();
    acc::OpenACCSupport &accSupport = getAnalysis<acc::OpenACCSupport>();

    RewritePatternSet patterns(context);
    patterns.insert<ACCLoopTilingImpl>(context, defaultTileSize, accSupport);
    GreedyRewriteConfig grc;
    grc.setUseTopDownTraversal(true);
    grc.setMaxIterations(1);
    (void)applyPatternsGreedily(funcOp, std::move(patterns), grc);
  }
};
} // namespace
