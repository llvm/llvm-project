//===- OpenACCParallelPlanTest.cpp - Unit tests for parallel level planning
//===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/OpenACCParallelPlan.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/OpenACC/Extensions/AllExtensions.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCParallelNest.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::acc;

//===----------------------------------------------------------------------===//
// Test Fixture
//===----------------------------------------------------------------------===//

/// Fills the body of a compute region. The builder is positioned before the
/// region's yield. The block argument is the region's trip count, which is
/// unknown to the planner.
using RegionBody = llvm::function_ref<void(OpBuilder &, Location, Value)>;

class OpenACCParallelPlanTest : public ::testing::Test {
protected:
  OpenACCParallelPlanTest() : b(&context), loc(UnknownLoc::get(&context)) {
    DialectRegistry extensions;
    acc::registerAllExtensions(extensions);
    context.appendDialectRegistry(extensions);
    context.loadDialect<acc::OpenACCDialect, arith::ArithDialect,
                        func::FuncDialect, scf::SCFDialect, gpu::GPUDialect>();
  }

  GPUParallelDimAttr blockX() {
    return GPUParallelDimAttr::blockXDim(&context);
  }
  GPUParallelDimAttr blockY() {
    return GPUParallelDimAttr::blockDim(&context, 1);
  }
  GPUParallelDimAttr threadX() {
    return GPUParallelDimAttr::threadXDim(&context);
  }
  GPUParallelDimAttr seq() { return GPUParallelDimAttr::seqDim(&context); }

  GPUParallelDimsAttr dims(ArrayRef<GPUParallelDimAttr> list) {
    return GPUParallelDimsAttr::get(&context, list);
  }

  /// Builds a region whose sequential loop contains a parallel loop with a
  /// reduction result, so every block runs the reduction.
  ComputeRegionOp buildRedundantReductionRegion(ModuleOp module,
                                                ParMapping mapping) {
    return buildRegion(
        module, mapping, [&](OpBuilder &rb, Location l, Value n) {
          Value c0 = arith::ConstantIndexOp::create(rb, l, 0);
          Value c1 = arith::ConstantIndexOp::create(rb, l, 1);
          auto seqLoop = scf::ForOp::create(
              rb, l, c0, n, c1, ValueRange{},
              [](OpBuilder &bb, Location bl, Value, ValueRange) {
                scf::YieldOp::create(bb, bl);
              });
          rb.setInsertionPoint(seqLoop.getBody()->getTerminator());

          Value init = arith::ConstantIntOp::create(rb, l, rb.getI32Type(), 0);
          auto red =
              scf::ParallelOp::create(rb, l, ValueRange{c0}, ValueRange{n},
                                      ValueRange{c1}, ValueRange{init});
          OpBuilder rbb(&context);
          rbb.setInsertionPointToStart(red.getBody());
          auto reduce = scf::ReduceOp::create(rbb, l, ValueRange{init});
          Block &combine = reduce.getReductions()[0].emplaceBlock();
          combine.addArguments(ArrayRef<Type>{rb.getI32Type(), rb.getI32Type()},
                               ArrayRef<Location>{l, l});
          OpBuilder cb(&context);
          cb.setInsertionPointToStart(&combine);
          Value sum = arith::AddIOp::create(cb, l, combine.getArgument(0),
                                            combine.getArgument(1));
          scf::ReduceReturnOp::create(cb, l, sum);
        });
  }

  /// Builds an acc.compute_region at the end of \p module. The region takes its
  /// trip count as an input, so the planner sees an unknown bound.
  ComputeRegionOp buildRegion(ModuleOp module, ParMapping mapping,
                              RegionBody body) {
    IRRewriter rewriter(&context);
    rewriter.setInsertionPointToEnd(module.getBody());
    Value tripCount = arith::ConstantIndexOp::create(rewriter, loc, 1024);

    Region sourceRegion;
    Block *block = new Block();
    sourceRegion.push_back(block);
    BlockArgument nArg = block->addArgument(b.getIndexType(), loc);
    OpBuilder srcBuilder(&context);
    srcBuilder.setInsertionPointToStart(block);
    YieldOp::create(srcBuilder, loc);
    srcBuilder.setInsertionPoint(block->getTerminator());
    body(srcBuilder, loc, nArg);

    IRMapping irMapping;
    return buildComputeRegion(loc, ValueRange{}, ValueRange{tripCount},
                              ParallelOp::getOperationName(), mapping,
                              sourceRegion, rewriter, irMapping,
                              /*output=*/{}, /*kernelFuncName=*/{},
                              /*kernelModuleName=*/{}, /*stream=*/{},
                              ValueRange{nArg});
  }

  /// Opens an scf.parallel loop from \p rb to \p ub, with unit lower bound and
  /// step. The builder stays where it was.
  scf::ParallelOp openLoop(OpBuilder &rb, Location l, Value ub) {
    Value c0 = arith::ConstantIndexOp::create(rb, l, 0);
    Value c1 = arith::ConstantIndexOp::create(rb, l, 1);
    return scf::ParallelOp::create(rb, l, ValueRange{c0}, ValueRange{ub},
                                   ValueRange{c1});
  }

  /// The scf.parallel loops of \p region in pre-order: an outer loop comes
  /// before the loops nested in it, and sibling loops keep program order.
  static SmallVector<scf::ParallelOp> parallelLoops(Operation *root) {
    SmallVector<scf::ParallelOp> loops;
    root->walk<WalkOrder::PreOrder>(
        [&](scf::ParallelOp op) { loops.push_back(op); });
    return loops;
  }

  static ParallelPlan planFor(ComputeRegionOp region,
                              const ParallelPlanOptions &options) {
    ParallelNest nest(region.getOperation());
    return planDefaultParallelism(region, nest, options);
  }

  /// Options for an explicit mapping: a second block dimension is offered and
  /// nesting is checked by dimension order.
  static ParallelPlanOptions explicitOptions() {
    ParallelPlanOptions options;
    options.maxBlockDims = 2;
    options.useDimOrderNestingValidation = true;
    return options;
  }

  MLIRContext context;
  OpBuilder b;
  Location loc;
};

//===----------------------------------------------------------------------===//
// Level planning, prescriptive mapping
//===----------------------------------------------------------------------===//

// A single loop with an unknown trip count takes a block level and a thread
// level.
TEST_F(OpenACCParallelPlanTest, SingleLoopGetsBlockAndThread) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::prescriptive,
      [&](OpBuilder &rb, Location l, Value n) { openLoop(rb, l, n); });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 1u);

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX(), threadX()}));
}

// A loop whose trip count is below the small-trip-count threshold takes only
// a block level.
TEST_F(OpenACCParallelPlanTest, SmallTripCountSingleLoopGetsBlockOnly) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::prescriptive, [&](OpBuilder &rb, Location l, Value) {
        Value c8 = arith::ConstantIndexOp::create(rb, l, 8);
        openLoop(rb, l, c8);
      });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 1u);

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX()}));
}

// Two nested loops: the outer takes block_x and the inner takes thread_x.
TEST_F(OpenACCParallelPlanTest, TwoLoopNestOuterBlockInnerThread) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    openLoop(rb, l, n);
                  });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX()}));
  EXPECT_EQ(plan.getAttr(loops[1]), dims({threadX()}));
}

// Three nested loops with the default one block and one thread dimension: the
// middle loop has no level left and is sequential.
TEST_F(OpenACCParallelPlanTest, ThreeLoopNestMiddleSequential) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    scf::ParallelOp middle = openLoop(rb, l, n);
                    rb.setInsertionPoint(middle.getBody()->getTerminator());
                    openLoop(rb, l, n);
                  });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 3u);

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX()}));
  EXPECT_EQ(plan.getAttr(loops[1]), dims({seq()}));
  EXPECT_EQ(plan.getAttr(loops[2]), dims({threadX()}));
}

// An innermost loop with a small trip count is serialized; the outer loop
// keeps block_x and thread_x.
TEST_F(OpenACCParallelPlanTest, SmallTripCountInnerLoopSerialized) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    Value c8 = arith::ConstantIndexOp::create(rb, l, 8);
                    openLoop(rb, l, c8);
                  });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX(), threadX()}));
  EXPECT_EQ(plan.getAttr(loops[1]), dims({seq()}));
}

// A loop given a sequential level stays sequential, and the loop around it
// takes the levels the nest allows.
TEST_F(OpenACCParallelPlanTest, GivenSequentialLoopIsKept) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::prescriptive,
      [&](OpBuilder &rb, Location l, Value n) {
        scf::ParallelOp outer = openLoop(rb, l, n);
        rb.setInsertionPoint(outer.getBody()->getTerminator());
        scf::ParallelOp inner = openLoop(rb, l, n);
        setParDimsAttr(inner, GPUParallelDimsAttr::get(&context, {seq()}));
      });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX(), threadX()}));
  EXPECT_EQ(plan.getAttr(loops[1]), dims({seq()}));
}

// A block-redundant loop is never given a block level.
TEST_F(OpenACCParallelPlanTest, BlockRedundantLoopHasNoBlockLevel) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(*module, ParMapping::prescriptive,
                                       [&](OpBuilder &rb, Location l, Value n) {
                                         scf::ParallelOp loop =
                                             openLoop(rb, l, n);
                                         setGPUBlockRedundantAttr(loop);
                                       });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 1u);

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({threadX()}));
}

// An unmapped reduction nested in a sequential loop runs in every block, so
// the planner does not assign it a block level automatically.
TEST_F(OpenACCParallelPlanTest, RedundantReductionHasNoBlockLevel) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRedundantReductionRegion(*module, ParMapping::prescriptive);
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 1u);

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({threadX()}));
}

// A reduction nested in a sequential loop that already carries a block level
// (e.g. from an explicit `gang` clause) keeps that block level.
TEST_F(OpenACCParallelPlanTest, RedundantReductionKeepsExplicitBlockLevel) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRedundantReductionRegion(*module, ParMapping::prescriptive);
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 1u);
  setParDimsAttr(loops[0], dims({blockX(), threadX()}));

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX(), threadX()}));
}

// A vector routine called from a sibling loop caps only the loops that enclose
// the call. The outer loop, which encloses the call, takes block_x, and the
// parallel loop beside the call takes thread_x.
TEST_F(OpenACCParallelPlanTest, VectorRoutineCallCapsOnlyEnclosingLoops) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder mb(&context);
  mb.setInsertionPointToEnd(module->getBody());

  // acc.routine @vector_routine func(@vector_callee) vector
  ArrayAttr vectorAttr = ArrayAttr::get(
      &context,
      SmallVector<Attribute>{DeviceTypeAttr::get(&context, DeviceType::None)});
  RoutineOp::create(mb, loc, StringAttr::get(&context, "vector_routine"),
                    StringAttr(), SymbolRefAttr::get(&context, "vector_callee"),
                    /*bindIdName=*/ArrayAttr(), /*bindStrName=*/ArrayAttr(),
                    /*bindIdNameDeviceType=*/ArrayAttr(),
                    /*bindStrNameDeviceType=*/ArrayAttr(),
                    /*worker=*/ArrayAttr(), /*vector=*/vectorAttr,
                    /*seq=*/ArrayAttr(), /*nohost=*/UnitAttr(),
                    /*implicit=*/UnitAttr(), /*gang=*/ArrayAttr(),
                    /*gangDim=*/ArrayAttr(),
                    /*gangDimDeviceType=*/ArrayAttr());

  // func.func private @vector_callee()
  //     attributes {acc.routine_info = #acc.routine_info<[@vector_routine]>}
  auto callee = func::FuncOp::create(mb, loc, "vector_callee",
                                     FunctionType::get(&context, {}, {}));
  callee.setPrivate();
  callee->setAttr(
      getRoutineInfoAttrName(),
      RoutineInfoAttr::get(&context,
                           {SymbolRefAttr::get(&context, "vector_routine")}));

  ComputeRegionOp region = buildRegion(
      *module, ParMapping::prescriptive,
      [&](OpBuilder &rb, Location l, Value n) {
        scf::ParallelOp outer = openLoop(rb, l, n);
        rb.setInsertionPoint(outer.getBody()->getTerminator());
        openLoop(rb, l, n);
        Value c0 = arith::ConstantIndexOp::create(rb, l, 0);
        Value c1 = arith::ConstantIndexOp::create(rb, l, 1);
        // Call the routine from a sequential loop beside the inner loop.
        scf::ForOp::create(rb, l, c0, n, c1, ValueRange{},
                           [](OpBuilder &bb, Location bl, Value, ValueRange) {
                             func::CallOp::create(bb, bl, "vector_callee",
                                                  TypeRange{}, ValueRange{});
                             scf::YieldOp::create(bb, bl);
                           });
      });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);

  ParallelPlan plan = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX()}));
  EXPECT_EQ(plan.getAttr(loops[1]), dims({threadX()}));
}

//===----------------------------------------------------------------------===//
// Level planning, explicit mapping
//===----------------------------------------------------------------------===//

// Explicit mapping offers a second block dimension, so a 2D nest puts block_y
// on the outer loop.
TEST_F(OpenACCParallelPlanTest, ExplicitTwoDimGridNest) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::explicit_, [&](OpBuilder &rb, Location l, Value n) {
        scf::ParallelOp outer = openLoop(rb, l, n);
        rb.setInsertionPoint(outer.getBody()->getTerminator());
        openLoop(rb, l, n);
      });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);

  ParallelPlan plan = planFor(region, explicitOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockY()}));
  EXPECT_EQ(plan.getAttr(loops[1]), dims({blockX(), threadX()}));
}

// Explicit mapping skips the small-trip-count rule.
TEST_F(OpenACCParallelPlanTest, ExplicitSkipsSmallTripCountRule) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::explicit_, [&](OpBuilder &rb, Location l, Value) {
        Value c8 = arith::ConstantIndexOp::create(rb, l, 8);
        openLoop(rb, l, c8);
      });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 1u);

  ParallelPlan plan = planFor(region, explicitOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX(), threadX()}));
}

// Under explicit mapping a level already stated on a loop is kept as given and
// not augmented with another dimension.
TEST_F(OpenACCParallelPlanTest, ExplicitFreezesGivenLevel) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::explicit_, [&](OpBuilder &rb, Location l, Value n) {
        scf::ParallelOp loop = openLoop(rb, l, n);
        setParDimsAttr(loop, GPUParallelDimsAttr::get(&context, {blockX()}));
      });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 1u);

  ParallelPlan plan = planFor(region, explicitOptions());
  EXPECT_EQ(plan.getAttr(loops[0]), dims({blockX()}));
}

//===----------------------------------------------------------------------===//
// Planner hooks
//===----------------------------------------------------------------------===//

// onBranchStart returning true discards the levels a branch came in with: the
// outer loop's thread_x is replanned instead of kept.
TEST_F(OpenACCParallelPlanTest, BranchStartHookForcesFlexibleAssignment) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::prescriptive,
      [&](OpBuilder &rb, Location l, Value n) {
        scf::ParallelOp outer = openLoop(rb, l, n);
        setParDimsAttr(outer, GPUParallelDimsAttr::get(&context, {threadX()}));
        rb.setInsertionPoint(outer.getBody()->getTerminator());
        openLoop(rb, l, n);
      });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);

  ParallelPlan unhooked = planFor(region, ParallelPlanOptions());
  EXPECT_FALSE(unhooked.isFlexiblyAssigned(loops[0]));

  ParallelPlanOptions options;
  options.hooks.onBranchStart = [](ArrayRef<const ParallelNest::Loop *>) {
    return true;
  };
  ParallelPlan hooked = planFor(region, options);
  EXPECT_TRUE(hooked.isFlexiblyAssigned(loops[0]));
  EXPECT_EQ(hooked.getAttr(loops[0]), dims({blockX()}));
  EXPECT_EQ(hooked.getAttr(loops[1]), dims({threadX()}));
}

// replaceBranchAssignment can assign a whole branch: here the inner loop goes
// to thread_x and the outer loop to block_x.
TEST_F(OpenACCParallelPlanTest, ReplaceBranchAssignmentHookAssignsBranch) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    openLoop(rb, l, n);
                  });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);

  GPUParallelDimAttr thread = threadX();
  GPUParallelDimAttr block = blockX();
  ParallelPlanOptions options;
  options.hooks.replaceBranchAssignment =
      [thread, block](ArrayRef<const ParallelNest::Loop *>,
                      MutableArrayRef<SmallVector<GPUParallelDimAttr>> levels) {
        // levels[0] is the innermost loop of the branch.
        levels[0] = SmallVector<GPUParallelDimAttr>{thread};
        levels[1] = SmallVector<GPUParallelDimAttr>{block};
        return true;
      };
  ParallelPlan plan = planFor(region, options);
  EXPECT_EQ(plan.getAttr(loops[0]), dims({block}));
  EXPECT_EQ(plan.getAttr(loops[1]), dims({thread}));
}

// A replaceBranchAssignment hook that returns false leaves the default
// assignment in place.
TEST_F(OpenACCParallelPlanTest, ReplaceBranchAssignmentHookDeclines) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    openLoop(rb, l, n);
                  });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);

  ParallelPlanOptions options;
  options.hooks.replaceBranchAssignment =
      [](ArrayRef<const ParallelNest::Loop *>,
         MutableArrayRef<SmallVector<GPUParallelDimAttr>>) { return false; };
  ParallelPlan declined = planFor(region, options);
  ParallelPlan unhooked = planFor(region, ParallelPlanOptions());
  EXPECT_EQ(declined.getAttr(loops[0]), unhooked.getAttr(loops[0]));
  EXPECT_EQ(declined.getAttr(loops[1]), unhooked.getAttr(loops[1]));
}

// A dimension listed in ignoredDims is planned as if the loop came in without
// it: an outer loop whose thread_x is ignored gets the same plan as a nest
// whose outer loop carries no level.
TEST_F(OpenACCParallelPlanTest, IgnoredDimsPlannedAsAbsent) {
  OwningOpRef<ModuleOp> absentModule = ModuleOp::create(loc);
  ComputeRegionOp absentRegion =
      buildRegion(*absentModule, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    openLoop(rb, l, n);
                  });
  OwningOpRef<ModuleOp> givenModule = ModuleOp::create(loc);
  ComputeRegionOp givenRegion = buildRegion(
      *givenModule, ParMapping::prescriptive,
      [&](OpBuilder &rb, Location l, Value n) {
        scf::ParallelOp outer = openLoop(rb, l, n);
        setParDimsAttr(outer, GPUParallelDimsAttr::get(&context, {threadX()}));
        rb.setInsertionPoint(outer.getBody()->getTerminator());
        openLoop(rb, l, n);
      });
  auto absentLoops = parallelLoops(absentRegion);
  auto givenLoops = parallelLoops(givenRegion);
  ASSERT_EQ(absentLoops.size(), 2u);
  ASSERT_EQ(givenLoops.size(), 2u);

  ParallelPlan expected = planFor(absentRegion, ParallelPlanOptions());

  ParallelPlanOptions options;
  options.ignoredDims[givenLoops[0].getOperation()] =
      SmallVector<GPUParallelDimAttr>{threadX()};
  ParallelPlan actual = planFor(givenRegion, options);
  EXPECT_EQ(actual.getAttr(givenLoops[0]), expected.getAttr(absentLoops[0]));
  EXPECT_EQ(actual.getAttr(givenLoops[1]), expected.getAttr(absentLoops[1]));
}

//===----------------------------------------------------------------------===//
// Nest structure
//===----------------------------------------------------------------------===//

// Two sibling inner loops under one outer loop: the nest records the depth,
// parent and children of each loop, and one branch per leaf.
TEST_F(OpenACCParallelPlanTest, NestRecordsSiblingsAndBranches) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    scf::ParallelOp first = openLoop(rb, l, n);
                    rb.setInsertionPointAfter(first);
                    openLoop(rb, l, n);
                  });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 3u);

  ParallelNest nest(region.getOperation());
  EXPECT_EQ(nest.getLoops().size(), 3u);

  const ParallelNest::Loop *outer = nest.getLoop(loops[0]);
  const ParallelNest::Loop *a = nest.getLoop(loops[1]);
  const ParallelNest::Loop *bLoop = nest.getLoop(loops[2]);
  ASSERT_TRUE(outer);
  ASSERT_TRUE(a);
  ASSERT_TRUE(bLoop);

  EXPECT_TRUE(outer->isOutermost());
  EXPECT_FALSE(outer->isInnermost());
  EXPECT_EQ(outer->getDepth(), 1u);
  EXPECT_EQ(a->getDepth(), 2u);
  EXPECT_EQ(bLoop->getDepth(), 2u);
  EXPECT_TRUE(a->isInnermost());
  EXPECT_TRUE(bLoop->isInnermost());
  EXPECT_EQ(outer->getChildrenIndices().size(), 2u);
  EXPECT_EQ(nest.getLoop(a->getParentIndex())->getOp(), loops[0]);
  EXPECT_EQ(nest.getLoop(bLoop->getParentIndex())->getOp(), loops[0]);

  SmallVector<SmallVector<const ParallelNest::Loop *>> branches;
  nest.collectBranches(outer, branches);
  ASSERT_EQ(branches.size(), 2u);
  // Each branch runs from its leaf up to the outer loop.
  EXPECT_EQ(branches[0].front()->getOp(), loops[1]);
  EXPECT_EQ(branches[0].back()->getOp(), loops[0]);
  EXPECT_EQ(branches[1].front()->getOp(), loops[2]);
  EXPECT_EQ(branches[1].back()->getOp(), loops[0]);
}

//===----------------------------------------------------------------------===//
// Plan verification
//===----------------------------------------------------------------------===//

// A plan from the default planner nests correctly under its own check.
TEST_F(OpenACCParallelPlanTest, DefaultPlanVerifies) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    scf::ParallelOp middle = openLoop(rb, l, n);
                    rb.setInsertionPoint(middle.getBody()->getTerminator());
                    openLoop(rb, l, n);
                  });
  ParallelNest nest(region.getOperation());
  ParallelPlanOptions options;
  ParallelPlan plan = planDefaultParallelism(region, nest, options);
  EXPECT_TRUE(succeeded(verifyParallelPlan(nest, plan, options)));
}

// The default check rejects two nested loops that share a level.
TEST_F(OpenACCParallelPlanTest, VerifyRejectsSameLevelNesting) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    openLoop(rb, l, n);
                  });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);
  ParallelNest nest(region.getOperation());

  ParallelPlan plan;
  plan.assign(loops[0], {threadX()});
  plan.assign(loops[1], {threadX()});
  EXPECT_TRUE(failed(verifyParallelPlan(nest, plan, ParallelPlanOptions())));
}

// The default check rejects an inner loop whose level is outside the outer
// loop's: block_x inside thread_x.
TEST_F(OpenACCParallelPlanTest, VerifyRejectsInvertedNesting) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive,
                  [&](OpBuilder &rb, Location l, Value n) {
                    scf::ParallelOp outer = openLoop(rb, l, n);
                    rb.setInsertionPoint(outer.getBody()->getTerminator());
                    openLoop(rb, l, n);
                  });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);
  ParallelNest nest(region.getOperation());

  ParallelPlan plan;
  plan.assign(loops[0], {threadX()});
  plan.assign(loops[1], {blockX()});
  EXPECT_TRUE(failed(verifyParallelPlan(nest, plan, ParallelPlanOptions())));
}

// Dimension-order validation accepts block_y outside block_x and thread_x,
// the layout the explicit planner produces.
TEST_F(OpenACCParallelPlanTest, DimOrderValidationAcceptsExplicitLayout) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::explicit_, [&](OpBuilder &rb, Location l, Value n) {
        scf::ParallelOp outer = openLoop(rb, l, n);
        rb.setInsertionPoint(outer.getBody()->getTerminator());
        openLoop(rb, l, n);
      });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);
  ParallelNest nest(region.getOperation());

  ParallelPlan plan;
  plan.assign(loops[0], {blockY()});
  plan.assign(loops[1], {blockX(), threadX()});
  EXPECT_TRUE(succeeded(verifyParallelPlan(nest, plan, explicitOptions())));
}

// Dimension-order validation rejects two loops that both take block_x.
TEST_F(OpenACCParallelPlanTest, DimOrderValidationRejectsSameBlockDim) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::explicit_, [&](OpBuilder &rb, Location l, Value n) {
        scf::ParallelOp outer = openLoop(rb, l, n);
        rb.setInsertionPoint(outer.getBody()->getTerminator());
        openLoop(rb, l, n);
      });
  auto loops = parallelLoops(region);
  ASSERT_EQ(loops.size(), 2u);
  ParallelNest nest(region.getOperation());

  ParallelPlan plan;
  plan.assign(loops[0], {blockX()});
  plan.assign(loops[1], {blockX()});
  EXPECT_TRUE(failed(verifyParallelPlan(nest, plan, explicitOptions())));
}
