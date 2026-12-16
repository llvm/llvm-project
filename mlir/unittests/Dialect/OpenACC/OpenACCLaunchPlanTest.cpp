//===- OpenACCLaunchPlanTest.cpp - Unit tests for launch width planning ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/OpenACCLaunchPlan.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/Extensions/AllExtensions.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::acc;

namespace {
/// Builds the body of a region from the region's own copy of its input.
using BodyFn = llvm::function_ref<void(OpBuilder &, Location, BlockArgument)>;

class OpenACCLaunchPlanTest : public ::testing::Test {
protected:
  OpenACCLaunchPlanTest() : b(&context), loc(UnknownLoc::get(&context)) {
    DialectRegistry extensions;
    acc::registerAllExtensions(extensions);
    context.appendDialectRegistry(extensions);
    context.loadDialect<acc::OpenACCDialect, arith::ArithDialect,
                        func::FuncDialect, memref::MemRefDialect,
                        scf::SCFDialect, gpu::GPUDialect>();
  }

  GPUParallelDimAttr blockX() {
    return GPUParallelDimAttr::blockXDim(&context);
  }
  GPUParallelDimAttr threadX() {
    return GPUParallelDimAttr::threadXDim(&context);
  }
  GPUParallelDimAttr threadY() {
    return GPUParallelDimAttr::threadYDim(&context);
  }

  /// Builds an index constant at the end of \p module.
  Value moduleIndex(ModuleOp module, int64_t value) {
    IRRewriter rewriter(&context);
    rewriter.setInsertionPointToEnd(module.getBody());
    return arith::ConstantIndexOp::create(rewriter, loc, value);
  }

  /// Builds a launch operand that sets \p dim to \p width. It is placed at the
  /// end of \p module, ahead of the region that uses it.
  Value launchArg(ModuleOp module, int64_t width, GPUParallelDimAttr dim) {
    IRRewriter rewriter(&context);
    rewriter.setInsertionPointToEnd(module.getBody());
    Value widthVal = arith::ConstantIndexOp::create(rewriter, loc, width);
    return ParWidthOp::create(rewriter, loc, widthVal, dim).getResult();
  }

  /// Opens an scf.parallel loop from 0 to \p ub with unit step.
  scf::ParallelOp openLoop(OpBuilder &rb, Location l, Value ub) {
    Value c0 = arith::ConstantIndexOp::create(rb, l, 0);
    Value c1 = arith::ConstantIndexOp::create(rb, l, 1);
    return scf::ParallelOp::create(rb, l, ValueRange{c0}, ValueRange{ub},
                                   ValueRange{c1});
  }

  /// Opens an scf.parallel loop from 0 to \p ub tagged with \p dims.
  scf::ParallelOp addLoop(OpBuilder &rb, Location l, Value ub,
                          ArrayRef<GPUParallelDimAttr> dims) {
    scf::ParallelOp loop = openLoop(rb, l, ub);
    setParDimsAttr(loop, GPUParallelDimsAttr::get(&context, dims));
    return loop;
  }

  /// Builds an acc.compute_region at the end of \p module over \p inputs. The
  /// body is built by \p body from the region's own copies of \p inputs. The
  /// region takes \p launchArgs.
  ComputeRegionOp buildRegion(
      ModuleOp module, ParMapping mapping, ValueRange launchArgs,
      ValueRange inputs,
      llvm::function_ref<void(OpBuilder &, Location, ValueRange)> body) {
    IRRewriter rewriter(&context);
    rewriter.setInsertionPointToEnd(module.getBody());

    Region sourceRegion;
    Block *block = new Block();
    sourceRegion.push_back(block);
    SmallVector<Value> args;
    args.reserve(inputs.size());
    for (Value input : inputs)
      args.push_back(block->addArgument(input.getType(), loc));
    OpBuilder srcBuilder(&context);
    srcBuilder.setInsertionPointToStart(block);
    YieldOp::create(srcBuilder, loc);
    srcBuilder.setInsertionPoint(block->getTerminator());
    body(srcBuilder, loc, args);

    IRMapping irMapping;
    return buildComputeRegion(loc, launchArgs, inputs,
                              ParallelOp::getOperationName(), mapping,
                              sourceRegion, rewriter, irMapping,
                              /*output=*/{}, /*kernelFuncName=*/{},
                              /*kernelModuleName=*/{}, /*stream=*/{}, args);
  }

  /// Builds an acc.compute_region at the end of \p module over \p input. The
  /// body is built by \p body from the region's copy of \p input. The region
  /// takes \p launchArgs.
  ComputeRegionOp buildRegion(ModuleOp module, ParMapping mapping,
                              ValueRange launchArgs, Value input, BodyFn body) {
    return buildRegion(module, mapping, launchArgs, ValueRange{input},
                       [&](OpBuilder &rb, Location l, ValueRange args) {
                         body(rb, l, cast<BlockArgument>(args[0]));
                       });
  }

  /// A region whose single loop is over a trip count of 1024 and carries
  /// \p loopDims.
  ComputeRegionOp loopRegion(ModuleOp module, ParMapping mapping,
                             ValueRange launchArgs,
                             ArrayRef<GPUParallelDimAttr> loopDims) {
    Value tripCount = moduleIndex(module, 1024);
    return buildRegion(module, mapping, launchArgs, tripCount,
                       [&](OpBuilder &rb, Location l, BlockArgument n) {
                         addLoop(rb, l, n, loopDims);
                       });
  }

  /// A region whose single loop, tagged with \p loopDims, runs to a bound read
  /// from memory inside the region. The host cannot compute that bound without
  /// a hoist.
  ComputeRegionOp memoryBoundRegion(ModuleOp module, ValueRange launchArgs,
                                    ArrayRef<GPUParallelDimAttr> loopDims) {
    IRRewriter rewriter(&context);
    rewriter.setInsertionPointToEnd(module.getBody());
    Value cell = memref::AllocaOp::create(
        rewriter, loc, MemRefType::get(ArrayRef<int64_t>(), b.getIndexType()));
    return buildRegion(module, ParMapping::prescriptive, launchArgs, cell,
                       [&](OpBuilder &rb, Location l, BlockArgument cellArg) {
                         Value bound = memref::LoadOp::create(rb, l, cellArg,
                                                              ValueRange{});
                         addLoop(rb, l, bound, loopDims);
                       });
  }

  /// Adds an acc routine that is called with vector parallelism, and the
  /// function that calls it, to \p module.
  void addVectorRoutine(ModuleOp module) {
    OpBuilder mb(&context);
    mb.setInsertionPointToEnd(module.getBody());
    ArrayAttr vectorAttr =
        ArrayAttr::get(&context, SmallVector<Attribute>{DeviceTypeAttr::get(
                                     &context, DeviceType::None)});
    RoutineOp::create(mb, loc, StringAttr::get(&context, "vector_routine"),
                      StringAttr(),
                      SymbolRefAttr::get(&context, "vector_callee"),
                      /*bindIdName=*/ArrayAttr(), /*bindStrName=*/ArrayAttr(),
                      /*bindIdNameDeviceType=*/ArrayAttr(),
                      /*bindStrNameDeviceType=*/ArrayAttr(),
                      /*worker=*/ArrayAttr(), /*vector=*/vectorAttr,
                      /*seq=*/ArrayAttr(), /*nohost=*/UnitAttr(),
                      /*implicit=*/UnitAttr(), /*gang=*/ArrayAttr(),
                      /*gangDim=*/ArrayAttr(),
                      /*gangDimDeviceType=*/ArrayAttr());

    auto callee = func::FuncOp::create(mb, loc, "vector_callee",
                                       FunctionType::get(&context, {}, {}));
    callee.setPrivate();
    callee->setAttr(
        getRoutineInfoAttrName(),
        RoutineInfoAttr::get(&context,
                             {SymbolRefAttr::get(&context, "vector_routine")}));
  }

  /// A region that calls the vector routine and has no loop.
  ComputeRegionOp routineRegion(ModuleOp module, ValueRange launchArgs) {
    addVectorRoutine(module);
    Value unused = moduleIndex(module, 1024);
    return buildRegion(module, ParMapping::prescriptive, launchArgs, unused,
                       [&](OpBuilder &rb, Location l, BlockArgument) {
                         func::CallOp::create(rb, l, "vector_callee",
                                              TypeRange{}, ValueRange{});
                       });
  }

  LaunchPlan planFor(ComputeRegionOp region,
                     ArrayRef<GPUParallelDimAttr> withheld = {},
                     const LaunchPlanOptions &options = LaunchPlanOptions{},
                     HostValueHoistFn hoist = {}, LaunchSeedFn seed = {}) {
    IRRewriter rewriter(&context);
    return planDefaultLaunch(region, rewriter, options, withheld, hoist, seed);
  }

  /// The constant value of \p v, or -1 when \p v is null or not a constant.
  static int64_t constOrNeg(Value v) {
    if (!v)
      return -1;
    return getConstantIntValue(v).value_or(-1);
  }

  MLIRContext context;
  OpBuilder b;
  Location loc;
};

//===----------------------------------------------------------------------===//
// Launch operands and extra dims
//===----------------------------------------------------------------------===//

// A loop dim with no launch operand is an extra dim, and it takes the default
// one-dimensional thread width.
TEST_F(OpenACCLaunchPlanTest, UnsizedParDimIsExtraAndGetsDefault) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      loopRegion(*module, ParMapping::prescriptive, {}, {threadX()});
  LaunchPlan plan = planFor(region);

  EXPECT_EQ(plan.collectedParDims.size(), 1u);
  EXPECT_EQ(plan.extraParDims.size(), 1u);
  EXPECT_EQ(constOrNeg(plan.threadWidths[0]), 128);
}

// A loop dim that has a launch operand is not extra, and keeps its width.
TEST_F(OpenACCLaunchPlanTest, GivenParDimIsNotExtra) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value given = launchArg(*module, 32, threadX());
  ComputeRegionOp region = loopRegion(*module, ParMapping::prescriptive,
                                      ValueRange{given}, {threadX()});
  LaunchPlan plan = planFor(region);

  EXPECT_EQ(plan.collectedParDims.size(), 1u);
  EXPECT_TRUE(plan.extraParDims.empty());
  EXPECT_EQ(constOrNeg(plan.threadWidths[0]), 32);
}

// A width the seed sets is taken as given: the thread-x width is derived from
// it, not from the default.
TEST_F(OpenACCLaunchPlanTest, SeededWidthCountsAsGiven) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      loopRegion(*module, ParMapping::prescriptive, {}, {threadX()});
  IRRewriter seedRewriter(&context);
  seedRewriter.setInsertionPoint(region);
  auto seed = [&](LaunchPlan &plan) {
    plan.threadWidths[1] = arith::ConstantIndexOp::create(seedRewriter, loc, 8);
  };
  LaunchPlan plan = planFor(region, {}, LaunchPlanOptions{}, {}, seed);

  EXPECT_EQ(constOrNeg(plan.threadWidths[1]), 8);
  EXPECT_EQ(constOrNeg(plan.threadWidths[0]), 16);
}

//===----------------------------------------------------------------------===//
// Thread widths and options
//===----------------------------------------------------------------------===//

// Two unsized thread dims take the default two-dimensional widths.
TEST_F(OpenACCLaunchPlanTest, UnsizedTwoDimDefaults) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      loopRegion(*module, ParMapping::prescriptive, {}, {threadX(), threadY()});
  LaunchPlan plan = planFor(region);

  EXPECT_EQ(constOrNeg(plan.threadWidths[0]), 32);
  EXPECT_EQ(constOrNeg(plan.threadWidths[1]), 4);
}

// A given thread-y width derives thread x from the block size.
TEST_F(OpenACCLaunchPlanTest, GivenThreadYDerivesThreadX) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value givenY = launchArg(*module, 4, threadY());
  ComputeRegionOp region =
      loopRegion(*module, ParMapping::prescriptive, ValueRange{givenY},
                 {threadX(), threadY()});
  LaunchPlan plan = planFor(region);

  EXPECT_EQ(constOrNeg(plan.threadWidths[1]), 4);
  EXPECT_EQ(constOrNeg(plan.threadWidths[0]), 32);
}

// With serialized unsized dims, a dim the loops leave unsized runs one wide.
TEST_F(OpenACCLaunchPlanTest, SerializeUnsizedDimsPinsToOne) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  ComputeRegionOp region =
      loopRegion(*module, ParMapping::prescriptive, {}, {threadX()});
  LaunchPlanOptions options;
  options.serializeUnsizedDims = true;
  LaunchPlan plan = planFor(region, {}, options);

  EXPECT_EQ(constOrNeg(plan.threadWidths[0]), 1);
}

//===----------------------------------------------------------------------===//
// Grid and trip counts
//===----------------------------------------------------------------------===//

// A block loop with a constant trip count sizes the grid to the trip count
// over the block, and the grid then covers the loop.
TEST_F(OpenACCLaunchPlanTest, ConstantTripCountSizesGridAndCovers) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value given = launchArg(*module, 32, threadX());
  ComputeRegionOp region = loopRegion(*module, ParMapping::prescriptive,
                                      ValueRange{given}, {blockX(), threadX()});
  LaunchPlan plan = planFor(region);

  EXPECT_EQ(constOrNeg(plan.blockWidths[0]), 32);
  EXPECT_EQ(plan.gridCoversTripCountLoops.size(), 1u);
}

// A preferred cap on the grid holds the grid below the trip count, so the
// grid no longer covers the loop.
TEST_F(OpenACCLaunchPlanTest, PreferredMaxBlocksCapsGrid) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value given = launchArg(*module, 32, threadX());
  ComputeRegionOp region = loopRegion(*module, ParMapping::prescriptive,
                                      ValueRange{given}, {blockX(), threadX()});
  LaunchPlanOptions options;
  options.preferredMaxBlocksX = 8;
  LaunchPlan plan = planFor(region, {}, options);

  EXPECT_EQ(constOrNeg(plan.blockWidths[0]), 8);
  EXPECT_TRUE(plan.gridCoversTripCountLoops.empty());
}

// A trip count the host cannot compute sizes the grid to the default width.
TEST_F(OpenACCLaunchPlanTest, UnknownTripCountUsesDefaultGrid) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value given = launchArg(*module, 32, threadX());
  ComputeRegionOp region =
      memoryBoundRegion(*module, ValueRange{given}, {blockX(), threadX()});
  LaunchPlan plan = planFor(region);

  EXPECT_EQ(constOrNeg(plan.blockWidths[0]), 1000);
  EXPECT_TRUE(plan.gridCoversTripCountLoops.empty());
}

// A host hoist supplies the host value of the trip count, so the grid is sized
// from it.
TEST_F(OpenACCLaunchPlanTest, HostHoistSuppliesTripCount) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value given = launchArg(*module, 32, threadX());
  ComputeRegionOp region =
      memoryBoundRegion(*module, ValueRange{given}, {blockX(), threadX()});
  auto hoist = [&](RewriterBase &rw, ComputeRegionOp, Value bound,
                   DenseMap<Value, Value> &hostValues) {
    hostValues[bound] = arith::ConstantIndexOp::create(rw, loc, 64);
  };
  LaunchPlan plan = planFor(region, {}, LaunchPlanOptions{}, hoist);

  EXPECT_EQ(constOrNeg(plan.blockWidths[0]), 2);
  EXPECT_EQ(plan.gridCoversTripCountLoops.size(), 1u);
}

//===----------------------------------------------------------------------===//
// Routine calls
//===----------------------------------------------------------------------===//

// A vector routine sets thread x to its default, replacing the given width,
// which is reported.
TEST_F(OpenACCLaunchPlanTest, VectorRoutineOverridesGivenThreadX) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value given = launchArg(*module, 64, threadX());
  ComputeRegionOp region = routineRegion(*module, ValueRange{given});
  LaunchPlan plan = planFor(region);

  EXPECT_EQ(constOrNeg(plan.threadWidths[0]), 32);
  ASSERT_EQ(plan.adjustedThreadWidths.size(), 1u);
  const auto &[dim, adjustment] = plan.adjustedThreadWidths[0];
  EXPECT_TRUE(dim == threadX());
  EXPECT_EQ(adjustment.first, 32);
  EXPECT_EQ(constOrNeg(adjustment.second), 64);
}

// Without the override, a given thread-x width survives the vector routine.
TEST_F(OpenACCLaunchPlanTest, VectorRoutineKeepsGivenThreadXWithoutOverride) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value given = launchArg(*module, 64, threadX());
  ComputeRegionOp region = routineRegion(*module, ValueRange{given});
  LaunchPlanOptions options;
  options.overrideRoutineThreadX = false;
  LaunchPlan plan = planFor(region, {}, options);

  EXPECT_EQ(constOrNeg(plan.threadWidths[0]), 64);
  EXPECT_TRUE(plan.adjustedThreadWidths.empty());
}

//===----------------------------------------------------------------------===//
// Block reductions
//===----------------------------------------------------------------------===//

// A block reduction with a nested thread-x loop of five iterations infers
// thread x as the next power of two of that trip count, and the grid no
// longer covers the loop.
TEST_F(OpenACCLaunchPlanTest, BlockReductionInfersThreadXFromTripCount) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  IRRewriter rewriter(&context);
  rewriter.setInsertionPointToEnd(module->getBody());
  Value cell = memref::AllocaOp::create(
      rewriter, loc, MemRefType::get(ArrayRef<int64_t>(), b.getIndexType()));
  CopyinOp copyin = CopyinOp::create(rewriter, loc, cell, /*structured=*/true,
                                     /*implicit=*/true, /*name=*/"sum");
  copyin.setDataClause(DataClause::acc_reduction);

  ComputeRegionOp region = buildRegion(
      *module, ParMapping::prescriptive, ValueRange{}, copyin.getAccVar(),
      [&](OpBuilder &rb, Location l, BlockArgument) {
        Value outerUb = arith::ConstantIndexOp::create(rb, l, 1024);
        scf::ParallelOp outer = addLoop(rb, l, outerUb, {blockX()});
        rb.setInsertionPoint(outer.getBody()->getTerminator());
        Value innerUb = arith::ConstantIndexOp::create(rb, l, 5);
        addLoop(rb, l, innerUb, {threadX()});
      });
  LaunchPlan plan = planFor(region);

  EXPECT_EQ(constOrNeg(plan.threadWidths[0]), 8);
  EXPECT_TRUE(plan.gridCoversTripCountLoops.empty());
}

//===----------------------------------------------------------------------===//
// Heavy-loop grid cap bypass
//===----------------------------------------------------------------------===//

// A loop with an inner sequential loop is heavy and bypasses
// preferredMaxBlocksX up to the hardware limit.
TEST_F(OpenACCLaunchPlanTest, HeavyInnerSeqLoopBypassesPreferredMaxBlocks) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value given = launchArg(*module, 32, threadX());
  Value tripCount = moduleIndex(*module, 1024);
  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive, ValueRange{given},
                  tripCount, [&](OpBuilder &rb, Location l, BlockArgument n) {
                    scf::ParallelOp loop =
                        addLoop(rb, l, n, {blockX(), threadX()});
                    rb.setInsertionPoint(loop.getBody()->getTerminator());
                    Value c0 = arith::ConstantIndexOp::create(rb, l, 0);
                    Value c1 = arith::ConstantIndexOp::create(rb, l, 1);
                    Value c4 = arith::ConstantIndexOp::create(rb, l, 4);
                    scf::ForOp::create(rb, l, c0, c4, c1);
                  });
  LaunchPlanOptions options;
  options.preferredMaxBlocksX = 8;
  LaunchPlan plan = planFor(region, {}, options);

  EXPECT_EQ(constOrNeg(plan.blockWidths[0]), 32);
  EXPECT_EQ(plan.gridCoversTripCountLoops.size(), 1u);
}

// A flat loop streaming at least heavyLoopMinBytesPerBlock (8 KB/block =
// 64 B/iter at 128 threads/block) across distinct arrays bypasses
// preferredMaxBlocksX.
TEST_F(OpenACCLaunchPlanTest, HeavyFlatLoopByStreamVolumeBypassesCap) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  IRRewriter rewriter(&context);
  rewriter.setInsertionPointToEnd(module->getBody());
  auto arrTy = MemRefType::get({ShapedType::kDynamic}, b.getF64Type());
  Value tripCount = arith::ConstantIndexOp::create(rewriter, loc, 128 * 1024);
  SmallVector<Value> inputs = {tripCount};
  for (int i = 0; i < 4; ++i)
    inputs.push_back(memref::AllocOp::create(rewriter, loc, arrTy, tripCount));

  ComputeRegionOp region = buildRegion(
      *module, ParMapping::prescriptive, ValueRange{}, inputs,
      [&](OpBuilder &rb, Location l, ValueRange args) {
        scf::ParallelOp loop = addLoop(rb, l, args[0], {blockX(), threadX()});
        rb.setInsertionPoint(loop.getBody()->getTerminator());
        Value iv = loop.getInductionVars()[0];
        // 4 distinct f64 arrays read + written = 64 B/iter = 8192 B/block.
        for (int i = 1; i <= 4; ++i) {
          Value v = memref::LoadOp::create(rb, l, args[i], ValueRange{iv});
          memref::StoreOp::create(rb, l, v, args[i], ValueRange{iv});
        }
      });
  LaunchPlanOptions options;
  options.preferredMaxBlocksX = 8;
  LaunchPlan plan = planFor(region, {}, options);

  EXPECT_EQ(constOrNeg(plan.blockWidths[0]), 1024);
  EXPECT_EQ(plan.gridCoversTripCountLoops.size(), 1u);
}

// A flat loop below heavyLoopMinBytesPerBlock stays capped at
// preferredMaxBlocksX, and repeated accesses to the same base are not
// double-counted.
TEST_F(OpenACCLaunchPlanTest, LightweightFlatLoopStaysCapped) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  IRRewriter rewriter(&context);
  rewriter.setInsertionPointToEnd(module->getBody());
  auto arrTy = MemRefType::get({ShapedType::kDynamic}, b.getF64Type());
  Value tripCount = arith::ConstantIndexOp::create(rewriter, loc, 128 * 1024);
  SmallVector<Value> inputs = {tripCount};
  for (int i = 0; i < 3; ++i)
    inputs.push_back(memref::AllocOp::create(rewriter, loc, arrTy, tripCount));

  ComputeRegionOp region = buildRegion(
      *module, ParMapping::prescriptive, ValueRange{}, inputs,
      [&](OpBuilder &rb, Location l, ValueRange args) {
        scf::ParallelOp loop = addLoop(rb, l, args[0], {blockX(), threadX()});
        rb.setInsertionPoint(loop.getBody()->getTerminator());
        Value iv = loop.getInductionVars()[0];
        // 3 distinct f64 arrays read + written = 48 B/iter = 6144 B/block.
        // Repeat loads/stores on the same bases to ensure deduplication.
        for (int pass = 0; pass < 2; ++pass) {
          for (int i = 1; i <= 3; ++i) {
            Value v = memref::LoadOp::create(rb, l, args[i], ValueRange{iv});
            memref::StoreOp::create(rb, l, v, args[i], ValueRange{iv});
          }
        }
      });
  LaunchPlanOptions options;
  options.preferredMaxBlocksX = 8;
  LaunchPlan plan = planFor(region, {}, options);

  EXPECT_EQ(constOrNeg(plan.blockWidths[0]), 8);
  EXPECT_TRUE(plan.gridCoversTripCountLoops.empty());
}

// Even a heavy loop stays capped when the compute region carries a block
// reduction.
TEST_F(OpenACCLaunchPlanTest, HeavyLoopWithBlockReductionStaysCapped) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  IRRewriter rewriter(&context);
  rewriter.setInsertionPointToEnd(module->getBody());
  Value given = launchArg(*module, 32, threadX());
  Value cell = memref::AllocaOp::create(
      rewriter, loc, MemRefType::get(ArrayRef<int64_t>(), b.getIndexType()));
  CopyinOp copyin = CopyinOp::create(rewriter, loc, cell, /*structured=*/true,
                                     /*implicit=*/true, /*name=*/"sum");
  copyin.setDataClause(DataClause::acc_reduction);
  Value tripCount = moduleIndex(*module, 1024);

  ComputeRegionOp region =
      buildRegion(*module, ParMapping::prescriptive, ValueRange{given},
                  ValueRange{tripCount, copyin.getAccVar()},
                  [&](OpBuilder &rb, Location l, ValueRange args) {
                    scf::ParallelOp loop =
                        addLoop(rb, l, args[0], {blockX(), threadX()});
                    rb.setInsertionPoint(loop.getBody()->getTerminator());
                    Value c0 = arith::ConstantIndexOp::create(rb, l, 0);
                    Value c1 = arith::ConstantIndexOp::create(rb, l, 1);
                    Value c4 = arith::ConstantIndexOp::create(rb, l, 4);
                    scf::ForOp::create(rb, l, c0, c4, c1);
                  });
  LaunchPlanOptions options;
  options.preferredMaxBlocksX = 8;
  LaunchPlan plan = planFor(region, {}, options);

  EXPECT_EQ(constOrNeg(plan.blockWidths[0]), 8);
  EXPECT_TRUE(plan.gridCoversTripCountLoops.empty());
}

// A non-automatic allocation (memref.alloc) inside the compute region may
// lower to grid-scaled global memory, keeping the grid capped.
TEST_F(OpenACCLaunchPlanTest, HeavyLoopWithNonAutomaticAllocStaysCapped) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Value given = launchArg(*module, 32, threadX());
  Value tripCount = moduleIndex(*module, 1024);
  ComputeRegionOp region = buildRegion(
      *module, ParMapping::prescriptive, ValueRange{given}, tripCount,
      [&](OpBuilder &rb, Location l, BlockArgument n) {
        scf::ParallelOp loop = addLoop(rb, l, n, {blockX(), threadX()});
        rb.setInsertionPoint(loop.getBody()->getTerminator());
        memref::AllocOp::create(rb, l, MemRefType::get({4}, b.getI32Type()));
        Value c0 = arith::ConstantIndexOp::create(rb, l, 0);
        Value c1 = arith::ConstantIndexOp::create(rb, l, 1);
        Value c4 = arith::ConstantIndexOp::create(rb, l, 4);
        scf::ForOp::create(rb, l, c0, c4, c1);
      });
  LaunchPlanOptions options;
  options.preferredMaxBlocksX = 8;
  LaunchPlan plan = planFor(region, {}, options);

  EXPECT_EQ(constOrNeg(plan.blockWidths[0]), 8);
  EXPECT_TRUE(plan.gridCoversTripCountLoops.empty());
}

// A small static alloca inside a thread_x loop fits in per-thread local memory
// and still bypasses preferredMaxBlocksX, while one at or above
// maxPrivateLocalBytes stays capped.
TEST_F(OpenACCLaunchPlanTest, HeavyLoopThreadXAllocaRespectsLocalLimit) {
  auto checkWithAllocaElems = [&](int64_t numElems, int64_t expectedBlocks,
                                  size_t expectedCovered) {
    OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
    Value given = launchArg(*module, 32, threadX());
    Value tripCount = moduleIndex(*module, 1024);
    ComputeRegionOp region = buildRegion(
        *module, ParMapping::prescriptive, ValueRange{given}, tripCount,
        [&](OpBuilder &rb, Location l, BlockArgument n) {
          scf::ParallelOp loop = addLoop(rb, l, n, {blockX(), threadX()});
          rb.setInsertionPoint(loop.getBody()->getTerminator());
          memref::AllocaOp::create(rb, l,
                                   MemRefType::get({numElems}, b.getI32Type()));
          Value c0 = arith::ConstantIndexOp::create(rb, l, 0);
          Value c1 = arith::ConstantIndexOp::create(rb, l, 1);
          Value c4 = arith::ConstantIndexOp::create(rb, l, 4);
          scf::ForOp::create(rb, l, c0, c4, c1);
        });
    LaunchPlanOptions options;
    options.preferredMaxBlocksX = 8;
    options.targetLimits.maxPrivateLocalBytes = 1024;
    LaunchPlan plan = planFor(region, {}, options);
    EXPECT_EQ(constOrNeg(plan.blockWidths[0]), expectedBlocks);
    EXPECT_EQ(plan.gridCoversTripCountLoops.size(), expectedCovered);
  };

  // 64 * 4 = 256 B < 1024 B -> fits in per-thread stack, bypasses cap.
  checkWithAllocaElems(64, /*expectedBlocks=*/32, /*expectedCovered=*/1u);
  // 256 * 4 = 1024 B >= 1024 B -> may fall back to global, stays capped.
  checkWithAllocaElems(256, /*expectedBlocks=*/8, /*expectedCovered=*/0u);
}

// A static alloca outside thread_x is checked against maxSharedMemoryBytes.
TEST_F(OpenACCLaunchPlanTest, HeavyLoopBlockAllocaRespectsSharedLimit) {
  auto checkWithAllocaElems = [&](int64_t numElems, int64_t expectedBlocks,
                                  size_t expectedCovered) {
    OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
    Value given = launchArg(*module, 32, threadX());
    Value tripCount = moduleIndex(*module, 1024);
    ComputeRegionOp region = buildRegion(
        *module, ParMapping::prescriptive, ValueRange{given}, tripCount,
        [&](OpBuilder &rb, Location l, BlockArgument n) {
          memref::AllocaOp::create(rb, l,
                                   MemRefType::get({numElems}, b.getI32Type()));
          scf::ParallelOp loop = addLoop(rb, l, n, {blockX(), threadX()});
          rb.setInsertionPoint(loop.getBody()->getTerminator());
          Value c0 = arith::ConstantIndexOp::create(rb, l, 0);
          Value c1 = arith::ConstantIndexOp::create(rb, l, 1);
          Value c4 = arith::ConstantIndexOp::create(rb, l, 4);
          scf::ForOp::create(rb, l, c0, c4, c1);
        });
    LaunchPlanOptions options;
    options.preferredMaxBlocksX = 8;
    options.targetLimits.maxSharedMemoryBytes = 1024;
    LaunchPlan plan = planFor(region, {}, options);
    EXPECT_EQ(constOrNeg(plan.blockWidths[0]), expectedBlocks);
    EXPECT_EQ(plan.gridCoversTripCountLoops.size(), expectedCovered);
  };

  // 64 * 4 = 256 B < 1024 B -> fits in shared memory, bypasses cap.
  checkWithAllocaElems(64, /*expectedBlocks=*/32, /*expectedCovered=*/1u);
  // 256 * 4 = 1024 B >= 1024 B -> exceeds shared budget, stays capped.
  checkWithAllocaElems(256, /*expectedBlocks=*/8, /*expectedCovered=*/0u);
}
} // namespace
