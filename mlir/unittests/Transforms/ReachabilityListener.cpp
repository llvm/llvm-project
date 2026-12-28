//===- ReachabilityListener.cpp - ReachabilityListener unit tests ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Transforms/ReachabilityListener.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

#include "../../test/lib/Dialect/Test/TestDialect.h"

using namespace mlir;

namespace {

/// Helper to retrieve the `idx`-th block of a region.
static Block *getBlock(Region &region, unsigned idx) {
  auto it = region.begin();
  std::advance(it, idx);
  return &*it;
}

class ReachabilityListenerTest : public testing::Test {
protected:
  ReachabilityListenerTest() { context.loadDialect<test::TestDialect>(); }

  OwningOpRef<ModuleOp> parse(StringRef source) {
    auto module = parseSourceString<ModuleOp>(source, &context);
    EXPECT_TRUE(module);
    return module;
  }

  MLIRContext context;
};

TEST_F(ReachabilityListenerTest, InitialReachability) {
  auto module = parse(R"mlir(
    "test.region"() ({
    ^entry:
      "test.br"()[^reachable] : () -> ()
    ^reachable:
      "test.return"() : () -> ()
    ^unreachable_isolated:
      "test.return"() : () -> ()
    ^unreachable_cycle:
      "test.br"()[^unreachable_cycle] : () -> ()
    }) : () -> ()
  )mlir");
  ASSERT_TRUE(module);

  Region &region = module->getBody()->front().getRegion(0);
  ReachabilityListener listener(/*listener=*/nullptr, &region);

  EXPECT_TRUE(listener.isReachable(&getBlock(region, 0)->front()));
  EXPECT_TRUE(listener.isReachable(&getBlock(region, 1)->front()));
  EXPECT_FALSE(listener.isReachable(&getBlock(region, 2)->front()));
  EXPECT_FALSE(listener.isReachable(&getBlock(region, 3)->front()));
}

TEST_F(ReachabilityListenerTest, DisconnectAndReconnectBranch) {
  auto module = parse(R"mlir(
    "test.region"() ({
    ^entry:
      "test.br"()[^b1] : () -> ()
    ^b1:
      "test.return"() : () -> ()
    ^b2:
      "test.return"() : () -> ()
    }) : () -> ()
  )mlir");
  ASSERT_TRUE(module);

  Region &region = module->getBody()->front().getRegion(0);
  Block *entry = getBlock(region, 0);
  Block *b1 = getBlock(region, 1);
  Block *b2 = getBlock(region, 2);

  ReachabilityListener listener(/*listener=*/nullptr, &region);
  IRRewriter rewriter(&context, &listener);

  // Populate cache.
  EXPECT_TRUE(listener.isReachable(&b1->front()));
  EXPECT_FALSE(listener.isReachable(&b2->front()));

  // Retarget entry -> b2.
  Operation *br = entry->getTerminator();
  rewriter.modifyOpInPlace(br, [&] { br->setSuccessor(b2, 0); });
  EXPECT_FALSE(listener.isReachable(&b1->front()));
  EXPECT_TRUE(listener.isReachable(&b2->front()));

  // Retarget back entry -> b1.
  rewriter.modifyOpInPlace(br, [&] { br->setSuccessor(b1, 0); });
  EXPECT_TRUE(listener.isReachable(&b1->front()));
  EXPECT_FALSE(listener.isReachable(&b2->front()));
}

TEST_F(ReachabilityListenerTest, DiamondLoseOneEdge) {
  auto module = parse(R"mlir(
    "test.region"() ({
    ^entry:
      %0 = "test.producing_br"()[^b1, ^b2] {operandSegmentSizes = array<i32: 0, 0>} : () -> i32
    ^b1:
      "test.br"()[^merge] : () -> ()
    ^b2:
      "test.br"()[^merge] : () -> ()
    ^merge:
      "test.return"() : () -> ()
    }) : () -> ()
  )mlir");
  ASSERT_TRUE(module);

  Region &region = module->getBody()->front().getRegion(0);
  Block *entry = getBlock(region, 0);
  Block *b1 = getBlock(region, 1);
  Block *b2 = getBlock(region, 2);
  Block *merge = getBlock(region, 3);

  ReachabilityListener listener(/*listener=*/nullptr, &region);
  IRRewriter rewriter(&context, &listener);

  EXPECT_TRUE(listener.isReachable(&b1->front()));
  EXPECT_TRUE(listener.isReachable(&b2->front()));
  EXPECT_TRUE(listener.isReachable(&merge->front()));

  // Collapse entry -> {b1, b2} to entry -> b2.
  Operation *oldTerm = entry->getTerminator();
  rewriter.setInsertionPoint(oldTerm);
  OperationState brState(oldTerm->getLoc(), "test.br");
  brState.addSuccessors(b2);
  rewriter.create(brState);
  rewriter.eraseOp(oldTerm);

  EXPECT_FALSE(listener.isReachable(&b1->front()));
  EXPECT_TRUE(listener.isReachable(&b2->front()));
  EXPECT_TRUE(listener.isReachable(&merge->front()));
}

TEST_F(ReachabilityListenerTest, LoopLoseEntryEdge) {
  auto module = parse(R"mlir(
    "test.region"() ({
    ^entry:
      %0 = "test.producing_br"()[^header, ^exit] {operandSegmentSizes = array<i32: 0, 0>} : () -> i32
    ^header:
      "test.br"()[^body] : () -> ()
    ^body:
      %1 = "test.producing_br"()[^header, ^exit] {operandSegmentSizes = array<i32: 0, 0>} : () -> i32
    ^exit:
      "test.return"() : () -> ()
    }) : () -> ()
  )mlir");
  ASSERT_TRUE(module);

  Region &region = module->getBody()->front().getRegion(0);
  Block *entry = getBlock(region, 0);
  Block *header = getBlock(region, 1);
  Block *body = getBlock(region, 2);
  Block *exit = getBlock(region, 3);

  ReachabilityListener listener(/*listener=*/nullptr, &region);
  IRRewriter rewriter(&context, &listener);

  EXPECT_TRUE(listener.isReachable(&header->front()));
  EXPECT_TRUE(listener.isReachable(&body->front()));
  EXPECT_TRUE(listener.isReachable(&exit->front()));

  // Drop entry -> header so the loop {header, body} becomes an unreachable
  // cycle even though both blocks still have predecessors.
  Operation *oldTerm = entry->getTerminator();
  rewriter.setInsertionPoint(oldTerm);
  OperationState brState(oldTerm->getLoc(), "test.br");
  brState.addSuccessors(exit);
  rewriter.create(brState);
  rewriter.eraseOp(oldTerm);

  EXPECT_FALSE(listener.isReachable(&header->front()));
  EXPECT_FALSE(listener.isReachable(&body->front()));
  EXPECT_TRUE(listener.isReachable(&exit->front()));
}

TEST_F(ReachabilityListenerTest, NestedRegionAndScope) {
  auto module = parse(R"mlir(
    "test.region"() ({
    ^entry:
      "test.br"()[^exit] : () -> ()
    ^dead:
      "test.region"() ({
      ^inner_entry:
        "test.return"() : () -> ()
      }) : () -> ()
      "test.return"() : () -> ()
    ^exit:
      "test.return"() : () -> ()
    }) : () -> ()
  )mlir");
  ASSERT_TRUE(module);

  Region &outerRegion = module->getBody()->front().getRegion(0);
  Block *deadBlock = getBlock(outerRegion, 1);
  Operation *innerRegionOp = &deadBlock->front();
  Region &innerRegion = innerRegionOp->getRegion(0);
  Operation *innerOp = &innerRegion.front().front();

  // Scoped to outerRegion: innerOp is unreachable because its enclosing block
  // is unreachable.
  ReachabilityListener outerListener(/*listener=*/nullptr, &outerRegion);
  EXPECT_FALSE(outerListener.isReachable(innerOp));

  // Scoped to innerRegion: checking stops at scope, so innerOp is reachable.
  ReachabilityListener innerListener(/*listener=*/nullptr, &innerRegion);
  EXPECT_TRUE(innerListener.isReachable(innerOp));
}

TEST_F(ReachabilityListenerTest, BlockErasureAndEntryChange) {
  auto module = parse(R"mlir(
    "test.region"() ({
    ^entry:
      "test.br"()[^b1] : () -> ()
    ^b1:
      "test.return"() : () -> ()
    ^b2:
      "test.return"() : () -> ()
    }) : () -> ()
  )mlir");
  ASSERT_TRUE(module);

  Region &region = module->getBody()->front().getRegion(0);
  Block *entry = getBlock(region, 0);
  Block *b1 = getBlock(region, 1);
  Block *b2 = getBlock(region, 2);

  ReachabilityListener listener(/*listener=*/nullptr, &region);
  IRRewriter rewriter(&context, &listener);

  EXPECT_TRUE(listener.isReachable(&b1->front()));
  EXPECT_FALSE(listener.isReachable(&b2->front()));

  // Make b2 the new entry block; entry and b1 become unreachable.
  rewriter.moveBlockBefore(b2, &region, region.begin());
  EXPECT_TRUE(listener.isReachable(&b2->front()));
  EXPECT_FALSE(listener.isReachable(&entry->front()));
  EXPECT_FALSE(listener.isReachable(&b1->front()));

  // Erase the unreachable blocks cleanly.
  rewriter.eraseBlock(entry);
  rewriter.eraseBlock(b1);
  EXPECT_TRUE(listener.isReachable(&b2->front()));
}

TEST_F(ReachabilityListenerTest, MoveBlockBetweenRegions) {
  auto module = parse(R"mlir(
    "test.region"() ({
    ^src_entry:
      "test.br"()[^src_target] : () -> ()
    ^src_target:
      "test.return"() : () -> ()
    }) : () -> ()
    "test.region"() ({
    ^dst_entry:
      "test.return"() : () -> ()
    }) : () -> ()
  )mlir");
  ASSERT_TRUE(module);

  Operation *srcOp = &module->getBody()->front();
  Operation *dstOp = srcOp->getNextNode();
  Region &srcRegion = srcOp->getRegion(0);
  Region &dstRegion = dstOp->getRegion(0);
  Block *srcTarget = getBlock(srcRegion, 1);

  ReachabilityListener listener(/*listener=*/nullptr, /*scope=*/nullptr);
  IRRewriter rewriter(&context, &listener);

  EXPECT_TRUE(listener.isReachable(&srcTarget->front()));

  // Replace src_entry's branch with a return so src_target can be moved out.
  Operation *oldTerm = getBlock(srcRegion, 0)->getTerminator();
  rewriter.setInsertionPoint(oldTerm);
  rewriter.create(OperationState(oldTerm->getLoc(), "test.return"));
  rewriter.eraseOp(oldTerm);

  // Move srcTarget to the end of dstRegion (unreachable in dstRegion).
  rewriter.moveBlockBefore(srcTarget, &dstRegion, dstRegion.end());
  EXPECT_FALSE(listener.isReachable(&srcTarget->front()));
  EXPECT_TRUE(listener.isReachable(&dstRegion.front().front()));
}

TEST_F(ReachabilityListenerTest, ForwardsNotifications) {
  struct CountingListener : public RewriterBase::Listener {
    unsigned inserted = 0;
    unsigned modified = 0;
    unsigned erased = 0;
    void notifyOperationInserted(Operation *, OpBuilder::InsertPoint) override {
      ++inserted;
    }
    void notifyOperationModified(Operation *) override { ++modified; }
    void notifyOperationErased(Operation *) override { ++erased; }
  };

  auto module = parse(R"mlir(
    "test.region"() ({
    ^entry:
      "test.br"()[^b1] : () -> ()
    ^b1:
      "test.return"() : () -> ()
    }) : () -> ()
  )mlir");
  ASSERT_TRUE(module);

  Region &region = module->getBody()->front().getRegion(0);
  Block *entry = getBlock(region, 0);
  Block *b1 = getBlock(region, 1);

  CountingListener wrapped;
  ReachabilityListener listener(&wrapped, &region);
  IRRewriter rewriter(&context, &listener);

  Operation *br = entry->getTerminator();
  rewriter.modifyOpInPlace(br, [&] { br->setSuccessor(b1, 0); });
  rewriter.setInsertionPoint(br);
  Operation *nop =
      rewriter.create(OperationState(br->getLoc(), "test.side_effect_op"));
  rewriter.eraseOp(nop);

  EXPECT_EQ(wrapped.modified, 1u);
  EXPECT_EQ(wrapped.inserted, 1u);
  EXPECT_EQ(wrapped.erased, 1u);
}

} // namespace
