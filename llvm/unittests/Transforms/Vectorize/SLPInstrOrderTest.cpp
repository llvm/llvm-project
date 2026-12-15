//===- SLPInstrOrderTest.cpp - Unit tests for SLP InstrOrderCache ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../lib/Transforms/Vectorize/SLPVectorizer/SLPUtils.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::slpvectorizer;

namespace {

class SLPInstrOrderTest : public ::testing::Test {
protected:
  void SetUp() override {
    M = std::make_unique<Module>("TestModule", Ctx);
    Nop = Intrinsic::getOrInsertDeclaration(M.get(), Intrinsic::donothing);
    FunctionType *FT = FunctionType::get(Type::getVoidTy(Ctx), {}, false);
    F = Function::Create(FT, Function::ExternalLinkage, "foo", *M);
    BB = BasicBlock::Create(Ctx, "entry", F);

    IRBuilder<> Builder(BB);
    I1 = Builder.CreateCall(Nop);
    I2 = Builder.CreateCall(Nop);
    I3 = Builder.CreateCall(Nop);
    Ret = Builder.CreateRetVoid();
  }

  /// Activates the local cache for \p Block by performing two queries separated
  /// by an invalidating edit.
  void activateCache(InstrOrderCache &Cache, BasicBlock *Block) {
    Instruction *A = &Block->front();
    Instruction *B = Block->getTerminator();
    EXPECT_TRUE(Cache.comesBefore(A, B));
    Block->invalidateOrders();
    EXPECT_TRUE(Cache.comesBefore(A, B));
  }

  void checkAllPairs(InstrOrderCache &Cache, BasicBlock *Block) {
    SmallVector<Instruction *> Insts;
    for (Instruction &I : *Block)
      Insts.push_back(&I);
    for (size_t I = 0; I != Insts.size(); ++I) {
      EXPECT_FALSE(Cache.comesBefore(Insts[I], Insts[I]));
      for (size_t J = I + 1; J != Insts.size(); ++J) {
        EXPECT_TRUE(Cache.comesBefore(Insts[I], Insts[J]));
        EXPECT_FALSE(Cache.comesBefore(Insts[J], Insts[I]));
      }
    }
    Cache.verify();
  }

  LLVMContext Ctx;
  std::unique_ptr<Module> M;
  Function *Nop = nullptr;
  Function *F = nullptr;
  BasicBlock *BB = nullptr;
  Instruction *I1 = nullptr;
  Instruction *I2 = nullptr;
  Instruction *I3 = nullptr;
  Instruction *Ret = nullptr;
};

TEST_F(SLPInstrOrderTest, ThresholdAndLazyActivation) {
  // Block has 4 instructions, so MinBlockSize = 4 stays on native ordering.
  InstrOrderCache SmallThresholdCache(/*MinBlockSize=*/4);
  EXPECT_TRUE(SmallThresholdCache.comesBefore(I1, I2));
  EXPECT_TRUE(BB->isInstrOrderValid());
  EXPECT_FALSE(SmallThresholdCache.hasCachedOrder(BB));

  BB->invalidateOrders();
  EXPECT_TRUE(SmallThresholdCache.comesBefore(I1, I2));
  EXPECT_TRUE(BB->isInstrOrderValid());
  EXPECT_FALSE(SmallThresholdCache.hasCachedOrder(BB));

  // With MinBlockSize = 3, the first invalidation still uses native ordering,
  // and the second activates the local cache without renumbering BB natively.
  BB->invalidateOrders();
  InstrOrderCache Cache(/*MinBlockSize=*/3);
  EXPECT_TRUE(Cache.comesBefore(I1, I2));
  EXPECT_TRUE(BB->isInstrOrderValid());
  EXPECT_FALSE(Cache.hasCachedOrder(BB));

  BB->invalidateOrders();
  EXPECT_TRUE(Cache.comesBefore(I1, I2));
  EXPECT_FALSE(BB->isInstrOrderValid());
  EXPECT_TRUE(Cache.hasCachedOrder(BB));
}

TEST_F(SLPInstrOrderTest, InsertBeginMiddleEnd) {
  InstrOrderCache Cache(/*MinBlockSize=*/0);
  activateCache(Cache, BB);
  ASSERT_TRUE(Cache.hasCachedOrder(BB));

  // Insert at beginning, middle, and after terminator (temporarily at end).
  Instruction *I0 = CallInst::Create(Nop);
  I0->insertBefore(*BB, BB->begin());
  Cache.onInsert(I0);

  Instruction *I1a = CallInst::Create(Nop);
  I1a->insertBefore(I2->getIterator());
  Cache.onInsert(I1a);

  Instruction *I4 = CallInst::Create(Nop);
  I4->insertInto(BB, BB->end());
  Cache.onInsert(I4);

  EXPECT_FALSE(BB->isInstrOrderValid());
  EXPECT_TRUE(Cache.hasCachedOrder(BB));
  checkAllPairs(Cache, BB);
}

TEST_F(SLPInstrOrderTest, RepeatedInsertTriggersLocalRebalance) {
  InstrOrderCache Cache(/*MinBlockSize=*/0);
  activateCache(Cache, BB);
  ASSERT_TRUE(Cache.hasCachedOrder(BB));

  // Insert 80 instructions at the same middle point (> 32 midpoint bisections),
  // plus 40 at the beginning and 40 at the end, forcing local rebalancing.
  for (unsigned K = 0; K != 80; ++K) {
    Instruction *New = CallInst::Create(Nop);
    New->insertBefore(I2->getIterator());
    Cache.onInsert(New);
  }
  for (unsigned K = 0; K != 40; ++K) {
    Instruction *New = CallInst::Create(Nop);
    New->insertBefore(*BB, BB->begin());
    Cache.onInsert(New);
  }
  for (unsigned K = 0; K != 40; ++K) {
    Instruction *New = CallInst::Create(Nop);
    New->insertInto(BB, BB->end());
    Cache.onInsert(New);
  }

  EXPECT_FALSE(BB->isInstrOrderValid());
  EXPECT_TRUE(Cache.hasCachedOrder(BB));
  checkAllPairs(Cache, BB);
}

TEST_F(SLPInstrOrderTest, MoveWithinAndAcrossBlocks) {
  BasicBlock *BB2 = BasicBlock::Create(Ctx, "other", F);
  IRBuilder<> Builder2(BB2);
  Instruction *J1 = Builder2.CreateCall(Nop);
  Instruction *J2 = Builder2.CreateCall(Nop);
  Instruction *Ret2 = Builder2.CreateRetVoid();
  (void)J1;
  (void)Ret2;

  InstrOrderCache Cache(/*MinBlockSize=*/0);
  activateCache(Cache, BB);
  activateCache(Cache, BB2);

  // Move backward, forward, and no-op within BB.
  I3->moveBefore(I1->getIterator());
  Cache.onMove(I3, BB);
  checkAllPairs(Cache, BB);

  I1->moveAfter(I2);
  Cache.onMove(I1, BB);
  checkAllPairs(Cache, BB);

  I1->moveAfter(I2);
  Cache.onMove(I1, BB);
  checkAllPairs(Cache, BB);

  // Move across blocks from BB to BB2.
  I2->moveBefore(J2->getIterator());
  Cache.onMove(I2, BB);

  EXPECT_FALSE(BB->isInstrOrderValid());
  EXPECT_FALSE(BB2->isInstrOrderValid());
  checkAllPairs(Cache, BB);
  checkAllPairs(Cache, BB2);
}

TEST_F(SLPInstrOrderTest, RemoveAndUntrackedInsertFallback) {
  InstrOrderCache Cache(/*MinBlockSize=*/0);
  activateCache(Cache, BB);
  ASSERT_TRUE(Cache.hasCachedOrder(BB));

  Cache.onRemove(I2);
  I2->eraseFromParent();
  I2 = nullptr;
  checkAllPairs(Cache, BB);

  // Insert without notifying the cache; querying should rebuild transparently.
  Instruction *Untracked = CallInst::Create(Nop);
  Untracked->insertBefore(I3->getIterator());
  EXPECT_TRUE(Cache.comesBefore(I1, Untracked));
  EXPECT_TRUE(Cache.comesBefore(Untracked, I3));
  EXPECT_FALSE(BB->isInstrOrderValid());
  checkAllPairs(Cache, BB);
}

TEST_F(SLPInstrOrderTest, DominatesUsesCacheWithoutRenumbering) {
  BasicBlock *BB2 = BasicBlock::Create(Ctx, "next", F);
  IRBuilder<> Builder2(BB2);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  PHINode *PN = Builder2.CreatePHI(I32Ty, 1);
  Instruction *Add1 = BinaryOperator::CreateAdd(ConstantInt::get(I32Ty, 1),
                                                ConstantInt::get(I32Ty, 2), "",
                                                I2->getIterator());
  Instruction *Add2 =
      BinaryOperator::CreateAdd(Add1, Add1, "", I3->getIterator());
  PN->addIncoming(Add2, BB);
  Builder2.CreateRetVoid();
  Ret->eraseFromParent();
  IRBuilder<>(BB).CreateBr(BB2);

  DominatorTree DT(*F);
  InstrOrderCache Cache(/*MinBlockSize=*/0);
  activateCache(Cache, BB);
  ASSERT_TRUE(Cache.hasCachedOrder(BB));
  ASSERT_FALSE(BB->isInstrOrderValid());

  EXPECT_TRUE(Cache.dominates(DT, Add1, Add2));
  EXPECT_FALSE(Cache.dominates(DT, Add2, Add1));
  EXPECT_FALSE(Cache.dominates(DT, Add1, Add1));
  EXPECT_TRUE(Cache.dominates(DT, Add1, Add2->getOperandUse(0)));
  EXPECT_TRUE(Cache.dominates(DT, Add2, PN->getOperandUse(0)));
  EXPECT_TRUE(Cache.dominates(DT, Add1, PN));
  EXPECT_FALSE(BB->isInstrOrderValid());
}

} // namespace
