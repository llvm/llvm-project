//===- BasicBlockUtils.cpp - Unit tests for BasicBlockUtils ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/BlockFrequencyInfo.h"
#include "llvm/Analysis/BranchProbabilityInfo.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/DomTreeUpdater.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/MemorySSAUpdater.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CycleInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/SourceMgr.h"
#include "gtest/gtest.h"

using namespace llvm;

static std::unique_ptr<Module> parseIR(LLVMContext &C, const char *IR) {
  SMDiagnostic Err;
  std::unique_ptr<Module> Mod = parseAssemblyString(IR, Err, C);
  if (!Mod)
    Err.print("BasicBlockUtilsTests", errs());
  return Mod;
}

static BasicBlock *getBasicBlockByName(Function &F, StringRef Name) {
  for (BasicBlock &BB : F)
    if (BB.getName() == Name)
      return &BB;
  llvm_unreachable("Expected to find basic block!");
}

TEST(BasicBlockUtils, EliminateUnreachableBlocks) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define i32 @has_unreachable(i1 %cond) {
entry:
  br i1 %cond, label %bb0, label %bb1
bb0:
  br label %bb1
bb1:
  %phi = phi i32 [ 0, %entry ], [ 1, %bb0 ]
  ret i32 %phi
bb2:
  ret i32 42
}
)IR");
  Function *F = M->getFunction("has_unreachable");
  DominatorTree DT(*F);
  DomTreeUpdater DTU(DT, DomTreeUpdater::UpdateStrategy::Eager);

  EXPECT_EQ(F->size(), (size_t)4);
  bool Result = EliminateUnreachableBlocks(*F, &DTU);
  EXPECT_TRUE(Result);
  EXPECT_EQ(F->size(), (size_t)3);
  EXPECT_TRUE(DT.verify());
}

TEST(BasicBlockUtils, ComputeReachableBlocks) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define i32 @f(i1 %cond) {
entry:
  br label %bb0
dead:
  br label %bb1
bb0:
  br i1 %cond, label %bb1, label %bb2
bb1:
  br label %bb0
bb2:
  ret i32 0
}
)IR");
  Function *F = M->getFunction("f");
  BasicBlock *Entry = getBasicBlockByName(*F, "entry");
  BasicBlock *Dead = getBasicBlockByName(*F, "dead");
  BasicBlock *BB0 = getBasicBlockByName(*F, "bb0");
  BasicBlock *BB1 = getBasicBlockByName(*F, "bb1");
  BasicBlock *BB2 = getBasicBlockByName(*F, "bb2");

  SmallVector<bool> Reachable = computeReachableBlocks(*Entry);
  EXPECT_EQ(Reachable.size(), F->getMaxBlockNumber());
  EXPECT_TRUE(Reachable[Entry->getNumber()]);
  EXPECT_FALSE(Reachable[Dead->getNumber()]);
  EXPECT_TRUE(Reachable[BB0->getNumber()]);
  EXPECT_TRUE(Reachable[BB1->getNumber()]);
  EXPECT_TRUE(Reachable[BB2->getNumber()]);

  BasicBlock *New0 = BasicBlock::Create(C, "new0", F);
  BasicBlock *New1 = BasicBlock::Create(C, "new1", F);
  BasicBlock *NewDead = BasicBlock::Create(C, "newdead", F);
  BasicBlock *New2 = BasicBlock::Create(C, "new2", F);
  IRBuilder<> Builder(New0);
  Builder.CreateCondBr(F->getArg(0), New1, New2);
  Builder.SetInsertPoint(New1);
  Builder.CreateBr(New0);
  Builder.SetInsertPoint(NewDead);
  Builder.CreateBr(New1);
  Builder.SetInsertPoint(New2);
  Builder.CreateRet(Builder.getInt32(0));

  Reachable = computeReachableBlocks(*New0);
  EXPECT_EQ(Reachable.size(), F->getMaxBlockNumber());
  EXPECT_EQ(count(Reachable, true), 3);
  EXPECT_TRUE(Reachable[New0->getNumber()]);
  EXPECT_TRUE(Reachable[New1->getNumber()]);
  EXPECT_FALSE(Reachable[NewDead->getNumber()]);
  EXPECT_TRUE(Reachable[New2->getNumber()]);
}

TEST(BasicBlockUtils, SplitEdge_ex1) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @foo(i1 %cond0) {
entry:
  br i1 %cond0, label %bb0, label %bb1
bb0:
 %0 = mul i32 1, 2
  br label %bb1
bb1:
  br label %bb2
bb2:
  ret void
}
)IR");
  Function *F = M->getFunction("foo");
  DominatorTree DT(*F);
  BasicBlock *SrcBlock;
  BasicBlock *DestBlock;
  BasicBlock *NewBB;

  SrcBlock = getBasicBlockByName(*F, "entry");
  DestBlock = getBasicBlockByName(*F, "bb0");
  NewBB = SplitEdge(SrcBlock, DestBlock, &DT, nullptr, nullptr);

  EXPECT_TRUE(DT.verify());
  EXPECT_EQ(NewBB->getSinglePredecessor(), SrcBlock);
  EXPECT_EQ(NewBB->getSingleSuccessor(), DestBlock);
  EXPECT_EQ(NewBB->getParent(), F);

  bool BBFlag = false;
  for (BasicBlock &BB : *F) {
    if (BB.getName() == NewBB->getName()) {
      BBFlag = true;
    }
  }
  EXPECT_TRUE(BBFlag);
}

TEST(BasicBlockUtils, SplitEdge_ex2) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @foo() {
bb0:
  br label %bb2
bb1:
  br label %bb2
bb2:
  ret void
}
)IR");
  Function *F = M->getFunction("foo");
  DominatorTree DT(*F);

  BasicBlock *SrcBlock;
  BasicBlock *DestBlock;
  BasicBlock *NewBB;

  SrcBlock = getBasicBlockByName(*F, "bb0");
  DestBlock = getBasicBlockByName(*F, "bb2");
  NewBB = SplitEdge(SrcBlock, DestBlock, &DT, nullptr, nullptr);

  EXPECT_TRUE(DT.verify());
  EXPECT_EQ(NewBB->getSinglePredecessor(), SrcBlock);
  EXPECT_EQ(NewBB->getSingleSuccessor(), DestBlock);
  EXPECT_EQ(NewBB->getParent(), F);

  bool BBFlag = false;
  for (BasicBlock &BB : *F) {
    if (BB.getName() == NewBB->getName()) {
      BBFlag = true;
    }
  }
  EXPECT_TRUE(BBFlag);
}

TEST(BasicBlockUtils, SplitEdge_ex3) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define i32 @foo(i32 %n) {
entry:
 br label %header
header:
 %sum.02 = phi i32 [ 0, %entry ], [ %sum.1, %bb3 ]
 %0 = phi i32 [ 0, %entry ], [ %4, %bb3 ]
 %1 = icmp slt i32 %0, %n
 br i1 %1, label %bb0, label %bb1
bb0:
  %2 = add nsw i32 %sum.02, 2
  br label %bb2
bb1:
  %3 = add nsw i32 %sum.02, 1
  br label %bb2
bb2:
  %sum.1 = phi i32 [ %2, %bb0 ], [ %3, %bb1 ]
  br label %bb3
bb3:
  %4 = add nsw i32 %0, 1
  %5 = icmp slt i32 %4, 100
  br i1 %5, label %header, label %bb4
bb4:
 %sum.0.lcssa = phi i32 [ %sum.1, %bb3 ]
 ret i32 %sum.0.lcssa
}
)IR");
  Function *F = M->getFunction("foo");
  DominatorTree DT(*F);

  LoopInfo LI(DT);

  DataLayout DL("e-i64:64-f80:128-n8:16:32:64-S128");
  TargetLibraryInfoImpl TLII(M->getTargetTriple());
  TargetLibraryInfo TLI(TLII);
  AssumptionCache AC(*F);
  AAResults AA(TLI);

  BasicAAResult BAA(DL, *F, TLI, AC, &DT);
  AA.addAAResult(BAA);

  MemorySSA MSSA(*F, &AA, &DT);
  MemorySSAUpdater Updater(&MSSA);

  BasicBlock *SrcBlock;
  BasicBlock *DestBlock;
  BasicBlock *NewBB;

  SrcBlock = getBasicBlockByName(*F, "header");
  DestBlock = getBasicBlockByName(*F, "bb0");
  NewBB = SplitEdge(SrcBlock, DestBlock, &DT, &LI, &Updater);

  Updater.getMemorySSA()->verifyMemorySSA();
  EXPECT_TRUE(DT.verify());
  EXPECT_NE(LI.getLoopFor(SrcBlock), nullptr);
  EXPECT_NE(LI.getLoopFor(DestBlock), nullptr);
  EXPECT_NE(LI.getLoopFor(NewBB), nullptr);
  EXPECT_EQ(NewBB->getSinglePredecessor(), SrcBlock);
  EXPECT_EQ(NewBB->getSingleSuccessor(), DestBlock);
  EXPECT_EQ(NewBB->getParent(), F);

  bool BBFlag = false;
  for (BasicBlock &BB : *F) {
    if (BB.getName() == NewBB->getName()) {
      BBFlag = true;
    }
  }
  EXPECT_TRUE(BBFlag);
}

TEST(BasicBlockUtils, SplitEdge_ex4) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @bar(i32 %cond) personality i8 0 {
entry:
  switch i32 %cond, label %exit [
    i32 -1, label %continue
    i32 0, label %continue
    i32 1, label %continue_alt
    i32 2, label %continue_alt
  ]
exit:
  ret void
continue:
  invoke void @sink() to label %normal unwind label %exception
continue_alt:
  invoke void @sink_alt() to label %normal unwind label %exception
exception:
  %cleanup = landingpad i8 cleanup
  br label %trivial-eh-handler
trivial-eh-handler:
  call void @sideeffect(i32 1)
  br label %normal
normal:
  call void @sideeffect(i32 0)
  ret void
}

declare void @sideeffect(i32)
declare void @sink() cold
declare void @sink_alt() cold
)IR");
  Function *F = M->getFunction("bar");

  DominatorTree DT(*F);

  LoopInfo LI(DT);

  TargetLibraryInfoImpl TLII(M->getTargetTriple());
  TargetLibraryInfo TLI(TLII);

  AAResults AA(TLI);

  MemorySSA MSSA(*F, &AA, &DT);
  MemorySSAUpdater MSSAU(&MSSA);

  BasicBlock *SrcBlock;
  BasicBlock *DestBlock;

  SrcBlock = getBasicBlockByName(*F, "continue");
  DestBlock = getBasicBlockByName(*F, "exception");

  unsigned SuccNum = GetSuccessorNumber(SrcBlock, DestBlock);
  Instruction *LatchTerm = SrcBlock->getTerminator();

  const CriticalEdgeSplittingOptions Options =
      CriticalEdgeSplittingOptions(&DT, &LI, &MSSAU);

  // Check that the following edge is both critical and the destination block is
  // an exception block. These must be handled differently by SplitEdge
  bool CriticalEdge =
      isCriticalEdge(LatchTerm, SuccNum, Options.MergeIdenticalEdges);
  EXPECT_TRUE(CriticalEdge);

  bool Ehpad = DestBlock->isEHPad();
  EXPECT_TRUE(Ehpad);

  BasicBlock *NewBB = SplitEdge(SrcBlock, DestBlock, &DT, &LI, &MSSAU, "");
  // SplitEdge cannot split an eh pad edge.
  EXPECT_EQ(NewBB, nullptr);
}

TEST(BasicBlockUtils, splitBasicBlockBefore_ex1) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @foo() {
bb0:
 %0 = mul i32 1, 2
  br label %bb2
bb1:
  br label %bb3
bb2:
  %1 = phi  i32 [ %0, %bb0 ]
  br label %bb3
bb3:
  ret void
}
)IR");
  Function *F = M->getFunction("foo");
  DominatorTree DT(*F);

  BasicBlock *DestBlock;
  BasicBlock *NewBB;

  DestBlock = getBasicBlockByName(*F, "bb2");

  NewBB = DestBlock->splitBasicBlockBefore(DestBlock->front().getIterator(),
                                           "test");

  PHINode *PN = dyn_cast<PHINode>(&(DestBlock->front()));
  EXPECT_EQ(PN->getIncomingBlock(0), NewBB);
  EXPECT_EQ(NewBB->getName(), "test");
  EXPECT_EQ(NewBB->getSingleSuccessor(), DestBlock);
  EXPECT_EQ(DestBlock->getSinglePredecessor(), NewBB);
}

#ifndef NDEBUG
TEST(BasicBlockUtils, splitBasicBlockBefore_ex2) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @foo() {
bb0:
 %0 = mul i32 1, 2
  br label %bb2
bb1:
  br label %bb2
bb2:
  %1 = phi  i32 [ %0, %bb0 ], [ 1, %bb1 ]
  br label %bb3
bb3:
  ret void
}
)IR");
  Function *F = M->getFunction("foo");
  DominatorTree DT(*F);

  BasicBlock *DestBlock = getBasicBlockByName(*F, "bb2");

  ASSERT_DEATH(
      {
        DestBlock->splitBasicBlockBefore(DestBlock->front().getIterator(),
                                         "test");
      },
      "cannot split on multi incoming phis");
}
#endif

TEST(BasicBlockUtils, splitBlockBefore2) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @split-block-before-test(i1 %flag) {
entry:
  br label %loop

loop:
  br i1 %flag, label %loop, label %exit

exit:
  ret void
}
)IR");
  Function *F = M->getFunction("split-block-before-test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  auto *LoopBB = getBasicBlockByName(*F, "loop");
  DomTreeUpdater DTU(DT, DomTreeUpdater::UpdateStrategy::Eager);
  auto *New = splitBlockBefore(LoopBB, LoopBB->getFirstInsertionPt(), &DTU, &LI,
                               /* MemorySSAUpdater */ nullptr,
                               LoopBB->getName() + ".split");

  EXPECT_TRUE(DT.verify());
  LI.verify();
  EXPECT_EQ(LI.getLoopFor(New)->getHeader(), New);
}

TEST(BasicBlockUtils, NoUnreachableBlocksToEliminate) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define i32 @no_unreachable(i1 %cond) {
entry:
  br i1 %cond, label %bb0, label %bb1
bb0:
  br label %bb1
bb1:
  %phi = phi i32 [ 0, %entry ], [ 1, %bb0 ]
  ret i32 %phi
}
)IR");
  Function *F = M->getFunction("no_unreachable");
  DominatorTree DT(*F);
  DomTreeUpdater DTU(DT, DomTreeUpdater::UpdateStrategy::Eager);

  EXPECT_EQ(F->size(), (size_t)3);
  bool Result = EliminateUnreachableBlocks(*F, &DTU);
  EXPECT_FALSE(Result);
  EXPECT_EQ(F->size(), (size_t)3);
  EXPECT_TRUE(DT.verify());
}

TEST(BasicBlockUtils, splitBlockBefore) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define i32 @basic_func(i1 %cond) {
entry:
  br i1 %cond, label %bb0, label %bb1
bb0:
  br label %bb1
bb1:
  %phi = phi i32 [ 0, %entry ], [ 1, %bb0 ]
  ret i32 %phi
}
)IR");
  Function *F = M->getFunction("basic_func");
  DominatorTree DT(*F);
  DomTreeUpdater DTU(DT, DomTreeUpdater::UpdateStrategy::Eager);
  BasicBlock *EntryBB = &F->getEntryBlock();
  Instruction *TI = EntryBB->getTerminator();

  // Make sure the dominator tree is properly updated if calling this on the
  // entry block.
  splitBlockBefore(EntryBB, TI, &DTU, nullptr, nullptr);
  EXPECT_TRUE(DTU.getDomTree().verify());
}

TEST(BasicBlockUtils, SplitBlockPredecessors) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define i32 @basic_func(i1 %cond) {
entry:
  br i1 %cond, label %bb0, label %bb1
bb0:
  br label %bb1
bb1:
  %phi = phi i32 [ 0, %entry ], [ 1, %bb0 ]
  ret i32 %phi
}
)IR");
  Function *F = M->getFunction("basic_func");
  DominatorTree DT(*F);

  // Make sure the dominator tree is properly updated if calling this on the
  // entry block.
  SplitBlockPredecessors(&F->getEntryBlock(), {}, "split.entry", &DT);
  EXPECT_TRUE(DT.verify());
}

TEST(BasicBlockUtils, SplitLandingPadPredecessors) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @foo()

define void @split-lp-predecessors-test() personality ptr null {
entry:
  invoke void @foo()
          to label %loop unwind label %catch_dest

loop:
  invoke void @foo()
          to label %latch unwind label %catch_dest

latch:
  br label %loop

catch_dest:
  %lp = landingpad i32
          cleanup
  invoke void @foo()
          to label %exit unwind label %catch_dest

exit:
  ret void
}
)IR");
  Function *F = M->getFunction("split-lp-predecessors-test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *CatchDest = getBasicBlockByName(*F, "catch_dest");
  Loop *CatchL = LI.getLoopFor(CatchDest);
  ASSERT_NE(CatchL, nullptr);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(CatchDest, {getBasicBlockByName(*F, "loop")}, "", &DT,
                         &LI);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  CycleInfo CI;
  CI.compute(*F);
  // The loop stays reducible, so it is kept with the same header.
  EXPECT_TRUE(CI.isReducible(CI.getCycle(CatchDest)));
  EXPECT_EQ(LI.getLoopFor(CatchDest), CatchL);
  EXPECT_EQ(CatchL->getHeader(), CatchDest);
  EXPECT_TRUE(CatchL->isOutermost());
}

TEST(BasicBlockUtils, SplitLandingPadPredecessorsLoopStruct) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @foo()

define void @split-lp-predecessors-test(i1 %flag) personality ptr null {
entry:
  br label %superloop

superloop:
  invoke void @foo()
          to label %loop unwind label %catch_dest

loop:
  invoke void @foo()
          to label %latch unwind label %catch_dest

latch:
  br label %loop

catch_dest:
  %lp = landingpad i32
          cleanup
  br label %loop2

loop2:
  br i1 %flag, label %loop2, label %loop2_exit

loop2_exit:
  invoke void @foo()
          to label %exit unwind label %catch_dest

exit:
  br label %superloop
}
)IR");
  Function *F = M->getFunction("split-lp-predecessors-test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *CatchDest = getBasicBlockByName(*F, "catch_dest");
  Loop *CatchL = LI.getLoopFor(CatchDest);
  ASSERT_NE(CatchL, nullptr);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(CatchDest, {getBasicBlockByName(*F, "loop")}, "", &DT,
                         &LI);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  CycleInfo CI;
  CI.compute(*F);
  // The loop stays reducible, so it is kept with the same header and parent.
  EXPECT_TRUE(CI.isReducible(CI.getCycle(CatchDest)));
  EXPECT_EQ(LI.getLoopFor(CatchDest), CatchL);
  EXPECT_EQ(CatchL->getHeader(), CatchDest);
  EXPECT_EQ(CatchL->getParentLoop(),
            LI.getLoopFor(getBasicBlockByName(*F, "superloop")));
}

// The %lpad loop is entered from a deeper loop, and also from a sibling loop.
// Two backedges: one from the %lpad loop, one from its nested loop.
// %lpad has a PHI.
//
// Loops: outer.header { inner.header { inner.body }, lpad { lpad.sub } }
//
//           [entry]
//              |
//              v
//       [outer.header] <-----------------------------+
//              |             +--+                    |
//              v             |  v                    |
//   +-> [inner.header] ---> [lpad] --> [lpad.sub]    |
//   |          |             ^  ^       |  |  ^      |
//   |          v             |  +-------+  |  |      |
//   |   [inner.body] --------+             v  |      |
//   |     ^    |                   [lpad.sub.latch] -+
//   |     |    v
//   +-- [inner.latch]
TEST(BasicBlockUtils, SplitLandingPadLoopHeaderSiblingOfParent) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()

define void @test(i1 %c, i1 %d) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  invoke void @f()
          to label %inner.body unwind label %lpad

inner.body:
  %i = phi i32 [ 0, %inner.header ], [ %i.next, %inner.latch ]
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  %i.next = add i32 %i, 1
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %p = phi i32 [ %i, %inner.body ], [ 0, %inner.header ], [ 1, %lpad ],
               [ %j, %lpad.sub ]
  %lp = landingpad { ptr, i32 }
          cleanup
  invoke void @f()
          to label %lpad.sub unwind label %lpad

lpad.sub:
  %j = phi i32 [ %p, %lpad ], [ %j.next, %lpad.sub.latch ]
  invoke void @f()
          to label %lpad.sub.latch unwind label %lpad

lpad.sub.latch:
  %j.next = add i32 %j, 1
  br i1 %d, label %lpad.sub, label %outer.header
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");
  Loop *LPadL = LI.getLoopFor(LPad);
  ASSERT_NE(LPadL, nullptr);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(LPad, {getBasicBlockByName(*F, "inner.body")}, "", &DT,
                         &LI, /*MSSAU=*/nullptr, /*PreserveLCSSA=*/true);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  Loop *OuterL = LI.getLoopFor(getBasicBlockByName(*F, "outer.header"));
  EXPECT_TRUE(OuterL->isRecursivelyLCSSAForm(DT, LI));
  CycleInfo CI;
  CI.compute(*F);
  // The loop stays reducible, so it is kept with the same header and parent.
  EXPECT_TRUE(CI.isReducible(CI.getCycle(LPad)));
  EXPECT_EQ(LI.getLoopFor(LPad), LPadL);
  EXPECT_EQ(LPadL->getHeader(), LPad);
  EXPECT_EQ(LPadL->getParentLoop(), OuterL);
}

// %lpad is the header of the outermost loop. Two backedges: one from the
// innermost loop, one from the outermost one.
//
// Loops: lpad { mid { inner } }
//
//   [exit] <------------ [entry]
//     ^                     |
//     |                     v
//     |    +------------> [lpad] <-----+
//     |    |                |          |
//     |    |                v          |
//     |    |    +-------> [mid]        |
//     |    |    |           |          |
//     |    |    |           v          |
//     |    |    |        [inner] ------+
//     |    |    |         ^  |
//     |    |    |         |  v
//     |    |    |        [inner.latch]
//     |    |    |           |
//     |    |    |           v
//     |    |    +------- [mid.latch]
//     |    |                |
//     |    |                v
//     |    +------------ [outer.latch]
//     |                     |
//     +---------------------+
TEST(BasicBlockUtils, SplitLandingPadLoopHeaderEnclosingLoop) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()

define void @test(i1 %c, i1 %d) personality ptr null {
entry:
  invoke void @f()
          to label %exit unwind label %lpad

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  br label %mid

mid:
  br label %inner

inner:
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner, label %mid.latch

mid.latch:
  br i1 %d, label %mid, label %outer.latch

outer.latch:
  invoke void @f()
          to label %exit unwind label %lpad

exit:
  ret void
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");
  Loop *LPadL = LI.getLoopFor(LPad);
  ASSERT_NE(LPadL, nullptr);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(LPad, {getBasicBlockByName(*F, "inner")}, "", &DT,
                         &LI);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  // The loop is kept, and %lpad is still its header.
  EXPECT_EQ(LI.getLoopFor(LPad), LPadL);
  EXPECT_EQ(LPadL->getHeader(), LPad);
  EXPECT_TRUE(LPadL->isOutermost());
}

// The %lpad loop is entered only from a deeper loop.
//
// Loops: outer.header { inner.header { inner.body }, lpad }
//
//           [entry]
//              |
//              v
//       [outer.header] <------+
//              |              |
//              v              |
//   +-> [inner.header]        |
//   |          |              |
//   |          v              |
//   |   [inner.body] -----> [lpad]
//   |     ^    |             ^  |
//   |     |    v             +--+
//   +-- [inner.latch]
TEST(BasicBlockUtils, SplitLandingPadLoopHeaderEnteredOnlyFromPreds) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()

define void @test(i1 %c) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  call void @f()
  br label %inner.body

inner.body:
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  invoke void @f()
          to label %outer.header unwind label %lpad
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");
  Loop *LPadL = LI.getLoopFor(LPad);
  ASSERT_NE(LPadL, nullptr);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(LPad, {getBasicBlockByName(*F, "inner.body")}, "", &DT,
                         &LI);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  // The loop is kept with the same header and parent.
  EXPECT_EQ(LI.getLoopFor(LPad), LPadL);
  EXPECT_EQ(LPadL->getHeader(), LPad);
  EXPECT_EQ(LPadL->getParentLoop(),
            LI.getLoopFor(getBasicBlockByName(*F, "outer.header")));
}

// The %lpad loop is entered from a deeper loop, and also from a sibling loop.
// All predecessors of %lpad are split off together.
//
// Loops: outer.header { inner.header { inner.body }, lpad }
//
//           [entry]
//              |
//              v
//       [outer.header] <------+
//              |              |
//              v              |
//   +-> [inner.header] ---> [lpad] <-+
//   |          |             ^  |    |
//   |          v             |  +----+
//   |   [inner.body] --------+
//   |     ^    |
//   |     |    v
//   +-- [inner.latch]
TEST(BasicBlockUtils, SplitLandingPadLoopHeaderAllPredsListed) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()

define void @test(i1 %c) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  invoke void @f()
          to label %inner.body unwind label %lpad

inner.body:
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  invoke void @f()
          to label %outer.header unwind label %lpad
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");
  Loop *LPadL = LI.getLoopFor(LPad);
  ASSERT_NE(LPadL, nullptr);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(LPad,
                         {getBasicBlockByName(*F, "inner.header"),
                          getBasicBlockByName(*F, "inner.body"), LPad},
                         "", &DT, &LI);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  // The loop is kept with the same parent.
  EXPECT_EQ(LI.getLoopFor(LPad), LPadL);
  EXPECT_EQ(LPadL->getParentLoop(),
            LI.getLoopFor(getBasicBlockByName(*F, "outer.header")));
}

// %lpad is in a loop, but is not its header. It is entered from that loop, and
// also from a nested loop.
//
// Loops: outer.header { inner }
//
//          [entry]
//             |
//             v
//   +-> [outer.header] ---+
//   |         |           |
//   |         v           v
//   |      [inner] ----> [lpad]
//   |       ^  |          ^  |
//   |       |  v          |  |
//   |      [inner.latch]  |  |
//   |         |           |  |
//   |         v           |  |
//   |       [body] -------+  |
//   |         |              |
//   |         v              |
//   +-- [outer.latch] <------+
//             |
//             v
//          [exit]
TEST(BasicBlockUtils, SplitLandingPadNotLoopHeader) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()

define void @test(i1 %c, i1 %d) personality ptr null {
entry:
  br label %outer.header

outer.header:
  invoke void @f()
          to label %inner unwind label %lpad

inner:
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner, label %body

body:
  invoke void @f()
          to label %outer.latch unwind label %lpad

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  br label %outer.latch

outer.latch:
  br i1 %d, label %outer.header, label %exit

exit:
  ret void
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");
  BasicBlock *OuterHeader = getBasicBlockByName(*F, "outer.header");
  Loop *OuterL = LI.getLoopFor(OuterHeader);
  ASSERT_NE(OuterL, nullptr);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(LPad, {OuterHeader, getBasicBlockByName(*F, "inner")},
                         "", &DT, &LI);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  // The loop is kept with the same header, and %lpad is still in it.
  EXPECT_EQ(LI.getLoopFor(LPad), OuterL);
  EXPECT_EQ(OuterL->getHeader(), OuterHeader);
}

// %lpad is in a loop, but is not its header. All predecessors of %lpad are
// split off together.
//
// Loops: outer.header { inner }
//
//          [entry]
//             |
//             v
//   +-> [outer.header] ---+
//   |         |           |
//   |         v           v
//   |      [inner] ----> [lpad]
//   |       ^  |          ^  |
//   |       |  v          |  |
//   |      [inner.latch]  |  |
//   |         |           |  |
//   |         v           |  |
//   |       [body] -------+  |
//   |         |              |
//   |         v              |
//   +-- [outer.latch] <------+
//             |
//             v
//          [exit]
TEST(BasicBlockUtils, SplitLandingPadNotLoopHeaderAllPredsListed) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()

define void @test(i1 %c, i1 %d) personality ptr null {
entry:
  br label %outer.header

outer.header:
  invoke void @f()
          to label %inner unwind label %lpad

inner:
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner, label %body

body:
  invoke void @f()
          to label %outer.latch unwind label %lpad

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  br label %outer.latch

outer.latch:
  br i1 %d, label %outer.header, label %exit

exit:
  ret void
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");
  BasicBlock *OuterHeader = getBasicBlockByName(*F, "outer.header");
  Loop *OuterL = LI.getLoopFor(OuterHeader);
  ASSERT_NE(OuterL, nullptr);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(LPad,
                         {OuterHeader, getBasicBlockByName(*F, "inner"),
                          getBasicBlockByName(*F, "body")},
                         "", &DT, &LI);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  // The loop is kept with the same header, and %lpad is still in it.
  EXPECT_EQ(LI.getLoopFor(LPad), OuterL);
  EXPECT_EQ(OuterL->getHeader(), OuterHeader);
}

// The %lpad loop is entered from a deeper loop, and also from a sibling loop.
// LoopInfo is not given.
//
// Loops: outer.header { inner.header { inner.body }, lpad }
//
//           [entry]
//              |
//              v
//       [outer.header] <------+
//              |              |
//              v              |
//   +-> [inner.header] ---> [lpad] <-+
//   |          |             ^  |    |
//   |          v             |  +----+
//   |   [inner.body] --------+
//   |     ^    |
//   |     |    v
//   +-- [inner.latch]
TEST(BasicBlockUtils, SplitLandingPadLoopHeaderWithoutLoopInfo) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()

define void @test(i1 %c) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  invoke void @f()
          to label %inner.body unwind label %lpad

inner.body:
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  invoke void @f()
          to label %outer.header unwind label %lpad
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");

  EXPECT_TRUE(DT.verify());
  SplitBlockPredecessors(LPad, {getBasicBlockByName(*F, "inner.body")}, "",
                         &DT);

  EXPECT_TRUE(DT.verify());
  CycleInfo CI;
  CI.compute(*F);
  // The backedge is not separated, so the loop becomes irreducible.
  EXPECT_FALSE(CI.isReducible(CI.getCycle(LPad)));
}

// The %lpad loop has two backedges. Both are split off together.
//
// Loops: outer.header { inner.header { inner.body }, lpad }
//
//           [entry]
//              |
//              v
//       [outer.header] <-----------------+
//              |             +--+        |
//              v             |  v        |
//   +-> [inner.header] ---> [lpad] --> [lpad.body]
//   |          |             ^  ^        |
//   |          v             |  +--------+
//   |   [inner.body] --------+
//   |     ^    |
//   |     |    v
//   +-- [inner.latch]
TEST(BasicBlockUtils, SplitLandingPadLoopHeaderAllBackedgesListed) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()

define void @test(i1 %c) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  invoke void @f()
          to label %inner.body unwind label %lpad

inner.body:
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  invoke void @f()
          to label %lpad.body unwind label %lpad

lpad.body:
  invoke void @f()
          to label %outer.header unwind label %lpad
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");
  Loop *LPadL = LI.getLoopFor(LPad);
  ASSERT_NE(LPadL, nullptr);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(LPad, {LPad, getBasicBlockByName(*F, "lpad.body")}, "",
                         &DT, &LI);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  // The loop is kept with the same header and parent.
  EXPECT_EQ(LI.getLoopFor(LPad), LPadL);
  EXPECT_EQ(LPadL->getHeader(), LPad);
  EXPECT_EQ(LPadL->getParentLoop(),
            LI.getLoopFor(getBasicBlockByName(*F, "outer.header")));
}

// The %lpad loop is entered from a deeper loop, and also from a sibling loop.
// One loop predecessor and the backedge are split off together.
//
// Loops: outer.header { inner.header { inner.body }, lpad }
//
//           [entry]
//              |
//              v
//       [outer.header] <------+
//              |              |
//              v              |
//   +-> [inner.header] ---> [lpad] <-+
//   |          |             ^  |    |
//   |          v             |  +----+
//   |   [inner.body] --------+
//   |     ^    |
//   |     |    v
//   +-- [inner.latch]
TEST(BasicBlockUtils, SplitLandingPadLoopHeaderMixedPreds) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()

define void @test(i1 %c) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  invoke void @f()
          to label %inner.body unwind label %lpad

inner.body:
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  invoke void @f()
          to label %outer.header unwind label %lpad
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(LPad, {getBasicBlockByName(*F, "inner.body"), LPad},
                         "", &DT, &LI);

  EXPECT_TRUE(DT.verify());
  LI.verify();
  CycleInfo CI;
  CI.compute(*F);
  // The loop becomes irreducible, so only the enclosing loop contains %lpad.
  EXPECT_FALSE(CI.isReducible(CI.getCycle(LPad)));
  EXPECT_EQ(LI.getLoopFor(LPad),
            LI.getLoopFor(getBasicBlockByName(*F, "outer.header")));
}

// The %lpad loop has two backedges. All its loop predecessors are split off
// together with one of them. The value of %lp is used in the loop.
//
// Loops: outer.header { inner.header { inner.body }, lpad }
//
//           [entry]
//              |
//              v
//       [outer.header] <-----------------+
//              |             +--+        |
//              v             |  v        |
//   +-> [inner.header] ---> [lpad] --> [lpad.body]
//   |          |             ^  ^        |
//   |          v             |  +--------+
//   |   [inner.body] --------+
//   |     ^    |
//   |     |    v
//   +-- [inner.latch]
TEST(BasicBlockUtils, SplitLandingPadLoopHeaderAllLoopPredsAndSomeBackedges) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare void @f()
declare void @g({ ptr, i32 })

define void @test(i1 %c) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  invoke void @f()
          to label %inner.body unwind label %lpad

inner.body:
  invoke void @f()
          to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  invoke void @f()
          to label %lpad.body unwind label %lpad

lpad.body:
  invoke void @g({ ptr, i32 } %lp)
          to label %outer.header unwind label %lpad
}
)IR");
  Function *F = M->getFunction("test");
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  BasicBlock *LPad = getBasicBlockByName(*F, "lpad");

  EXPECT_TRUE(DT.verify());
  LI.verify();
  SplitBlockPredecessors(LPad,
                         {getBasicBlockByName(*F, "inner.header"),
                          getBasicBlockByName(*F, "inner.body"),
                          getBasicBlockByName(*F, "lpad.body")},
                         "", &DT, &LI, /*MSSAU=*/nullptr,
                         /*PreserveLCSSA=*/true);

  EXPECT_TRUE(DT.verify());
  Loop *OuterL = LI.getLoopFor(getBasicBlockByName(*F, "outer.header"));
  EXPECT_TRUE(OuterL->isRecursivelyLCSSAForm(DT, LI));
  // FIXME: The loop becomes two nested loops, but LoopInfo misses the inner
  // one, of which %lpad is the header.
  Loop *L = LI.getLoopFor(LPad);
  ASSERT_NE(L, nullptr);
  EXPECT_NE(L->getHeader(), LPad);
  EXPECT_EQ(L->getParentLoop(), OuterL);
}

TEST(BasicBlockUtils, SplitCriticalEdge) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @crit_edge(i1 %cond0, i1 %cond1) {
entry:
  br i1 %cond0, label %bb0, label %bb1
bb0:
  br label %bb1
bb1:
  br label %bb2
bb2:
  ret void
}
)IR");
  Function *F = M->getFunction("crit_edge");
  DominatorTree DT(*F);
  PostDominatorTree PDT(*F);

  CriticalEdgeSplittingOptions CESO(&DT, nullptr, nullptr, &PDT);
  EXPECT_EQ(1u, SplitAllCriticalEdges(*F, CESO));
  EXPECT_TRUE(DT.verify());
  EXPECT_TRUE(PDT.verify());
}

TEST(BasicBlockUtils, SplitCriticalEdgeSharedLatchMetadata) {
  for (bool UpdateDT : {false, true}) {
    for (bool UpdateLI : {false, true}) {
      for (bool MergeIdenticalEdges : {false, true}) {
        for (unsigned SuccNum : {0u, 1u, 2u, 3u}) {
          SCOPED_TRACE(testing::Message()
                       << "UpdateDT=" << UpdateDT << ", UpdateLI=" << UpdateLI
                       << ", MergeIdenticalEdges=" << MergeIdenticalEdges
                       << ", SuccNum=" << SuccNum);
          LLVMContext C;
          std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @shared_latch(i1 %enter, i32 %choice) {
entry:
  br i1 %enter, label %outer, label %exit
outer:
  br label %inner
inner:
  switch i32 %choice, label %exit [ i32 0, label %inner
                                  i32 1, label %inner
                                  i32 2, label %outer ], !llvm.loop !0
exit:
  ret void
}
!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.disable"}
)IR");
          Function *F = M->getFunction("shared_latch");
          BasicBlock *Inner = getBasicBlockByName(*F, "inner");
          BasicBlock *Outer = getBasicBlockByName(*F, "outer");
          Instruction *TI = Inner->getTerminator();
          MDNode *LoopMD = TI->getMetadata(LLVMContext::MD_loop);
          DominatorTree DT(*F);
          LoopInfo LI(DT);
          ASSERT_EQ(LoopMD, LI.getLoopFor(Inner)->getLoopID());
          ASSERT_EQ(LoopMD, LI.getLoopFor(Outer)->getLoopID());
          CriticalEdgeSplittingOptions Options(UpdateDT ? &DT : nullptr,
                                               UpdateLI ? &LI : nullptr);
          if (MergeIdenticalEdges)
            Options.setMergeIdenticalEdges();
          BasicBlock *Split = SplitCriticalEdge(TI, SuccNum, Options);
          ASSERT_NE(nullptr, Split);
          EXPECT_EQ(SuccNum == 0 && (UpdateDT || UpdateLI) ? nullptr : LoopMD,
                    Split->getTerminator()->getMetadata(LLVMContext::MD_loop));
          // The old terminator still latches at least one of the two loops.
          EXPECT_EQ(LoopMD, TI->getMetadata(LLVMContext::MD_loop));
          if (UpdateDT)
            EXPECT_TRUE(DT.verify());
          if (UpdateLI) {
            LI.verify();
            EXPECT_EQ(LoopMD, LI.getLoopFor(Inner)->getLoopID());
            EXPECT_EQ(LoopMD, LI.getLoopFor(Outer)->getLoopID());
          }
          DominatorTree FreshDT(*F);
          LoopInfo FreshLI(FreshDT);
          EXPECT_EQ(LoopMD, FreshLI.getLoopFor(Inner)->getLoopID());
          EXPECT_EQ(LoopMD, FreshLI.getLoopFor(Outer)->getLoopID());
        }
      }
    }
  }
}

TEST(BasicBlockUtils, SplitCriticalEdgeLoopMetadata) {
  for (bool UpdateDT : {false, true}) {
    for (bool UpdateLI : {false, true}) {
      for (bool Reachable : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << "UpdateDT=" << UpdateDT << ", UpdateLI=" << UpdateLI
                     << ", Reachable=" << Reachable);
        LLVMContext C;
        std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @loop(i1 %enter, i1 %again) {
entry:
  br i1 %enter, label %preheader, label %exit
preheader:
  br label %loop
loop:
  br i1 %again, label %loop, label %exit, !llvm.loop !0
exit:
  ret void
}
!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.disable"}
)IR");
        Function *F = M->getFunction("loop");
        BasicBlock *LoopBB = getBasicBlockByName(*F, "loop");
        BasicBlock *Exit = getBasicBlockByName(*F, "exit");
        if (!Reachable)
          F->getEntryBlock().getTerminator()->setSuccessor(0, Exit);
        Instruction *TI = LoopBB->getTerminator();
        MDNode *LoopMD = TI->getMetadata(LLVMContext::MD_loop);
        DominatorTree DT(*F);
        LoopInfo LI(DT);
        CriticalEdgeSplittingOptions Options(UpdateDT ? &DT : nullptr,
                                             UpdateLI ? &LI : nullptr);
        BasicBlock *Latch = SplitCriticalEdge(TI, 0, Options);
        ASSERT_NE(nullptr, Latch);
        EXPECT_EQ(LoopMD,
                  Latch->getTerminator()->getMetadata(LLVMContext::MD_loop));
        // Without usable analysis, preserve the existing conservative behavior.
        MDNode *RemainingMD =
            Reachable && (UpdateDT || UpdateLI) ? nullptr : LoopMD;
        EXPECT_EQ(RemainingMD, TI->getMetadata(LLVMContext::MD_loop));
        BasicBlock *SplitExit = SplitCriticalEdge(TI, 1, Options);
        ASSERT_NE(nullptr, SplitExit);
        EXPECT_EQ(RemainingMD, SplitExit->getTerminator()->getMetadata(
                                   LLVMContext::MD_loop));
        if (UpdateDT)
          EXPECT_TRUE(DT.verify());
        if (UpdateLI)
          LI.verify();
        if (Reachable) {
          DominatorTree FreshDT(*F);
          LoopInfo FreshLI(FreshDT);
          EXPECT_EQ(LoopMD, FreshLI.getLoopFor(LoopBB)->getLoopID());
        }
      }
    }
  }
}

TEST(BasicBlockUtils, SplitLoopCriticalEdge) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
declare i1 @predicate(ptr %p)

define ptr @Parse(ptr %gp) {
entry:
  br label %for.inc

for.inc:
  %phi = phi ptr [ %gp, %entry ], [ %cp, %while.cond ], [ %cp, %while.cond ]
  %cond = call i1 @predicate(ptr %phi)
  %inc= getelementptr inbounds i8, ptr %phi, i64 1
  br i1 %cond, label %while.cond, label %exit

while.cond:
  %cp = phi ptr [ %inc, %for.inc ], [ %incdec, %while.body ]
  %val = load i8, ptr %cp, align 1
  switch i8 %val, label %while.body [
    i8 10, label %for.inc
    i8 0, label %for.inc
  ]

while.body:
  %incdec = getelementptr inbounds i8, ptr %cp, i64 1
  br label %while.cond

exit:
  ret ptr %phi
}
)IR");
  Function *F = M->getFunction("Parse");
  DominatorTree DT(*F);
  LoopInfo LI(DT);

  CriticalEdgeSplittingOptions CESO =
      CriticalEdgeSplittingOptions(nullptr, &LI, nullptr)
          .setMergeIdenticalEdges()
          .setPreserveLCSSA();
  EXPECT_EQ(2u, SplitAllCriticalEdges(*F, CESO));

  BasicBlock *WhileBB = getBasicBlockByName(*F, "while.cond");
  BasicBlock *SplitBB = WhileBB->getTerminator()->getSuccessor(1);
  // The only 1 successor of SplitBB is %for.inc
  EXPECT_EQ(1u, SplitBB->getTerminator()->getNumSuccessors());
  // MergeIdenticalEdges: SplitBB has two identical predecessors, %while.cond.
  EXPECT_EQ(WhileBB, SplitBB->getUniquePredecessor());
  EXPECT_TRUE(SplitBB->hasNPredecessors(2));

  auto *PN = dyn_cast<PHINode>(&SplitBB->front());
  // PreserveLCSSA: should insert a PHI node in front of SplitBB
  EXPECT_NE(nullptr, PN);
  // The PHI node should have 2 identical incoming blocks.
  EXPECT_EQ(2u, PN->getNumIncomingValues());
  EXPECT_EQ(PN->getIncomingBlock(0), PN->getIncomingBlock(1));
}

TEST(BasicBlockUtils, SplitIndirectBrCriticalEdgesIgnorePHIs) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @crit_edge(ptr %tgt, i1 %cond0, i1 %cond1) {
entry:
  indirectbr ptr %tgt, [label %bb0, label %bb1, label %bb2]
bb0:
  br i1 %cond0, label %bb1, label %bb2
bb1:
  %p = phi i32 [0, %bb0], [0, %entry]
  br i1 %cond1, label %bb3, label %bb4
bb2:
  ret void
bb3:
  ret void
bb4:
  ret void
}
)IR");
  Function *F = M->getFunction("crit_edge");
  DominatorTree DT(*F);
  CycleInfo CI;
  CI.compute(*F);
  BranchProbabilityInfo BPI(*F, CI);
  BlockFrequencyInfo BFI(*F, BPI, CI);

  ASSERT_TRUE(SplitIndirectBrCriticalEdges(*F, /*IgnoreBlocksWithoutPHI=*/true,
                                           &BPI, &BFI));

  // Check that successors of the split block get their probability correct.
  BasicBlock *BB1 = getBasicBlockByName(*F, "bb1");
  BasicBlock *SplitBB = BB1->getTerminator()->getSuccessor(0);
  ASSERT_EQ(2u, SplitBB->getTerminator()->getNumSuccessors());
  EXPECT_EQ(BranchProbability(1, 2), BPI.getEdgeProbability(SplitBB, 0u));
  EXPECT_EQ(BranchProbability(1, 2), BPI.getEdgeProbability(SplitBB, 1u));

  // bb2 has no PHI, so we shouldn't split bb0 -> bb2
  BasicBlock *BB0 = getBasicBlockByName(*F, "bb0");
  ASSERT_EQ(2u, BB0->getTerminator()->getNumSuccessors());
  EXPECT_EQ(BB0->getTerminator()->getSuccessor(1),
            getBasicBlockByName(*F, "bb2"));
}

TEST(BasicBlockUtils, SplitIndirectBrCriticalEdges) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @crit_edge(ptr %tgt, i1 %cond0, i1 %cond1) {
entry:
  indirectbr ptr %tgt, [label %bb0, label %bb1, label %bb2]
bb0:
  br i1 %cond0, label %bb1, label %bb2
bb1:
  %p = phi i32 [0, %bb0], [0, %entry]
  br i1 %cond1, label %bb3, label %bb4
bb2:
  ret void
bb3:
  ret void
bb4:
  ret void
}
)IR");
  Function *F = M->getFunction("crit_edge");
  DominatorTree DT(*F);
  CycleInfo CI;
  CI.compute(*F);
  BranchProbabilityInfo BPI(*F, CI);
  BlockFrequencyInfo BFI(*F, BPI, CI);

  ASSERT_TRUE(SplitIndirectBrCriticalEdges(*F, /*IgnoreBlocksWithoutPHI=*/false,
                                           &BPI, &BFI));

  // Check that successors of the split block get their probability correct.
  BasicBlock *BB1 = getBasicBlockByName(*F, "bb1");
  BasicBlock *SplitBB = BB1->getTerminator()->getSuccessor(0);
  ASSERT_EQ(2u, SplitBB->getTerminator()->getNumSuccessors());
  EXPECT_EQ(BranchProbability(1, 2), BPI.getEdgeProbability(SplitBB, 0u));
  EXPECT_EQ(BranchProbability(1, 2), BPI.getEdgeProbability(SplitBB, 1u));

  // Should split, resulting in:
  //   bb0 -> bb2.clone; bb2 -> split1; bb2.clone -> split,
  BasicBlock *BB0 = getBasicBlockByName(*F, "bb0");
  ASSERT_EQ(2u, BB0->getTerminator()->getNumSuccessors());
  BasicBlock *BB2Clone = BB0->getTerminator()->getSuccessor(1);
  BasicBlock *BB2 = getBasicBlockByName(*F, "bb2");
  EXPECT_NE(BB2Clone, BB2);
  ASSERT_EQ(1u, BB2->getTerminator()->getNumSuccessors());
  ASSERT_EQ(1u, BB2Clone->getTerminator()->getNumSuccessors());
  EXPECT_EQ(BB2->getTerminator()->getSuccessor(0),
            BB2Clone->getTerminator()->getSuccessor(0));
}

TEST(BasicBlockUtils, SetEdgeProbability) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @edge_probability(i32 %0) {
entry:
switch i32 %0, label %LD [
  i32 700, label %L0
  i32 701, label %L1
  i32 702, label %L2
  i32 703, label %L3
  i32 704, label %L4
  i32 705, label %L5
  i32 706, label %L6
  i32 707, label %L7
  i32 708, label %L8
  i32 709, label %L9
  i32 710, label %L10
  i32 711, label %L11
  i32 712, label %L12
  i32 713, label %L13
  i32 714, label %L14
  i32 715, label %L15
  i32 716, label %L16
  i32 717, label %L17
  i32 718, label %L18
  i32 719, label %L19
], !prof !{!"branch_weights", i32 1, i32 1, i32 1, i32 1, i32 1, i32 451, i32 1,
           i32 12, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1,
           i32 1, i32 1, i32 1, i32 1, i32 1}
LD:
  unreachable
L0:
  ret void
L1:
  ret void
L2:
  ret void
L3:
  ret void
L4:
  ret void
L5:
  ret void
L6:
  ret void
L7:
  ret void
L8:
  ret void
L9:
  ret void
L10:
  ret void
L11:
  ret void
L12:
  ret void
L13:
  ret void
L14:
  ret void
L15:
  ret void
L16:
  ret void
L17:
  ret void
L18:
  ret void
L19:
  ret void
}
)IR");
  Function *F = M->getFunction("edge_probability");
  DominatorTree DT(*F);
  CycleInfo CI;
  CI.compute(*F);
  BranchProbabilityInfo BPI(*F, CI);

  // Check that the unreachable block has the minimal probability.
  const BasicBlock *EntryBB = getBasicBlockByName(*F, "entry");
  const BasicBlock *UnreachableBB = getBasicBlockByName(*F, "LD");
  EXPECT_EQ(BranchProbability::getRaw(1),
            BPI.getEdgeProbability(EntryBB, UnreachableBB));
}

TEST(BasicBlockUtils, IsPresplitCoroSuspendExitTest) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @positive_case(i32 %0) #0 {
entry:
  %save = call token @llvm.coro.save(ptr null)
  %suspend = call i8 @llvm.coro.suspend(token %save, i1 false)
  switch i8 %suspend, label %exit [
    i8 0, label %resume
    i8 1, label %destroy
  ]
resume:
  ret void
destroy:
  ret void
exit:
  call void @llvm.coro.end(ptr null, i1 false, token none)
  ret void
}

define void @notpresplit(i32 %0) {
entry:
  %save = call token @llvm.coro.save(ptr null)
  %suspend = call i8 @llvm.coro.suspend(token %save, i1 false)
  switch i8 %suspend, label %exit [
    i8 0, label %resume
    i8 1, label %destroy
  ]
resume:
  ret void
destroy:
  ret void
exit:
  call void @llvm.coro.end(ptr null, i1 false, token none)
  ret void
}

declare token @llvm.coro.save(ptr)
declare i8 @llvm.coro.suspend(token, i1)
declare void @llvm.coro.end(ptr, i1, token)

attributes #0 = { presplitcoroutine }
)IR");

  auto FindExit = [](const Function &F) -> const BasicBlock * {
    for (const auto &BB : F)
      if (BB.getName() == "exit")
        return &BB;
    return nullptr;
  };
  Function *P = M->getFunction("positive_case");
  const auto &ExitP = *FindExit(*P);
  EXPECT_TRUE(llvm::isPresplitCoroSuspendExitEdge(*ExitP.getSinglePredecessor(),
                                                  ExitP));

  Function *N = M->getFunction("notpresplit");
  const auto &ExitN = *FindExit(*N);
  EXPECT_FALSE(llvm::isPresplitCoroSuspendExitEdge(
      *ExitN.getSinglePredecessor(), ExitN));
}

TEST(BasicBlockUtils, BasicBlockPrintable) {
  std::string S;
  std::string SCheck;
  llvm::raw_string_ostream OS{S};
  llvm::raw_string_ostream OSCheck{SCheck};

  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"IR(
define void @foo() {
  br label %bb0
bb0:
  br label %.exit
.exit:
  ret void
}
)IR");

  Function *F = M->getFunction("foo");
  for (const BasicBlock &BB : *F) {
    OS << printBasicBlock(&BB);
    BB.printAsOperand(OSCheck);
    EXPECT_EQ(OS.str(), OSCheck.str());
    S.clear();
    SCheck.clear();
  }
  OS << printBasicBlock(nullptr);
  EXPECT_EQ(OS.str(), "<nullptr>");
}
