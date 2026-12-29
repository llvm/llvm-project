//===- SLPSESERegionTest.cpp - Unit tests for SLPSESERegion ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../lib/Transforms/Vectorize/SLPVectorizer/SLPSESERegion.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::slpvectorizer;

namespace {

class SLPSESERegionTest : public testing::Test {
protected:
  LLVMContext Ctx;
  std::unique_ptr<Module> M;
  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;

  Function *parseFunction(StringRef IR, StringRef FnName = "f") {
    SMDiagnostic Err;
    M = parseAssemblyString(IR, Err, Ctx);
    EXPECT_TRUE(M) << Err.getMessage();
    Function *F = M->getFunction(FnName);
    EXPECT_NE(F, nullptr);
    DT = std::make_unique<DominatorTree>(*F);
    LI = std::make_unique<LoopInfo>(*DT);
    return F;
  }

  static BasicBlock *getBlock(Function *F, StringRef Name) {
    for (BasicBlock &BB : *F)
      if (BB.getName() == Name)
        return &BB;
    return nullptr;
  }

  static Instruction *getInst(Function *F, StringRef Name) {
    for (BasicBlock &BB : *F)
      for (Instruction &I : BB)
        if (I.getName() == Name)
          return &I;
    return nullptr;
  }
};

TEST_F(SLPSESERegionTest, DiamondAndBlockMasks) {
  Function *F = parseFunction(R"(
define void @f(i1 %c0, i1 %c1) {
pre:
  %outside = add i32 0, 1
  br label %entry
entry:
  %e0 = add i32 0, 2
  br i1 %c0, label %then0, label %merge0
then0:
  %v0 = add i32 1, 2
  br label %merge0
merge0:
  br i1 %c1, label %else1, label %then1
then1:
  %v1 = add i32 3, 4
  br label %merge1
else1:
  br label %merge1
merge1:
  %v2 = add i32 5, 6
  ret void
}
)");
  Instruction *Outside = getInst(F, "outside");
  Instruction *E0 = getInst(F, "e0");
  Instruction *V0 = getInst(F, "v0");
  Instruction *V1 = getInst(F, "v1");
  Instruction *V2 = getInst(F, "v2");

  auto R = SLPSESERegion::build({V0, V1}, *DT, *LI);
  ASSERT_NE(R, nullptr);
  EXPECT_EQ(R->getEntry(), getBlock(F, "entry"));
  EXPECT_EQ(R->getExit(), getBlock(F, "merge1"));
  EXPECT_TRUE(R->hasConditionalBlocks());

  EXPECT_TRUE(R->isControlEquivalentToEntry(getBlock(F, "entry")));
  EXPECT_TRUE(R->isControlEquivalentToEntry(getBlock(F, "merge0")));
  EXPECT_TRUE(R->isControlEquivalentToEntry(getBlock(F, "merge1")));
  EXPECT_FALSE(R->isControlEquivalentToEntry(getBlock(F, "then0")));
  EXPECT_FALSE(R->isControlEquivalentToEntry(getBlock(F, "then1")));
  EXPECT_FALSE(R->isControlEquivalentToEntry(getBlock(F, "else1")));

  EXPECT_FALSE(R->isConditionalBlock(getBlock(F, "entry")));
  EXPECT_FALSE(R->isConditionalBlock(getBlock(F, "merge0")));
  EXPECT_FALSE(R->isConditionalBlock(getBlock(F, "merge1")));
  EXPECT_TRUE(R->isConditionalBlock(getBlock(F, "then0")));
  EXPECT_TRUE(R->isConditionalBlock(getBlock(F, "then1")));
  EXPECT_TRUE(R->hasConditionalLane({V0, V2}));
  EXPECT_FALSE(R->hasConditionalLane({V2}));
  EXPECT_TRUE(R->containsNonEntryInsts({V0, V1}));
  EXPECT_FALSE(R->containsNonEntryInsts({E0}));
  EXPECT_FALSE(R->containsNonEntryInsts({V0, Outside}));

  std::optional<SESELaneMaskExpr> Mask = R->buildBlockLaneMask({V0, V1}, Ctx);
  ASSERT_TRUE(Mask.has_value());
  ASSERT_EQ(Mask->Nodes.size(), 1u);
  EXPECT_EQ(Mask->Nodes[0].Kind, SESELaneMaskExpr::Node::Leaf);
  EXPECT_EQ(Mask->Nodes[0].InvertBits, APInt(2, 0b10));
  ASSERT_EQ(Mask->getNumLeaves(), 1u);
  EXPECT_EQ(Mask->LeafValues[0][0], F->getArg(0));
  EXPECT_EQ(Mask->LeafValues[0][1], F->getArg(1));
  EXPECT_EQ(*Mask, *Mask);

  // Non-instruction values stay unconditionally active.
  Value *ConstLane = ConstantInt::get(Type::getInt32Ty(Ctx), 7);
  std::optional<SESELaneMaskExpr> MixedConst =
      R->buildBlockLaneMask({V0, ConstLane}, Ctx);
  ASSERT_TRUE(MixedConst.has_value());
  EXPECT_EQ(MixedConst->LeafValues[0][0], F->getArg(0));
  EXPECT_EQ(MixedConst->LeafValues[0][1], ConstantInt::getTrue(Ctx));
  EXPECT_FALSE(*Mask == *MixedConst);

  // Out-of-region instructions fail mask construction.
  EXPECT_FALSE(R->buildBlockLaneMask({V0, Outside}, Ctx).has_value());

  std::optional<SESELaneMaskExpr> AllTrueMask =
      R->buildBlockLaneMask({V2}, Ctx);
  ASSERT_TRUE(AllTrueMask.has_value());
  EXPECT_TRUE(AllTrueMask->isAllTrue());
  TargetTransformInfo TTI(M->getDataLayout());
  auto *MaskTy = FixedVectorType::get(Type::getInt1Ty(Ctx), 2);
  EXPECT_EQ(AllTrueMask->getCost(MaskTy, TTI,
                                 TargetTransformInfo::TCK_RecipThroughput),
            0);
}

TEST_F(SLPSESERegionTest, NestedConditionAndEmitMask) {
  Function *F = parseFunction(R"(
define <2 x i1> @f(i1 %a, i1 %b, <2 x i1> %leaf0, <2 x i1> %leaf1) {
entry:
  br i1 %a, label %mid, label %exit
mid:
  br i1 %b, label %inner, label %exit
inner:
  %v0 = add i32 1, 2
  br label %exit
exit:
  %v1 = add i32 3, 4
  ret <2 x i1> zeroinitializer
}
)");
  Instruction *V0 = getInst(F, "v0");
  Instruction *V1 = getInst(F, "v1");
  auto R = SLPSESERegion::build({V0, V1}, *DT, *LI);
  ASSERT_NE(R, nullptr);

  std::optional<SESELaneMaskExpr> Mask = R->buildBlockLaneMask({V0, V1}, Ctx);
  ASSERT_TRUE(Mask.has_value());
  EXPECT_EQ(Mask->getNumLeaves(), 2u);
  EXPECT_EQ(Mask->Nodes.back().Kind, SESELaneMaskExpr::Node::LogicalAnd);

  TargetTransformInfo TTI(M->getDataLayout());
  auto *MaskTy = FixedVectorType::get(Type::getInt1Ty(Ctx), 2);
  EXPECT_TRUE(
      Mask->getCost(MaskTy, TTI, TargetTransformInfo::TCK_RecipThroughput)
          .isValid());

  IRBuilder<> Builder(getBlock(F, "exit")->getTerminator());
  Value *Emitted = Mask->emit({F->getArg(2), F->getArg(3)}, Builder);
  ASSERT_NE(Emitted, nullptr);
  auto *Sel = dyn_cast<SelectInst>(Emitted);
  ASSERT_NE(Sel, nullptr);
  EXPECT_EQ(Sel->getCondition(), F->getArg(2));
  EXPECT_EQ(Sel->getTrueValue(), F->getArg(3));
  EXPECT_TRUE(isa<ConstantAggregateZero>(Sel->getFalseValue()));
  EXPECT_FALSE(verifyFunction(*F, &errs()));
}

TEST_F(SLPSESERegionTest, OrAbsorptionAndInvertEmit) {
  Function *F = parseFunction(R"(
define void @f(i1 %a, i1 %b, <2 x i1> %leaf) {
entry:
  br i1 %a, label %join, label %rhs
rhs:
  br i1 %b, label %join, label %skip
join:
  %v0 = add i32 1, 2
  br label %exit
skip:
  %v1 = add i32 3, 4
  br label %exit
exit:
  ret void
}
)");
  Instruction *V0 = getInst(F, "v0");
  Instruction *V1 = getInst(F, "v1");
  auto R = SLPSESERegion::build({V0, V1}, *DT, *LI);
  ASSERT_NE(R, nullptr);

  // join executes on (a || (!a && b)) which absorbs to (a || b).
  // skip executes on (!a && !b).
  std::optional<SESELaneMaskExpr> Mask = R->buildBlockLaneMask({V0, V1}, Ctx);
  ASSERT_TRUE(Mask.has_value());
  EXPECT_EQ(Mask->Nodes.back().Kind, SESELaneMaskExpr::Node::LogicalOr);

  // Single-leaf partial invert emits xor with non-splat mask vector; all-ones
  // invert emits xor with splat true.
  Instruction *Term = getBlock(F, "exit")->getTerminator();
  SESELaneMaskExpr MixedLeaf;
  MixedLeaf.LeafValues.push_back({F->getArg(0), F->getArg(1)});
  MixedLeaf.Nodes.push_back(
      {SESELaneMaskExpr::Node::Leaf, 0, APInt(2, 0b01), 0, 0});
  IRBuilder<> Builder(Term);
  Value *Emitted = MixedLeaf.emit({F->getArg(2)}, Builder);
  auto *BO = dyn_cast<BinaryOperator>(Emitted);
  ASSERT_NE(BO, nullptr);
  EXPECT_EQ(BO->getOpcode(), Instruction::Xor);

  SESELaneMaskExpr AllInvertedLeaf;
  AllInvertedLeaf.LeafValues.push_back({F->getArg(0), F->getArg(1)});
  AllInvertedLeaf.Nodes.push_back(
      {SESELaneMaskExpr::Node::Leaf, 0, APInt(2, 0b11), 0, 0});
  Value *NotEmitted = AllInvertedLeaf.emit({F->getArg(2)}, Builder);
  auto *NotBO = dyn_cast<BinaryOperator>(NotEmitted);
  ASSERT_NE(NotBO, nullptr);
  EXPECT_EQ(NotBO->getOpcode(), Instruction::Xor);
  EXPECT_TRUE(isa<Constant>(NotBO->getOperand(1)));
  EXPECT_FALSE(verifyFunction(*F, &errs()));
}

TEST_F(SLPSESERegionTest, ConstantBranchAndDuplicateSuccessors) {
  Function *F = parseFunction(R"(
define void @f(i1 %c) {
entry:
  br i1 true, label %always, label %never
always:
  %a = add i32 1, 2
  br label %mid
never:
  %n = add i32 3, 4
  br label %mid
mid:
  br i1 %c, label %exit, label %exit
exit:
  %x = add i32 5, 6
  ret void
}
)");
  Instruction *A = getInst(F, "a");
  Instruction *N = getInst(F, "n");
  Instruction *X = getInst(F, "x");
  auto R = SLPSESERegion::build({A, X}, *DT, *LI);
  ASSERT_NE(R, nullptr);
  EXPECT_FALSE(R->isConditionalBlock(getBlock(F, "always")));
  EXPECT_TRUE(R->isConditionalBlock(getBlock(F, "never")));
  EXPECT_FALSE(R->isConditionalBlock(getBlock(F, "exit")));

  std::optional<SESELaneMaskExpr> Mask = R->buildBlockLaneMask({A, N}, Ctx);
  ASSERT_TRUE(Mask.has_value());
  ASSERT_EQ(Mask->getNumLeaves(), 1u);
  EXPECT_EQ(Mask->LeafValues[0][0], ConstantInt::getTrue(Ctx));
  EXPECT_EQ(Mask->LeafValues[0][1], ConstantInt::getFalse(Ctx));
  // Duplicate edges from one predecessor alongside another predecessor still
  // deduplicate cleanly.
  Function *F2 = parseFunction(R"(
define void @f(i1 %a, i1 %b, i1 %c) {
entry:
  br i1 %a, label %dup, label %alt
dup:
  br i1 %b, label %join, label %join
alt:
  br i1 %c, label %join, label %skip
join:
  %j = add i32 1, 2
  br label %exit
skip:
  %s = add i32 3, 4
  br label %exit
exit:
  ret void
}
)");
  Instruction *J = getInst(F2, "j");
  Instruction *S = getInst(F2, "s");
  auto R2 = SLPSESERegion::build({J, S}, *DT, *LI);
  ASSERT_NE(R2, nullptr);
  // join executes on (a || (!a && c)) -> (a || c), with dup deduplicated.
  std::optional<SESELaneMaskExpr> JoinMask =
      R2->buildBlockLaneMask({J, S}, Ctx);
  ASSERT_TRUE(JoinMask.has_value());
  EXPECT_EQ(JoinMask->Nodes.back().Kind, SESELaneMaskExpr::Node::LogicalOr);
}

TEST_F(SLPSESERegionTest, OrderingAndExecutionBarriers) {
  Function *F = parseFunction(R"(
declare void @may_exit()
declare ptr @llvm.stacksave.p0()

define void @f(i1 %c) {
entry:
  %e0 = add i32 1, 2
  %sp = call ptr @llvm.stacksave.p0()
  %e1 = add i32 3, 4
  br i1 %c, label %left, label %right
left:
  %l_before = add i32 4, 5
  call void @may_exit()
  %l0 = add i32 5, 6
  br label %left_cont
left_cont:
  %lc = add i32 6, 7
  br label %exit
right:
  %r0 = add i32 7, 8
  br label %exit
exit:
  %x0 = add i32 9, 10
  ret void
}
)");
  Instruction *E0 = getInst(F, "e0");
  Instruction *SP = getInst(F, "sp");
  Instruction *E1 = getInst(F, "e1");
  Instruction *LBefore = getInst(F, "l_before");
  Instruction *L0 = getInst(F, "l0");
  Instruction *LC = getInst(F, "lc");
  Instruction *R0 = getInst(F, "r0");
  Instruction *X0 = getInst(F, "x0");

  auto R = SLPSESERegion::build({L0, R0}, *DT, *LI);
  ASSERT_NE(R, nullptr);
  Instruction *EntryTerm = getBlock(F, "entry")->getTerminator();

  EXPECT_TRUE(R->canExecuteBefore(E0, E1));
  EXPECT_FALSE(R->canExecuteBefore(E1, E0));
  EXPECT_TRUE(R->canExecuteBefore(L0, X0));
  EXPECT_FALSE(R->canExecuteBefore(L0, R0));

  // Entry-local hoisting and sinking checks.
  EXPECT_TRUE(R->canExecuteBetween(E1, E0, SP));
  EXPECT_FALSE(R->canExecuteBetween(E1, E0, E1));
  EXPECT_TRUE(R->canExecuteBetween(E0, E1, E0));
  EXPECT_TRUE(R->canExecuteBetween(E0, E1, SP));
  EXPECT_FALSE(R->canExecuteBetween(E0, E1, E1));
  EXPECT_FALSE(R->canExecuteBetween(E0, E0, SP));

  EXPECT_TRUE(R->canExecuteBetween(E0, L0, E1));
  EXPECT_FALSE(R->canExecuteBetween(EntryTerm, L0, E1));
  EXPECT_TRUE(R->canExecuteBetween(EntryTerm, X0, L0));
  EXPECT_FALSE(R->canExecuteBetween(EntryTerm, R0, L0));

  // stacksave in entry blocks hoisting/sinking across it; may_exit in left
  // blocks instructions after it and in transitive successors, not before it
  // or in right.
  EXPECT_TRUE(R->hasExecutionBarrierBetween(E0, E1));
  EXPECT_TRUE(R->hasExecutionBarrierBetween(E1, E0));
  EXPECT_TRUE(R->hasExecutionBarrierBetween(E0, R0));
  EXPECT_FALSE(R->hasExecutionBarrierBetween(E1, R0));
  EXPECT_FALSE(R->hasExecutionBarrierBetween(EntryTerm, LBefore));
  EXPECT_TRUE(R->hasExecutionBarrierBetween(EntryTerm, L0));
  EXPECT_TRUE(R->hasExecutionBarrierBetween(EntryTerm, LC));
  EXPECT_FALSE(R->hasExecutionBarrierBetween(EntryTerm, R0));
  EXPECT_TRUE(R->hasExecutionBarrierBetween(EntryTerm, X0));
}

TEST_F(SLPSESERegionTest, InsideSingleLoopAndMaxMaskDepth) {
  // Region fully inside one loop iteration is valid.
  {
    Function *F = parseFunction(R"(
define void @f(i1 %c, i1 %loop_cond) {
entry:
  br label %header
header:
  br i1 %c, label %then, label %latch
then:
  %a = add i32 1, 2
  br label %latch
latch:
  %b = add i32 3, 4
  br i1 %loop_cond, label %header, label %exit
exit:
  ret void
}
)");
    auto R = SLPSESERegion::build({getInst(F, "a"), getInst(F, "b")}, *DT, *LI);
    ASSERT_NE(R, nullptr);
    EXPECT_EQ(R->getEntry(), getBlock(F, "header"));
    EXPECT_EQ(R->getExit(), getBlock(F, "latch"));
  }

  // Nesting deeper than MaxMaskDepth (4) returns std::nullopt.
  {
    Function *F = parseFunction(R"(
define void @f(i1 %c0, i1 %c1, i1 %c2, i1 %c3, i1 %c4, i1 %c5) {
b0:
  br i1 %c0, label %b1, label %exit
b1:
  br i1 %c1, label %b2, label %exit
b2:
  br i1 %c2, label %b3, label %exit
b3:
  br i1 %c3, label %b4, label %exit
b4:
  br i1 %c4, label %b5, label %exit
b5:
  br i1 %c5, label %deep, label %exit
deep:
  %a = add i32 1, 2
  br label %exit
exit:
  %b = add i32 3, 4
  ret void
}
)");
    Instruction *A = getInst(F, "a");
    Instruction *B = getInst(F, "b");
    auto R = SLPSESERegion::build({A, B}, *DT, *LI);
    ASSERT_NE(R, nullptr);
    EXPECT_FALSE(R->buildBlockLaneMask({A, B}, Ctx).has_value());
  }
}

TEST_F(SLPSESERegionTest, RejectsInvalidRegions) {
  // Empty and single-block roots.
  {
    Function *F = parseFunction(R"(
define void @f() {
entry:
  %a = add i32 1, 2
  %b = add i32 3, 4
  ret void
}
)");
    EXPECT_EQ(SLPSESERegion::build({}, *DT, *LI), nullptr);
    EXPECT_EQ(
        SLPSESERegion::build({getInst(F, "a"), getInst(F, "b")}, *DT, *LI),
        nullptr);
  }

  // Roots across different loop levels.
  {
    Function *F = parseFunction(R"(
define void @f(i1 %c) {
entry:
  %a = add i32 1, 2
  br label %loop
loop:
  %b = add i32 3, 4
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
)");
    EXPECT_EQ(
        SLPSESERegion::build({getInst(F, "a"), getInst(F, "b")}, *DT, *LI),
        nullptr);
  }

  // Side exit (ret) inside region between Entry and Exit.
  {
    Function *F = parseFunction(R"(
define void @f(i1 %c) {
entry:
  %a = add i32 1, 2
  br i1 %c, label %then, label %early
then:
  br label %exit
early:
  ret void
exit:
  %b = add i32 3, 4
  ret void
}
)");
    EXPECT_EQ(
        SLPSESERegion::build({getInst(F, "a"), getInst(F, "b")}, *DT, *LI),
        nullptr);
  }

  // Exit ending in unreachable.
  {
    Function *F = parseFunction(R"(
define void @f(i1 %c) {
entry:
  br i1 %c, label %then, label %exit
then:
  %a = add i32 1, 2
  br label %exit
exit:
  %b = add i32 3, 4
  unreachable
}
)");
    EXPECT_EQ(
        SLPSESERegion::build({getInst(F, "a"), getInst(F, "b")}, *DT, *LI),
        nullptr);
  }

  // Region exceeding the 64-block limit.
  {
    std::string IR;
    raw_string_ostream OS(IR);
    OS << "define void @f() {\nb0:\n  %a = add i32 1, 2\n  br label %b1\n";
    for (unsigned I = 1; I < 64; ++I)
      OS << "b" << I << ":\n  br label %b" << (I + 1) << "\n";
    OS << "b64:\n  %b = add i32 3, 4\n  ret void\n}\n";
    Function *F = parseFunction(IR);
    EXPECT_EQ(
        SLPSESERegion::build({getInst(F, "a"), getInst(F, "b")}, *DT, *LI),
        nullptr);
  }

  // Excluded block callback.
  {
    Function *F = parseFunction(R"(
define void @f(i1 %c) {
entry:
  br i1 %c, label %then, label %exit
then:
  %a = add i32 1, 2
  br label %exit
exit:
  %b = add i32 3, 4
  ret void
}
)");
    BasicBlock *Then = getBlock(F, "then");
    EXPECT_EQ(
        SLPSESERegion::build({getInst(F, "a"), getInst(F, "b")}, *DT, *LI,
                             [&](const BasicBlock *BB) { return BB == Then; }),
        nullptr);
  }
}

TEST_F(SLPSESERegionTest, PointerMaterialization) {
  Function *F = parseFunction(R"(
define void @f(ptr %base, i64 %idx, i1 %c) {
entry:
  %dom_gep = getelementptr inbounds i32, ptr %base, i64 %idx
  br i1 %c, label %then, label %exit
then:
  %g0 = getelementptr inbounds nuw i32, ptr %base, i64 %idx
  %g1 = getelementptr inbounds i32, ptr %g0, i64 1
  %g2 = getelementptr inbounds i32, ptr %g1, i64 1
  %g3 = getelementptr inbounds i32, ptr %g2, i64 1
  %g4 = getelementptr inbounds i32, ptr %g3, i64 1
  %dyn = add i64 %idx, 1
  %bad = getelementptr inbounds i32, ptr %base, i64 %dyn
  br label %exit
exit:
  ret void
}
)");
  Instruction *InsertPt = getBlock(F, "entry")->getTerminator();
  Instruction *DomGEP = getInst(F, "dom_gep");
  Instruction *G1 = getInst(F, "g1");
  Instruction *G3 = getInst(F, "g3");
  Instruction *G4 = getInst(F, "g4");
  Instruction *Bad = getInst(F, "bad");

  // Already-dominating pointer returns itself unchanged.
  IRBuilder<> Builder(InsertPt);
  EXPECT_TRUE(canMaterializeSESEPointerAt(DomGEP, InsertPt, *DT));
  EXPECT_EQ(materializeSESEPointerAt(DomGEP, InsertPt, /*IsConditional=*/true,
                                     *DT, Builder),
            DomGEP);

  // Depth 4 succeeds; depth 5 fails and leaves Leaves untouched.
  EXPECT_TRUE(canMaterializeSESEPointerAt(G3, InsertPt, *DT));
  SmallVector<Value *> TooDeepLeaves;
  EXPECT_FALSE(canMaterializeSESEPointerAt(G4, InsertPt, *DT, &TooDeepLeaves));
  EXPECT_TRUE(TooDeepLeaves.empty());

  SmallVector<Value *> Leaves;
  EXPECT_TRUE(canMaterializeSESEPointerAt(G1, InsertPt, *DT, &Leaves));
  EXPECT_EQ(Leaves.size(), 3u);

  // Failed materialization must not leave stale leaves behind.
  SmallVector<Value *> BadLeaves;
  EXPECT_FALSE(canMaterializeSESEPointerAt(Bad, InsertPt, *DT, &BadLeaves));
  EXPECT_TRUE(BadLeaves.empty());

  Value *CondPtr =
      materializeSESEPointerAt(G1, InsertPt,
                               /*IsConditional=*/true, *DT, Builder);
  auto *CondGEP = dyn_cast<GetElementPtrInst>(CondPtr);
  ASSERT_NE(CondGEP, nullptr);
  EXPECT_EQ(CondGEP->getParent(), getBlock(F, "entry"));
  EXPECT_EQ(CondGEP->getNoWrapFlags(), GEPNoWrapFlags::none());

  Value *UncondPtr =
      materializeSESEPointerAt(G1, InsertPt,
                               /*IsConditional=*/false, *DT, Builder);
  auto *UncondGEP = dyn_cast<GetElementPtrInst>(UncondPtr);
  ASSERT_NE(UncondGEP, nullptr);
  EXPECT_TRUE(UncondGEP->isInBounds());
  EXPECT_FALSE(verifyFunction(*F, &errs()));
}

} // namespace
