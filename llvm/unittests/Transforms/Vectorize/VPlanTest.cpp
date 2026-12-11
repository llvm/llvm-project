//===- llvm/unittests/Transforms/Vectorize/VPlanTest.cpp - VPlan tests ----===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../lib/Transforms/Vectorize/VPlan.h"
#include "../lib/Transforms/Vectorize/LoopVectorizationPlanner.h"
#include "../lib/Transforms/Vectorize/VPlanCFG.h"
#include "../lib/Transforms/Vectorize/VPlanHelpers.h"
#include "../lib/Transforms/Vectorize/VPlanUtils.h"
#include "VPlanTestBase.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "gtest/gtest.h"
#include <string>

namespace llvm {

namespace {

#define CHECK_ITERATOR(Range1, ...)                                            \
  do {                                                                         \
    std::vector<VPInstruction *> Tmp = {__VA_ARGS__};                          \
    EXPECT_EQ((size_t)std::distance(Range1.begin(), Range1.end()),             \
              Tmp.size());                                                     \
    for (auto Pair : zip(Range1, make_range(Tmp.begin(), Tmp.end())))          \
      EXPECT_EQ(&std::get<0>(Pair), std::get<1>(Pair));                        \
  } while (0)

using VPInstructionTest = VPlanTestBase;
using VPlanSCEVTest = VPlanTestIRBase;

// Extract the final segment for fixed and scalable VFs, including <1 x T>.
TEST_F(VPInstructionTest, ExtractLastSegment) {
  VPlan &Plan = getPlan();
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  AssumptionCache AC(*F);
  IRBuilder<> Builder(ScalarHeader->getTerminator());
  for (unsigned Width : {1u, 4u}) {
    auto *SegmentTy = FixedVectorType::get(Type::getInt32Ty(C), Width);
    for (ElementCount VF :
         {ElementCount::getFixed(1), ElementCount::getFixed(2),
          ElementCount::getScalable(1), ElementCount::getScalable(2)}) {
      auto *WideTy = cast<VectorType>(toVectorizedTy(SegmentTy, VF));
      VPInstruction Wide(Instruction::Freeze, {Plan.getPoison(WideTy)}, {}, {},
                         {}, "", WideTy);
      VPInstruction Extract(VPInstruction::ExtractLastSegment, {&Wide}, {}, {},
                            {}, "", SegmentTy);
      VPTransformState State(nullptr, VF, &LI, &DT, &AC, Builder, &Plan,
                             nullptr);
      Value *Input = Builder.CreateFreeze(PoisonValue::get(WideTy));
      State.set(&Wide, Input);
      Extract.execute(State);
      Value *Result = State.get(&Extract);
      EXPECT_EQ(SegmentTy, Result->getType());
      if (VF.isScalar()) {
        EXPECT_EQ(Input, Result);
      } else {
        auto *ExtractCall = cast<IntrinsicInst>(Result);
        EXPECT_EQ(Intrinsic::vector_extract, ExtractCall->getIntrinsicID());
        EXPECT_EQ(WideTy, ExtractCall->getArgOperand(0)->getType());
        auto *Index = cast<ConstantInt>(ExtractCall->getArgOperand(1));
        EXPECT_EQ(VF.isScalable() ? 0u : Width, Index->getZExtValue());
        if (VF.isScalable()) {
          auto *Splice = cast<IntrinsicInst>(ExtractCall->getArgOperand(0));
          EXPECT_EQ(Intrinsic::vector_splice_right, Splice->getIntrinsicID());
        }
      }
    }
  }
}

// Repeat whole segments for fixed/scalable VFs, including VF=1.
TEST_F(VPInstructionTest, RepeatSegment) {
  VPlan &Plan = getPlan();
  Type *Int32Ty = Type::getInt32Ty(C);
  Constant *Segment =
      ConstantDataVector::get(C, ArrayRef<uint32_t>{0, 1, 2, 3});
  Constant *Repeated =
      ConstantDataVector::get(C, ArrayRef<uint32_t>{0, 1, 2, 3, 0, 1, 2, 3});
  VPValue *Vector = Plan.getOrAddLiveIn(Segment);
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  AssumptionCache AC(*F);
  IRBuilder<> Builder(ScalarHeader->getTerminator());

  VPValue *Length = Plan.getConstantInt(32, 4);
  for (ElementCount VF :
       {ElementCount::getFixed(1), ElementCount::getFixed(2),
        ElementCount::getScalable(1), ElementCount::getScalable(2)}) {
    auto *ResultTy = VectorType::get(Int32Ty, VF * 4);
    VPInstruction Repeat(VPInstruction::RepeatSegment, {Vector, Length}, {}, {},
                         {}, "", ResultTy);
    VPTransformState State(nullptr, VF, &LI, &DT, &AC, Builder, &Plan, nullptr);
    Repeat.execute(State);
    Value *Result = State.get(&Repeat);
    EXPECT_EQ(ResultTy, Result->getType());
    if (VF.isScalable()) {
      auto *RepeatCall = cast<IntrinsicInst>(Result);
      EXPECT_EQ(Intrinsic::vector_repeat, RepeatCall->getIntrinsicID());
      Result = RepeatCall->getArgOperand(0);
    }
    EXPECT_EQ(VF.getKnownMinValue() == 1 ? Segment : Repeated, Result);
  }
}

// Preserve concrete vector types through cloning and result type inference.
TEST_F(VPInstructionTest, ConcreteVectorResultTypes) {
  Type *Int32Ty = Type::getInt32Ty(C);
  VPValue *One = getPlan().getConstantInt(32, 1);
  EXPECT_FALSE(One->hasConcreteResultType());
  for (ElementCount VF :
       {ElementCount::getFixed(2), ElementCount::getScalable(2)}) {
    auto *ResultTy = VectorType::get(Int32Ty, VF * 4);
    VPWidenRecipe Add(Instruction::Add, {One, One},
                      VPIRFlags::getDefaultFlags(Instruction::Add), {}, {},
                      ResultTy);
    EXPECT_EQ(Int32Ty, Add.getScalarType());
    EXPECT_EQ(ResultTy, Add.getResultType());
    EXPECT_TRUE(Add.hasConcreteResultType());
    EXPECT_EQ(ResultTy, Add.getWideType(VF));
    EXPECT_EQ(VF * 4, Add.getWideningVF(VF));

    VPValue *LiveIn = getPlan().getPoison(ResultTy);
    EXPECT_EQ(Int32Ty, LiveIn->getScalarType());
    EXPECT_EQ(ResultTy, LiveIn->getResultType());
    EXPECT_TRUE(LiveIn->hasConcreteResultType());
    VPInstruction MixedAdd(Instruction::Add, {LiveIn, &Add},
                           VPIRFlags::getDefaultFlags(Instruction::Add));
    EXPECT_EQ(ResultTy, MixedAdd.getResultType());

    std::unique_ptr<VPWidenRecipe> Clone(Add.clone());
    EXPECT_EQ(ResultTy, Clone->getResultType());
    VPInstruction Reverse(VPInstruction::Reverse, {Clone.get()});
    EXPECT_EQ(ResultTy, Reverse.getResultType());
    VPInstruction Cmp(Instruction::ICmp, {Clone.get(), Clone.get()},
                      VPIRFlags(CmpInst::ICMP_EQ));
    EXPECT_EQ(VectorType::get(Type::getInt1Ty(C), VF * 4), Cmp.getResultType());
  }
}

TEST_F(VPInstructionTest, ReductionStartVectorWithScaleEqualToVF) {
  VPlan &Plan = getPlan();
  Type *Int64Ty = Type::getInt64Ty(C);
  VPValue *Zero = Plan.getZero(Int64Ty);
  VPValue *Scale = Plan.getConstantInt(32, 8);
  VPInstruction Start(VPInstruction::ReductionStartVector, {Zero, Zero, Scale});

  DominatorTree DT(*F);
  LoopInfo LI(DT);
  AssumptionCache AC(*F);
  IRBuilder<> Builder(ScalarHeader->getTerminator());
  VPTransformState State(nullptr, ElementCount::getFixed(8), &LI, &DT, &AC,
                         Builder, &Plan, nullptr);

  Start.execute(State);

  EXPECT_EQ(FixedVectorType::get(Int64Ty, 1), State.get(&Start)->getType());
}

// Concrete vectors use vector storage; scalar results keep lane storage.
TEST_F(VPInstructionTest, ScalarAndConcreteVectorStorage) {
  VPlan &Plan = getPlan();
  DominatorTree DT(*F);
  LoopInfo LI(DT);
  AssumptionCache AC(*F);
  IRBuilder<> Builder(ScalarHeader->getTerminator());
  Type *Int32Ty = Type::getInt32Ty(C);
  Type *ResultTypes[] = {Int32Ty, FixedVectorType::get(Int32Ty, 1),
                         FixedVectorType::get(Int32Ty, 4),
                         ScalableVectorType::get(Int32Ty, 4)};
  for (Type *ResultTy : ResultTypes) {
    bool IsScalar = !ResultTy->isVectorTy();
    VPValue *Val = Plan.getPoison(ResultTy);
    VPInstruction Single(Instruction::Freeze, {Val}, {}, {}, {}, "", ResultTy,
                         {}, /*GeneratesSingleScalar=*/IsScalar);
    EXPECT_EQ(IsScalar, Single.doesGenerateSingleScalar());
    EXPECT_EQ(IsScalar, vputils::isSingleScalar(&Single));
    EXPECT_EQ(IsScalar, vputils::isSingleScalar(Val));

    VPTransformState State(nullptr, ElementCount::getScalable(2), &LI, &DT, &AC,
                           Builder, &Plan, nullptr);
    Single.execute(State);
    EXPECT_EQ(IsScalar, State.hasScalarValue(&Single, VPLane::getFirstLane()));
    EXPECT_EQ(!IsScalar, State.hasVectorValue(&Single));
    EXPECT_EQ(ResultTy, State.get(&Single, IsScalar)->getType());
  }
}

TEST_F(VPlanSCEVTest, GetSCEVExprForVPValueAbs) {
  const char *ModuleString = R"(
define void @f(i32 %x) {
entry:
  br label %loop
loop:
  br label %loop
}
)";

  Module &M = parseModule(ModuleString);
  Function *F = M.getFunction("f");
  BasicBlock *LoopHeader = F->getEntryBlock().getSingleSuccessor();
  doAnalysis(*F);

  Loop *L = LI->getLoopFor(LoopHeader);
  PredicatedScalarEvolution PSE(*SE, *L);
  VPlan Plan(LoopHeader, IntegerType::get(*Ctx, 32));
  Argument *X = F->getArg(0);
  VPValue *Op = Plan.getOrAddLiveIn(X);

  // is_int_min_poison is local to the call, not a global no-wrap fact.
  // Exercise both getAbsExpr flag paths; SCEV drops IsNSW for this input.
  const SCEV *XSCEV = SE->getSCEV(X);

  VPWidenIntrinsicRecipe Abs(Intrinsic::abs, {Op, Plan.getTrue()},
                             X->getType());
  EXPECT_EQ(SE->getAbsExpr(XSCEV, /*IsNSW=*/true),
            vputils::getSCEVExprForVPValue(&Abs, PSE, L));

  VPWidenIntrinsicRecipe WrappingAbs(Intrinsic::abs, {Op, Plan.getFalse()},
                                     X->getType());
  EXPECT_EQ(SE->getAbsExpr(XSCEV, /*IsNSW=*/false),
            vputils::getSCEVExprForVPValue(&WrappingAbs, PSE, L));

  // A concrete vector result cannot be represented by a scalar SCEV.
  VPInstruction Wide(Instruction::Add, {Op, Op},
                     VPIRFlags::getDefaultFlags(Instruction::Add), {}, {}, "",
                     FixedVectorType::get(X->getType(), 4));
  EXPECT_EQ(SE->getCouldNotCompute(),
            vputils::getSCEVExprForVPValue(&Wide, PSE, L));
}

TEST_F(VPInstructionTest, insertBefore) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPInstruction *I1 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I2 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I3 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);

  VPBasicBlock &VPBB1 = *getPlan().createVPBasicBlock("");
  VPBB1.appendRecipe(I1);

  I2->insertBefore(I1);
  CHECK_ITERATOR(VPBB1, I2, I1);

  I3->insertBefore(I2);
  CHECK_ITERATOR(VPBB1, I3, I2, I1);
}

TEST_F(VPInstructionTest, eraseFromParent) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPInstruction *I1 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I2 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I3 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);

  VPBasicBlock &VPBB1 = *getPlan().createVPBasicBlock("");
  VPBB1.appendRecipe(I1);
  VPBB1.appendRecipe(I2);
  VPBB1.appendRecipe(I3);

  I2->eraseFromParent();
  CHECK_ITERATOR(VPBB1, I1, I3);

  I1->eraseFromParent();
  CHECK_ITERATOR(VPBB1, I3);

  I3->eraseFromParent();
  EXPECT_TRUE(VPBB1.empty());
}

TEST_F(VPInstructionTest, moveAfter) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPInstruction *I1 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I2 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I3 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);

  VPBasicBlock &VPBB1 = *getPlan().createVPBasicBlock("");
  VPBB1.appendRecipe(I1);
  VPBB1.appendRecipe(I2);
  VPBB1.appendRecipe(I3);

  I1->moveAfter(I2);

  CHECK_ITERATOR(VPBB1, I2, I1, I3);

  VPInstruction *I4 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I5 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPBasicBlock &VPBB2 = *getPlan().createVPBasicBlock("");
  VPBB2.appendRecipe(I4);
  VPBB2.appendRecipe(I5);

  I3->moveAfter(I4);

  CHECK_ITERATOR(VPBB1, I2, I1);
  CHECK_ITERATOR(VPBB2, I4, I3, I5);
  EXPECT_EQ(I3->getParent(), I4->getParent());
}

TEST_F(VPInstructionTest, moveBefore) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPInstruction *I1 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I2 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I3 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);

  VPBasicBlock &VPBB1 = *getPlan().createVPBasicBlock("");
  VPBB1.appendRecipe(I1);
  VPBB1.appendRecipe(I2);
  VPBB1.appendRecipe(I3);

  I1->moveBefore(I3->getIterator());

  CHECK_ITERATOR(VPBB1, I2, I1, I3);

  VPInstruction *I4 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction *I5 =
      new VPInstruction(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPBasicBlock &VPBB2 = *getPlan().createVPBasicBlock("");
  VPBB2.appendRecipe(I4);
  VPBB2.appendRecipe(I5);

  I3->moveBefore(I4->getIterator());

  CHECK_ITERATOR(VPBB1, I2, I1);
  CHECK_ITERATOR(VPBB2, I3, I4, I5);
  EXPECT_EQ(I3->getParent(), I4->getParent());

  VPBasicBlock &VPBB3 = *getPlan().createVPBasicBlock("");

  I4->moveBefore(VPBB3.end());

  CHECK_ITERATOR(VPBB1, I2, I1);
  CHECK_ITERATOR(VPBB2, I3, I5);
  CHECK_ITERATOR(VPBB3, I4);
  EXPECT_EQ(&VPBB3, I4->getParent());
}

TEST_F(VPInstructionTest, setOperand) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *VPV1 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *VPV2 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPInstruction *I1 =
      new VPInstruction(Instruction::Add, {VPV1, VPV2},
                        VPIRFlags::getDefaultFlags(Instruction::Add));
  EXPECT_TRUE(VPV1->hasOneUse());
  EXPECT_EQ(I1, *VPV1->user_begin());
  EXPECT_TRUE(VPV2->hasOneUse());
  EXPECT_EQ(I1, *VPV2->user_begin());

  // Replace operand 0 (VPV1) with VPV3.
  VPValue *VPV3 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 3));
  I1->setOperand(0, VPV3);
  EXPECT_TRUE(VPV1->user_empty());
  EXPECT_TRUE(VPV2->hasOneUse());
  EXPECT_EQ(I1, *VPV2->user_begin());
  EXPECT_TRUE(VPV3->hasOneUse());
  EXPECT_EQ(I1, *VPV3->user_begin());

  // Replace operand 1 (VPV2) with VPV3.
  I1->setOperand(1, VPV3);
  EXPECT_TRUE(VPV1->user_empty());
  EXPECT_TRUE(VPV2->user_empty());
  EXPECT_EQ(2u, VPV3->getNumUsers());
  EXPECT_EQ(I1, *VPV3->user_begin());
  EXPECT_EQ(I1, *std::next(VPV3->user_begin()));

  // Replace operand 0 (VPV3) with VPV4.
  VPValue *VPV4 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 4));
  I1->setOperand(0, VPV4);
  EXPECT_TRUE(VPV3->hasOneUse());
  EXPECT_EQ(I1, *VPV3->user_begin());
  EXPECT_EQ(I1, *VPV4->user_begin());

  // Replace operand 1 (VPV3) with VPV4.
  I1->setOperand(1, VPV4);
  EXPECT_TRUE(VPV3->user_empty());
  EXPECT_EQ(I1, *VPV4->user_begin());
  EXPECT_EQ(I1, *std::next(VPV4->user_begin()));

  delete I1;
}

TEST_F(VPInstructionTest, replaceAllUsesWith) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *VPV1 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *VPV2 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPInstruction *I1 =
      new VPInstruction(Instruction::Add, {VPV1, VPV2},
                        VPIRFlags::getDefaultFlags(Instruction::Add));

  // Replace all uses of VPV1 with VPV3.
  VPValue *VPV3 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 3));
  VPV1->replaceAllUsesWith(VPV3);
  EXPECT_EQ(VPV3, I1->getOperand(0));
  EXPECT_EQ(VPV2, I1->getOperand(1));
  EXPECT_TRUE(VPV1->user_empty());
  EXPECT_TRUE(VPV2->hasOneUse());
  EXPECT_EQ(I1, *VPV2->user_begin());
  EXPECT_TRUE(VPV3->hasOneUse());
  EXPECT_EQ(I1, *VPV3->user_begin());

  // Replace all uses of VPV2 with VPV3.
  VPV2->replaceAllUsesWith(VPV3);
  EXPECT_EQ(VPV3, I1->getOperand(0));
  EXPECT_EQ(VPV3, I1->getOperand(1));
  EXPECT_TRUE(VPV1->user_empty());
  EXPECT_TRUE(VPV2->user_empty());
  EXPECT_EQ(2u, VPV3->getNumUsers());
  EXPECT_EQ(I1, *VPV3->user_begin());

  // Replace all uses of VPV3 with VPV1.
  VPV3->replaceAllUsesWith(VPV1);
  EXPECT_EQ(VPV1, I1->getOperand(0));
  EXPECT_EQ(VPV1, I1->getOperand(1));
  EXPECT_EQ(2u, VPV1->getNumUsers());
  EXPECT_EQ(I1, *VPV1->user_begin());
  EXPECT_TRUE(VPV2->user_empty());
  EXPECT_TRUE(VPV3->user_empty());

  VPInstruction *I2 =
      new VPInstruction(Instruction::Add, {VPV1, VPV2},
                        VPIRFlags::getDefaultFlags(Instruction::Add));
  EXPECT_EQ(3u, VPV1->getNumUsers());
  VPV1->replaceAllUsesWith(VPV3);
  EXPECT_EQ(3u, VPV3->getNumUsers());

  delete I1;
  delete I2;
}

TEST_F(VPInstructionTest, releaseOperandsAtDeletion) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *VPV1 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *VPV2 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPInstruction *I1 =
      new VPInstruction(Instruction::Add, {VPV1, VPV2},
                        VPIRFlags::getDefaultFlags(Instruction::Add));

  EXPECT_TRUE(VPV1->hasOneUse());
  EXPECT_EQ(I1, *VPV1->user_begin());
  EXPECT_TRUE(VPV2->hasOneUse());
  EXPECT_EQ(I1, *VPV2->user_begin());

  delete I1;

  EXPECT_TRUE(VPV1->user_empty());
  EXPECT_TRUE(VPV2->user_empty());
}

using VPBasicBlockTest = VPlanTestBase;

TEST_F(VPBasicBlockTest, getPlan) {
  {
    VPlan &Plan = getPlan();
    VPBasicBlock *VPBB1 = Plan.getEntry();
    VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
    VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");
    VPBasicBlock *VPBB4 = Plan.createVPBasicBlock("");

    //     VPBB1
    //     /   \
    // VPBB2  VPBB3
    //    \    /
    //    VPBB4
    VPBlockUtils::connectBlocks(VPBB1, VPBB2);
    VPBlockUtils::connectBlocks(VPBB1, VPBB3);
    VPBlockUtils::connectBlocks(VPBB2, VPBB4);
    VPBlockUtils::connectBlocks(VPBB3, VPBB4);
    VPBlockUtils::connectBlocks(VPBB4, Plan.getScalarHeader());

    EXPECT_EQ(&Plan, VPBB1->getPlan());
    EXPECT_EQ(&Plan, VPBB2->getPlan());
    EXPECT_EQ(&Plan, VPBB3->getPlan());
    EXPECT_EQ(&Plan, VPBB4->getPlan());
  }

  {
    VPlan &Plan = getPlan();
    VPBasicBlock *VPBB1 = Plan.getEntry();
    // VPBasicBlock is the entry into the VPlan, followed by a region.
    VPBasicBlock *R1BB1 = Plan.createVPBasicBlock("");
    VPBasicBlock *R1BB2 = Plan.createVPBasicBlock("");
    VPRegionBlock *R1 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R1", R1BB1, R1BB2);
    VPBlockUtils::connectBlocks(R1BB1, R1BB2);

    VPBlockUtils::connectBlocks(VPBB1, R1);

    VPBlockUtils::connectBlocks(R1, Plan.getScalarHeader());

    EXPECT_EQ(&Plan, VPBB1->getPlan());
    EXPECT_EQ(&Plan, R1->getPlan());
    EXPECT_EQ(&Plan, R1BB1->getPlan());
    EXPECT_EQ(&Plan, R1BB2->getPlan());
  }

  {
    VPlan &Plan = getPlan();
    VPBasicBlock *R1BB1 = Plan.createVPBasicBlock("");
    VPBasicBlock *R1BB2 = Plan.createVPBasicBlock("");
    VPRegionBlock *R1 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R1", R1BB1, R1BB2);
    VPBlockUtils::connectBlocks(R1BB1, R1BB2);

    VPBasicBlock *R2BB1 = Plan.createVPBasicBlock("");
    VPBasicBlock *R2BB2 = Plan.createVPBasicBlock("");
    VPRegionBlock *R2 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R2", R2BB1, R2BB2);
    VPBlockUtils::connectBlocks(R2BB1, R2BB2);

    VPBasicBlock *VPBB1 = Plan.getEntry();
    VPBlockUtils::connectBlocks(VPBB1, R1);
    VPBlockUtils::connectBlocks(VPBB1, R2);

    VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
    VPBlockUtils::connectBlocks(R1, VPBB2);
    VPBlockUtils::connectBlocks(R2, VPBB2);

    VPBlockUtils::connectBlocks(R2, Plan.getScalarHeader());

    EXPECT_EQ(&Plan, VPBB1->getPlan());
    EXPECT_EQ(&Plan, R1->getPlan());
    EXPECT_EQ(&Plan, R1BB1->getPlan());
    EXPECT_EQ(&Plan, R1BB2->getPlan());
    EXPECT_EQ(&Plan, R2->getPlan());
    EXPECT_EQ(&Plan, R2BB1->getPlan());
    EXPECT_EQ(&Plan, R2BB2->getPlan());
    EXPECT_EQ(&Plan, VPBB2->getPlan());
  }
}

TEST_F(VPBasicBlockTest, TraversingIteratorTest) {
  {
    // VPBasicBlocks only
    //     VPBB1
    //     /   \
    // VPBB2  VPBB3
    //    \    /
    //    VPBB4
    //
    VPlan &Plan = getPlan();
    VPBasicBlock *VPBB1 = Plan.getEntry();
    VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
    VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");
    VPBasicBlock *VPBB4 = Plan.createVPBasicBlock("");

    VPBlockUtils::connectBlocks(VPBB1, VPBB2);
    VPBlockUtils::connectBlocks(VPBB1, VPBB3);
    VPBlockUtils::connectBlocks(VPBB2, VPBB4);
    VPBlockUtils::connectBlocks(VPBB3, VPBB4);

    VPBlockDeepTraversalWrapper<const VPBlockBase *> Start(VPBB1);
    SmallVector<const VPBlockBase *> FromIterator(depth_first(Start));
    EXPECT_EQ(4u, FromIterator.size());
    EXPECT_EQ(VPBB1, FromIterator[0]);
    EXPECT_EQ(VPBB2, FromIterator[1]);

    VPBlockUtils::connectBlocks(VPBB4, Plan.getScalarHeader());
  }

  {
    // 2 consecutive regions.
    // VPBB0
    //  |
    // R1 {
    //     \
    //     R1BB1
    //    /     \   |--|
    //  R1BB2   R1BB3 -|
    //    \      /
    //     R1BB4
    //  }
    //   |
    // R2 {
    //   \
    //    R2BB1
    //      |
    //    R2BB2
    //
    VPlan &Plan = getPlan();
    VPBasicBlock *VPBB0 = Plan.getEntry();
    VPBasicBlock *R1BB1 = Plan.createVPBasicBlock("");
    VPBasicBlock *R1BB2 = Plan.createVPBasicBlock("");
    VPBasicBlock *R1BB3 = Plan.createVPBasicBlock("");
    VPBasicBlock *R1BB4 = Plan.createVPBasicBlock("");
    VPRegionBlock *R1 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R1", R1BB1, R1BB4);
    R1BB2->setParent(R1);
    R1BB3->setParent(R1);
    VPBlockUtils::connectBlocks(VPBB0, R1);
    VPBlockUtils::connectBlocks(R1BB1, R1BB2);
    VPBlockUtils::connectBlocks(R1BB1, R1BB3);
    VPBlockUtils::connectBlocks(R1BB2, R1BB4);
    VPBlockUtils::connectBlocks(R1BB3, R1BB4);
    // Cycle.
    VPBlockUtils::connectBlocks(R1BB3, R1BB3);

    VPBasicBlock *R2BB1 = Plan.createVPBasicBlock("");
    VPBasicBlock *R2BB2 = Plan.createVPBasicBlock("");
    VPRegionBlock *R2 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R2", R2BB1, R2BB2);
    VPBlockUtils::connectBlocks(R2BB1, R2BB2);
    VPBlockUtils::connectBlocks(R1, R2);

    // Successors of R1.
    SmallVector<const VPBlockBase *> FromIterator(
        VPHierarchicalChildrenIterator<VPBlockBase *>(R1),
        VPHierarchicalChildrenIterator<VPBlockBase *>::end(R1));
    EXPECT_EQ(1u, FromIterator.size());
    EXPECT_EQ(R1BB1, FromIterator[0]);

    // Predecessors of R1.
    FromIterator.clear();
    copy(VPHierarchicalChildrenIterator<VPBlockBase *, false>(R1),
         VPHierarchicalChildrenIterator<VPBlockBase *, false>::end(R1),
         std::back_inserter(FromIterator));
    EXPECT_EQ(1u, FromIterator.size());
    EXPECT_EQ(R1BB4, FromIterator[0]);

    // Predecessors of R1BB1.
    FromIterator.clear();
    copy(VPHierarchicalChildrenIterator<VPBlockBase *, false>(R1BB1),
         VPHierarchicalChildrenIterator<VPBlockBase *, false>::end(R1BB1),
         std::back_inserter(FromIterator));
    EXPECT_EQ(1u, FromIterator.size());
    EXPECT_EQ(VPBB0, FromIterator[0]);

    // Depth-first.
    VPBlockDeepTraversalWrapper<VPBlockBase *> Start(R1);
    FromIterator.clear();
    copy(df_begin(Start), df_end(Start), std::back_inserter(FromIterator));
    EXPECT_EQ(8u, FromIterator.size());
    EXPECT_EQ(R1, FromIterator[0]);
    EXPECT_EQ(R1BB1, FromIterator[1]);
    EXPECT_EQ(R1BB2, FromIterator[2]);
    EXPECT_EQ(R1BB4, FromIterator[3]);
    EXPECT_EQ(R2, FromIterator[4]);
    EXPECT_EQ(R2BB1, FromIterator[5]);
    EXPECT_EQ(R2BB2, FromIterator[6]);
    EXPECT_EQ(R1BB3, FromIterator[7]);

    // Depth-first on the inverse graph (traverse predecessors).
    FromIterator.clear();
    copy(depth_first<Inverse<VPBlockBase *>>(R2),
         std::back_inserter(FromIterator));
    EXPECT_EQ(9u, FromIterator.size());
    EXPECT_EQ(R2, FromIterator[0]);
    EXPECT_EQ(R2BB2, FromIterator[1]);
    EXPECT_EQ(R2BB1, FromIterator[2]);
    EXPECT_EQ(R1, FromIterator[3]);
    EXPECT_EQ(R1BB4, FromIterator[4]);
    EXPECT_EQ(R1BB2, FromIterator[5]);
    EXPECT_EQ(R1BB1, FromIterator[6]);
    EXPECT_EQ(VPBB0, FromIterator[7]);
    EXPECT_EQ(R1BB3, FromIterator[8]);

    // const VPBasicBlocks only.
    FromIterator.clear();
    copy(VPBlockUtils::blocksOnly<const VPBasicBlock>(depth_first(Start)),
         std::back_inserter(FromIterator));
    EXPECT_EQ(6u, FromIterator.size());
    EXPECT_EQ(R1BB1, FromIterator[0]);
    EXPECT_EQ(R1BB2, FromIterator[1]);
    EXPECT_EQ(R1BB4, FromIterator[2]);
    EXPECT_EQ(R2BB1, FromIterator[3]);
    EXPECT_EQ(R2BB2, FromIterator[4]);
    EXPECT_EQ(R1BB3, FromIterator[5]);

    // VPRegionBlocks only.
    SmallVector<VPRegionBlock *> FromIteratorVPRegion(
        VPBlockUtils::blocksOnly<VPRegionBlock>(depth_first(Start)));
    EXPECT_EQ(2u, FromIteratorVPRegion.size());
    EXPECT_EQ(R1, FromIteratorVPRegion[0]);
    EXPECT_EQ(R2, FromIteratorVPRegion[1]);

    // Post-order.
    FromIterator.clear();
    copy(post_order(Start), std::back_inserter(FromIterator));
    EXPECT_EQ(8u, FromIterator.size());
    EXPECT_EQ(R2BB2, FromIterator[0]);
    EXPECT_EQ(R2BB1, FromIterator[1]);
    EXPECT_EQ(R2, FromIterator[2]);
    EXPECT_EQ(R1BB4, FromIterator[3]);
    EXPECT_EQ(R1BB2, FromIterator[4]);
    EXPECT_EQ(R1BB3, FromIterator[5]);
    EXPECT_EQ(R1BB1, FromIterator[6]);
    EXPECT_EQ(R1, FromIterator[7]);

    VPBlockUtils::connectBlocks(R2, Plan.getScalarHeader());
  }

  {
    // 2 nested regions.
    //  VPBB1
    //    |
    //  R1 {
    //         R1BB1
    //       /        \
    //   R2 {          |
    //     \           |
    //     R2BB1       |
    //       |   \    R1BB2
    //     R2BB2-|     |
    //        \        |
    //         R2BB3   |
    //   }            /
    //      \        /
    //        R1BB3
    //  }
    //   |
    //  VPBB2
    //
    VPlan &Plan = getPlan();
    VPBasicBlock *R1BB1 = Plan.createVPBasicBlock("R1BB1");
    VPBasicBlock *R1BB2 = Plan.createVPBasicBlock("R1BB2");
    VPBasicBlock *R1BB3 = Plan.createVPBasicBlock("R1BB3");
    VPRegionBlock *R1 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R1", R1BB1, R1BB3);

    VPBasicBlock *R2BB1 = Plan.createVPBasicBlock("R2BB1");
    VPBasicBlock *R2BB2 = Plan.createVPBasicBlock("R2BB2");
    VPBasicBlock *R2BB3 = Plan.createVPBasicBlock("R2BB3");
    VPRegionBlock *R2 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R2", R2BB1, R2BB3);
    R2BB2->setParent(R2);
    VPBlockUtils::connectBlocks(R2BB1, R2BB2);
    VPBlockUtils::connectBlocks(R2BB2, R2BB1);
    VPBlockUtils::connectBlocks(R2BB2, R2BB3);

    R2->setParent(R1);
    VPBlockUtils::connectBlocks(R1BB1, R2);
    R1BB2->setParent(R1);
    VPBlockUtils::connectBlocks(R1BB1, R1BB2);
    VPBlockUtils::connectBlocks(R1BB2, R1BB3);
    VPBlockUtils::connectBlocks(R2, R1BB3);

    VPBasicBlock *VPBB1 = Plan.getEntry();
    VPBlockUtils::connectBlocks(VPBB1, R1);
    VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("VPBB2");
    VPBlockUtils::connectBlocks(R1, VPBB2);

    // Depth-first.
    VPBlockDeepTraversalWrapper<VPBlockBase *> Start(VPBB1);
    SmallVector<VPBlockBase *> FromIterator(depth_first(Start));
    EXPECT_EQ(10u, FromIterator.size());
    EXPECT_EQ(VPBB1, FromIterator[0]);
    EXPECT_EQ(R1, FromIterator[1]);
    EXPECT_EQ(R1BB1, FromIterator[2]);
    EXPECT_EQ(R2, FromIterator[3]);
    EXPECT_EQ(R2BB1, FromIterator[4]);
    EXPECT_EQ(R2BB2, FromIterator[5]);
    EXPECT_EQ(R2BB3, FromIterator[6]);
    EXPECT_EQ(R1BB3, FromIterator[7]);
    EXPECT_EQ(VPBB2, FromIterator[8]);
    EXPECT_EQ(R1BB2, FromIterator[9]);

    // Post-order.
    FromIterator.clear();
    copy(post_order(Start), std::back_inserter(FromIterator));
    EXPECT_EQ(10u, FromIterator.size());
    EXPECT_EQ(VPBB2, FromIterator[0]);
    EXPECT_EQ(R1BB3, FromIterator[1]);
    EXPECT_EQ(R2BB3, FromIterator[2]);
    EXPECT_EQ(R2BB2, FromIterator[3]);
    EXPECT_EQ(R2BB1, FromIterator[4]);
    EXPECT_EQ(R2, FromIterator[5]);
    EXPECT_EQ(R1BB2, FromIterator[6]);
    EXPECT_EQ(R1BB1, FromIterator[7]);
    EXPECT_EQ(R1, FromIterator[8]);
    EXPECT_EQ(VPBB1, FromIterator[9]);

    VPBlockUtils::connectBlocks(VPBB2, Plan.getScalarHeader());
  }

  {
    //  VPBB1
    //    |
    //  R1 {
    //    \
    //     R2 {
    //      R2BB1
    //        |
    //      R2BB2
    //   }
    //
    VPlan &Plan = getPlan();
    VPBasicBlock *R2BB1 = Plan.createVPBasicBlock("R2BB1");
    VPBasicBlock *R2BB2 = Plan.createVPBasicBlock("R2BB2");
    VPRegionBlock *R2 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R2", R2BB1, R2BB2);
    VPBlockUtils::connectBlocks(R2BB1, R2BB2);

    VPRegionBlock *R1 =
        Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(), "R1", R2, R2);
    R2->setParent(R1);

    VPBasicBlock *VPBB1 = Plan.getEntry();
    VPBlockUtils::connectBlocks(VPBB1, R1);

    // Depth-first.
    VPBlockDeepTraversalWrapper<VPBlockBase *> Start(VPBB1);
    SmallVector<VPBlockBase *> FromIterator(depth_first(Start));
    EXPECT_EQ(5u, FromIterator.size());
    EXPECT_EQ(VPBB1, FromIterator[0]);
    EXPECT_EQ(R1, FromIterator[1]);
    EXPECT_EQ(R2, FromIterator[2]);
    EXPECT_EQ(R2BB1, FromIterator[3]);
    EXPECT_EQ(R2BB2, FromIterator[4]);

    // Post-order.
    FromIterator.clear();
    copy(post_order(Start), std::back_inserter(FromIterator));
    EXPECT_EQ(5u, FromIterator.size());
    EXPECT_EQ(R2BB2, FromIterator[0]);
    EXPECT_EQ(R2BB1, FromIterator[1]);
    EXPECT_EQ(R2, FromIterator[2]);
    EXPECT_EQ(R1, FromIterator[3]);
    EXPECT_EQ(VPBB1, FromIterator[4]);

    VPBlockUtils::connectBlocks(R1, Plan.getScalarHeader());
  }

  {
    //  Nested regions with both R3 and R2 being exit nodes without successors.
    //  The successors of R1 should be used.
    //
    //  VPBB1
    //    |
    //  R1 {
    //    \
    //     R2 {
    //      \
    //      R2BB1
    //        |
    //       R3 {
    //          R3BB1
    //      }
    //   }
    //   |
    //  VPBB2
    //
    VPlan &Plan = getPlan();
    VPBasicBlock *R3BB1 = Plan.createVPBasicBlock("R3BB1");
    VPRegionBlock *R3 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R3", R3BB1, R3BB1);

    VPBasicBlock *R2BB1 = Plan.createVPBasicBlock("R2BB1");
    VPRegionBlock *R2 =
        Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(), "R2", R2BB1, R3);
    R3->setParent(R2);
    VPBlockUtils::connectBlocks(R2BB1, R3);

    VPRegionBlock *R1 =
        Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(), "R1", R2, R2);
    R2->setParent(R1);

    VPBasicBlock *VPBB1 = Plan.getEntry();
    VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("VPBB2");
    VPBlockUtils::connectBlocks(VPBB1, R1);
    VPBlockUtils::connectBlocks(R1, VPBB2);

    // Depth-first.
    VPBlockDeepTraversalWrapper<VPBlockBase *> Start(VPBB1);
    SmallVector<VPBlockBase *> FromIterator(depth_first(Start));
    EXPECT_EQ(7u, FromIterator.size());
    EXPECT_EQ(VPBB1, FromIterator[0]);
    EXPECT_EQ(R1, FromIterator[1]);
    EXPECT_EQ(R2, FromIterator[2]);
    EXPECT_EQ(R2BB1, FromIterator[3]);
    EXPECT_EQ(R3, FromIterator[4]);
    EXPECT_EQ(R3BB1, FromIterator[5]);
    EXPECT_EQ(VPBB2, FromIterator[6]);

    SmallVector<VPBlockBase *> FromIteratorVPBB;
    copy(VPBlockUtils::blocksOnly<VPBasicBlock>(depth_first(Start)),
         std::back_inserter(FromIteratorVPBB));
    EXPECT_EQ(VPBB1, FromIteratorVPBB[0]);
    EXPECT_EQ(R2BB1, FromIteratorVPBB[1]);
    EXPECT_EQ(R3BB1, FromIteratorVPBB[2]);
    EXPECT_EQ(VPBB2, FromIteratorVPBB[3]);

    // Post-order.
    FromIterator.clear();
    copy(post_order(Start), std::back_inserter(FromIterator));
    EXPECT_EQ(7u, FromIterator.size());
    EXPECT_EQ(VPBB2, FromIterator[0]);
    EXPECT_EQ(R3BB1, FromIterator[1]);
    EXPECT_EQ(R3, FromIterator[2]);
    EXPECT_EQ(R2BB1, FromIterator[3]);
    EXPECT_EQ(R2, FromIterator[4]);
    EXPECT_EQ(R1, FromIterator[5]);
    EXPECT_EQ(VPBB1, FromIterator[6]);

    // Post-order, const VPRegionBlocks only.
    VPBlockDeepTraversalWrapper<const VPBlockBase *> StartConst(VPBB1);
    SmallVector<const VPRegionBlock *> FromIteratorVPRegion;
    copy(VPBlockUtils::blocksOnly<const VPRegionBlock>(post_order(StartConst)),
         std::back_inserter(FromIteratorVPRegion));
    EXPECT_EQ(3u, FromIteratorVPRegion.size());
    EXPECT_EQ(R3, FromIteratorVPRegion[0]);
    EXPECT_EQ(R2, FromIteratorVPRegion[1]);
    EXPECT_EQ(R1, FromIteratorVPRegion[2]);

    // Post-order, VPBasicBlocks only.
    FromIterator.clear();
    copy(VPBlockUtils::blocksOnly<VPBasicBlock>(post_order(Start)),
         std::back_inserter(FromIterator));
    EXPECT_EQ(FromIterator.size(), 4u);
    EXPECT_EQ(VPBB2, FromIterator[0]);
    EXPECT_EQ(R3BB1, FromIterator[1]);
    EXPECT_EQ(R2BB1, FromIterator[2]);
    EXPECT_EQ(VPBB1, FromIterator[3]);

    VPBlockUtils::connectBlocks(VPBB2, Plan.getScalarHeader());
  }
}

TEST_F(VPBasicBlockTest, reassociateBlocks) {
  {
    // Ensure that when we reassociate a basic block, we make sure to update any
    // references to it in VPWidenPHIRecipes' incoming blocks.
    VPlan &Plan = getPlan();
    VPBasicBlock *VPBB1 = Plan.createVPBasicBlock("VPBB1");
    VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("VPBB2");
    VPBlockUtils::connectBlocks(VPBB1, VPBB2);

    IntegerType *Int32 = IntegerType::get(C, 32);
    VPValue *Val = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    auto *WidenPhi = new VPWidenPHIRecipe(ArrayRef<VPValue *>{Val});
    VPBB2->appendRecipe(WidenPhi);

    VPBasicBlock *VPBBNew = Plan.createVPBasicBlock("VPBBNew");
    VPBlockUtils::reassociateBlocks(VPBB1, VPBBNew);
    EXPECT_EQ(VPBB2->getSinglePredecessor(), VPBBNew);
    EXPECT_EQ(WidenPhi->getIncomingBlock(0), VPBBNew);
  }

  {
    // Ensure that we update VPWidenPHIRecipes that are nested inside a
    // VPRegionBlock.
    VPlan &Plan = getPlan();
    VPBasicBlock *VPBB1 = Plan.createVPBasicBlock("VPBB1");
    VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("VPBB2");
    VPRegionBlock *R1 = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                              "R1", VPBB2, VPBB2);
    VPBlockUtils::connectBlocks(VPBB1, R1);

    IntegerType *Int32 = IntegerType::get(C, 32);
    VPValue *Val = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    auto *WidenPhi = new VPWidenPHIRecipe({Val, Val});
    VPBB2->appendRecipe(WidenPhi);

    VPBasicBlock *VPBBNew = Plan.createVPBasicBlock("VPBBNew");
    VPBlockUtils::reassociateBlocks(VPBB1, VPBBNew);
    EXPECT_EQ(R1->getSinglePredecessor(), VPBBNew);
    EXPECT_EQ(WidenPhi->getIncomingBlock(0), VPBBNew);
  }
}

TEST_F(VPBasicBlockTest, splitAtEnd) {
  VPlan &Plan = getPlan();
  VPInstruction *VPI = new VPInstruction(VPInstruction::StepVector, {}, {}, {},
                                         {}, "", IntegerType::get(C, 32));
  VPBasicBlock *VPBB = Plan.createVPBasicBlock("VPBB1", VPI);
  VPBlockUtils::connectBlocks(Plan.getEntry(), VPBB);
  VPBlockUtils::connectBlocks(VPBB, Plan.getScalarHeader());
  VPBB->splitAt(VPBB->end());
  EXPECT_EQ(VPBB->size(), 1u);
  EXPECT_EQ(&VPBB->front(), VPI);
  auto *Split = cast<VPBasicBlock>(VPBB->getSingleSuccessor());
  EXPECT_TRUE(Split->empty());
  EXPECT_EQ(Split->getSingleSuccessor(), Plan.getScalarHeader());
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
TEST_F(VPBasicBlockTest, print) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *Val = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPBasicBlock *VPBB0 = Plan.getEntry();

  VPInstruction *I1 =
      new VPInstruction(Instruction::Add, {Val, Val},
                        VPIRFlags::getDefaultFlags(Instruction::Add));
  VPInstruction *I2 =
      new VPInstruction(Instruction::Sub, {I1, Val},
                        VPIRFlags::getDefaultFlags(Instruction::Sub));
  VPInstruction *I3 = new VPInstruction(Instruction::Store, {I1, I2});

  VPBasicBlock *VPBB1 = Plan.createVPBasicBlock("");
  VPBB1->appendRecipe(I1);
  VPBB1->appendRecipe(I2);
  VPBB1->appendRecipe(I3);
  VPBB1->setName("bb1");

  VPInstruction *I4 = new VPInstruction(
      Instruction::Mul, {I2, I1}, VPIRFlags::getDefaultFlags(Instruction::Mul));
  VPInstruction *I5 = new VPInstruction(Instruction::Freeze, {I4});
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBB2->appendRecipe(I4);
  VPBB2->appendRecipe(I5);
  VPBB2->setName("bb2");

  VPBlockUtils::connectBlocks(VPBB1, VPBB2);

  // Check printing an instruction without associated VPlan.
  {
    std::string I3Dump;
    raw_string_ostream OS(I3Dump);
    VPSlotTracker SlotTracker;
    cast<VPRecipeBase>(I3)->print(OS, "", SlotTracker);
    EXPECT_EQ("EMIT store <badref>, <badref>", I3Dump);
  }

  VPBlockUtils::connectBlocks(VPBB2, Plan.getScalarHeader());
  VPBlockUtils::connectBlocks(VPBB0, VPBB1);
  std::string FullDump;
  raw_string_ostream OS(FullDump);
  Plan.printDOT(OS);

  const char *ExpectedStr = R"(digraph VPlan {
graph [labelloc=t, fontsize=30; label="Vectorization Plan\n for UF\>=1\n"]
node [shape=rect, fontname=Courier, fontsize=30]
edge [fontname=Courier, fontsize=30]
compound=true
  N0 [label =
    "preheader:\l" +
    "Successor(s): bb1\l"
  ]
  N0 -> N1 [ label=""]
  N1 [label =
    "bb1:\l" +
    "  EMIT vp\<%1\> = add ir\<1\>, ir\<1\>\l" +
    "  EMIT vp\<%2\> = sub vp\<%1\>, ir\<1\>\l" +
    "  EMIT store vp\<%1\>, vp\<%2\>\l" +
    "Successor(s): bb2\l"
  ]
  N1 -> N2 [ label=""]
  N2 [label =
    "bb2:\l" +
    "  EMIT vp\<%4\> = mul vp\<%2\>, vp\<%1\>\l" +
    "  EMIT vp\<%5\> = freeze vp\<%4\>\l" +
    "Successor(s): ir-bb\<scalar.header\>\l"
  ]
  N2 -> N3 [ label=""]
  N3 [label =
    "ir-bb\<scalar.header\>:\l" +
    "No successors\l"
  ]
}
)";
  EXPECT_EQ(ExpectedStr, FullDump);

  const char *ExpectedBlock1Str = R"(bb1:
  EMIT vp<%1> = add ir<1>, ir<1>
  EMIT vp<%2> = sub vp<%1>, ir<1>
  EMIT store vp<%1>, vp<%2>
Successor(s): bb2
)";
  std::string Block1Dump;
  raw_string_ostream OS1(Block1Dump);
  VPBB1->print(OS1);
  EXPECT_EQ(ExpectedBlock1Str, Block1Dump);

  // Ensure that numbering is good when dumping the second block in isolation.
  const char *ExpectedBlock2Str = R"(bb2:
  EMIT vp<%4> = mul vp<%2>, vp<%1>
  EMIT vp<%5> = freeze vp<%4>
Successor(s): ir-bb<scalar.header>
)";
  std::string Block2Dump;
  raw_string_ostream OS2(Block2Dump);
  VPBB2->print(OS2);
  EXPECT_EQ(ExpectedBlock2Str, Block2Dump);

  {
    std::string I3Dump;
    raw_string_ostream OS(I3Dump);
    VPSlotTracker SlotTracker(&Plan);
    cast<VPRecipeBase>(I3)->print(OS, "", SlotTracker);
    EXPECT_EQ("EMIT store vp<%1>, vp<%2>", I3Dump);
  }

  {
    std::string I4Dump;
    raw_string_ostream OS(I4Dump);
    OS << *I4;
    EXPECT_EQ("EMIT vp<%4> = mul vp<%2>, vp<%1>", I4Dump);
  }
}

TEST_F(VPBasicBlockTest, printPlanWithVFsAndUFs) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *Val = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPBasicBlock *VPBB0 = Plan.getEntry();

  VPInstruction *I1 =
      new VPInstruction(Instruction::Add, {Val, Val},
                        VPIRFlags::getDefaultFlags(Instruction::Add));
  VPBasicBlock *VPBB1 = Plan.createVPBasicBlock("");
  VPBB1->appendRecipe(I1);
  VPBB1->setName("bb1");

  VPBlockUtils::connectBlocks(VPBB1, Plan.getScalarHeader());
  VPBlockUtils::connectBlocks(VPBB0, VPBB1);
  Plan.setName("TestPlan");
  Plan.addVF(ElementCount::getFixed(4));

  {
    std::string FullDump;
    raw_string_ostream OS(FullDump);
    Plan.print(OS);

    const char *ExpectedStr = R"(VPlan 'TestPlan for VF={4},UF>=1' {

preheader:
Successor(s): bb1

bb1:
  EMIT vp<%1> = add ir<1>, ir<1>
Successor(s): ir-bb<scalar.header>

ir-bb<scalar.header>:
No successors
}
)";
    EXPECT_EQ(ExpectedStr, FullDump);
  }

  {
    Plan.addVF(ElementCount::getScalable(8));
    std::string FullDump;
    raw_string_ostream OS(FullDump);
    Plan.print(OS);

    const char *ExpectedStr = R"(VPlan 'TestPlan for VF={4,vscale x 8},UF>=1' {

preheader:
Successor(s): bb1

bb1:
  EMIT vp<%1> = add ir<1>, ir<1>
Successor(s): ir-bb<scalar.header>

ir-bb<scalar.header>:
No successors
}
)";
    EXPECT_EQ(ExpectedStr, FullDump);
  }

  {
    Plan.setUF(4);
    std::string FullDump;
    raw_string_ostream OS(FullDump);
    Plan.print(OS);

    const char *ExpectedStr = R"(VPlan 'TestPlan for VF={4,vscale x 8},UF={4}' {

preheader:
Successor(s): bb1

bb1:
  EMIT vp<%1> = add ir<1>, ir<1>
Successor(s): ir-bb<scalar.header>

ir-bb<scalar.header>:
No successors
}
)";
    EXPECT_EQ(ExpectedStr, FullDump);
  }
}

TEST_F(VPBasicBlockTest, cloneAndPrint) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB0 = Plan.getEntry();

  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *Val = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));

  VPInstruction *I1 =
      new VPInstruction(Instruction::Add, {Val, Val},
                        VPIRFlags::getDefaultFlags(Instruction::Add));
  VPInstruction *I2 =
      new VPInstruction(Instruction::Sub, {I1, Val},
                        VPIRFlags::getDefaultFlags(Instruction::Sub));
  VPInstruction *I3 = new VPInstruction(Instruction::Store, {I1, I2});

  VPBasicBlock *VPBB1 = Plan.createVPBasicBlock("");
  VPBB1->appendRecipe(I1);
  VPBB1->appendRecipe(I2);
  VPBB1->appendRecipe(I3);
  VPBB1->setName("bb1");
  VPBlockUtils::connectBlocks(VPBB0, VPBB1);

  const char *ExpectedStr = R"(digraph VPlan {
graph [labelloc=t, fontsize=30; label="Vectorization Plan\n for UF\>=1\n"]
node [shape=rect, fontname=Courier, fontsize=30]
edge [fontname=Courier, fontsize=30]
compound=true
  N0 [label =
    "preheader:\l" +
    "Successor(s): bb1\l"
  ]
  N0 -> N1 [ label=""]
  N1 [label =
    "bb1:\l" +
    "  EMIT vp\<%1\> = add ir\<1\>, ir\<1\>\l" +
    "  EMIT vp\<%2\> = sub vp\<%1\>, ir\<1\>\l" +
    "  EMIT store vp\<%1\>, vp\<%2\>\l" +
    "No successors\l"
  ]
}
)";
  // Check that printing a cloned plan produces the same output.
  std::string FullDump;
  raw_string_ostream OS(FullDump);
  VPlan *Clone = Plan.duplicate();
  Clone->printDOT(OS);
  EXPECT_EQ(ExpectedStr, FullDump);
  delete Clone;
}
#endif

using VPRecipeTest = VPlanTestBase;

namespace {
template <typename RecipeT, typename T, typename... Rest>
void checkVPRecipeCastImpl(RecipeT *R) {
  // Direct checks on recipe pointer
  EXPECT_TRUE(isa<T>(R));
  EXPECT_EQ(R, dyn_cast<T>(R));
  (void)cast<T>(R); // Verify cast succeeds (asserts on failure)

  // Check through base pointer
  VPRecipeBase *BaseR = R;
  EXPECT_TRUE(isa<T>(BaseR));
  EXPECT_EQ(R, dyn_cast<T>(BaseR));
  (void)cast<T>(BaseR);

  // Check through const base pointer
  const VPRecipeBase *ConstBaseR = R;
  EXPECT_TRUE(isa<T>(ConstBaseR));
  EXPECT_EQ(R, dyn_cast<T>(ConstBaseR));
  (void)cast<T>(ConstBaseR);

  if constexpr (sizeof...(Rest) > 0)
    checkVPRecipeCastImpl<RecipeT, Rest...>(R);
}
} // namespace

TEST_F(VPRecipeTest, CastVPInstructionToVPUser) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPlan &Plan = getPlan();
  VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPInstruction Recipe(Instruction::Add, {Op1, Op2},
                       VPIRFlags::getDefaultFlags(Instruction::Add));

  checkVPRecipeCastImpl<VPInstruction, VPUser, VPIRMetadata>(&Recipe);
}

TEST_F(VPRecipeTest, CastVPWidenRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  auto *AI = BinaryOperator::CreateAdd(PoisonValue::get(Int32),
                                       PoisonValue::get(Int32));
  VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  SmallVector<VPValue *, 2> Args;
  Args.push_back(Op1);
  Args.push_back(Op2);
  VPWidenRecipe WidenR(*AI, Args, VPIRFlags::getDefaultFlags(AI->getOpcode()));

  checkVPRecipeCastImpl<VPWidenRecipe, VPUser, VPIRMetadata>(&WidenR);
  delete AI;
}

TEST_F(VPRecipeTest, CastVPWidenCallRecipeToVPUserAndVPRecipeBase) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  FunctionType *FTy = FunctionType::get(Int32, false);
  Function *Fn = Function::Create(FTy, GlobalValue::ExternalLinkage, 0);
  auto *Call = CallInst::Create(FTy, Fn);
  VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPValue *CalledFn = Plan.getOrAddLiveIn(Call->getCalledFunction());
  SmallVector<VPValue *, 2> Args;
  Args.push_back(Op1);
  Args.push_back(Op2);
  Args.push_back(CalledFn);
  VPWidenCallRecipe Recipe(Call, Fn, Args);

  checkVPRecipeCastImpl<VPWidenCallRecipe, VPUser, VPIRMetadata>(&Recipe);

  VPValue *VPV = &Recipe;
  EXPECT_TRUE(VPV->getDefiningRecipe());
  EXPECT_EQ(&Recipe, VPV->getDefiningRecipe());

  delete Call;
  delete Fn;
}

TEST_F(VPRecipeTest, CastVPWidenGEPRecipeToVPUserAndVPDef) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  PointerType *Int32Ptr = PointerType::get(C, 0);
  auto *GEP = GetElementPtrInst::Create(Int32, PoisonValue::get(Int32Ptr),
                                        PoisonValue::get(Int32));
  VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  SmallVector<VPValue *, 4> Args;
  Args.push_back(Op1);
  Args.push_back(Op2);
  VPWidenGEPRecipe Recipe(GEP->getSourceElementType(), Args, {}, {}, GEP);

  checkVPRecipeCastImpl<VPWidenGEPRecipe, VPUser>(&Recipe);

  VPValue *VPV = &Recipe;
  EXPECT_EQ(&Recipe, VPV->getDefiningRecipe());

  delete GEP;
}

TEST_F(VPRecipeTest, CastVPWidenCastRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  IntegerType *Int64 = IntegerType::get(C, 64);
  auto *Cast = CastInst::CreateZExtOrBitCast(PoisonValue::get(Int32), Int64);
  VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPWidenCastRecipe Recipe(Instruction::ZExt, Op1, Int64, Cast,
                           VPIRFlags::getDefaultFlags(Instruction::ZExt));

  checkVPRecipeCastImpl<VPWidenCastRecipe, VPUser, VPIRMetadata>(&Recipe);
  delete Cast;
}

TEST_F(VPRecipeTest, CastVPWidenIntrinsicRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPWidenIntrinsicRecipe Recipe(Intrinsic::smax, {Op1, Op2}, Int32);

  checkVPRecipeCastImpl<VPWidenIntrinsicRecipe, VPUser, VPIRMetadata>(&Recipe);
}

TEST_F(VPRecipeTest, CastVPBlendRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  auto *Phi = PHINode::Create(Int32, 1);

  VPValue *I1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *I2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPValue *M2 = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
  SmallVector<VPValue *, 4> Args;
  Args.push_back(I1);
  Args.push_back(I2);
  Args.push_back(M2);
  VPBlendRecipe Recipe(Phi, Args, {}, {});

  checkVPRecipeCastImpl<VPBlendRecipe, VPUser>(&Recipe);

  delete Phi;
}

TEST_F(VPRecipeTest, CastVPInterleaveRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *Addr = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  InterleaveGroup<Instruction> IG(4, false, Align(4));
  VPInterleaveRecipe Recipe(&IG, Addr, {}, Mask, false, {}, DebugLoc());

  checkVPRecipeCastImpl<VPInterleaveRecipe, VPUser, VPIRMetadata>(&Recipe);
}

TEST_F(VPRecipeTest, CastVPReplicateRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  FunctionType *FTy = FunctionType::get(Int32, false);
  Function *Fn = Function::Create(FTy, GlobalValue::ExternalLinkage, 0);
  auto *Call = CallInst::Create(FTy, Fn);
  VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPValue *CalledFn = Plan.getOrAddLiveIn(Call->getCalledFunction());
  SmallVector<VPValue *, 4> Args;
  Args.push_back(Op1);
  Args.push_back(Op2);
  Args.push_back(CalledFn);
  VPReplicateRecipe Recipe(Call, make_range(Args.begin(), Args.end()), true);

  checkVPRecipeCastImpl<VPReplicateRecipe, VPUser, VPIRMetadata>(&Recipe);

  delete Call;
  delete Fn;
}

TEST_F(VPRecipeTest, CastVPBranchOnMaskRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPBranchOnMaskRecipe Recipe(Mask, {});

  checkVPRecipeCastImpl<VPBranchOnMaskRecipe, VPUser>(&Recipe);
}

TEST_F(VPRecipeTest, CastVPWidenMemoryRecipeToVPUserAndVPRecipeBase) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  PointerType *Int32Ptr = PointerType::get(C, 0);
  auto *Load =
      new LoadInst(Int32, PoisonValue::get(Int32Ptr), "", false, Align(1));
  VPValue *Addr = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
  VPWidenLoadRecipe Recipe(*Load, Addr, Mask, true, Load->getAlign(), {}, {});

  checkVPRecipeCastImpl<VPWidenLoadRecipe, VPUser, VPIRMetadata>(&Recipe);

  VPValue *VPV = Recipe.getVPSingleValue();
  EXPECT_EQ(&Recipe, VPV->getDefiningRecipe());

  delete Load;
}

TEST_F(VPRecipeTest, CastVPInterleaveEVLRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *Addr = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPValue *EVL = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 8));
  InterleaveGroup<Instruction> IG(4, false, Align(4));
  VPInterleaveRecipe BaseRecipe(&IG, Addr, {}, Mask, false, {}, DebugLoc());
  VPInterleaveEVLRecipe Recipe(BaseRecipe, *EVL, Mask);

  checkVPRecipeCastImpl<VPInterleaveEVLRecipe, VPUser, VPIRMetadata>(&Recipe);
}

TEST_F(VPRecipeTest, CastVPWidenLoadEVLRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  PointerType *Int32Ptr = PointerType::get(C, 0);
  auto *Load =
      new LoadInst(Int32, PoisonValue::get(Int32Ptr), "", false, Align(1));
  VPValue *Addr = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
  VPValue *EVL = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 8));
  VPWidenLoadRecipe BaseLoad(*Load, Addr, Mask, true, Load->getAlign(), {}, {});
  VPWidenLoadEVLRecipe Recipe(BaseLoad, Addr, *EVL, Mask);

  checkVPRecipeCastImpl<VPWidenLoadEVLRecipe, VPUser, VPIRMetadata>(&Recipe);

  delete Load;
}

TEST_F(VPRecipeTest, CastVPWidenStoreRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  PointerType *Int32Ptr = PointerType::get(C, 0);
  auto *Store = new StoreInst(PoisonValue::get(Int32),
                              PoisonValue::get(Int32Ptr), false, Align(1));
  VPValue *Addr = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *StoredVal = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 42));
  VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
  VPWidenStoreRecipe Recipe(*Store, Addr, StoredVal, Mask, true,
                            Store->getAlign(), {}, {});

  checkVPRecipeCastImpl<VPWidenStoreRecipe, VPUser, VPIRMetadata>(&Recipe);

  delete Store;
}

TEST_F(VPRecipeTest, CastVPWidenStoreEVLRecipeToVPUser) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);
  PointerType *Int32Ptr = PointerType::get(C, 0);
  auto *Store = new StoreInst(PoisonValue::get(Int32),
                              PoisonValue::get(Int32Ptr), false, Align(1));
  VPValue *Addr = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *StoredVal = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 42));
  VPValue *EVL = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 8));
  VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
  VPWidenStoreRecipe BaseStore(*Store, Addr, StoredVal, Mask, true,
                               Store->getAlign(), {}, {});
  VPWidenStoreEVLRecipe Recipe(BaseStore, Addr, StoredVal, *EVL, Mask);

  checkVPRecipeCastImpl<VPWidenStoreEVLRecipe, VPUser, VPIRMetadata>(&Recipe);

  delete Store;
}

TEST_F(VPRecipeTest, MayHaveSideEffectsAndMayReadWriteMemory) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  PointerType *Int32Ptr = PointerType::get(C, 0);
  VPlan &Plan = getPlan();

  {
    auto *AI = BinaryOperator::CreateAdd(PoisonValue::get(Int32),
                                         PoisonValue::get(Int32));
    VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    SmallVector<VPValue *, 2> Args;
    Args.push_back(Op1);
    Args.push_back(Op2);
    VPWidenRecipe Recipe(*AI, Args,
                         VPIRFlags::getDefaultFlags(AI->getOpcode()));
    EXPECT_FALSE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_FALSE(Recipe.mayReadOrWriteMemory());
    delete AI;
  }

  {
    auto *GEP = GetElementPtrInst::Create(Int32, PoisonValue::get(Int32Ptr),
                                          PoisonValue::get(Int32));
    VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    SmallVector<VPValue *, 4> Args;
    Args.push_back(Op1);
    Args.push_back(Op2);
    VPWidenGEPRecipe Recipe(GEP->getSourceElementType(), Args, {}, {}, GEP);
    EXPECT_FALSE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_FALSE(Recipe.mayReadOrWriteMemory());
    delete GEP;
  }

  {
    VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));

    VPBranchOnMaskRecipe Recipe(Mask, {});
    EXPECT_TRUE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_FALSE(Recipe.mayReadOrWriteMemory());
  }

  {
    VPValue *ChainOp = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    VPValue *VecOp = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    VPValue *CondOp = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
    VPReductionRecipe Recipe(RecurKind::Add, FastMathFlags(), ChainOp, VecOp,
                             CondOp, RdxUnordered{});
    EXPECT_FALSE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_FALSE(Recipe.mayReadOrWriteMemory());
  }

  {
    VPValue *ChainOp = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    VPValue *VecOp = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    VPValue *CondOp = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
    VPReductionRecipe Recipe(RecurKind::Add, FastMathFlags(), ChainOp, VecOp,
                             CondOp, RdxUnordered{});
    VPValue *EVL = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 4));
    VPReductionEVLRecipe EVLRecipe(Recipe, *EVL, CondOp);
    EXPECT_FALSE(EVLRecipe.mayHaveSideEffects());
    EXPECT_FALSE(EVLRecipe.mayReadFromMemory());
    EXPECT_FALSE(EVLRecipe.mayWriteToMemory());
    EXPECT_FALSE(EVLRecipe.mayReadOrWriteMemory());
  }

  {
    auto *Load =
        new LoadInst(Int32, PoisonValue::get(Int32Ptr), "", false, Align(1));
    VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
    VPValue *Addr = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    VPWidenLoadRecipe Recipe(*Load, Addr, Mask, true, Load->getAlign(), {}, {});
    EXPECT_FALSE(Recipe.mayHaveSideEffects());
    EXPECT_TRUE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_TRUE(Recipe.mayReadOrWriteMemory());
    delete Load;
  }

  {
    auto *Store = new StoreInst(PoisonValue::get(Int32),
                                PoisonValue::get(Int32Ptr), false, Align(1));
    VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
    VPValue *Addr = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    VPValue *StoredV = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 3));
    VPWidenStoreRecipe Recipe(*Store, Addr, StoredV, Mask, false,
                              Store->getAlign(), {}, {});
    EXPECT_TRUE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_TRUE(Recipe.mayWriteToMemory());
    EXPECT_TRUE(Recipe.mayReadOrWriteMemory());
    delete Store;
  }

  {
    FunctionType *FTy = FunctionType::get(Int32, false);
    Function *Fn = Function::Create(FTy, GlobalValue::ExternalLinkage, 0);
    auto *Call = CallInst::Create(FTy, Fn);
    VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    VPValue *CalledFn = Plan.getOrAddLiveIn(Call->getCalledFunction());
    SmallVector<VPValue *, 3> Args;
    Args.push_back(Op1);
    Args.push_back(Op2);
    Args.push_back(CalledFn);
    VPWidenCallRecipe Recipe(Call, Fn, Args);
    EXPECT_TRUE(Recipe.mayHaveSideEffects());
    EXPECT_TRUE(Recipe.mayReadFromMemory());
    EXPECT_TRUE(Recipe.mayWriteToMemory());
    EXPECT_TRUE(Recipe.mayReadOrWriteMemory());
    delete Call;
    delete Fn;
  }

  {
    // Test for a call to a function without side-effects.
    Module M("", C);
    PointerType *PtrTy = PointerType::get(C, 0);
    Function *TheFn =
        Intrinsic::getOrInsertDeclaration(&M, Intrinsic::thread_pointer, PtrTy);

    auto *Call = CallInst::Create(TheFn->getFunctionType(), TheFn);
    VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    VPValue *CalledFn = Plan.getOrAddLiveIn(Call->getCalledFunction());
    SmallVector<VPValue *, 3> Args;
    Args.push_back(Op1);
    Args.push_back(Op2);
    Args.push_back(CalledFn);
    VPWidenCallRecipe Recipe(Call, TheFn, Args, VPIRFlags(), VPIRMetadata());
    EXPECT_FALSE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_FALSE(Recipe.mayReadOrWriteMemory());
    delete Call;
  }

  {
    VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    VPScalarIVStepsRecipe Recipe(Op1, Op2, Op2, Instruction::BinaryOpsEnd);
    EXPECT_FALSE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_FALSE(Recipe.mayReadOrWriteMemory());
  }

  {
    VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    VPValue *Op2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
    VPInstruction VPInst(Instruction::Add, {Op1, Op2},
                         VPIRFlags::getDefaultFlags(Instruction::Add));
    VPRecipeBase &Recipe = VPInst;
    EXPECT_FALSE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_FALSE(Recipe.mayReadOrWriteMemory());
  }
  {
    VPValue *Op1 = Plan.getConstantInt(Int32, 1);
    VPInstruction VPInst(Instruction::FNeg, {Op1},
                         VPIRFlags::getDefaultFlags(Instruction::FNeg));
    VPRecipeBase &Recipe = VPInst;
    EXPECT_FALSE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_FALSE(Recipe.mayReadOrWriteMemory());
  }
  {
    VPValue *Op1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
    VPPredInstPHIRecipe Recipe(Op1, {});
    EXPECT_FALSE(Recipe.mayHaveSideEffects());
    EXPECT_FALSE(Recipe.mayReadFromMemory());
    EXPECT_FALSE(Recipe.mayWriteToMemory());
    EXPECT_FALSE(Recipe.mayReadOrWriteMemory());
  }
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
TEST_F(VPRecipeTest, dumpRecipeInPlan) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB0 = Plan.getEntry();
  VPBasicBlock *VPBB1 = Plan.createVPBasicBlock("");
  VPBlockUtils::connectBlocks(VPBB1, Plan.getScalarHeader());
  VPBlockUtils::connectBlocks(VPBB0, VPBB1);

  IntegerType *Int32 = IntegerType::get(C, 32);
  auto *AI = BinaryOperator::CreateAdd(PoisonValue::get(Int32),
                                       PoisonValue::get(Int32));
  AI->setName("a");
  SmallVector<VPValue *, 2> Args;
  VPValue *ExtVPV1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *ExtVPV2 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 2));
  Args.push_back(ExtVPV1);
  Args.push_back(ExtVPV2);
  VPWidenRecipe *WidenR =
      new VPWidenRecipe(*AI, Args, VPIRFlags::getDefaultFlags(AI->getOpcode()));
  VPBB1->appendRecipe(WidenR);

  {
    // Use EXPECT_EXIT to capture stderr and compare against expected output.
    //
    // Test VPValue::dump().
    VPValue *VPV = WidenR;
    EXPECT_EXIT(
        {
          VPV->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "WIDEN ir<%a> = add ir<1>, ir<2>");

    VPRecipeBase *Def = WidenR;
    EXPECT_EXIT(
        {
          Def->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "WIDEN ir<%a> = add ir<1>, ir<2>");

    EXPECT_EXIT(
        {
          WidenR->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "WIDEN ir<%a> = add ir<1>, ir<2>");

    // Test VPRecipeBase::dump().
    VPRecipeBase *R = WidenR;
    EXPECT_EXIT(
        {
          R->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "WIDEN ir<%a> = add ir<1>, ir<2>");
  }

  // Avoid use-after-free of AI when the VPlan destructor is called.
  WidenR->eraseFromParent();

  delete AI;
}

TEST_F(VPRecipeTest, dumpRecipeUnnamedVPValuesInPlan) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB0 = Plan.getEntry();
  VPBasicBlock *VPBB1 = Plan.createVPBasicBlock("");
  VPBlockUtils::connectBlocks(VPBB1, Plan.getScalarHeader());
  VPBlockUtils::connectBlocks(VPBB0, VPBB1);

  IntegerType *Int32 = IntegerType::get(C, 32);
  auto *AI = BinaryOperator::CreateAdd(PoisonValue::get(Int32),
                                       PoisonValue::get(Int32));
  AI->setName("a");
  SmallVector<VPValue *, 2> Args;
  VPValue *ExtVPV1 = Plan.getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *ExtVPV2 = Plan.getOrAddLiveIn(AI);
  Args.push_back(ExtVPV1);
  Args.push_back(ExtVPV2);
  VPInstruction *I1 =
      new VPInstruction(Instruction::Add, {ExtVPV1, ExtVPV2},
                        VPIRFlags::getDefaultFlags(Instruction::Add));
  VPInstruction *I2 = new VPInstruction(
      Instruction::Mul, {I1, I1}, VPIRFlags::getDefaultFlags(Instruction::Mul));
  VPBB1->appendRecipe(I1);
  VPBB1->appendRecipe(I2);

  // Check printing I1.
  {
    // Use EXPECT_EXIT to capture stderr and compare against expected output.
    //
    // Test VPValue::dump().
    VPValue *VPV = I1;
    EXPECT_EXIT(
        {
          VPV->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "EMIT vp<%1> = add ir<1>, ir<%a>");

    // Test VPRecipeBase::dump().
    VPRecipeBase *R = I1;
    EXPECT_EXIT(
        {
          R->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "EMIT vp<%1> = add ir<1>, ir<%a>");
  }
  // Check printing I2.
  {
    // Use EXPECT_EXIT to capture stderr and compare against expected output.
    //
    // Test VPValue::dump().
    VPValue *VPV = I2;
    EXPECT_EXIT(
        {
          VPV->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "EMIT vp<%2> = mul vp<%1>, vp<%1>");

    // Test VPRecipeBase::dump().
    VPRecipeBase *R = I2;
    EXPECT_EXIT(
        {
          R->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "EMIT vp<%2> = mul vp<%1>, vp<%1>");
  }

  // Avoid use-after-free of AI when the VPlan destructor is called.
  I2->eraseFromParent();
  I1->eraseFromParent();

  delete AI;
}

TEST_F(VPRecipeTest, dumpRecipeUnnamedVPValuesNotInPlanOrBlock) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  auto *AI = BinaryOperator::CreateAdd(PoisonValue::get(Int32),
                                       PoisonValue::get(Int32));
  AI->setName("a");
  VPValue *ExtVPV1 = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *ExtVPV2 = getPlan().getOrAddLiveIn(AI);

  VPInstruction *I1 =
      new VPInstruction(Instruction::Add, {ExtVPV1, ExtVPV2},
                        VPIRFlags::getDefaultFlags(Instruction::Add));
  VPInstruction *I2 = new VPInstruction(
      Instruction::Mul, {I1, I1}, VPIRFlags::getDefaultFlags(Instruction::Mul));

  // Check printing I1.
  {
    // Use EXPECT_EXIT to capture stderr and compare against expected output.
    //
    // Test VPValue::dump().
    VPValue *VPV = I1;
    EXPECT_EXIT(
        {
          VPV->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "EMIT <badref> = add ir<1>, ir<%a>");

    // Test VPRecipeBase::dump().
    VPRecipeBase *R = I1;
    EXPECT_EXIT(
        {
          R->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "EMIT <badref> = add ir<1>, ir<%a>");
  }
  // Check printing I2.
  {
    // Use EXPECT_EXIT to capture stderr and compare against expected output.
    //
    // Test VPValue::dump().
    VPValue *VPV = I2;
    EXPECT_EXIT(
        {
          VPV->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "EMIT <badref> = mul <badref>, <badref>");

    // Test VPRecipeBase::dump().
    VPRecipeBase *R = I2;
    EXPECT_EXIT(
        {
          R->dump();
          exit(0);
        },
        testing::ExitedWithCode(0), "EMIT <badref> = mul <badref>, <badref>");
  }

  delete I2;
  delete I1;
  delete AI;
}

#endif

TEST_F(VPRecipeTest, CastVPReductionRecipeToVPUser) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *ChainOp = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *VecOp = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPValue *CondOp = getPlan().getOrAddLiveIn(ConstantInt::getTrue(C));
  VPReductionRecipe Recipe(RecurKind::Add, FastMathFlags(), ChainOp, VecOp,
                           CondOp, RdxUnordered{});
  checkVPRecipeCastImpl<VPReductionRecipe, VPUser>(&Recipe);
  EXPECT_TRUE(isa<VPUser>(&Recipe));
  VPRecipeBase *BaseR = &Recipe;
  EXPECT_TRUE(isa<VPUser>(BaseR));
}

TEST_F(VPRecipeTest, CastVPReductionEVLRecipeToVPUser) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *ChainOp = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 1));
  VPValue *VecOp = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 2));
  VPValue *CondOp = getPlan().getOrAddLiveIn(ConstantInt::getTrue(C));
  VPReductionRecipe Recipe(RecurKind::Add, FastMathFlags(), ChainOp, VecOp,
                           CondOp, RdxUnordered{});
  VPValue *EVL = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 0));
  VPReductionEVLRecipe EVLRecipe(Recipe, *EVL, CondOp);
  checkVPRecipeCastImpl<VPReductionEVLRecipe, VPUser>(&EVLRecipe);
}
} // namespace

struct VPDoubleValueDef : public VPRecipeBase {
  VPDoubleValueDef(ArrayRef<VPValue *> Operands, Type *Ty)
      : VPRecipeBase(VPRecipeBase::VPInterleaveSC, Operands) {
    new VPMultiDefValue(this, /*UV=*/nullptr, Ty);
    new VPMultiDefValue(this, /*UV=*/nullptr, Ty);
  }

  VPRecipeBase *clone() override { return nullptr; }

  void execute(struct VPTransformState &State) override {}
#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  void printRecipe(raw_ostream &O, const Twine &Indent,
                   VPSlotTracker &SlotTracker) const override {}
#endif
};

namespace {

TEST(VPDoubleValueDefTest, traverseUseLists) {
  // Check that the def-use chains of a multi-def can be traversed in both
  // directions.

  // Create a new VPRecipeBase which defines 2 values and has 2 operands.
  LLVMContext C;
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPInstruction Op0(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPInstruction Op1(VPInstruction::StepVector, {}, {}, {}, {}, "", Int32);
  VPDoubleValueDef DoubleValueDef({&Op0, &Op1}, IntegerType::get(C, 32));

  // Create a new users of the defined values.
  VPInstruction I1(Instruction::Add,
                   {DoubleValueDef.getVPValue(0), DoubleValueDef.getVPValue(1)},
                   VPIRFlags::getDefaultFlags(Instruction::Add));
  VPInstruction I2(Instruction::Freeze, {DoubleValueDef.getVPValue(0)});
  VPInstruction I3(Instruction::Freeze, {DoubleValueDef.getVPValue(1)});

  // Check operands of the VPRecipeBase (traversing upwards).
  SmallVector<VPValue *, 4> DoubleOperands(DoubleValueDef.op_begin(),
                                           DoubleValueDef.op_end());
  EXPECT_EQ(2u, DoubleOperands.size());
  EXPECT_EQ(&Op0, DoubleOperands[0]);
  EXPECT_EQ(&Op1, DoubleOperands[1]);

  // Check users of the defined values (traversing downwards).
  SmallVector<VPUser *, 4> DoubleValueDefV0Users(
      DoubleValueDef.getVPValue(0)->user_begin(),
      DoubleValueDef.getVPValue(0)->user_end());
  EXPECT_EQ(2u, DoubleValueDefV0Users.size());
  EXPECT_EQ(&I1, DoubleValueDefV0Users[0]);
  EXPECT_EQ(&I2, DoubleValueDefV0Users[1]);

  SmallVector<VPUser *, 4> DoubleValueDefV1Users(
      DoubleValueDef.getVPValue(1)->user_begin(),
      DoubleValueDef.getVPValue(1)->user_end());
  EXPECT_EQ(2u, DoubleValueDefV1Users.size());
  EXPECT_EQ(&I1, DoubleValueDefV1Users[0]);
  EXPECT_EQ(&I3, DoubleValueDefV1Users[1]);

  // Now check that we can get the right VPRecipeBase for each defined value.
  EXPECT_EQ(&DoubleValueDef, I1.getOperand(0)->getDefiningRecipe());
  EXPECT_EQ(&DoubleValueDef, I1.getOperand(1)->getDefiningRecipe());
  EXPECT_EQ(&DoubleValueDef, I2.getOperand(0)->getDefiningRecipe());
  EXPECT_EQ(&DoubleValueDef, I3.getOperand(0)->getDefiningRecipe());
}

TEST_F(VPRecipeTest, CastToVPSingleDefRecipe) {
  IntegerType *Int32 = IntegerType::get(C, 32);
  VPValue *Start = getPlan().getOrAddLiveIn(ConstantInt::get(Int32, 0));
  VPCurrentIterationPHIRecipe R(Start, {});
  VPRecipeBase *B = &R;
  EXPECT_TRUE(isa<VPSingleDefRecipe>(B));
  // TODO: check other VPSingleDefRecipes.
}

TEST_F(VPInstructionTest, VPSymbolicValueMaterialization) {
  VPlan &Plan = getPlan();

  // Initially, VF is not materialized.
  EXPECT_FALSE(Plan.getVF().isMaterialized());

  // Create a recipe that uses VF.
  VPValue *VF = &Plan.getVF();
  VPInstruction *I =
      new VPInstruction(VPInstruction::ExplicitVectorLength, {VF});
  VPBasicBlock &VPBB = *Plan.createVPBasicBlock("");
  VPBB.appendRecipe(I);

  // Replace VF with a constant.
  VF->replaceAllUsesWith(Plan.getConstantInt(64, 1));

  // Now VF should be materialized.
  EXPECT_TRUE(Plan.getVF().isMaterialized());
}

using VPUtilsTest = VPlanTestBase;

// SSA joins retain whole vector segments and do not claim scalar operand uses.
TEST_F(VPUtilsTest, ReconstructSSAWithVectorSegments) {
  VPlan &Plan = getPlan();
  VPBasicBlock *Other = Plan.createVPBasicBlock("other");
  VPBasicBlock *Merge = Plan.createVPBasicBlock("merge");
  VPBlockUtils::connectBlocks(Plan.getEntry(), Other);
  VPBlockUtils::connectBlocks(Plan.getEntry(), Merge);
  VPBlockUtils::connectBlocks(Other, Merge);
  auto *Ty = FixedVectorType::get(Type::getInt32Ty(C), 4);
  VPValue *A = Plan.getOrAddLiveIn(ConstantInt::get(Ty, 1));
  VPValue *B = Plan.getOrAddLiveIn(ConstantInt::get(Ty, 2));
  DenseMap<VPBasicBlock *, VPValue *> Defs = {{Plan.getEntry(), A}, {Other, B}};
  auto *Phi = cast<VPPhi>(vputils::reconstructSSA(Merge, Defs));
  EXPECT_EQ(Ty, Phi->getResultType());
  EXPECT_FALSE(Phi->doesGenerateSingleScalar());
  EXPECT_FALSE(Phi->usesScalars(A));
  EXPECT_FALSE(Phi->usesFirstLaneOnly(B));
}

// Fold vector constants using their complete types and actual extracted lane.
TEST_F(VPUtilsTest, FoldVectorLiveIns) {
  VPlan &Plan = getPlan();
  VPValue *Input = Plan.getOrAddLiveIn(
      ConstantDataVector::get(C, ArrayRef<uint32_t>{1, 2, 3, 4}));
  auto *WideTy = FixedVectorType::get(Type::getInt64Ty(C), 4);
  auto *Cast = new VPInstruction(Instruction::ZExt, {Input},
                                 VPIRFlags::getDefaultFlags(Instruction::ZExt),
                                 {}, {}, "", WideTy);
  auto *PopCount = new VPWidenIntrinsicRecipe(Intrinsic::ctpop, {Input},
                                              Input->getResultType());
  auto *Extract = new VPInstruction(Instruction::ExtractElement,
                                    {Input, Plan.getConstantInt(32, 2)});
  VPSingleDefRecipe *Recipes[] = {Cast, PopCount, Extract};
  for (VPSingleDefRecipe *R : Recipes) {
    Plan.getEntry()->appendRecipe(R);
    VPIRValue *Folded =
        vputils::tryToFoldLiveIns(*R, R->operands(), M->getDataLayout());
    ASSERT_NE(nullptr, Folded);
    EXPECT_EQ(R->getResultType(), Folded->getResultType());
    if (R == Extract)
      EXPECT_EQ(Plan.getConstantInt(32, 3), Folded);
  }
  std::unique_ptr<VPWidenIntrinsicRecipe> Clone(PopCount->clone());
  EXPECT_EQ(PopCount->getResultType(), Clone->getResultType());
}

TEST_F(VPUtilsTest, IsUniformAcrossVFsAndUFsWithSharedOperands) {
  VPlan &Plan = getPlan();
  VPBasicBlock *Body = Plan.createVPBasicBlock("body");
  VPBlockUtils::connectBlocks(Plan.getEntry(), Body);
  VPBuilder Builder(Body);
  VPValue *Value = Plan.getConstantInt(64, 1);
  for (unsigned I = 0; I != 40; ++I)
    Value = Builder.createOverflowingOp(Instruction::Add, {Value, Value});
  EXPECT_TRUE(vputils::isUniformAcrossVFsAndUFs(Value));

  auto *Step = Builder.createNaryOp(VPInstruction::StepVector, {},
                                    IntegerType::get(C, 64));
  auto *Root = Builder.createOverflowingOp(Instruction::Add, {Value, Step});
  EXPECT_FALSE(vputils::isUniformAcrossVFsAndUFs(Root));
}

TEST_F(VPUtilsTest, IsUniformAcrossVFsAndUFsAfterOperandChange) {
  VPlan &Plan = getPlan();
  VPBasicBlock *Body = Plan.createVPBasicBlock("body");
  VPBlockUtils::connectBlocks(Plan.getEntry(), Body);
  VPBuilder Builder(Body);
  VPValue *One = Plan.getConstantInt(64, 1);
  auto *Step = Builder.createNaryOp(VPInstruction::StepVector, {},
                                    IntegerType::get(C, 64));
  auto *Value = Builder.createOverflowingOp(Instruction::Add, {One, One});
  auto *Root = Builder.createOverflowingOp(Instruction::Add, {Value, Value});
  EXPECT_TRUE(vputils::isUniformAcrossVFsAndUFs(Root));

  Value->setOperand(1, Step);
  EXPECT_FALSE(vputils::isUniformAcrossVFsAndUFs(Root));
  Value->setOperand(1, One);
  EXPECT_TRUE(vputils::isUniformAcrossVFsAndUFs(Root));
}

TEST_F(VPUtilsTest, IsUniformAcrossVFsAndUFsForSingleScalarOpcodes) {
  VPlan &Plan = getPlan();
  IntegerType *Int32 = IntegerType::get(C, 32);

  // Recipes in the entry/preheader are treated as uniform if their operands
  // are; use a separate block connected to the entry so the opcode-based
  // uniformity checks are exercised.
  VPBasicBlock *Body = Plan.createVPBasicBlock("body");
  VPBlockUtils::connectBlocks(Plan.getEntry(), Body);
  VPBuilder Builder(Body);

  // isSingleScalar opcode without operands.
  VPInstruction *VScale = Builder.createVScale(Int32);
  EXPECT_TRUE(vputils::isUniformAcrossVFsAndUFs(VScale));

  // isSingleScalar opcode with a uniform operand.
  VPInstruction *EVL = Builder.createNaryOp(VPInstruction::ExplicitVectorLength,
                                            {&Plan.getVF()});
  EXPECT_TRUE(vputils::isUniformAcrossVFsAndUFs(EVL));

  // isVectorToScalar opcode with a uniform operand.
  VPInstruction *FirstActiveLane = Builder.createNaryOp(
      VPInstruction::FirstActiveLane, {&Plan.getVF()}, Int32);
  EXPECT_TRUE(vputils::isUniformAcrossVFsAndUFs(FirstActiveLane));

  // StepVector produces a distinct value per lane and is non-uniform; use it
  // as the non-single-scalar operand in the negative cases below.
  VPInstruction *StepVector =
      Builder.createNaryOp(VPInstruction::StepVector, {}, Int32);
  EXPECT_FALSE(vputils::isUniformAcrossVFsAndUFs(StepVector));

  // isSingleScalar opcode with a non-single-scalar operand.
  VPInstruction *EVLNonUniform =
      Builder.createNaryOp(VPInstruction::ExplicitVectorLength, {StepVector});
  EXPECT_FALSE(vputils::isUniformAcrossVFsAndUFs(EVLNonUniform));

  // isVectorToScalar opcode with a non-single-scalar operand.
  VPInstruction *FirstActiveLaneNonUniform =
      Builder.createNaryOp(VPInstruction::FirstActiveLane, {StepVector}, Int32);
  EXPECT_FALSE(vputils::isUniformAcrossVFsAndUFs(FirstActiveLaneNonUniform));
}

static VPValue *reconstructSSA(VPBasicBlock *VPBB,
                               DenseMap<VPBasicBlock *, VPValue *> &&Defs) {
  return vputils::reconstructSSA(VPBB, Defs);
}

TEST_F(VPUtilsTest, ReconstructSSA) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB4 = Plan.createVPBasicBlock("");

  //     VPBB1
  //     /   \
  // VPBB2  VPBB3
  //    \    /
  //    VPBB4
  VPBlockUtils::connectBlocks(VPBB1, VPBB2);
  VPBlockUtils::connectBlocks(VPBB1, VPBB3);
  VPBlockUtils::connectBlocks(VPBB2, VPBB4);
  VPBlockUtils::connectBlocks(VPBB3, VPBB4);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def1 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB1->appendRecipe(Def1);
  auto *Def2 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB2->appendRecipe(Def2);

  auto *Res =
      cast<VPPhi>(reconstructSSA(VPBB4, {{VPBB1, Def1}, {VPBB2, Def2}}));
  EXPECT_EQ(Res->getIncomingValueForBlock(VPBB2), Def2);
  EXPECT_EQ(Res->getIncomingValueForBlock(VPBB3), Def1);
}

TEST_F(VPUtilsTest, ReconstructSSAPoisonExample) {
  // Test that the resulting phi isn't affected by the parent block of any
  // definition. The resulting value in VPBB4 should be Def1 on any path that
  // goes through VPPB2, and poison otherwise.
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB4 = Plan.createVPBasicBlock("");

  //     VPBB1
  //     /   \
  // VPBB2  VPBB3
  //    \    /
  //    VPBB4
  VPBlockUtils::connectBlocks(VPBB1, VPBB2);
  VPBlockUtils::connectBlocks(VPBB1, VPBB3);
  VPBlockUtils::connectBlocks(VPBB2, VPBB4);
  VPBlockUtils::connectBlocks(VPBB3, VPBB4);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPValue *Poison = Plan.getPoison(C->getScalarType());
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def1 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB1->appendRecipe(Def1);

  auto *Res =
      cast<VPPhi>(reconstructSSA(VPBB4, {{VPBB1, Poison}, {VPBB2, Def1}}));
  EXPECT_EQ(Res->getIncomingValueForBlock(VPBB2), Def1);
  EXPECT_EQ(Res->getIncomingValueForBlock(VPBB3), Poison);
}

TEST_F(VPUtilsTest, ReconstructSSAMultiplePhis) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB4 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB5 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB6 = Plan.createVPBasicBlock("");

  //     VPBB1
  //     /   \
  // VPBB2  VPBB3
  //    \    / \
  //    VPBB4  VPBB5
  //        \  /
  //       VPBB6
  VPBlockUtils::connectBlocks(VPBB1, VPBB2);
  VPBlockUtils::connectBlocks(VPBB1, VPBB3);
  VPBlockUtils::connectBlocks(VPBB2, VPBB4);
  VPBlockUtils::connectBlocks(VPBB3, VPBB4);
  VPBlockUtils::connectBlocks(VPBB3, VPBB5);
  VPBlockUtils::connectBlocks(VPBB4, VPBB6);
  VPBlockUtils::connectBlocks(VPBB5, VPBB6);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def2 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB2->appendRecipe(Def2);
  auto *Def3 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB3->appendRecipe(Def3);

  auto *Phi6 =
      cast<VPPhi>(reconstructSSA(VPBB6, {{VPBB2, Def2}, {VPBB3, Def3}}));
  EXPECT_EQ(Phi6->getIncomingValueForBlock(VPBB5), Def3);
  EXPECT_TRUE(isa<VPPhi>(Phi6->getIncomingValueForBlock(VPBB4)));

  auto *Phi4 = cast<VPPhi>(Phi6->getIncomingValueForBlock(VPBB4));
  EXPECT_EQ(Phi4->getIncomingValueForBlock(VPBB2), Def2);
  EXPECT_EQ(Phi4->getIncomingValueForBlock(VPBB3), Def3);
}

TEST_F(VPUtilsTest, ReconstructSSAFold) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB4 = Plan.createVPBasicBlock("");

  //     VPBB1
  //     /   \
  // VPBB2  VPBB3
  //    \    /
  //    VPBB4
  VPBlockUtils::connectBlocks(VPBB1, VPBB2);
  VPBlockUtils::connectBlocks(VPBB1, VPBB3);
  VPBlockUtils::connectBlocks(VPBB2, VPBB4);
  VPBlockUtils::connectBlocks(VPBB3, VPBB4);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB1->appendRecipe(Def);

  // Check that phis with all equal incoming values are folded away.
  EXPECT_EQ(reconstructSSA(VPBB4, {{VPBB2, Def}, {VPBB3, Def}}), Def);
}

TEST_F(VPUtilsTest, ReconstructSSACycle) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB4 = Plan.createVPBasicBlock("");

  //     VPBB1
  //       |
  //     VPBB2
  //     / | ^
  // VPBB3 | |
  //    \  | /
  //    VPBB4
  VPBlockUtils::connectBlocks(VPBB1, VPBB2);
  VPBlockUtils::connectBlocks(VPBB2, VPBB3);
  VPBlockUtils::connectBlocks(VPBB2, VPBB4);
  VPBlockUtils::connectBlocks(VPBB3, VPBB4);
  VPBlockUtils::connectBlocks(VPBB4, VPBB2);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def1 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB1->appendRecipe(Def1);
  auto *Def2 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB3->appendRecipe(Def2);

  auto *Phi1 =
      cast<VPPhi>(reconstructSSA(VPBB4, {{VPBB1, Def1}, {VPBB3, Def2}}));
  EXPECT_EQ(Phi1->getIncomingValueForBlock(VPBB3), Def2);
  EXPECT_TRUE(isa<VPPhi>(Phi1->getIncomingValueForBlock(VPBB2)));

  auto *Phi2 = cast<VPPhi>(Phi1->getIncomingValueForBlock(VPBB2));
  EXPECT_EQ(Phi2->getIncomingValueForBlock(VPBB4), Phi1);
  EXPECT_EQ(Phi2->getIncomingValueForBlock(VPBB1), Def1);
}

#if defined(GTEST_HAS_DEATH_TEST) && !defined(NDEBUG)
TEST_F(VPUtilsTest, ReconstructSSAUnreachableCycle) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");

  //     VPBB1     VPBB2 <-+
  //                 |     |
  //                 +-----+
  VPBlockUtils::connectBlocks(VPBB2, VPBB2);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def1 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB1->appendRecipe(Def1);

  EXPECT_DEATH(reconstructSSA(VPBB2, {{VPBB1, Def1}}),
               "VPBB isn't reachable from entry");
}

TEST_F(VPUtilsTest, ReconstructSSAUnreachableCyclePredecessor) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");

  //     VPBB1     VPBB2 <-+
  //          \   /  |     |
  //           \ /   +-----+
  //          VPBB3
  VPBlockUtils::connectBlocks(VPBB2, VPBB2);
  VPBlockUtils::connectBlocks(VPBB1, VPBB3);
  VPBlockUtils::connectBlocks(VPBB2, VPBB3);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def1 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB1->appendRecipe(Def1);

  EXPECT_DEATH(reconstructSSA(VPBB3, {{VPBB1, Def1}}),
               "VPBB isn't reachable from entry");
}
#endif

TEST_F(VPUtilsTest, ReconstructSSADuplicatePredecessor) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");

  //     VPBB1
  //     / \  \
  //     | |  VPBB2
  //     \ /  /
  //      VPBB3
  VPBlockUtils::connectBlocks(VPBB1, VPBB3);
  VPBlockUtils::connectBlocks(VPBB1, VPBB3);
  VPBlockUtils::connectBlocks(VPBB1, VPBB2);
  VPBlockUtils::connectBlocks(VPBB2, VPBB3);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def1 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB1->appendRecipe(Def1);
  auto *Def2 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB2->appendRecipe(Def2);

  auto *Phi =
      cast<VPPhi>(reconstructSSA(VPBB3, {{VPBB1, Def1}, {VPBB2, Def2}}));
  EXPECT_EQ(Phi->getIncomingValue(0), Def1);
  EXPECT_EQ(Phi->getIncomingValue(1), Def1);
  EXPECT_EQ(Phi->getIncomingValue(2), Def2);
}

TEST_F(VPUtilsTest, ReconstructSSADuplicatePredecessorAllEqual) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");

  //     VPBB1
  //    /   \ \
  //   /     \ \
  //  VPBB2  VPBB3
  VPBlockUtils::connectBlocks(VPBB1, VPBB2);
  VPBlockUtils::connectBlocks(VPBB1, VPBB3);
  VPBlockUtils::connectBlocks(VPBB1, VPBB3);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def1 = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB1->appendRecipe(Def1);

  EXPECT_EQ(reconstructSSA(VPBB3, {{VPBB1, Def1}}), Def1);
  EXPECT_EQ(reconstructSSA(VPBB2, {{VPBB1, Def1}}), Def1);
}

TEST_F(VPUtilsTest, ReconstructSSAStaleDefAfterFold) {
  VPlan &Plan = getPlan();
  VPBasicBlock *VPBB1 = Plan.getEntry();
  VPBasicBlock *VPBB2 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB3 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB4 = Plan.createVPBasicBlock("");
  VPBasicBlock *VPBB5 = Plan.createVPBasicBlock("");

  //       VPBB1
  //         |
  //   +-> VPBB2
  //   |    | |
  //   |   VPBB3 --+
  //   |    | |    |
  //   +-- VPBB4   |
  //         |     |
  //       VPBB5 <-+
  VPBlockUtils::connectBlocks(VPBB1, VPBB2);
  VPBlockUtils::connectBlocks(VPBB4, VPBB2);
  VPBlockUtils::connectBlocks(VPBB2, VPBB3);
  VPBlockUtils::connectBlocks(VPBB2, VPBB3);
  VPBlockUtils::connectBlocks(VPBB3, VPBB4);
  VPBlockUtils::connectBlocks(VPBB3, VPBB4);
  VPBlockUtils::connectBlocks(VPBB3, VPBB5);
  VPBlockUtils::connectBlocks(VPBB4, VPBB5);

  VPValue *C = Plan.getConstantInt(32, 1);
  VPIRFlags AddFlags = VPIRFlags::getDefaultFlags(Instruction::Add);
  auto *Def = new VPInstruction(Instruction::Add, {C, C}, AddFlags);
  VPBB1->appendRecipe(Def);

  // The phi VPBB4 is folded to the phi in VPBB3, then the phi in VPBB3 is
  // folded to the phi in VPBB2. Make sure that we update Defs[VPBB4] from
  // phi@VPPB3->phi@VPBB2.
  auto *Res = cast<VPPhi>(reconstructSSA(VPBB5, {{VPBB1, Def}}));
  EXPECT_EQ(Res->getParent(), VPBB2);
}

TEST_F(VPBasicBlockTest, VPRegionValueClonePropagatesMaterialized) {
  VPlan &Plan = getPlan();
  VPBasicBlock *Preheader = Plan.getEntry();
  VPBasicBlock *Header = Plan.createVPBasicBlock("header");
  VPBasicBlock *Latch = Plan.createVPBasicBlock("latch");
  VPRegionBlock *Region = Plan.createLoopRegion(Type::getInt32Ty(C), DebugLoc(),
                                                "loop", Header, Latch);
  VPBlockUtils::connectBlocks(Header, Latch);
  VPBlockUtils::connectBlocks(Preheader, Region);
  VPBlockUtils::connectBlocks(Region, Plan.getScalarHeader());

  VPRegionValue *CanIV = Region->getCanonicalIV();
  EXPECT_TRUE(isa<VPSymbolicValue>(CanIV));
  EXPECT_FALSE(CanIV->isMaterialized());

  // Materialize the canonical IV by replacing all uses, then verify clone
  // propagates the materialized state.
  CanIV->replaceAllUsesWith(Plan.getConstantInt(32, 0));
  EXPECT_TRUE(CanIV->isMaterialized());

  std::unique_ptr<VPlan> Clone(Plan.duplicate());
  VPRegionValue *ClonedCanIV = Clone->getVectorLoopRegion()->getCanonicalIV();
  EXPECT_NE(CanIV, ClonedCanIV);
  EXPECT_TRUE(ClonedCanIV->isMaterialized());
}

TEST_F(VPBasicBlockTest, VPRegionBlockCloneSyncsCanonicalIVNUW) {
  VPlan &Plan = getPlan();
  VPBasicBlock *Preheader = Plan.getEntry();
  VPBasicBlock *Header = Plan.createVPBasicBlock("header");
  VPBasicBlock *Latch = Plan.createVPBasicBlock("latch");

  VPBuilder Builder(Latch);
  Builder.createNaryOp(VPInstruction::BranchOnCond, Plan.getTrue());

  VPRegionBlock *Region = Plan.createLoopRegion(Type::getInt64Ty(C), DebugLoc(),
                                                "loop", Header, Latch);
  VPBlockUtils::connectBlocks(Header, Latch);
  VPBlockUtils::connectBlocks(Preheader, Region);
  VPBlockUtils::connectBlocks(Region, Plan.getScalarHeader());

  // Loop regions start out with NUW set for their canonical IV.
  EXPECT_TRUE(Region->hasCanonicalIVNUW());

  // Drop NUW, e.g. as done when the increment is proven to possibly wrap.
  VPInstruction *Increment = Region->getOrCreateCanonicalIVIncrement();
  Region->clearCanonicalIVNUW(Increment);
  EXPECT_FALSE(Region->hasCanonicalIVNUW());

  // The clone must carry over the cleared NUW flag rather than resetting it.
  VPRegionBlock *Clone = Region->clone();
  EXPECT_FALSE(Clone->hasCanonicalIVNUW());
}

TEST_F(VPRecipeTest, VPWidenCompressStoreExpandLoadIntr) {
  VPlan &Plan = getPlan();

  IntegerType *Int64 = IntegerType::get(C, 64);
  VPValue *Addr = Plan.getOrAddLiveIn(ConstantInt::get(Int64, 1));
  VPValue *Mask = Plan.getOrAddLiveIn(ConstantInt::getTrue(C));
  VPValue *Value = Plan.getOrAddLiveIn(ConstantInt::get(Int64, 8));

  VPWidenMemIntrinsicRecipe ExpandLoad(Intrinsic::masked_expandload,
                                       {Addr, Mask, Plan.getPoison(Int64)},
                                       Int64, Align(8));

  VPWidenMemIntrinsicRecipe CompressStore(Intrinsic::masked_compressstore,
                                          {Value, Addr, Mask},
                                          Type::getVoidTy(C), Align(8));

  auto VF = ElementCount::getFixed(4);
  for (VPWidenMemIntrinsicRecipe *Intr : {&ExpandLoad, &CompressStore}) {
    EXPECT_EQ(Intr->getMask(), Mask);
    EXPECT_EQ(Intr->getAccessType(VF)->getScalarType(), Int64);
    EXPECT_EQ(Intr->getOperand(Intr->getAddrOpIdx()), Addr);
  }
}

#if defined(GTEST_HAS_DEATH_TEST) && !defined(NDEBUG)
TEST_F(VPInstructionTest, VPSymbolicValueConstructUserAfterMaterialization) {
  VPlan &Plan = getPlan();

  // Materialize VF by replacing all uses.
  VPValue *VF = &Plan.getVF();
  VF->replaceAllUsesWith(Plan.getConstantInt(64, 1));
  EXPECT_TRUE(Plan.getVF().isMaterialized());

  // Adding a new user to a materialized value should crash.
  EXPECT_DEATH(new VPInstruction(VPInstruction::ExplicitVectorLength, {VF}),
               "accessing materialized symbolic value");
}

TEST_F(VPInstructionTest, VPSymbolicValueAddOperandAfterMaterialization) {
  VPlan &Plan = getPlan();

  IntegerType *I64 = IntegerType::get(C, 64);
  VPValue *Seed = Plan.getOrAddLiveIn(ConstantInt::get(I64, 0));
  std::unique_ptr<VPInstruction> BV(
      new VPInstruction(VPInstruction::BuildVector, {Seed}));

  // Materialize VF by replacing all uses.
  VPValue *VF = &Plan.getVF();
  VF->replaceAllUsesWith(Plan.getConstantInt(64, 1));
  EXPECT_TRUE(Plan.getVF().isMaterialized());

  // Appending a new operand referencing the materialized VF should crash.
  EXPECT_DEATH(BV->addOperand(VF), "accessing materialized symbolic value");
}
#endif

} // namespace
} // namespace llvm
