//===- ScalarEvolutionsTest.cpp - ScalarEvolution unit tests --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ScalarEvolutionNormalization.h"
#include "llvm/Analysis/ScalarEvolutionPatternMatch.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace llvm {

using namespace SCEVPatternMatch;

// We use this fixture to ensure that we clean up ScalarEvolution before
// deleting the PassManager.
class ScalarEvolutionsTest : public testing::Test {
protected:
  LLVMContext Context;
  Module M;
  TargetLibraryInfoImpl TLII;
  TargetLibraryInfo TLI;

  std::unique_ptr<AssumptionCache> AC;
  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;

  ScalarEvolutionsTest()
      : M("", Context), TLII(M.getTargetTriple()), TLI(TLII) {}

  ScalarEvolution buildSE(Function &F) {
    AC.reset(new AssumptionCache(F));
    DT.reset(new DominatorTree(F));
    LI.reset(new LoopInfo(*DT));
    return ScalarEvolution(F, TLI, *AC, *DT, *LI);
  }

  void runWithSE(
      Module &M, StringRef FuncName,
      function_ref<void(Function &F, LoopInfo &LI, ScalarEvolution &SE)> Test) {
    auto *F = M.getFunction(FuncName);
    ASSERT_NE(F, nullptr) << "Could not find " << FuncName;
    ScalarEvolution SE = buildSE(*F);
    Test(*F, *LI, SE);
  }

static std::optional<APInt> computeConstantDifference(ScalarEvolution &SE,
                                                      const SCEV *LHS,
                                                      const SCEV *RHS) {
  return SE.computeConstantDifference(LHS, RHS);
}

  static bool isImpliedCond(
      ScalarEvolution &SE, ICmpInst::Predicate Pred, const SCEV *LHS,
      const SCEV *RHS, ICmpInst::Predicate FoundPred, const SCEV *FoundLHS,
      const SCEV *FoundRHS) {
    return SE.isImpliedCond(Pred, LHS, RHS, FoundPred, FoundLHS, FoundRHS);
  }
};

TEST_F(ScalarEvolutionsTest, SCEVUnknownRAUW) {
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Context),
                                              std::vector<Type *>(), false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "f", M);
  BasicBlock *BB = BasicBlock::Create(Context, "entry", F);
  ReturnInst::Create(Context, nullptr, BB);

  Type *Ty = Type::getInt1Ty(Context);
  Constant *Init = Constant::getNullValue(Ty);
  Value *V0 = new GlobalVariable(M, Ty, false, GlobalValue::ExternalLinkage, Init, "V0");
  Value *V1 = new GlobalVariable(M, Ty, false, GlobalValue::ExternalLinkage, Init, "V1");
  Value *V2 = new GlobalVariable(M, Ty, false, GlobalValue::ExternalLinkage, Init, "V2");

  ScalarEvolution SE = buildSE(*F);

  const SCEV *S0 = SE.getSCEV(V0);
  const SCEV *S1 = SE.getSCEV(V1);
  const SCEV *S2 = SE.getSCEV(V2);

  const SCEV *P0 = SE.getAddExpr(S0, SE.getConstant(S0->getType(), 2));
  const SCEV *P1 = SE.getAddExpr(S1, SE.getConstant(S0->getType(), 2));
  const SCEV *P2 = SE.getAddExpr(S2, SE.getConstant(S0->getType(), 2));

  auto *M0 = cast<SCEVAddExpr>(P0);
  auto *M1 = cast<SCEVAddExpr>(P1);
  auto *M2 = cast<SCEVAddExpr>(P2);

  EXPECT_EQ(cast<SCEVConstant>(M0->getOperand(0))->getValue()->getZExtValue(),
            2u);
  EXPECT_EQ(cast<SCEVConstant>(M1->getOperand(0))->getValue()->getZExtValue(),
            2u);
  EXPECT_EQ(cast<SCEVConstant>(M2->getOperand(0))->getValue()->getZExtValue(),
            2u);

  // Before the RAUWs, these are all pointing to separate values.
  EXPECT_EQ(cast<SCEVUnknown>(M0->getOperand(1))->getValue(), V0);
  EXPECT_EQ(cast<SCEVUnknown>(M1->getOperand(1))->getValue(), V1);
  EXPECT_EQ(cast<SCEVUnknown>(M2->getOperand(1))->getValue(), V2);

  // Do some RAUWs.
  V2->replaceAllUsesWith(V1);
  V1->replaceAllUsesWith(V0);

  // After the RAUWs, existing SCEVUnknown nodes must still refer to their
  // original values because RAUW does not delete them.
  EXPECT_EQ(cast<SCEVUnknown>(M0->getOperand(1))->getValue(), V0);
  EXPECT_EQ(cast<SCEVUnknown>(M1->getOperand(1))->getValue(), V1);
  EXPECT_EQ(cast<SCEVUnknown>(M2->getOperand(1))->getValue(), V2);
  EXPECT_EQ(SE.getSCEV(V0), S0);
  EXPECT_EQ(SE.getSCEV(V1), S1);
  EXPECT_EQ(SE.getSCEV(V2), S2);
}

TEST_F(ScalarEvolutionsTest, SimplifiedPHI) {
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Context),
                                              std::vector<Type *>(), false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "f", M);
  BasicBlock *EntryBB = BasicBlock::Create(Context, "entry", F);
  BasicBlock *LoopBB = BasicBlock::Create(Context, "loop", F);
  BasicBlock *ExitBB = BasicBlock::Create(Context, "exit", F);
  UncondBrInst::Create(LoopBB, EntryBB);
  CondBrInst::Create(PoisonValue::get(Type::getInt1Ty(Context)), LoopBB, ExitBB,
                     LoopBB);
  ReturnInst::Create(Context, nullptr, ExitBB);
  auto *Ty = Type::getInt32Ty(Context);
  auto *PN = PHINode::Create(Ty, 2, "", LoopBB->begin());
  PN->addIncoming(Constant::getNullValue(Ty), EntryBB);
  PN->addIncoming(PoisonValue::get(Ty), LoopBB);
  ScalarEvolution SE = buildSE(*F);
  const SCEV *S1 = SE.getSCEV(PN);
  const SCEV *S2 = SE.getSCEV(PN);
  const SCEV *ZeroConst = SE.getConstant(Ty, 0);

  // At some point, only the first call to getSCEV returned the simplified
  // SCEVConstant and later calls just returned a SCEVUnknown referencing the
  // PHI node.
  EXPECT_EQ(S1, ZeroConst);
  EXPECT_EQ(S1, S2);
}


static Instruction *getInstructionByName(Function &F, StringRef Name) {
  for (auto &I : instructions(F))
    if (I.getName() == Name)
      return &I;
  llvm_unreachable("Expected to find instruction!");
}

static Value *getArgByName(Function &F, StringRef Name) {
  for (auto &Arg : F.args())
    if (Arg.getName() == Name)
      return &Arg;
  llvm_unreachable("Expected to find instruction!");
}
TEST_F(ScalarEvolutionsTest, CommutativeExprOperandOrder) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "target datalayout = \"e-m:e-p:32:32-f64:32:64-f80:32-n8:16:32-S128\" "
      " "
      "@var_0 = external global i32, align 4"
      "@var_1 = external global i32, align 4"
      "@var_2 = external global i32, align 4"
      " "
      "declare i32 @unknown(i32, i32, i32)"
      " "
      "define void @f_1(ptr nocapture %arr, i32 %n, ptr %A, ptr %B) "
      "    local_unnamed_addr { "
      "entry: "
      "  %entrycond = icmp sgt i32 %n, 0 "
      "  br i1 %entrycond, label %loop.ph, label %for.end "
      " "
      "loop.ph: "
      "  %a = load i32, ptr %A, align 4 "
      "  %b = load i32, ptr %B, align 4 "
      "  %mul = mul nsw i32 %b, %a "
      "  %iv0.init = getelementptr inbounds i8, ptr %arr, i32 %mul "
      "  br label %loop "
      " "
      "loop: "
      "  %iv0 = phi ptr [ %iv0.inc, %loop ], [ %iv0.init, %loop.ph ] "
      "  %iv1 = phi i32 [ %iv1.inc, %loop ], [ 0, %loop.ph ] "
      "  %conv = trunc i32 %iv1 to i8 "
      "  store i8 %conv, ptr %iv0, align 1 "
      "  %iv0.inc = getelementptr inbounds i8, ptr %iv0, i32 %b "
      "  %iv1.inc = add nuw nsw i32 %iv1, 1 "
      "  %exitcond = icmp eq i32 %iv1.inc, %n "
      "  br i1 %exitcond, label %for.end.loopexit, label %loop "
      " "
      "for.end.loopexit: "
      "  br label %for.end "
      " "
      "for.end: "
      "  ret void "
      "} "
      " "
      "define void @f_2(ptr %X, ptr %Y, ptr %Z) { "
      "  %x = load i32, ptr %X "
      "  %y = load i32, ptr %Y "
      "  %z = load i32, ptr %Z "
      "  ret void "
      "} "
      " "
      "define void @f_3() { "
      "  %x = load i32, ptr @var_0"
      "  %y = load i32, ptr @var_1"
      "  %z = load i32, ptr @var_2"
      "  ret void"
      "} "
      " "
      "define void @f_4(i32 %a, i32 %b, i32 %c) { "
      "  %x = call i32 @unknown(i32 %a, i32 %b, i32 %c)"
      "  %y = call i32 @unknown(i32 %b, i32 %c, i32 %a)"
      "  %z = call i32 @unknown(i32 %c, i32 %a, i32 %b)"
      "  ret void"
      "} ",
      Err, C);

  assert(M && "Could not parse module?");
  assert(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "f_1", [&](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    auto *IV0 = getInstructionByName(F, "iv0");
    auto *IV0Inc = getInstructionByName(F, "iv0.inc");

    const SCEV *FirstExprForIV0 = SE.getSCEV(IV0);
    const SCEV *FirstExprForIV0Inc = SE.getSCEV(IV0Inc);
    const SCEV *SecondExprForIV0 = SE.getSCEV(IV0);

    EXPECT_TRUE(isa<SCEVAddRecExpr>(FirstExprForIV0));
    EXPECT_TRUE(isa<SCEVAddRecExpr>(FirstExprForIV0Inc));
    EXPECT_TRUE(isa<SCEVAddRecExpr>(SecondExprForIV0));
  });

  auto CheckCommutativeMulExprs = [&](ScalarEvolution &SE, const SCEV *A,
                                      const SCEV *B, const SCEV *C) {
    EXPECT_EQ(SE.getMulExpr(A, B), SE.getMulExpr(B, A));
    EXPECT_EQ(SE.getMulExpr(B, C), SE.getMulExpr(C, B));
    EXPECT_EQ(SE.getMulExpr(A, C), SE.getMulExpr(C, A));

    SmallVector<SCEVUse, 3> Ops0 = {A, B, C};
    SmallVector<SCEVUse, 3> Ops1 = {A, C, B};
    SmallVector<SCEVUse, 3> Ops2 = {B, A, C};
    SmallVector<SCEVUse, 3> Ops3 = {B, C, A};
    SmallVector<SCEVUse, 3> Ops4 = {C, B, A};
    SmallVector<SCEVUse, 3> Ops5 = {C, A, B};

    const SCEV *Mul0 = SE.getMulExpr(Ops0);
    const SCEV *Mul1 = SE.getMulExpr(Ops1);
    const SCEV *Mul2 = SE.getMulExpr(Ops2);
    const SCEV *Mul3 = SE.getMulExpr(Ops3);
    const SCEV *Mul4 = SE.getMulExpr(Ops4);
    const SCEV *Mul5 = SE.getMulExpr(Ops5);

    EXPECT_EQ(Mul0, Mul1) << "Expected " << *Mul0 << " == " << *Mul1;
    EXPECT_EQ(Mul1, Mul2) << "Expected " << *Mul1 << " == " << *Mul2;
    EXPECT_EQ(Mul2, Mul3) << "Expected " << *Mul2 << " == " << *Mul3;
    EXPECT_EQ(Mul3, Mul4) << "Expected " << *Mul3 << " == " << *Mul4;
    EXPECT_EQ(Mul4, Mul5) << "Expected " << *Mul4 << " == " << *Mul5;
  };

  for (StringRef FuncName : {"f_2", "f_3", "f_4"})
    runWithSE(
        *M, FuncName, [&](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
          CheckCommutativeMulExprs(SE, SE.getSCEV(getInstructionByName(F, "x")),
                                   SE.getSCEV(getInstructionByName(F, "y")),
                                   SE.getSCEV(getInstructionByName(F, "z")));
        });
}

TEST_F(ScalarEvolutionsTest, CompareSCEVComplexity) {
  FunctionType *FTy =
      FunctionType::get(Type::getVoidTy(Context), std::vector<Type *>(), false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "f", M);
  BasicBlock *EntryBB = BasicBlock::Create(Context, "entry", F);
  BasicBlock *LoopBB = BasicBlock::Create(Context, "bb1", F);
  UncondBrInst::Create(LoopBB, EntryBB);

  auto *Ty = Type::getInt32Ty(Context);
  SmallVector<Instruction*, 8> Muls(8), Acc(8), NextAcc(8);

  Acc[0] = PHINode::Create(Ty, 2, "", LoopBB);
  Acc[1] = PHINode::Create(Ty, 2, "", LoopBB);
  Acc[2] = PHINode::Create(Ty, 2, "", LoopBB);
  Acc[3] = PHINode::Create(Ty, 2, "", LoopBB);
  Acc[4] = PHINode::Create(Ty, 2, "", LoopBB);
  Acc[5] = PHINode::Create(Ty, 2, "", LoopBB);
  Acc[6] = PHINode::Create(Ty, 2, "", LoopBB);
  Acc[7] = PHINode::Create(Ty, 2, "", LoopBB);

  for (int i = 0; i < 20; i++) {
    Muls[0] = BinaryOperator::CreateMul(Acc[0], Acc[0], "", LoopBB);
    NextAcc[0] = BinaryOperator::CreateAdd(Muls[0], Acc[4], "", LoopBB);
    Muls[1] = BinaryOperator::CreateMul(Acc[1], Acc[1], "", LoopBB);
    NextAcc[1] = BinaryOperator::CreateAdd(Muls[1], Acc[5], "", LoopBB);
    Muls[2] = BinaryOperator::CreateMul(Acc[2], Acc[2], "", LoopBB);
    NextAcc[2] = BinaryOperator::CreateAdd(Muls[2], Acc[6], "", LoopBB);
    Muls[3] = BinaryOperator::CreateMul(Acc[3], Acc[3], "", LoopBB);
    NextAcc[3] = BinaryOperator::CreateAdd(Muls[3], Acc[7], "", LoopBB);

    Muls[4] = BinaryOperator::CreateMul(Acc[4], Acc[4], "", LoopBB);
    NextAcc[4] = BinaryOperator::CreateAdd(Muls[4], Acc[0], "", LoopBB);
    Muls[5] = BinaryOperator::CreateMul(Acc[5], Acc[5], "", LoopBB);
    NextAcc[5] = BinaryOperator::CreateAdd(Muls[5], Acc[1], "", LoopBB);
    Muls[6] = BinaryOperator::CreateMul(Acc[6], Acc[6], "", LoopBB);
    NextAcc[6] = BinaryOperator::CreateAdd(Muls[6], Acc[2], "", LoopBB);
    Muls[7] = BinaryOperator::CreateMul(Acc[7], Acc[7], "", LoopBB);
    NextAcc[7] = BinaryOperator::CreateAdd(Muls[7], Acc[3], "", LoopBB);
    Acc = NextAcc;
  }

  auto II = LoopBB->begin();
  for (int i = 0; i < 8; i++) {
    PHINode *Phi = cast<PHINode>(&*II++);
    Phi->addIncoming(Acc[i], LoopBB);
    Phi->addIncoming(PoisonValue::get(Ty), EntryBB);
  }

  BasicBlock *ExitBB = BasicBlock::Create(Context, "bb2", F);
  CondBrInst::Create(PoisonValue::get(Type::getInt1Ty(Context)), LoopBB, ExitBB,
                     LoopBB);

  Acc[0] = BinaryOperator::CreateAdd(Acc[0], Acc[1], "", ExitBB);
  Acc[1] = BinaryOperator::CreateAdd(Acc[2], Acc[3], "", ExitBB);
  Acc[2] = BinaryOperator::CreateAdd(Acc[4], Acc[5], "", ExitBB);
  Acc[3] = BinaryOperator::CreateAdd(Acc[6], Acc[7], "", ExitBB);
  Acc[0] = BinaryOperator::CreateAdd(Acc[0], Acc[1], "", ExitBB);
  Acc[1] = BinaryOperator::CreateAdd(Acc[2], Acc[3], "", ExitBB);
  Acc[0] = BinaryOperator::CreateAdd(Acc[0], Acc[1], "", ExitBB);

  ReturnInst::Create(Context, nullptr, ExitBB);

  ScalarEvolution SE = buildSE(*F);

  EXPECT_NE(nullptr, SE.getSCEV(Acc[0]));
}

TEST_F(ScalarEvolutionsTest, CompareValueComplexity) {
  IntegerType *IntPtrTy = M.getDataLayout().getIntPtrType(Context);
  PointerType *IntPtrPtrTy = PointerType::getUnqual(Context);

  FunctionType *FTy =
      FunctionType::get(Type::getVoidTy(Context), {IntPtrTy, IntPtrTy}, false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "f", M);
  BasicBlock *EntryBB = BasicBlock::Create(Context, "entry", F);

  Value *X = &*F->arg_begin();
  Value *Y = &*std::next(F->arg_begin());

  const int ValueDepth = 10;
  for (int i = 0; i < ValueDepth; i++) {
    X = new LoadInst(IntPtrTy, new IntToPtrInst(X, IntPtrPtrTy, "", EntryBB),
                     "",
                     /*isVolatile*/ false, EntryBB);
    Y = new LoadInst(IntPtrTy, new IntToPtrInst(Y, IntPtrPtrTy, "", EntryBB),
                     "",
                     /*isVolatile*/ false, EntryBB);
  }

  auto *MulA = BinaryOperator::CreateMul(X, Y, "", EntryBB);
  auto *MulB = BinaryOperator::CreateMul(Y, X, "", EntryBB);
  ReturnInst::Create(Context, nullptr, EntryBB);

  // CompareValueComplexity cannot distinguish X and Y within its depth limit,
  // but SCEV operand order is a total order, so A and B still resolve to the
  // same SCEV.
  ScalarEvolution SE = buildSE(*F);
  const SCEV *A = SE.getSCEV(MulA);
  const SCEV *B = SE.getSCEV(MulB);
  EXPECT_EQ(A, B);
}

TEST_F(ScalarEvolutionsTest, SCEVAddExpr) {
  Type *Ty32 = Type::getInt32Ty(Context);
  Type *ArgTys[] = {Type::getInt64Ty(Context), Ty32, Ty32, Ty32, Ty32, Ty32};

  FunctionType *FTy =
      FunctionType::get(Type::getVoidTy(Context), ArgTys, false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "f", M);

  Argument *A1 = &*F->arg_begin();
  Argument *A2 = &*(std::next(F->arg_begin()));
  BasicBlock *EntryBB = BasicBlock::Create(Context, "entry", F);

  Instruction *Trunc = CastInst::CreateTruncOrBitCast(A1, Ty32, "", EntryBB);
  Instruction *Mul1 = BinaryOperator::CreateMul(Trunc, A2, "", EntryBB);
  Instruction *Add1 = BinaryOperator::CreateAdd(Mul1, Trunc, "", EntryBB);
  Mul1 = BinaryOperator::CreateMul(Add1, Trunc, "", EntryBB);
  Instruction *Add2 = BinaryOperator::CreateAdd(Mul1, Add1, "", EntryBB);
  // FIXME: The size of this is arbitrary and doesn't seem to change the
  // result, but SCEV will do quadratic work for these so a large number here
  // will be extremely slow. We should revisit what and how this is testing
  // SCEV.
  for (int i = 0; i < 10; i++) {
    Mul1 = BinaryOperator::CreateMul(Add2, Add1, "", EntryBB);
    Add1 = Add2;
    Add2 = BinaryOperator::CreateAdd(Mul1, Add1, "", EntryBB);
  }

  ReturnInst::Create(Context, nullptr, EntryBB);
  ScalarEvolution SE = buildSE(*F);
  EXPECT_NE(nullptr, SE.getSCEV(Mul1));

  Argument *A3 = &*(std::next(F->arg_begin(), 2));
  Argument *A4 = &*(std::next(F->arg_begin(), 3));
  Argument *A5 = &*(std::next(F->arg_begin(), 4));
  Argument *A6 = &*(std::next(F->arg_begin(), 5));

  auto *AddWithNUW = cast<SCEVAddExpr>(SE.getAddExpr(
      SE.getAddExpr(SE.getSCEV(A2), SE.getSCEV(A3), SCEV::FlagNUW),
      SE.getConstant(APInt(/*numBits=*/32, 5)), SCEV::FlagNUW));
  EXPECT_EQ(AddWithNUW->getNumOperands(), 3u);
  EXPECT_EQ(AddWithNUW->getNoWrapFlags(), SCEV::FlagNUW);

  const SCEV *AddWithAnyWrap =
      SE.getAddExpr(SE.getSCEV(A3), SE.getSCEV(A4), SCEV::FlagNone);
  auto *AddWithAnyWrapNUW = cast<SCEVAddExpr>(
      SE.getAddExpr(AddWithAnyWrap, SE.getSCEV(A5), SCEV::FlagNUW));
  EXPECT_EQ(AddWithAnyWrapNUW->getNumOperands(), 3u);
  EXPECT_EQ(AddWithAnyWrapNUW->getNoWrapFlags(), SCEV::FlagNone);

  const SCEV *AddWithNSW = SE.getAddExpr(
      SE.getSCEV(A2), SE.getConstant(APInt(32, 99)), SCEV::FlagNSW);
  auto *AddWithNSW_NUW = cast<SCEVAddExpr>(
      SE.getAddExpr(AddWithNSW, SE.getSCEV(A5), SCEV::FlagNUW));
  EXPECT_EQ(AddWithNSW_NUW->getNumOperands(), 3u);
  EXPECT_EQ(AddWithNSW_NUW->getNoWrapFlags(), SCEV::FlagNone);

  const SCEV *AddWithNSWNUW =
      SE.getAddExpr(SE.getSCEV(A2), SE.getSCEV(A4),
                    ScalarEvolution::setFlags(SCEV::FlagNUW, SCEV::FlagNSW));
  auto *AddWithNSWNUW_NUW = cast<SCEVAddExpr>(
      SE.getAddExpr(AddWithNSWNUW, SE.getSCEV(A5), SCEV::FlagNUW));
  EXPECT_EQ(AddWithNSWNUW_NUW->getNumOperands(), 3u);
  EXPECT_EQ(AddWithNSWNUW_NUW->getNoWrapFlags(), SCEV::FlagNUW);

  auto *AddWithNSW_NSWNUW = cast<SCEVAddExpr>(
      SE.getAddExpr(AddWithNSW, SE.getSCEV(A6),
                    ScalarEvolution::setFlags(SCEV::FlagNUW, SCEV::FlagNSW)));
  EXPECT_EQ(AddWithNSW_NSWNUW->getNumOperands(), 3u);
  EXPECT_EQ(AddWithNSW_NSWNUW->getNoWrapFlags(), SCEV::FlagNone);
}

static Instruction &GetInstByName(Function &F, StringRef Name) {
  for (auto &I : instructions(F))
    if (I.getName() == Name)
      return I;
  llvm_unreachable("Could not find instructions!");
}

TEST_F(ScalarEvolutionsTest, SCEVNormalization) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "target datalayout = \"e-m:e-p:32:32-f64:32:64-f80:32-n8:16:32-S128\" "
      " "
      "@var_0 = external global i32, align 4"
      "@var_1 = external global i32, align 4"
      "@var_2 = external global i32, align 4"
      " "
      "declare i32 @unknown(i32, i32, i32)"
      " "
      "define void @f_1(ptr nocapture %arr, i32 %n, ptr %A, ptr %B) "
      "    local_unnamed_addr { "
      "entry: "
      "  br label %loop.ph "
      " "
      "loop.ph: "
      "  br label %loop "
      " "
      "loop: "
      "  %iv0 = phi i32 [ %iv0.inc, %loop ], [ 0, %loop.ph ] "
      "  %iv1 = phi i32 [ %iv1.inc, %loop ], [ -2147483648, %loop.ph ] "
      "  %iv0.inc = add i32 %iv0, 1 "
      "  %iv1.inc = add i32 %iv1, 3 "
      "  br i1 poison, label %for.end.loopexit, label %loop "
      " "
      "for.end.loopexit: "
      "  ret void "
      "} "
      " "
      "define void @f_2(i32 %a, i32 %b, i32 %c, i32 %d) "
      "    local_unnamed_addr { "
      "entry: "
      "  br label %loop_0 "
      " "
      "loop_0: "
      "  br i1 poison, label %loop_0, label %loop_1 "
      " "
      "loop_1: "
      "  br i1 poison, label %loop_2, label %loop_1 "
      " "
      " "
      "loop_2: "
      "  br i1 poison, label %end, label %loop_2 "
      " "
      "end: "
      "  ret void "
      "} ",
      Err, C);

  assert(M && "Could not parse module?");
  assert(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "f_1", [&](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    auto &I0 = GetInstByName(F, "iv0");
    auto &I1 = *I0.getNextNode();

    auto *S0 = cast<SCEVAddRecExpr>(SE.getSCEV(&I0));
    PostIncLoopSet Loops;
    Loops.insert(S0->getLoop());
    auto *N0 = normalizeForPostIncUse(S0, Loops, SE);
    auto *D0 = denormalizeForPostIncUse(N0, Loops, SE);
    EXPECT_EQ(S0, D0) << *S0 << " " << *D0;

    auto *S1 = cast<SCEVAddRecExpr>(SE.getSCEV(&I1));
    Loops.clear();
    Loops.insert(S1->getLoop());
    auto *N1 = normalizeForPostIncUse(S1, Loops, SE);
    auto *D1 = denormalizeForPostIncUse(N1, Loops, SE);
    EXPECT_EQ(S1, D1) << *S1 << " " << *D1;
  });

  runWithSE(*M, "f_2", [&](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    auto *L2 = *LI.begin();
    auto *L1 = *std::next(LI.begin());
    auto *L0 = *std::next(LI.begin(), 2);

    auto GetAddRec = [&SE](const Loop *L,
                           std::initializer_list<const SCEV *> Ops) {
      SmallVector<SCEVUse, 4> OpsCopy(Ops.begin(), Ops.end());
      return SE.getAddRecExpr(OpsCopy, L, SCEV::FlagNone);
    };

    auto GetAdd = [&SE](std::initializer_list<const SCEV *> Ops) {
      SmallVector<SCEVUse, 4> OpsCopy(Ops.begin(), Ops.end());
      return SE.getAddExpr(OpsCopy, SCEV::FlagNone);
    };

    // We first populate the AddRecs vector with a few "interesting" SCEV
    // expressions, and then we go through the list and assert that each
    // expression in it has an invertible normalization.

    std::vector<const SCEV *> Exprs;
    {
      const SCEV *V0 = SE.getSCEV(&*F.arg_begin());
      const SCEV *V1 = SE.getSCEV(&*std::next(F.arg_begin(), 1));
      const SCEV *V2 = SE.getSCEV(&*std::next(F.arg_begin(), 2));
      const SCEV *V3 = SE.getSCEV(&*std::next(F.arg_begin(), 3));

      Exprs.push_back(GetAddRec(L0, {V0}));             // 0
      Exprs.push_back(GetAddRec(L0, {V0, V1}));         // 1
      Exprs.push_back(GetAddRec(L0, {V0, V1, V2}));     // 2
      Exprs.push_back(GetAddRec(L0, {V0, V1, V2, V3})); // 3

      Exprs.push_back(
          GetAddRec(L1, {Exprs[1], Exprs[2], Exprs[3], Exprs[0]})); // 4
      Exprs.push_back(
          GetAddRec(L1, {Exprs[1], Exprs[2], Exprs[0], Exprs[3]})); // 5
      Exprs.push_back(
          GetAddRec(L1, {Exprs[1], Exprs[3], Exprs[3], Exprs[1]})); // 6

      Exprs.push_back(GetAdd({Exprs[6], Exprs[3], V2})); // 7

      Exprs.push_back(
          GetAddRec(L2, {Exprs[4], Exprs[3], Exprs[3], Exprs[5]})); // 8

      Exprs.push_back(
          GetAddRec(L2, {Exprs[4], Exprs[6], Exprs[7], Exprs[3], V0})); // 9
    }

    std::vector<PostIncLoopSet> LoopSets;
    for (int i = 0; i < 8; i++) {
      LoopSets.emplace_back();
      if (i & 1)
        LoopSets.back().insert(L0);
      if (i & 2)
        LoopSets.back().insert(L1);
      if (i & 4)
        LoopSets.back().insert(L2);
    }

    for (const auto &LoopSet : LoopSets)
      for (auto *S : Exprs) {
        {
          auto *N = llvm::normalizeForPostIncUse(S, LoopSet, SE);
          auto *D = llvm::denormalizeForPostIncUse(N, LoopSet, SE);

          // Normalization and then denormalizing better give us back the same
          // value.
          EXPECT_EQ(S, D) << "S = " << *S << "  D = " << *D << " N = " << *N;
        }
        {
          auto *D = llvm::denormalizeForPostIncUse(S, LoopSet, SE);
          auto *N = llvm::normalizeForPostIncUse(D, LoopSet, SE);

          // Denormalization and then normalizing better give us back the same
          // value.
          EXPECT_EQ(S, N) << "S = " << *S << "  N = " << *N;
        }
      }
  });
}

// Expect the call of getZeroExtendExpr will not cost exponential time.
TEST_F(ScalarEvolutionsTest, SCEVZeroExtendExpr) {
  LLVMContext C;
  SMDiagnostic Err;

  // Generate a function like below:
  // define void @foo() {
  // entry:
  //   br label %for.cond
  //
  // for.cond:
  //   %0 = phi i64 [ 100, %entry ], [ %dec, %for.inc ]
  //   %cmp = icmp sgt i64 %0, 90
  //   br i1 %cmp, label %for.inc, label %for.cond1
  //
  // for.inc:
  //   %dec = add nsw i64 %0, -1
  //   br label %for.cond
  //
  // for.cond1:
  //   %1 = phi i64 [ 100, %for.cond ], [ %dec5, %for.inc2 ]
  //   %cmp3 = icmp sgt i64 %1, 90
  //   br i1 %cmp3, label %for.inc2, label %for.cond4
  //
  // for.inc2:
  //   %dec5 = add nsw i64 %1, -1
  //   br label %for.cond1
  //
  // ......
  //
  // for.cond89:
  //   %19 = phi i64 [ 100, %for.cond84 ], [ %dec94, %for.inc92 ]
  //   %cmp93 = icmp sgt i64 %19, 90
  //   br i1 %cmp93, label %for.inc92, label %for.end
  //
  // for.inc92:
  //   %dec94 = add nsw i64 %19, -1
  //   br label %for.cond89
  //
  // for.end:
  //   %gep = getelementptr i8, ptr null, i64 %dec
  //   %gep6 = getelementptr i8, ptr %gep, i64 %dec5
  //   ......
  //   %gep95 = getelementptr i8, ptr %gep91, i64 %dec94
  //   ret void
  // }
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Context), {}, false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "foo", M);

  BasicBlock *EntryBB = BasicBlock::Create(Context, "entry", F);
  BasicBlock *CondBB = BasicBlock::Create(Context, "for.cond", F);
  BasicBlock *EndBB = BasicBlock::Create(Context, "for.end", F);
  UncondBrInst::Create(CondBB, EntryBB);
  BasicBlock *PrevBB = EntryBB;

  Type *I64Ty = Type::getInt64Ty(Context);
  Type *I8Ty = Type::getInt8Ty(Context);
  Type *I8PtrTy = PointerType::getUnqual(Context);
  Value *Accum = Constant::getNullValue(I8PtrTy);
  int Iters = 20;
  for (int i = 0; i < Iters; i++) {
    BasicBlock *IncBB = BasicBlock::Create(Context, "for.inc", F, EndBB);
    auto *PN = PHINode::Create(I64Ty, 2, "", CondBB);
    PN->addIncoming(ConstantInt::get(Context, APInt(64, 100)), PrevBB);
    auto *Cmp = CmpInst::Create(Instruction::ICmp, CmpInst::ICMP_SGT, PN,
                                ConstantInt::get(Context, APInt(64, 90)), "cmp",
                                CondBB);
    BasicBlock *NextBB;
    if (i != Iters - 1)
      NextBB = BasicBlock::Create(Context, "for.cond", F, EndBB);
    else
      NextBB = EndBB;
    CondBrInst::Create(Cmp, IncBB, NextBB, CondBB);
    auto *Dec = BinaryOperator::CreateNSWAdd(
        PN, ConstantInt::get(Context, APInt(64, -1)), "dec", IncBB);
    PN->addIncoming(Dec, IncBB);
    UncondBrInst::Create(CondBB, IncBB);

    Accum = GetElementPtrInst::Create(I8Ty, Accum, PN, "gep", EndBB);

    PrevBB = CondBB;
    CondBB = NextBB;
  }
  ReturnInst::Create(Context, nullptr, EndBB);
  ScalarEvolution SE = buildSE(*F);
  const SCEV *S = SE.getSCEV(Accum);
  S = SE.getPtrToAddrExpr(S);
  Type *I128Ty = Type::getInt128Ty(Context);
  SE.getZeroExtendExpr(S, I128Ty);
}

// Make sure that SCEV invalidates exit limits after invalidating the values it
// depends on when we forget a loop.
TEST_F(ScalarEvolutionsTest, SCEVExitLimitForgetLoop) {
  /*
   * Create the following code:
   * func(i64 addrspace(10)* %arg)
   * top:
   *  br label %L.ph
   * L.ph:
   *  br label %L
   * L:
   *  %phi = phi i64 [i64 0, %L.ph], [ %add, %L2 ]
   *  %add = add i64 %phi2, 1
   *  %cond = icmp slt i64 %add, 1000; then becomes 2000.
   *  br i1 %cond, label %post, label %L2
   * post:
   *  ret void
   *
   */

  // Create a module with non-integral pointers in it's datalayout
  Module NIM("nonintegral", Context);
  std::string DataLayout = M.getDataLayoutStr();
  if (!DataLayout.empty())
    DataLayout += "-";
  DataLayout += "ni:10";
  NIM.setDataLayout(DataLayout);

  Type *T_int64 = Type::getInt64Ty(Context);
  Type *T_pint64 = PointerType::get(Context, 10);

  FunctionType *FTy =
      FunctionType::get(Type::getVoidTy(Context), {T_pint64}, false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "foo", NIM);

  BasicBlock *Top = BasicBlock::Create(Context, "top", F);
  BasicBlock *LPh = BasicBlock::Create(Context, "L.ph", F);
  BasicBlock *L = BasicBlock::Create(Context, "L", F);
  BasicBlock *Post = BasicBlock::Create(Context, "post", F);

  IRBuilder<> Builder(Top);
  Builder.CreateBr(LPh);

  Builder.SetInsertPoint(LPh);
  Builder.CreateBr(L);

  Builder.SetInsertPoint(L);
  PHINode *Phi = Builder.CreatePHI(T_int64, 2);
  auto *Add = cast<Instruction>(
      Builder.CreateAdd(Phi, ConstantInt::get(T_int64, 1), "add"));
  auto *Limit = ConstantInt::get(T_int64, 1000);
  auto *Cond = cast<Instruction>(
      Builder.CreateICmp(ICmpInst::ICMP_SLT, Add, Limit, "cond"));
  auto *Br = cast<Instruction>(Builder.CreateCondBr(Cond, L, Post));
  Phi->addIncoming(ConstantInt::get(T_int64, 0), LPh);
  Phi->addIncoming(Add, L);

  Builder.SetInsertPoint(Post);
  Builder.CreateRetVoid();

  ScalarEvolution SE = buildSE(*F);
  auto *Loop = LI->getLoopFor(L);
  const SCEV *EC = SE.getBackedgeTakenCount(Loop);
  EXPECT_FALSE(isa<SCEVCouldNotCompute>(EC));
  EXPECT_TRUE(isa<SCEVConstant>(EC));
  EXPECT_EQ(cast<SCEVConstant>(EC)->getAPInt().getLimitedValue(), 999u);

  // The add recurrence {5,+,1} does not correspond to any PHI in the IR, and
  // that is relevant to this test.
  const SCEV *Five = SE.getConstant(APInt(/*numBits=*/64, 5));
  const SCEV *AR =
      SE.getAddRecExpr(Five, SE.getOne(T_int64), Loop, SCEV::FlagNone);
  const SCEV *ARAtLoopExit = SE.getSCEVAtScope(AR, nullptr);
  EXPECT_FALSE(isa<SCEVCouldNotCompute>(ARAtLoopExit));
  EXPECT_TRUE(isa<SCEVConstant>(ARAtLoopExit));
  EXPECT_EQ(cast<SCEVConstant>(ARAtLoopExit)->getAPInt().getLimitedValue(),
            1004u);

  SE.forgetLoop(Loop);
  Br->eraseFromParent();
  Cond->eraseFromParent();

  Builder.SetInsertPoint(L);
  auto *NewCond = Builder.CreateICmp(
      ICmpInst::ICMP_SLT, Add, ConstantInt::get(T_int64, 2000), "new.cond");
  Builder.CreateCondBr(NewCond, L, Post);
  const SCEV *NewEC = SE.getBackedgeTakenCount(Loop);
  EXPECT_FALSE(isa<SCEVCouldNotCompute>(NewEC));
  EXPECT_TRUE(isa<SCEVConstant>(NewEC));
  EXPECT_EQ(cast<SCEVConstant>(NewEC)->getAPInt().getLimitedValue(), 1999u);
  const SCEV *NewARAtLoopExit = SE.getSCEVAtScope(AR, nullptr);
  EXPECT_FALSE(isa<SCEVCouldNotCompute>(NewARAtLoopExit));
  EXPECT_TRUE(isa<SCEVConstant>(NewARAtLoopExit));
  EXPECT_EQ(cast<SCEVConstant>(NewARAtLoopExit)->getAPInt().getLimitedValue(),
            2004u);
}

// Make sure that SCEV invalidates exit limits after invalidating the values it
// depends on when we forget a value.
TEST_F(ScalarEvolutionsTest, SCEVExitLimitForgetValue) {
  /*
   * Create the following code:
   * func(i64 addrspace(10)* %arg)
   * top:
   *  br label %L.ph
   * L.ph:
   *  %load = load i64 addrspace(10)* %arg
   *  br label %L
   * L:
   *  %phi = phi i64 [i64 0, %L.ph], [ %add, %L2 ]
   *  %add = add i64 %phi2, 1
   *  %cond = icmp slt i64 %add, %load ; then becomes 2000.
   *  br i1 %cond, label %post, label %L2
   * post:
   *  ret void
   *
   */

  // Create a module with non-integral pointers in it's datalayout
  Module NIM("nonintegral", Context);
  std::string DataLayout = M.getDataLayoutStr();
  if (!DataLayout.empty())
    DataLayout += "-";
  DataLayout += "ni:10";
  NIM.setDataLayout(DataLayout);

  Type *T_int64 = Type::getInt64Ty(Context);
  Type *T_pint64 = PointerType::get(Context, 10);

  FunctionType *FTy =
      FunctionType::get(Type::getVoidTy(Context), {T_pint64}, false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "foo", NIM);

  Argument *Arg = &*F->arg_begin();

  BasicBlock *Top = BasicBlock::Create(Context, "top", F);
  BasicBlock *LPh = BasicBlock::Create(Context, "L.ph", F);
  BasicBlock *L = BasicBlock::Create(Context, "L", F);
  BasicBlock *Post = BasicBlock::Create(Context, "post", F);

  IRBuilder<> Builder(Top);
  Builder.CreateBr(LPh);

  Builder.SetInsertPoint(LPh);
  auto *Load = cast<Instruction>(Builder.CreateLoad(T_int64, Arg, "load"));
  Builder.CreateBr(L);

  Builder.SetInsertPoint(L);
  PHINode *Phi = Builder.CreatePHI(T_int64, 2);
  auto *Add = cast<Instruction>(
      Builder.CreateAdd(Phi, ConstantInt::get(T_int64, 1), "add"));
  auto *Cond = cast<Instruction>(
      Builder.CreateICmp(ICmpInst::ICMP_SLT, Add, Load, "cond"));
  auto *Br = cast<Instruction>(Builder.CreateCondBr(Cond, L, Post));
  Phi->addIncoming(ConstantInt::get(T_int64, 0), LPh);
  Phi->addIncoming(Add, L);

  Builder.SetInsertPoint(Post);
  Builder.CreateRetVoid();

  ScalarEvolution SE = buildSE(*F);
  auto *Loop = LI->getLoopFor(L);
  const SCEV *EC = SE.getBackedgeTakenCount(Loop);
  EXPECT_FALSE(isa<SCEVCouldNotCompute>(EC));
  EXPECT_FALSE(isa<SCEVConstant>(EC));

  SE.forgetValue(Load);
  Br->eraseFromParent();
  Cond->eraseFromParent();
  Load->eraseFromParent();

  Builder.SetInsertPoint(L);
  auto *NewCond = Builder.CreateICmp(
      ICmpInst::ICMP_SLT, Add, ConstantInt::get(T_int64, 2000), "new.cond");
  Builder.CreateCondBr(NewCond, L, Post);
  const SCEV *NewEC = SE.getBackedgeTakenCount(Loop);
  EXPECT_FALSE(isa<SCEVCouldNotCompute>(NewEC));
  EXPECT_TRUE(isa<SCEVConstant>(NewEC));
  EXPECT_EQ(cast<SCEVConstant>(NewEC)->getAPInt().getLimitedValue(), 1999u);
}

TEST_F(ScalarEvolutionsTest, SCEVAddRecFromPHIwithLargeConstants) {
  // Reference: https://reviews.llvm.org/D37265
  // Make sure that SCEV does not blow up when constructing an AddRec
  // with predicates for a phi with the update pattern:
  //  (SExt/ZExt ix (Trunc iy (%SymbolicPHI) to ix) to iy) + InvariantAccum
  // when either the initial value of the Phi or the InvariantAccum are
  // constants that are too large to fit in an ix but are zero when truncated to
  // ix.
  FunctionType *FTy =
      FunctionType::get(Type::getVoidTy(Context), std::vector<Type *>(), false);
  Function *F =
      Function::Create(FTy, Function::ExternalLinkage, "addrecphitest", M);

  /*
    Create IR:
    entry:
     br label %loop
    loop:
     %0 = phi i64 [-9223372036854775808, %entry], [%3, %loop]
     %1 = shl i64 %0, 32
     %2 = ashr exact i64 %1, 32
     %3 = add i64 %2, -9223372036854775808
     br i1 poison, label %exit, label %loop
    exit:
     ret void
   */
  BasicBlock *EntryBB = BasicBlock::Create(Context, "entry", F);
  BasicBlock *LoopBB = BasicBlock::Create(Context, "loop", F);
  BasicBlock *ExitBB = BasicBlock::Create(Context, "exit", F);

  // entry:
  UncondBrInst::Create(LoopBB, EntryBB);
  // loop:
  auto *MinInt64 =
      ConstantInt::get(Context, APInt(64, 0x8000000000000000U, true));
  auto *Int64_32 = ConstantInt::get(Context, APInt(64, 32));
  auto *Br = CondBrInst::Create(PoisonValue::get(Type::getInt1Ty(Context)),
                                LoopBB, ExitBB, LoopBB);
  auto *Phi =
      PHINode::Create(Type::getInt64Ty(Context), 2, "", Br->getIterator());
  auto *Shl = BinaryOperator::CreateShl(Phi, Int64_32, "", Br->getIterator());
  auto *AShr =
      BinaryOperator::CreateExactAShr(Shl, Int64_32, "", Br->getIterator());
  auto *Add = BinaryOperator::CreateAdd(AShr, MinInt64, "", Br->getIterator());
  Phi->addIncoming(MinInt64, EntryBB);
  Phi->addIncoming(Add, LoopBB);
  // exit:
  ReturnInst::Create(Context, nullptr, ExitBB);

  // Make sure that SCEV doesn't blow up
  ScalarEvolution SE = buildSE(*F);
  const SCEV *Expr = SE.getSCEV(Phi);
  EXPECT_NE(nullptr, Expr);
  EXPECT_TRUE(isa<SCEVUnknown>(Expr));
  auto Result = SE.createAddRecFromPHIWithCasts(cast<SCEVUnknown>(Expr));
}

TEST_F(ScalarEvolutionsTest, SCEVAddRecFromPHIwithLargeConstantAccum) {
  // Make sure that SCEV does not blow up when constructing an AddRec
  // with predicates for a phi with the update pattern:
  //  (SExt/ZExt ix (Trunc iy (%SymbolicPHI) to ix) to iy) + InvariantAccum
  // when the InvariantAccum is a constant that is too large to fit in an
  // ix but are zero when truncated to ix, and the initial value of the
  // phi is not a constant.
  Type *Int32Ty = Type::getInt32Ty(Context);
  SmallVector<Type *, 1> Types;
  Types.push_back(Int32Ty);
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Context), Types, false);
  Function *F =
      Function::Create(FTy, Function::ExternalLinkage, "addrecphitest", M);

  /*
    Create IR:
    define @addrecphitest(i32)
    entry:
     br label %loop
    loop:
     %1 = phi i32 [%0, %entry], [%4, %loop]
     %2 = shl i32 %1, 16
     %3 = ashr exact i32 %2, 16
     %4 = add i32 %3, -2147483648
     br i1 poison, label %exit, label %loop
    exit:
     ret void
   */
  BasicBlock *EntryBB = BasicBlock::Create(Context, "entry", F);
  BasicBlock *LoopBB = BasicBlock::Create(Context, "loop", F);
  BasicBlock *ExitBB = BasicBlock::Create(Context, "exit", F);

  // entry:
  UncondBrInst::Create(LoopBB, EntryBB);
  // loop:
  auto *MinInt32 = ConstantInt::get(Context, APInt(32, 0x80000000U));
  auto *Int32_16 = ConstantInt::get(Context, APInt(32, 16));
  auto *Br = CondBrInst::Create(PoisonValue::get(Type::getInt1Ty(Context)),
                                LoopBB, ExitBB, LoopBB);
  auto *Phi = PHINode::Create(Int32Ty, 2, "", Br->getIterator());
  auto *Shl = BinaryOperator::CreateShl(Phi, Int32_16, "", Br->getIterator());
  auto *AShr =
      BinaryOperator::CreateExactAShr(Shl, Int32_16, "", Br->getIterator());
  auto *Add = BinaryOperator::CreateAdd(AShr, MinInt32, "", Br->getIterator());
  auto *Arg = &*(F->arg_begin());
  Phi->addIncoming(Arg, EntryBB);
  Phi->addIncoming(Add, LoopBB);
  // exit:
  ReturnInst::Create(Context, nullptr, ExitBB);

  // Make sure that SCEV doesn't blow up
  ScalarEvolution SE = buildSE(*F);
  const SCEV *Expr = SE.getSCEV(Phi);
  EXPECT_NE(nullptr, Expr);
  EXPECT_TRUE(isa<SCEVUnknown>(Expr));
  auto Result = SE.createAddRecFromPHIWithCasts(cast<SCEVUnknown>(Expr));
}

TEST_F(ScalarEvolutionsTest, SCEVFoldSumOfTruncs) {
  // Verify that the following SCEV gets folded to a zero:
  //  (-1 * (trunc i64 (-1 * %0) to i32)) + (-1 * (trunc i64 %0 to i32)
  Type *ArgTy = Type::getInt64Ty(Context);
  Type *Int32Ty = Type::getInt32Ty(Context);
  SmallVector<Type *, 1> Types;
  Types.push_back(ArgTy);
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Context), Types, false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "f", M);
  BasicBlock *BB = BasicBlock::Create(Context, "entry", F);
  ReturnInst::Create(Context, nullptr, BB);

  ScalarEvolution SE = buildSE(*F);

  auto *Arg = &*(F->arg_begin());
  const SCEV *ArgSCEV = SE.getSCEV(Arg);

  // Build the SCEV
  const SCEV *A0 = SE.getNegativeSCEV(ArgSCEV);
  const SCEV *A1 = SE.getTruncateExpr(A0, Int32Ty);
  const SCEV *A = SE.getNegativeSCEV(A1);

  const SCEV *B0 = SE.getTruncateExpr(ArgSCEV, Int32Ty);
  const SCEV *B = SE.getNegativeSCEV(B0);

  const SCEV *Expr = SE.getAddExpr(A, B);
  // Verify that the SCEV was folded to 0
  const SCEV *ZeroConst = SE.getConstant(Int32Ty, 0);
  EXPECT_EQ(Expr, ZeroConst);
}

// Check logic of SCEV expression size computation.
TEST_F(ScalarEvolutionsTest, SCEVComputeExpressionSize) {
  /*
   * Create the following code:
   * void func(i64 %a, i64 %b)
   * entry:
   *  %s1 = add i64 %a, 1
   *  %s2 = udiv i64 %s1, %b
   *  br label %exit
   * exit:
   *  ret
   */

  // Create a module.
  Module M("SCEVComputeExpressionSize", Context);

  Type *T_int64 = Type::getInt64Ty(Context);

  FunctionType *FTy =
      FunctionType::get(Type::getVoidTy(Context), { T_int64, T_int64 }, false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "func", M);
  Argument *A = &*F->arg_begin();
  Argument *B = &*std::next(F->arg_begin());
  ConstantInt *C = ConstantInt::get(Context, APInt(64, 1));

  BasicBlock *Entry = BasicBlock::Create(Context, "entry", F);
  BasicBlock *Exit = BasicBlock::Create(Context, "exit", F);

  IRBuilder<> Builder(Entry);
  auto *S1 = cast<Instruction>(Builder.CreateAdd(A, C, "s1"));
  auto *S2 = cast<Instruction>(Builder.CreateUDiv(S1, B, "s2"));
  Builder.CreateBr(Exit);

  Builder.SetInsertPoint(Exit);
  Builder.CreateRetVoid();

  ScalarEvolution SE = buildSE(*F);
  // Get S2 first to move it to cache.
  const SCEV *AS = SE.getSCEV(A);
  const SCEV *BS = SE.getSCEV(B);
  const SCEV *CS = SE.getSCEV(C);
  const SCEV *S1S = SE.getSCEV(S1);
  const SCEV *S2S = SE.getSCEV(S2);
  EXPECT_EQ(AS->getExpressionSize(), 1u);
  EXPECT_EQ(BS->getExpressionSize(), 1u);
  EXPECT_EQ(CS->getExpressionSize(), 1u);
  EXPECT_EQ(S1S->getExpressionSize(), 3u);
  EXPECT_EQ(S2S->getExpressionSize(), 5u);
}

TEST_F(ScalarEvolutionsTest, SCEVLoopDecIntrinsic) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "define void @foo(i32 %N) { "
      "entry: "
      "  %cmp3 = icmp sgt i32 %N, 0 "
      "  br i1 %cmp3, label %for.body, label %for.cond.cleanup "
      "for.cond.cleanup: "
      "  ret void "
      "for.body: "
      "  %i.04 = phi i32 [ %inc, %for.body ], [ 100, %entry ] "
      "  %inc = call i32 @llvm.loop.decrement.reg.i32.i32.i32(i32 %i.04, i32 1) "
      "  %exitcond = icmp ne i32 %inc, 0 "
      "  br i1 %exitcond, label %for.cond.cleanup, label %for.body "
      "} "
      "declare i32 @llvm.loop.decrement.reg.i32.i32.i32(i32, i32) ",
      Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [&](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *ScevInc = SE.getSCEV(getInstructionByName(F, "inc"));
    EXPECT_TRUE(isa<SCEVAddRecExpr>(ScevInc));
  });
}

TEST_F(ScalarEvolutionsTest, SCEVComputeConstantDifference) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      R"(define void @foo(ptr %ptr, i32 %sz, i32 %pp, i32 %x) {
      entry:
        %v0 = add i32 %pp, 0
        %v3 = add i32 %pp, 3
        %vx = add i32 %pp, %x
        %vx3 = add i32 %vx, 3
        br label %loop.body
      loop.body:
        %iv = phi i32 [ %iv.next, %loop.body ], [ 0, %entry ]
        %xa = add nsw i32 %iv, %v0
        %yy = add nsw i32 %iv, %v3
        %xb = sub nsw i32 %yy, 3
        %iv.next = add nsw i32 %iv, 1
        %cmp = icmp sle i32 %iv.next, %sz
        br i1 %cmp, label %loop.body, label %loop2.body
      loop2.body:
        %iv2 = phi i32 [ %iv2.next, %loop2.body ], [ %iv, %loop.body ]
        %iv2.next = add nsw i32 %iv2, 1
        %iv2p3 = add i32 %iv2, 3
        %var = load i32, ptr %ptr
        %iv2pvar = add i32 %iv2, %var
        %iv2pvarp3 = add i32 %iv2pvar, 3
        %iv2pvarm3 = mul i32 %iv2pvar, 3
        %iv2pvarp3m3 = mul i32 %iv2pvarp3, 3
        %cmp2 = icmp sle i32 %iv2.next, %sz
        br i1 %cmp2, label %loop2.body, label %exit
      exit:
        ret void
      })",
      Err, C);

  if (!M) {
    Err.print("ScalarEvolutionTest", errs());
    ASSERT_TRUE(M && "Could not parse module?");
  }
  ASSERT_TRUE(!verifyModule(*M, &errs()) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *ScevV0 = SE.getSCEV(getInstructionByName(F, "v0")); // %pp
    const SCEV *ScevV3 = SE.getSCEV(getInstructionByName(F, "v3")); // (3 + %pp)
    const SCEV *ScevVX =
        SE.getSCEV(getInstructionByName(F, "vx")); // (%pp + %x)
    // (%pp + %x + 3)
    const SCEV *ScevVX3 = SE.getSCEV(getInstructionByName(F, "vx3"));
    const SCEV *ScevIV = SE.getSCEV(getInstructionByName(F, "iv")); // {0,+,1}
    const SCEV *ScevXA = SE.getSCEV(getInstructionByName(F, "xa")); // {%pp,+,1}
    const SCEV *ScevYY =
        SE.getSCEV(getInstructionByName(F, "yy")); // {(3 + %pp),+,1}
    const SCEV *ScevXB = SE.getSCEV(getInstructionByName(F, "xb")); // {%pp,+,1}
    const SCEV *ScevIVNext =
        SE.getSCEV(getInstructionByName(F, "iv.next")); // {1,+,1}
    // {{0,+,1},+,1}
    const SCEV *ScevIV2 = SE.getSCEV(getInstructionByName(F, "iv2"));
    // {{3,+,1},+,1}
    const SCEV *ScevIV2P3 = SE.getSCEV(getInstructionByName(F, "iv2p3"));
    // %var + {{0,+,1},+,1}
    const SCEV *ScevIV2PVar = SE.getSCEV(getInstructionByName(F, "iv2pvar"));
    // %var + {{3,+,1},+,1}
    const SCEV *ScevIV2PVarP3 =
        SE.getSCEV(getInstructionByName(F, "iv2pvarp3"));
    // 3 * (%var + {{0,+,1},+,1})
    const SCEV *ScevIV2PVarM3 =
        SE.getSCEV(getInstructionByName(F, "iv2pvarm3"));
    // 3 * (%var + {{3,+,1},+,1})
    const SCEV *ScevIV2PVarP3M3 =
        SE.getSCEV(getInstructionByName(F, "iv2pvarp3m3"));

    auto diff = [&SE](const SCEV *LHS, const SCEV *RHS) -> std::optional<int> {
      auto ConstantDiffOrNone = computeConstantDifference(SE, LHS, RHS);
      if (!ConstantDiffOrNone)
        return std::nullopt;

      auto ExtDiff = ConstantDiffOrNone->getSExtValue();
      int Diff = ExtDiff;
      assert(Diff == ExtDiff && "Integer overflow");
      return Diff;
    };

    EXPECT_EQ(diff(ScevV3, ScevV0), 3);
    EXPECT_EQ(diff(ScevV0, ScevV3), -3);
    EXPECT_EQ(diff(ScevV0, ScevV0), 0);
    EXPECT_EQ(diff(ScevV3, ScevV3), 0);
    EXPECT_EQ(diff(ScevVX3, ScevVX), 3);
    EXPECT_EQ(diff(ScevIV, ScevIV), 0);
    EXPECT_EQ(diff(ScevXA, ScevXB), 0);
    EXPECT_EQ(diff(ScevXA, ScevYY), -3);
    EXPECT_EQ(diff(ScevYY, ScevXB), 3);
    EXPECT_EQ(diff(ScevIV, ScevIVNext), -1);
    EXPECT_EQ(diff(ScevIVNext, ScevIV), 1);
    EXPECT_EQ(diff(ScevIVNext, ScevIVNext), 0);
    EXPECT_EQ(diff(ScevIV2P3, ScevIV2), 3);
    EXPECT_EQ(diff(ScevIV2PVar, ScevIV2PVarP3), -3);
    EXPECT_EQ(diff(ScevIV2PVarP3M3, ScevIV2PVarM3), 9);
    EXPECT_EQ(diff(ScevV0, ScevIV), std::nullopt);
    EXPECT_EQ(diff(ScevIVNext, ScevV3), std::nullopt);
    EXPECT_EQ(diff(ScevYY, ScevV3), std::nullopt);
  });
}

TEST_F(ScalarEvolutionsTest, SCEVrewriteUnknowns) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "define void @foo(i32 %i) { "
      "entry: "
      "  %cmp3 = icmp ult i32 %i, 16 "
      "  br i1 %cmp3, label %loop.body, label %exit "
      "loop.body: "
      "  %iv = phi i32 [ %iv.next, %loop.body ], [ %i, %entry ] "
      "  %iv.next = add nsw i32 %iv, 1 "
      "  %cmp = icmp eq i32 %iv.next, 16 "
      "  br i1 %cmp, label %exit, label %loop.body "
      "exit: "
      "  ret void "
      "} ",
      Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *ScevIV = SE.getSCEV(getInstructionByName(F, "iv")); // {0,+,1}
    const SCEV *ScevI = SE.getSCEV(getArgByName(F, "i"));           // {0,+,1}

    ValueToSCEVMapTy RewriteMap;
    RewriteMap[cast<SCEVUnknown>(ScevI)->getValue()] =
        SE.getUMinExpr(ScevI, SE.getConstant(ScevI->getType(), 17));
    const SCEV *WithUMin =
        SCEVParameterRewriter::rewrite(ScevIV, SE, RewriteMap);

    EXPECT_NE(WithUMin, ScevIV);
    const auto *AR = dyn_cast<SCEVAddRecExpr>(WithUMin);
    EXPECT_TRUE(AR);
    EXPECT_EQ(AR->getStart(),
              SE.getUMinExpr(ScevI, SE.getConstant(ScevI->getType(), 17)));
    EXPECT_EQ(AR->getStepRecurrence(SE),
              cast<SCEVAddRecExpr>(ScevIV)->getStepRecurrence(SE));
  });
}

TEST_F(ScalarEvolutionsTest, SCEVAddNUW) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString("define void @foo(i32 %x) { "
                                                  "  ret void "
                                                  "} ",
                                                  Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *X = SE.getSCEV(getArgByName(F, "x"));
    const SCEV *One = SE.getOne(X->getType());
    const SCEV *Sum = SE.getAddExpr(X, One, SCEV::FlagNUW);
    EXPECT_TRUE(SE.isKnownPredicate(ICmpInst::ICMP_UGE, Sum, X));
    EXPECT_TRUE(SE.isKnownPredicate(ICmpInst::ICMP_UGT, Sum, X));
  });
}

TEST_F(ScalarEvolutionsTest, SCEVUseDropsRedundantFlags) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M =
      parseAssemblyString("define void @foo(i32 %x, i32 %y, i32 %z) { "
                          "  ret void "
                          "} ",
                          Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *X = SE.getSCEV(getArgByName(F, "x"));
    const SCEV *Y = SE.getSCEV(getArgByName(F, "y"));
    const SCEV *Z = SE.getSCEV(getArgByName(F, "z"));
    const SCEV *NUWAdd = SE.getAddExpr(X, Y, SCEV::FlagNUW);
    ASSERT_TRUE(cast<SCEVAddExpr>(NUWAdd)->hasNoUnsignedWrap());
    ASSERT_FALSE(cast<SCEVAddExpr>(NUWAdd)->hasNoSignedWrap());

    // Flags the expression already carries are not attached to the use, so the
    // use remains the expression itself.
    SCEVUse RedundantFlags(NUWAdd, SCEV::FlagNUW);
    EXPECT_FALSE(RedundantFlags.hasUseFlags());
    EXPECT_EQ(RedundantFlags, NUWAdd);

    // Only flags the expression does not carry itself remain on the use, while
    // the flags the use provides stay the same.
    SCEVUse MixedFlags(NUWAdd, SCEV::FlagNUW | SCEV::FlagNSW);
    EXPECT_TRUE(MixedFlags.hasUseFlags());
    EXPECT_FALSE(any(MixedFlags.getUseNoWrapFlags() & SCEV::FlagNUW));
    EXPECT_TRUE(any(MixedFlags.getUseNoWrapFlags() & SCEV::FlagNSW));
    EXPECT_EQ(MixedFlags.getNoWrapFlags(SCEV::FlagNUW | SCEV::FlagNSW),
              SCEV::FlagNUW | SCEV::FlagNSW);

    // Use flags are part of an expression's identity, so dropping the redundant
    // ones keeps expressions built from RedundantFlags canonical.
    const SCEV *MaxRedundantFlags = SE.getUMaxExpr(RedundantFlags, Z);
    EXPECT_EQ(MaxRedundantFlags, SE.getUMaxExpr(NUWAdd, Z));
    EXPECT_TRUE(SCEVUse(MaxRedundantFlags).isCanonical());

    // Flags that add information are still part of the expression's identity.
    const SCEV *MaxMixedFlags = SE.getUMaxExpr(MixedFlags, Z);
    EXPECT_NE(MaxMixedFlags, MaxRedundantFlags);
    EXPECT_FALSE(SCEVUse(MaxMixedFlags).isCanonical());
    EXPECT_EQ(SCEVUse(MaxMixedFlags).getCanonical(), MaxRedundantFlags);

    // Expressions that cannot carry no-wrap flags themselves must not get use
    // flags either, while FlagNone remains fine for them.
    const SCEV *ZExt =
        SE.getZeroExtendExpr(X, Type::getInt64Ty(F.getContext()));
    EXPECT_FALSE(SCEVUse(ZExt, SCEV::FlagNone).hasUseFlags());
#ifndef NDEBUG
    EXPECT_DEATH((void)SCEVUse(ZExt, SCEV::FlagNUW),
                 "use flags require an expression that can carry no-wrap");
    EXPECT_DEATH((void)SCEVUse(MaxRedundantFlags, SCEV::FlagNSW),
                 "use flags require an expression that can carry no-wrap");
#endif
  });
}

TEST_F(ScalarEvolutionsTest, ProveUMinULT) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M =
      parseAssemblyString("define void @foo(i32 %x, i32 %y) { "
                          "  ret void "
                          "} ",
                          Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    auto *Ty = Type::getInt32Ty(F.getContext());
    const SCEV *X = SE.getSCEV(getArgByName(F, "x"));
    const SCEV *Y = SE.getSCEV(getArgByName(F, "y"));
    const SCEV *UMin = SE.getUMinExpr(X, Y);

    // umin(X, Y) u< X + 1 when add is NUW.
    const SCEV *XPlusOneNUW = SE.getAddExpr(X, SE.getOne(Ty), SCEV::FlagNUW);
    EXPECT_TRUE(SE.isKnownPredicate(ICmpInst::ICMP_ULT, UMin, XPlusOneNUW));

    // Same via ICMP_UGT (swapped operands).
    EXPECT_TRUE(SE.isKnownPredicate(ICmpInst::ICMP_UGT, XPlusOneNUW, UMin));

    // Check the second operand: umin(X, Y) u< Y + 5 with NUW.
    const SCEV *Five = SE.getConstant(APInt(32, 5));
    const SCEV *YPlus5NUW = SE.getAddExpr(Y, Five, SCEV::FlagNUW);
    EXPECT_TRUE(SE.isKnownPredicate(ICmpInst::ICMP_ULT, UMin, YPlus5NUW));

    // Negative: without NUW, X + 2 might wrap to 0.
    const SCEV *Two = SE.getConstant(APInt(32, 2));
    const SCEV *XPlus2NoFlags = SE.getAddExpr(X, Two);
    EXPECT_FALSE(SE.isKnownPredicate(ICmpInst::ICMP_ULT, UMin, XPlus2NoFlags));

    // Negative: umin(X, Y) u< X is not provable (equal when X <= Y).
    EXPECT_FALSE(SE.isKnownPredicate(ICmpInst::ICMP_ULT, UMin, X));
  });
}

TEST_F(ScalarEvolutionsTest, SCEVgetRanges) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "define void @foo(i32 %i) { "
      "entry: "
      "  br label %loop.body "
      "loop.body: "
      "  %iv = phi i32 [ %iv.next, %loop.body ], [ 0, %entry ] "
      "  %iv.next = add nsw i32 %iv, 1 "
      "  %cmp = icmp eq i32 %iv.next, 16 "
      "  br i1 %cmp, label %exit, label %loop.body "
      "exit: "
      "  ret void "
      "} ",
      Err, C);

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *ScevIV = SE.getSCEV(getInstructionByName(F, "iv")); // {0,+,1}
    const SCEV *ScevI = SE.getSCEV(getArgByName(F, "i"));
    EXPECT_EQ(SE.getUnsignedRange(ScevIV).getLower(), 0);
    EXPECT_EQ(SE.getUnsignedRange(ScevIV).getUpper(), 16);

    const SCEV *Add = SE.getAddExpr(ScevI, ScevIV);
    ValueToSCEVMapTy RewriteMap;
    RewriteMap[cast<SCEVUnknown>(ScevI)->getValue()] =
        SE.getUMinExpr(ScevI, SE.getConstant(ScevI->getType(), 17));
    const SCEV *AddWithUMin =
        SCEVParameterRewriter::rewrite(Add, SE, RewriteMap);
    EXPECT_EQ(SE.getUnsignedRange(AddWithUMin).getLower(), 0);
    EXPECT_EQ(SE.getUnsignedRange(AddWithUMin).getUpper(), 33);
  });
}

TEST_F(ScalarEvolutionsTest, SCEVgetExitLimitForGuardedLoop) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "define void @foo(i32 %i) { "
      "entry: "
      "  %cmp3 = icmp ult i32 %i, 16 "
      "  br i1 %cmp3, label %loop.body, label %exit "
      "loop.body: "
      "  %iv = phi i32 [ %iv.next, %loop.body ], [ %i, %entry ] "
      "  %iv.next = add nsw i32 %iv, 1 "
      "  %cmp = icmp eq i32 %iv.next, 16 "
      "  br i1 %cmp, label %exit, label %loop.body "
      "exit: "
      "  ret void "
      "} ",
      Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *ScevIV = SE.getSCEV(getInstructionByName(F, "iv")); // {0,+,1}
    const Loop *L = cast<SCEVAddRecExpr>(ScevIV)->getLoop();

    const SCEV *BTC = SE.getBackedgeTakenCount(L);
    EXPECT_FALSE(isa<SCEVConstant>(BTC));
    const SCEV *MaxBTC = SE.getConstantMaxBackedgeTakenCount(L);
    EXPECT_EQ(cast<SCEVConstant>(MaxBTC)->getAPInt(), 15);
  });
}

TEST_F(ScalarEvolutionsTest, ImpliedViaAddRecStart) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "define void @foo(ptr %p) { "
      "entry: "
      "  %x = load i32, ptr %p, !range !0 "
      "  br label %loop "
      "loop: "
      "  %iv = phi i32 [ %x, %entry], [%iv.next, %backedge] "
      "  %ne.check = icmp ne i32 %iv, 0 "
      "  br i1 %ne.check, label %backedge, label %exit "
      "backedge: "
      "  %iv.next = add i32 %iv, -1 "
      "  br label %loop "
      "exit:"
      "  ret void "
      "} "
      "!0 = !{i32 0, i32 2147483647}",
      Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *X = SE.getSCEV(getInstructionByName(F, "x"));
    auto *Context = getInstructionByName(F, "iv.next");
    EXPECT_TRUE(SE.isKnownPredicateAt(ICmpInst::ICMP_NE, X,
                                      SE.getZero(X->getType()), Context));
  });
}

TEST_F(ScalarEvolutionsTest, UnsignedIsImpliedViaOperations) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M =
      parseAssemblyString("define void @foo(ptr %p1, ptr %p2) { "
                          "entry: "
                          "  %x = load i32, ptr %p1, !range !0 "
                          "  %cond = icmp ne i32 %x, 0 "
                          "  br i1 %cond, label %guarded, label %exit "
                          "guarded: "
                          "  %y = add i32 %x, -1 "
                          "  ret void "
                          "exit: "
                          "  ret void "
                          "} "
                          "!0 = !{i32 0, i32 2147483647}",
                          Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *X = SE.getSCEV(getInstructionByName(F, "x"));
    const SCEV *Y = SE.getSCEV(getInstructionByName(F, "y"));
    auto *Guarded = getInstructionByName(F, "y")->getParent();
    ASSERT_TRUE(Guarded);
    EXPECT_TRUE(
        SE.isBasicBlockEntryGuardedByCond(Guarded, ICmpInst::ICMP_ULT, Y, X));
    EXPECT_TRUE(
        SE.isBasicBlockEntryGuardedByCond(Guarded, ICmpInst::ICMP_UGT, X, Y));
  });
}

TEST_F(ScalarEvolutionsTest, ProveImplicationViaNarrowing) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "define i32 @foo(i32 %start, ptr %q) { "
      "entry: "
      "  %wide.start = zext i32 %start to i64 "
      "  br label %loop "
      "loop: "
      "  %wide.iv = phi i64 [%wide.start, %entry], [%wide.iv.next, %backedge] "
      "  %iv = phi i32 [%start, %entry], [%iv.next, %backedge] "
      "  %cond = icmp eq i64 %wide.iv, 0 "
      "  br i1 %cond, label %exit, label %backedge "
      "backedge: "
      "  %iv.next = add i32 %iv, -1 "
      "  %index = zext i32 %iv.next to i64 "
      "  %load.addr = getelementptr i32, ptr %q, i64 %index "
      "  %stop = load i32, ptr %load.addr "
      "  %loop.cond = icmp eq i32 %stop, 0 "
      "  %wide.iv.next = add nsw i64 %wide.iv, -1 "
      "  br i1 %loop.cond, label %loop, label %failure "
      "exit: "
      "  ret i32 0 "
      "failure: "
      "  unreachable "
      "} ",
      Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *IV = SE.getSCEV(getInstructionByName(F, "iv"));
    const SCEV *Zero = SE.getZero(IV->getType());
    auto *Backedge = getInstructionByName(F, "iv.next")->getParent();
    ASSERT_TRUE(Backedge);
    (void)IV;
    (void)Zero;
    // FIXME: This can only be proved with turned on option
    // scalar-evolution-use-expensive-range-sharpening which is currently off.
    // Enable the check once it's switched true by default.
    // EXPECT_TRUE(SE.isBasicBlockEntryGuardedByCond(Backedge,
    //                                               ICmpInst::ICMP_UGT,
    //                                               IV, Zero));
  });
}

TEST_F(ScalarEvolutionsTest, MatchURem) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "target datalayout = \"e-m:e-p:32:32-f64:32:64-f80:32-n8:16:32-S128\" "
      " "
      "define void @test(i32 %a, i32 %b, i16 %c, i64 %d) {"
      "entry: "
      "  %rem1 = urem i32 %a, 2"
      "  %rem2 = urem i32 %a, 5"
      "  %rem3 = urem i32 %a, %b"
      "  %c.ext = zext i16 %c to i32"
      "  %rem4 = urem i32 %c.ext, 2"
      "  %ext = zext i32 %rem4 to i64"
      "  %rem5 = urem i64 %d, 17179869184"
      "  ret void "
      "} ",
      Err, C);

  assert(M && "Could not parse module?");
  assert(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "test", [&](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    for (auto *N : {"rem1", "rem2", "rem3", "rem5"}) {
      auto *URemI = getInstructionByName(F, N);
      auto *S = SE.getSCEV(URemI);
      const SCEV *LHS, *RHS;
      EXPECT_TRUE(match(S, m_scev_URem(m_SCEV(LHS), m_SCEV(RHS), SE)));
      EXPECT_EQ(LHS, SE.getSCEV(URemI->getOperand(0)));
      EXPECT_EQ(RHS, SE.getSCEV(URemI->getOperand(1)));
      EXPECT_EQ(LHS->getType(), S->getType());
      EXPECT_EQ(RHS->getType(), S->getType());
    }

    // Check the case where the urem operand is zero-extended. Make sure the
    // match results are extended to the size of the input expression.
    auto *Ext = getInstructionByName(F, "ext");
    auto *URem1 = getInstructionByName(F, "rem4");
    auto *S = SE.getSCEV(Ext);
    const SCEV *LHS, *RHS;
    EXPECT_TRUE(match(S, m_scev_URem(m_SCEV(LHS), m_SCEV(RHS), SE)));
    EXPECT_NE(LHS, SE.getSCEV(URem1->getOperand(0)));
    // RHS and URem1->getOperand(1) have different widths, so compare the
    // integer values.
    EXPECT_EQ(cast<SCEVConstant>(RHS)->getValue()->getZExtValue(),
              cast<SCEVConstant>(SE.getSCEV(URem1->getOperand(1)))
                  ->getValue()
                  ->getZExtValue());
    EXPECT_EQ(LHS->getType(), S->getType());
    EXPECT_EQ(RHS->getType(), S->getType());
  });
}

TEST_F(ScalarEvolutionsTest, SCEVUDivFloorCeiling) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString("define void @foo() { "
                                                  "  ret void "
                                                  "} ",
                                                  Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    // Check that SCEV's udiv and uceil handling produce the correct results
    // for all 8 bit options. Div-by-zero is deliberately excluded.
    for (unsigned N = 0; N < 256; N++)
      for (unsigned D = 1; D < 256; D++) {
        APInt NInt(8, N);
        APInt DInt(8, D);
        using namespace llvm::APIntOps;
        APInt FloorInt = RoundingUDiv(NInt, DInt, APInt::Rounding::DOWN);
        APInt CeilingInt = RoundingUDiv(NInt, DInt, APInt::Rounding::UP);
        const SCEV *NS = SE.getConstant(NInt);
        const SCEV *DS = SE.getConstant(DInt);
        auto *FloorS = cast<SCEVConstant>(SE.getUDivExpr(NS, DS));
        auto *CeilingS = cast<SCEVConstant>(SE.getUDivCeilSCEV(NS, DS));
        ASSERT_TRUE(FloorS->getAPInt() == FloorInt);
        ASSERT_TRUE(CeilingS->getAPInt() == CeilingInt);
      }
  });
}

TEST_F(ScalarEvolutionsTest, CheckGetPowerOfTwo) {
  Module M("CheckGetPowerOfTwo", Context);
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Context), {}, false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "foo", M);
  BasicBlock *Entry = BasicBlock::Create(Context, "entry", F);
  IRBuilder<> Builder(Entry);
  Builder.CreateRetVoid();
  ScalarEvolution SE = buildSE(*F);

  for (unsigned short i = 0; i < 64; ++i)
    EXPECT_TRUE(
        dyn_cast<SCEVConstant>(SE.getPowerOfTwo(Type::getInt64Ty(Context), i))
            ->getValue()
            ->equalsInt(1ULL << i));
}

TEST_F(ScalarEvolutionsTest, ApplyLoopGuards) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "declare void @llvm.assume(i1)\n"
      "define void @test(i32 %num) {\n"
      "entry:\n"
      "  %u = urem i32 %num, 4\n"
      "  %cmp = icmp eq i32 %u, 0\n"
      "  tail call void @llvm.assume(i1 %cmp)\n"
      "  %cmp.1 = icmp ugt i32 %num, 0\n"
      "  tail call void @llvm.assume(i1 %cmp.1)\n"
      "  br label %for.body\n"
      "for.body:\n"
      "  %i.010 = phi i32 [ 0, %entry ], [ %inc, %for.body ]\n"
      "  %inc = add nuw nsw i32 %i.010, 1\n"
      "  %cmp2 = icmp ult i32 %inc, %num\n"
      "  br i1 %cmp2, label %for.body, label %exit\n"
      "exit:\n"
      "  ret void\n"
      "}\n",
      Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "test", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *TCScev = SE.getSCEV(getArgByName(F, "num"));
    const SCEV *ApplyLoopGuardsTC = SE.applyLoopGuards(TCScev, *LI.begin());
    // Assert that the new TC is (4 * ((4 umax %num) /u 4))
    APInt Four(32, 4);
    const SCEV *Constant4 = SE.getConstant(Four);
    const SCEV *Max = SE.getUMaxExpr(TCScev, Constant4);
    const SCEV *Mul = SE.getMulExpr(SE.getUDivExpr(Max, Constant4), Constant4);
    ASSERT_TRUE(Mul == ApplyLoopGuardsTC);
  });
}

TEST_F(ScalarEvolutionsTest, ForgetValueWithOverflowInst) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "declare { i32, i1 } @llvm.smul.with.overflow.i32(i32, i32) "
      "define void @foo(i32 %i) { "
      "entry: "
      "  br label %loop.body "
      "loop.body: "
      "  %iv = phi i32 [ %iv.next, %loop.body ], [ 0, %entry ] "
      "  %iv.next = add nsw i32 %iv, 1 "
      "  %call = call {i32, i1} @llvm.smul.with.overflow.i32(i32 %iv, i32 -2) "
      "  %extractvalue = extractvalue {i32, i1} %call, 0 "
      "  %cmp = icmp eq i32 %iv.next, 16 "
      "  br i1 %cmp, label %exit, label %loop.body "
      "exit: "
      "  ret void "
      "} ",
      Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    auto *ExtractValue = getInstructionByName(F, "extractvalue");
    auto *IV = getInstructionByName(F, "iv");

    auto *ExtractValueScev = SE.getSCEV(ExtractValue);
    EXPECT_NE(ExtractValueScev, nullptr);

    SE.forgetValue(IV);
    auto *ExtractValueScevForgotten = SE.getExistingSCEV(ExtractValue);
    EXPECT_EQ(ExtractValueScevForgotten, nullptr);
  });
}

TEST_F(ScalarEvolutionsTest, ComplexityComparatorIsStrictWeakOrdering) {
  // Regression test for a case where caching of equivalent values caused the
  // comparator to get inconsistent.
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(R"(
    define i32 @foo(i32 %arg0) {
      %1 = add i32 %arg0, 1
      %2 = add i32 %arg0, 1
      %3 = xor i32 %2, %1
      %4 = add i32 %3, %2
      %5 = add i32 %arg0, 1
      %6 = xor i32 %5, %arg0
      %7 = add i32 %arg0, %6
      %8 = add i32 %5, %7
      %9 = xor i32 %8, %7
      %10 = add i32 %9, %8
      %11 = xor i32 %10, %9
      %12 = add i32 %11, %10
      %13 = xor i32 %12, %11
      %14 = add i32 %12, %13
      %15 = add i32 %14, %4
      ret i32 %15
    })",
                                                  Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    // When _LIBCPP_HARDENING_MODE == _LIBCPP_HARDENING_MODE_DEBUG, this will
    // crash if the comparator has the specific caching bug.
    SE.getSCEV(F.getEntryBlock().getTerminator()->getOperand(0));
  });
}

TEST_F(ScalarEvolutionsTest, ComplexityComparatorIsStrictWeakOrdering2) {
  // Regression test for a case where caching of equivalent values caused the
  // comparator to get inconsistent.

  Type *Int64Ty = Type::getInt64Ty(Context);
  Type *PtrTy = PointerType::get(Context, 0);
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Context),
                                        {PtrTy, PtrTy, PtrTy, Int64Ty}, false);
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "f", M);
  BasicBlock *BB = BasicBlock::Create(Context, "entry", F);
  ReturnInst::Create(Context, nullptr, BB);

  ScalarEvolution SE = buildSE(*F);

  const SCEV *S0 = SE.getSCEV(F->getArg(0));
  const SCEV *S1 = SE.getSCEV(F->getArg(1));
  const SCEV *S2 = SE.getSCEV(F->getArg(2));

  const SCEV *P0 = SE.getPtrToAddrExpr(S0);
  const SCEV *P1 = SE.getPtrToAddrExpr(S1);
  const SCEV *P2 = SE.getPtrToAddrExpr(S2);

  const SCEV *M0 = SE.getNegativeSCEV(P0);
  const SCEV *M2 = SE.getNegativeSCEV(P2);

  SmallVector<SCEVUse, 6> Ops = {M2, P0, M0, P1, P2};
  // When _LIBCPP_HARDENING_MODE == _LIBCPP_HARDENING_MODE_DEBUG, this will
  // crash if the comparator has the specific caching bug.
  SE.getAddExpr(Ops);
}

TEST_F(ScalarEvolutionsTest, ComplexityComparatorIsStrictWeakOrdering3) {
  Type *Int64Ty = Type::getInt64Ty(Context);
  Constant *Init = Constant::getNullValue(Int64Ty);
  Type *PtrTy = PointerType::get(Context, 0);
  Constant *Null = Constant::getNullValue(PtrTy);
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Context), {}, false);

  Value *V0 = new GlobalVariable(M, Int64Ty, false,
                                 GlobalValue::ExternalLinkage, Init, "V0");
  Value *V1 = new GlobalVariable(M, Int64Ty, false,
                                 GlobalValue::ExternalLinkage, Init, "V1");
  Value *V2 = new GlobalVariable(M, Int64Ty, false,
                                 GlobalValue::InternalLinkage, Init, "V2");
  Function *F = Function::Create(FTy, Function::ExternalLinkage, "f", M);
  BasicBlock *BB = BasicBlock::Create(Context, "entry", F);
  Value *C0 = ICmpInst::Create(Instruction::ICmp, ICmpInst::ICMP_EQ, V0, Null,
                               "c0", BB);
  Value *C1 = ICmpInst::Create(Instruction::ICmp, ICmpInst::ICMP_EQ, V1, Null,
                               "c1", BB);
  Value *C2 = ICmpInst::Create(Instruction::ICmp, ICmpInst::ICMP_EQ, V2, Null,
                               "c2", BB);
  Value *Or0 = BinaryOperator::CreateOr(C0, C1, "or0", BB);
  Value *Or1 = BinaryOperator::CreateOr(Or0, C2, "or1", BB);
  ReturnInst::Create(Context, nullptr, BB);
  ScalarEvolution SE = buildSE(*F);
  // When _LIBCPP_HARDENING_MODE == _LIBCPP_HARDENING_MODE_DEBUG, this will
  // crash if the comparator is inconsistent about global variable linkage.
  SE.getSCEV(Or1);
}

TEST_F(ScalarEvolutionsTest, SimplifyICmpOperands) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M =
      parseAssemblyString("define i32 @foo(ptr %loc, i32 %a, i32 %b) {"
                          "entry: "
                          "  ret i32 %a "
                          "} ",
                          Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  // Remove common factor when there's no signed wrapping.
  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *B = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *VS = SE.getVScale(A->getType());
    const SCEV *VSxA = SE.getMulExpr(VS, A, SCEV::FlagNSW);
    const SCEV *VSxB = SE.getMulExpr(VS, B, SCEV::FlagNSW);

    {
      CmpPredicate NewPred = ICmpInst::ICMP_SLT;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = VSxB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_SLT);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }

    {
      CmpPredicate NewPred = ICmpInst::ICMP_ULT;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = VSxB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_ULT);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }

    {
      CmpPredicate NewPred = ICmpInst::ICMP_EQ;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = VSxB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_EQ);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }

    // Verify the common factor's position doesn't impede simplification.
    {
      const SCEV *C = SE.getConstant(A->getType(), 100);
      const SCEV *CxVS = SE.getMulExpr(C, VS, SCEV::FlagNSW);

      // Verify common factor is available at different indices.
      ASSERT_TRUE(isa<SCEVVScale>(cast<SCEVMulExpr>(VSxA)->getOperand(0)) !=
                  isa<SCEVVScale>(cast<SCEVMulExpr>(CxVS)->getOperand(0)));

      CmpPredicate NewPred = ICmpInst::ICMP_SLT;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = CxVS;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_SLT);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, C);
    }
  });

  // Remove common factor when there's no unsigned wrapping.
  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *B = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *VS = SE.getVScale(A->getType());
    const SCEV *VSxA = SE.getMulExpr(VS, A, SCEV::FlagNUW);
    const SCEV *VSxB = SE.getMulExpr(VS, B, SCEV::FlagNUW);

    {
      CmpPredicate NewPred = ICmpInst::ICMP_SLT;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = VSxB;
      EXPECT_FALSE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
    }

    {
      CmpPredicate NewPred = ICmpInst::ICMP_ULT;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = VSxB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_ULT);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }

    {
      CmpPredicate NewPred = ICmpInst::ICMP_EQ;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = VSxB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_EQ);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }
  });

  // Do not remove common factor due to wrap flag mismatch.
  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *B = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *VS = SE.getVScale(A->getType());
    const SCEV *VSxA = SE.getMulExpr(VS, A, SCEV::FlagNSW);
    const SCEV *VSxB = SE.getMulExpr(VS, B, SCEV::FlagNUW);

    {
      CmpPredicate NewPred = ICmpInst::ICMP_SLT;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = VSxB;
      EXPECT_FALSE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
    }

    {
      CmpPredicate NewPred = ICmpInst::ICMP_ULT;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = VSxB;
      EXPECT_FALSE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
    }

    {
      CmpPredicate NewPred = ICmpInst::ICMP_EQ;
      SCEVUse NewLHS = VSxA;
      SCEVUse NewRHS = VSxB;
      EXPECT_FALSE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
    }
  });

  // Cancel common constant addend: (K + A) pred (K + B) --> A pred B
  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *B = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *K1 = SE.getConstant(A->getType(), 42);
    const SCEV *K2 = SE.getConstant(A->getType(), 99);

    // (42 + %a)<nsw> slt (42 + %b)<nsw>  -->  %a slt %b
    {
      const SCEV *K1pA = SE.getAddExpr(K1, A, SCEV::FlagNSW);
      const SCEV *K1pB = SE.getAddExpr(K1, B, SCEV::FlagNSW);
      CmpPredicate NewPred = ICmpInst::ICMP_SLT;
      SCEVUse NewLHS = K1pA;
      SCEVUse NewRHS = K1pB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_SLT);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }

    // (42 + %a)<nuw> ult (42 + %b)<nuw>  -->  %a ult %b
    {
      const SCEV *K1pA = SE.getAddExpr(K1, A, SCEV::FlagNUW);
      const SCEV *K1pB = SE.getAddExpr(K1, B, SCEV::FlagNUW);
      CmpPredicate NewPred = ICmpInst::ICMP_ULT;
      SCEVUse NewLHS = K1pA;
      SCEVUse NewRHS = K1pB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_ULT);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }

    // (42 + %a)<nsw> slt (99 + %b)<nsw>  -->  no simplification (K mismatch)
    {
      const SCEV *K1pA = SE.getAddExpr(K1, A, SCEV::FlagNSW);
      const SCEV *K2pB = SE.getAddExpr(K2, B, SCEV::FlagNSW);
      CmpPredicate NewPred = ICmpInst::ICMP_SLT;
      SCEVUse NewLHS = K1pA;
      SCEVUse NewRHS = K2pB;
      EXPECT_FALSE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
    }
  });

  // Cancel common constant multiplier: (C * A) pred (C * B) --> A pred B
  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *B = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *PosC = SE.getConstant(A->getType(), 3);
    const SCEV *NegC = SE.getConstant(A->getType(), -3, /*isSigned=*/true);

    // (3 * %a)<nsw> slt (3 * %b)<nsw>  -->  %a slt %b  (C > 0)
    {
      const SCEV *PosCA = SE.getMulExpr(PosC, A, SCEV::FlagNSW);
      const SCEV *PosCB = SE.getMulExpr(PosC, B, SCEV::FlagNSW);
      CmpPredicate NewPred = ICmpInst::ICMP_SLT;
      SCEVUse NewLHS = PosCA;
      SCEVUse NewRHS = PosCB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_SLT);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }

    // (3 * %a)<nuw> ult (3 * %b)<nuw>  -->  %a ult %b  (C != 0)
    {
      const SCEV *PosCA = SE.getMulExpr(PosC, A, SCEV::FlagNUW);
      const SCEV *PosCB = SE.getMulExpr(PosC, B, SCEV::FlagNUW);
      CmpPredicate NewPred = ICmpInst::ICMP_ULT;
      SCEVUse NewLHS = PosCA;
      SCEVUse NewRHS = PosCB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_ULT);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }

    // (-3 * %a)<nsw> slt (-3 * %b)<nsw>  -->  no simplification (C < 0)
    {
      const SCEV *NegCA = SE.getMulExpr(NegC, A, SCEV::FlagNSW);
      const SCEV *NegCB = SE.getMulExpr(NegC, B, SCEV::FlagNSW);
      CmpPredicate NewPred = ICmpInst::ICMP_SLT;
      SCEVUse NewLHS = NegCA;
      SCEVUse NewRHS = NegCB;
      EXPECT_FALSE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
    }
  });

  // Equality: cancel common constant addend without no-wrap flags.
  // (K + A) eq/ne (K + B) --> A eq/ne B
  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *B = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *K = SE.getConstant(A->getType(), 42);

    const SCEV *KpA = SE.getAddExpr(K, A);
    const SCEV *KpB = SE.getAddExpr(K, B);

    // (42 + %a) eq (42 + %b)  -->  %a eq %b
    {
      CmpPredicate NewPred = ICmpInst::ICMP_EQ;
      SCEVUse NewLHS = KpA;
      SCEVUse NewRHS = KpB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_EQ);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }

    // (42 + %a) ne (42 + %b)  -->  %a ne %b
    {
      CmpPredicate NewPred = ICmpInst::ICMP_NE;
      SCEVUse NewLHS = KpA;
      SCEVUse NewRHS = KpB;
      EXPECT_TRUE(SE.SimplifyICmpOperands(NewPred, NewLHS, NewRHS));
      EXPECT_EQ(NewPred, ICmpInst::ICMP_NE);
      EXPECT_EQ(NewLHS, A);
      EXPECT_EQ(NewRHS, B);
    }
  });

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *Numerator = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *Denominator = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *Quotient = SE.getUDivExpr(Numerator, Denominator);
    const SCEV *Zero = SE.getZero(Numerator->getType());

    auto CheckSimplification = [&](CmpPredicate Pred,
                                   ICmpInst::Predicate ExpectedPred) {
      SCEVUse LHS = Quotient;
      SCEVUse RHS = Zero;
      EXPECT_TRUE(SE.SimplifyICmpOperands(Pred, LHS, RHS));
      EXPECT_EQ(Pred, ExpectedPred);
      EXPECT_EQ(LHS, Numerator);
      EXPECT_EQ(RHS, Denominator);
    };

    // a / b == 0  =>  a < b
    CheckSimplification(ICmpInst::ICMP_EQ, ICmpInst::ICMP_ULT);
    // a / b != 0  =>  a >= b
    CheckSimplification(ICmpInst::ICMP_NE, ICmpInst::ICMP_UGE);
  });
}

// A compare of a umin with one of its operands is simplified when the umin
// operand only differs from the compared value by a use flag.
TEST_F(ScalarEvolutionsTest, SimplifyCmpOfUMinWithFlaggedOperand) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M =
      parseAssemblyString("define void @foo(i32 %x, i32 %y, i32 %z) { "
                          "  ret void "
                          "} ",
                          Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *X = SE.getSCEV(getArgByName(F, "x"));
    const SCEV *Y = SE.getSCEV(getArgByName(F, "y"));
    const SCEV *Z = SE.getSCEV(getArgByName(F, "z"));
    const SCEV *E = SE.getAddExpr(X, Y);
    SCEVUse FlaggedE(E, SCEV::FlagNUW);
    ASSERT_TRUE(FlaggedE.hasUseFlags());
    SmallVector<SCEVUse, 2> Ops = {Z, FlaggedE};
    const SCEV *UMin = SE.getUMinExpr(Ops);
    ASSERT_TRUE(isa<SCEVUMinExpr>(UMin));

    CmpPredicate Pred = ICmpInst::ICMP_ULT;
    SCEVUse LHS = UMin, RHS = E;
    EXPECT_TRUE(SE.SimplifyICmpOperands(Pred, LHS, RHS));
    EXPECT_EQ(Pred, ICmpInst::ICMP_ULT);
    EXPECT_EQ(LHS.getPointer(), Z);
    EXPECT_EQ(RHS.getPointer(), E);
  });
}

// Same as above, with the use flag on an operand of the umin operand.
TEST_F(ScalarEvolutionsTest, SimplifyCmpOfUMinWithNestedFlaggedOperand) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M =
      parseAssemblyString("define void @foo(i32 %x, i32 %y, i32 %z) { "
                          "  ret void "
                          "} ",
                          Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *X = SE.getSCEV(getArgByName(F, "x"));
    const SCEV *Y = SE.getSCEV(getArgByName(F, "y"));
    const SCEV *Z = SE.getSCEV(getArgByName(F, "z"));
    const SCEV *E = SE.getAddExpr(X, Y);
    SCEVUse FlaggedE(E, SCEV::FlagNUW);
    const SCEV *NestedE = SE.getUDivExpr(E, Z);
    const SCEV *FlaggedNestedE = SE.getUDivExpr(FlaggedE, Z);
    ASSERT_NE(NestedE, FlaggedNestedE);
    SmallVector<SCEVUse, 2> Ops = {X, FlaggedNestedE};
    const SCEV *UMin = SE.getUMinExpr(Ops);
    ASSERT_TRUE(isa<SCEVUMinExpr>(UMin));

    CmpPredicate Pred = ICmpInst::ICMP_ULT;
    SCEVUse LHS = UMin, RHS = NestedE;
    EXPECT_TRUE(SE.SimplifyICmpOperands(Pred, LHS, RHS));
    EXPECT_EQ(Pred, ICmpInst::ICMP_ULT);
    EXPECT_EQ(LHS.getPointer(), X);
    EXPECT_EQ(RHS.getPointer(), NestedE);
  });
}

// The simplified compare of a umin with one of its operands has no samesign,
// as the other operands need not have the same sign as the compared operand.
TEST_F(ScalarEvolutionsTest, SimplifyCmpOfUMinDropsSameSign) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M =
      parseAssemblyString("define void @foo(i32 %x, i32 %y) { "
                          "  ret void "
                          "} ",
                          Err, C);

  ASSERT_TRUE(M && "Could not parse module?");
  ASSERT_TRUE(!verifyModule(*M) && "Must have been well formed!");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *X = SE.getSCEV(getArgByName(F, "x"));
    const SCEV *Y = SE.getSCEV(getArgByName(F, "y"));
    const SCEV *UMin = SE.getUMinExpr(X, Y);
    ASSERT_TRUE(isa<SCEVUMinExpr>(UMin));

    CmpPredicate Pred(ICmpInst::ICMP_ULT, /*HasSameSign=*/true);
    SCEVUse LHS = UMin, RHS = Y;
    EXPECT_TRUE(SE.SimplifyICmpOperands(Pred, LHS, RHS));
    EXPECT_EQ(Pred, ICmpInst::ICMP_ULT);
    EXPECT_FALSE(Pred.hasSameSign());
    EXPECT_EQ(LHS.getPointer(), X);
    EXPECT_EQ(RHS.getPointer(), Y);
  });
}

// An operand of a SCEV expression is a SCEVUse and may carry use-specific
// no-wrap flags. Check that SCEV::print renders the operands as uses, so such a
// flag is visible in the printout of the expression using it.
TEST_F(ScalarEvolutionsTest, PrintUseFlagsOfOperands) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      R"(define void @f(i32 %a, i32 %b) {
      entry:
        br label %loop

      loop:
        %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
        %iv.next = add i32 %iv, 1
        %c = icmp ult i32 %iv.next, 10
        br i1 %c, label %loop, label %exit

      exit:
        ret void
      })",
      Err, C);

  if (!M) {
    Err.print("ScalarEvolutionTest", errs());
    ASSERT_TRUE(M && "Could not parse module?");
  }
  ASSERT_TRUE(!verifyModule(*M, &errs()) && "Must have been well formed!");

  runWithSE(*M, "f", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    auto Rendered = [](SCEVUse U) {
      std::string S;
      raw_string_ostream OS(S);
      OS << U;
      return S;
    };

    SCEVUse A = SE.getSCEV(getArgByName(F, "a"));
    SCEVUse B = SE.getSCEV(getArgByName(F, "b"));
    const Loop *L = LI.getLoopFor(getInstructionByName(F, "iv")->getParent());

    // Uses of (%a + %b) and (4 + %a) carrying use-specific no-wrap flags.
    SCEVUse Add = SE.getAddExpr(A, B);
    SCEVUse Add4 = SE.getAddExpr(A, SE.getConstant(APInt(32, 4)));
    SCEVUse NUWAdd(Add, SCEV::FlagNUW);
    SCEVUse NSWAdd4(Add4, SCEV::FlagNSW);
    EXPECT_EQ(Rendered(Add), "(%a + %b)");
    EXPECT_EQ(Rendered(Add4), "(4 + %a)");
    EXPECT_EQ(Rendered(NUWAdd), "(%a + %b)<u nuw>");
    EXPECT_EQ(Rendered(NSWAdd4), "(4 + %a)<u nsw>");

    SCEVUse Max = SE.getUMaxExpr(NUWAdd, NSWAdd4);
    EXPECT_EQ(Rendered(Max), "((4 + %a)<u nsw> umax (%a + %b)<u nuw>)");

    SCEVUse UDiv = SE.getUDivExpr(NUWAdd, NSWAdd4);
    EXPECT_EQ(Rendered(UDiv), "((%a + %b)<u nuw> /u (4 + %a)<u nsw>)");

    SCEVUse AR = SE.getAddRecExpr(NUWAdd, NSWAdd4, L, SCEV::FlagNone);
    EXPECT_EQ(Rendered(AR), "{(%a + %b)<u nuw>,+,(4 + %a)<u nsw>}<%loop>");

    // Casts print their operand as a use as well.
    Type *I16 = Type::getInt16Ty(F.getContext());
    Type *I64 = Type::getInt64Ty(F.getContext());
    EXPECT_EQ(Rendered(SE.getTruncateExpr(NUWAdd, I16)),
              "(trunc i32 (%a + %b)<u nuw> to i16)");
    EXPECT_EQ(Rendered(SE.getZeroExtendExpr(NSWAdd4, I64)),
              "(zext i32 (4 + %a)<u nsw> to i64)");
    EXPECT_EQ(Rendered(SE.getSignExtendExpr(NUWAdd, I64)),
              "(sext i32 (%a + %b)<u nuw> to i64)");
  });
}

// An operand carrying use-specific no-wrap flags makes the expression built
// from it distinct from the one built from the bare operand
TEST_F(ScalarEvolutionsTest, OperandUseFlagsArePartOfIdentity) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      R"(define void @f(i32 %x, i32 %y, i32 %z, i1 %c) {
      entry:
        br label %loop
      loop:
        br i1 %c, label %loop, label %exit
      exit:
        ret void
      })",
      Err, C);

  if (!M) {
    Err.print("ScalarEvolutionTest", errs());
    ASSERT_TRUE(M && "Could not parse module?");
  }

  runWithSE(*M, "f", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *X = SE.getSCEV(getArgByName(F, "x"));
    const SCEV *Y = SE.getSCEV(getArgByName(F, "y"));
    const SCEV *Z = SE.getSCEV(getArgByName(F, "z"));
    // Only expressions that can carry no-wrap flags themselves may have use
    // flags. Flag a product for the sum below and a sum for all other nodes, so
    // the flagged operand does not fold into the expression built from it.
    const SCEV *Mul = SE.getMulExpr(X, Y);
    const SCEV *Add = SE.getAddExpr(X, Y);
    SCEVUse MulNUW(Mul, SCEV::FlagNUW);
    SCEVUse MulNSW(Add, SCEV::FlagNUW);
    ASSERT_FALSE(LI.empty());
    const Loop *L = *LI.begin();

    // Each builder keys its uniquing on the operand uses, so the flagged
    // operand yields a different expression for every kind of node.
    SCEVUse FlaggedAdd = SE.getAddExpr(MulNUW, Z);
    EXPECT_NE(FlaggedAdd, SE.getAddExpr(Mul, Z));
    EXPECT_NE(SE.getMulExpr(MulNSW, Z), SE.getMulExpr(Add, Z));
    EXPECT_NE(SE.getUDivExpr(MulNSW, Z), SE.getUDivExpr(Add, Z));
    EXPECT_NE(SE.getUMaxExpr(MulNSW, Z), SE.getUMaxExpr(Add, Z));
    EXPECT_NE(SE.getAddRecExpr(MulNSW, Z, L, SCEV::FlagNone),
              SE.getAddRecExpr(Add, Z, L, SCEV::FlagNone));
    SmallVector<SCEVUse, 2> FlaggedSeqOps = {MulNSW, Z};
    SmallVector<SCEVUse, 2> BareSeqOps = {Add, Z};
    EXPECT_NE(SE.getUMinExpr(FlaggedSeqOps, /*Sequential=*/true),
              SE.getUMinExpr(BareSeqOps, /*Sequential=*/true));

    EXPECT_EQ(FlaggedAdd->getCanonical(), SE.getAddExpr(Mul, Z));
    EXPECT_EQ(SE.getUDivExpr(MulNSW, Z)->getCanonical(),
              SE.getUDivExpr(Add, Z));

    // The flagged use is the operand of the expression built from it, while the
    // canonical form's operands are all bare.
    SmallVector<SCEVUse> FlaggedOps;
    copy_if(FlaggedAdd->operands(), std::back_inserter(FlaggedOps),
            [](SCEVUse Op) { return Op.hasUseFlags(); });
    ASSERT_EQ(FlaggedOps.size(), 1u);
    EXPECT_EQ(FlaggedOps[0], MulNUW);
    EXPECT_TRUE(none_of(FlaggedAdd->getCanonical()->operands(),
                        [](SCEVUse Op) { return Op.hasUseFlags(); }));
  });
}

TEST_F(ScalarEvolutionsTest, CastsOfUsesWithNoWrapFlags) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      R"(define void @f(i32 %a, i32 %b) {
      entry:
        ret void
      })",
      Err, C);

  if (!M) {
    Err.print("ScalarEvolutionTest", errs());
    ASSERT_TRUE(M && "Could not parse module?");
  }
  ASSERT_TRUE(!verifyModule(*M, &errs()) && "Must have been well formed!");

  runWithSE(*M, "f", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    Type *I16 = Type::getInt16Ty(F.getContext());
    Type *I64 = Type::getInt64Ty(F.getContext());

    SCEVUse Add = SE.getAddExpr(SE.getSCEV(getArgByName(F, "a")),
                                SE.getSCEV(getArgByName(F, "b")));
    SCEVUse NUWAdd(Add, SCEV::FlagNUW);

    // Check that Cast keeps the use-specific flags of NUWAdd and is a
    // node distinct from Canon, the same cast of the canonical operand.
    auto CheckCast = [&Add](const SCEV *Cast, const SCEV *Canon) {
      SCEVUse Op = cast<SCEVCastExpr>(Cast)->getOperand();
      EXPECT_EQ(Op.getPointer(), Add.getPointer());
      EXPECT_EQ(Op.getUseNoWrapFlags(), SCEV::FlagNUW);
      EXPECT_NE(Cast, Canon);
    };
    CheckCast(SE.getTruncateExpr(NUWAdd, I16), SE.getTruncateExpr(Add, I16));
    CheckCast(SE.getZeroExtendExpr(NUWAdd, I64),
              SE.getZeroExtendExpr(Add, I64));
    CheckCast(SE.getSignExtendExpr(NUWAdd, I64),
              SE.getSignExtendExpr(Add, I64));
    CheckCast(SE.getCastExpr(scTruncate, NUWAdd, I16),
              SE.getCastExpr(scTruncate, Add, I16));
    CheckCast(SE.getCastExpr(scZeroExtend, NUWAdd, I64),
              SE.getCastExpr(scZeroExtend, Add, I64));
    CheckCast(SE.getCastExpr(scSignExtend, NUWAdd, I64),
              SE.getCastExpr(scSignExtend, Add, I64));
    CheckCast(SE.getAnyExtendExpr(NUWAdd, I64), SE.getAnyExtendExpr(Add, I64));
  });
}

TEST_F(ScalarEvolutionsTest, ExtendFoldCacheKeysUseFlags) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      R"(define void @f(i32 %x) {
      entry:
        ret void
      })",
      Err, C);

  if (!M) {
    Err.print("ScalarEvolutionTest", errs());
    ASSERT_TRUE(M && "Could not parse module?");
  }
  ASSERT_TRUE(!verifyModule(*M, &errs()) && "Must have been well formed!");

  runWithSE(*M, "f", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    Type *I32 = Type::getInt32Ty(F.getContext());
    Type *I64 = Type::getInt64Ty(F.getContext());

    // Build (-2 * smax(smin(%x, 0), -50)), which is known to be in [0, 100],
    // but cannot be proven to not wrap in an unsigned sense.
    const SCEV *X = SE.getSCEV(getArgByName(F, "x"));
    const SCEV *Bounded = SE.getSMaxExpr(SE.getSMinExpr(X, SE.getZero(I32)),
                                         SE.getConstant(I32, -50, true));
    SCEVUse Mul = SE.getMulExpr(SE.getConstant(I32, -2, true), Bounded);
    ASSERT_TRUE(isa<SCEVMulExpr>(Mul));
    ASSERT_FALSE(cast<SCEVMulExpr>(Mul.getPointer())->hasNoUnsignedWrap());
    ASSERT_TRUE(SE.isKnownNonNegative(Mul));

    SCEVUse MulNUW(Mul, SCEV::FlagNUW);
    ASSERT_TRUE(MulNUW.hasUseFlags());

    // For a known non-negative operand, getSignExtendExpr folds to a zero
    // extend of the same operand use, and the fold gets cached. Make sure flags
    // of SCEVUse operands are handled correctly.
    const SCEV *SExtNUW = SE.getSignExtendExpr(MulNUW, I64);
    const SCEV *SExtPlain = SE.getSignExtendExpr(Mul, I64);
    EXPECT_NE(SExtNUW, SExtPlain);
    EXPECT_EQ(cast<SCEVZeroExtendExpr>(SExtNUW)->getOperand(), MulNUW);
    EXPECT_EQ(cast<SCEVZeroExtendExpr>(SExtPlain)->getOperand(), Mul);
  });
}

TEST_F(ScalarEvolutionsTest, AddExprUseFlags) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      R"(define void @f(i32 %a, i32 %b, i32 %c) {
      entry:
        ret void
      })",
      Err, C);

  if (!M) {
    Err.print("ScalarEvolutionTest", errs());
    ASSERT_TRUE(M && "Could not parse module?");
  }
  ASSERT_TRUE(!verifyModule(*M, &errs()) && "Must have been well formed!");

  runWithSE(*M, "f", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *B = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *Cc = SE.getSCEV(getArgByName(F, "c"));
    Type *I32 = A->getType();

    // The sum is built as-is, so the use carries the requested flags.
    SCEVUse Sum = SE.getAddExpr(A, B, {SCEV::FlagNone, SCEV::FlagNUW});
    EXPECT_TRUE(Sum.hasUseFlags());
    EXPECT_EQ(Sum.getUseNoWrapFlags(), SCEV::FlagNUW);

    // Same as Sun, but without NUW use flags.
    const SCEV *BareSum = SE.getAddExpr(A, B);
    EXPECT_EQ(Sum.getPointer(), BareSum);
    EXPECT_EQ(cast<SCEVAddExpr>(BareSum)->getNoWrapFlags(SCEV::FlagNUW),
              SCEV::FlagNone);
    EXPECT_EQ(Sum.getCanonical(), BareSum);
    EXPECT_FALSE(SCEVUse(BareSum).hasUseFlags());

    // Operands get sorted by complexity, so their order does not matter.
    EXPECT_EQ(SE.getAddExpr(B, A, {SCEV::FlagNone, SCEV::FlagNUW}), Sum);

    // The same holds for sums of more than two operands.
    SmallVector<SCEVUse, 3> Ops = {Cc, B, A};
    SCEVUse Sum3 = SE.getAddExpr(Ops, {SCEV::FlagNone, SCEV::FlagNSW});
    EXPECT_EQ(Sum3.getUseNoWrapFlags(), SCEV::FlagNSW);
    EXPECT_EQ(Sum3.getCanonical(), SE.getAddExpr(A, B, Cc));

    // Flags the expression already carries add nothing to the use.
    SCEVUse NUWSum = SE.getAddExpr(A, Cc, {SCEV::FlagNUW, SCEV::FlagNUW});
    ASSERT_TRUE(cast<SCEVAddExpr>(NUWSum.getPointer())->hasNoUnsignedWrap());
    EXPECT_FALSE(NUWSum.hasUseFlags());

    // A sum folded to a single operand, a flattened nested sum and a
    // sum distributed into a product all describe a different computation than
    // the requested sum, so none of them may carry its flags.
    auto CheckNoUseFlags = [](SCEVUse U) {
      EXPECT_FALSE(U.hasUseFlags());
      EXPECT_EQ(U.getUseNoWrapFlags(), SCEV::FlagNone);
    };
    CheckNoUseFlags(SE.getAddExpr(SE.getConstant(APInt(32, 1)),
                                  SE.getConstant(APInt(32, 2)),
                                  {SCEV::FlagNone, SCEV::FlagNUW}));
    CheckNoUseFlags(
        SE.getAddExpr(A, SE.getZero(I32), {SCEV::FlagNone, SCEV::FlagNUW}));
    CheckNoUseFlags(SE.getAddExpr(A, SE.getAddExpr(B, Cc),
                                  {SCEV::FlagNone, SCEV::FlagNUW}));
    CheckNoUseFlags(SE.getAddExpr(A, A, {SCEV::FlagNone, SCEV::FlagNUW}));

    // SCEV flags are valid for all subsets and orders of the operands, so
    // use-specific flags can be preserved when folding constants. the requested
    // flags already cover, so it keeps carrying them.
    SmallVector<SCEVUse, 3> FoldedOps = {SE.getConstant(APInt(32, 1)),
                                         SE.getConstant(APInt(32, 2)), A};
    SCEVUse FoldedSum = SE.getAddExpr(
        FoldedOps, {SCEV::FlagNone, SCEV::FlagNUW | SCEV::FlagNSW});
    EXPECT_EQ(FoldedSum.getCanonical(),
              SE.getAddExpr(SE.getConstant(I32, 3), A));
    EXPECT_EQ(FoldedSum.getUseNoWrapFlags(), SCEV::FlagNUW | SCEV::FlagNSW);

#ifndef NDEBUG
    EXPECT_DEATH((void)SE.getAddExpr(A, B, {SCEV::FlagNone, SCEV::FlagNW}),
                 "only nuw or nsw allowed");
#endif
  });
}

TEST_F(ScalarEvolutionsTest, MulExprUseFlags) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      R"(define void @f(i32 %a, i32 %b, i32 %c) {
      entry:
        br label %loop

      loop:
        %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
        %iv.next = add i32 %iv, 1
        %cond = icmp ult i32 %iv.next, 10
        br i1 %cond, label %loop, label %exit

      exit:
        ret void
      })",
      Err, C);

  if (!M) {
    Err.print("ScalarEvolutionTest", errs());
    ASSERT_TRUE(M && "Could not parse module?");
  }
  ASSERT_TRUE(!verifyModule(*M, &errs()) && "Must have been well formed!");

  runWithSE(*M, "f", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *B = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *Cc = SE.getSCEV(getArgByName(F, "c"));
    const SCEV *IV = SE.getSCEV(getInstructionByName(F, "iv"));
    ASSERT_TRUE(isa<SCEVAddRecExpr>(IV));
    Type *I32 = A->getType();
    const SCEV *Two = SE.getConstant(I32, 2);
    const SCEV *Three = SE.getConstant(I32, 3);

    // The product is built as-is, use carries the requested flags.
    SCEVUse Prod = SE.getMulExpr(A, B, {SCEV::FlagNone, SCEV::FlagNUW});
    EXPECT_TRUE(Prod.hasUseFlags());
    EXPECT_EQ(Prod.getUseNoWrapFlags(), SCEV::FlagNUW);

    // Same as Prod, but without NUW use flags.
    const SCEV *BareProd = SE.getMulExpr(A, B);
    EXPECT_EQ(Prod.getPointer(), BareProd);
    EXPECT_EQ(cast<SCEVMulExpr>(BareProd)->getNoWrapFlags(SCEV::FlagNUW),
              SCEV::FlagNone);
    EXPECT_EQ(Prod.getCanonical(), BareProd);
    EXPECT_FALSE(SCEVUse(BareProd).hasUseFlags());

    // Operands get sorted by complexity, so their order does not matter.
    EXPECT_EQ(SE.getMulExpr(B, A, {SCEV::FlagNone, SCEV::FlagNUW}), Prod);

    // The same holds for products of more than two operands.
    SmallVector<SCEVUse, 3> Ops = {Cc, B, A};
    SCEVUse Prod3 = SE.getMulExpr(Ops, {SCEV::FlagNone, SCEV::FlagNSW});
    EXPECT_EQ(Prod3.getUseNoWrapFlags(), SCEV::FlagNSW);
    EXPECT_EQ(Prod3.getCanonical(), SE.getMulExpr(A, B, Cc));

    // Flags the expression already carries add nothing to the use.
    SCEVUse NUWProd = SE.getMulExpr(A, Cc, {SCEV::FlagNUW, SCEV::FlagNUW});
    ASSERT_TRUE(cast<SCEVMulExpr>(NUWProd.getPointer())->hasNoUnsignedWrap());
    EXPECT_FALSE(NUWProd.hasUseFlags());

    // A product folded to a single operand, a flattened nested product and a
    // constant distributed over a sum or into a recurrence all describe a
    // different computation than the requested product, so none of them may
    // carry its flags.
    auto CheckNoUseFlags = [](SCEVUse U) {
      EXPECT_FALSE(U.hasUseFlags());
      EXPECT_EQ(U.getUseNoWrapFlags(), SCEV::FlagNone);
    };
    CheckNoUseFlags(SE.getMulExpr(Two, Three, {SCEV::FlagNone, SCEV::FlagNUW}));
    CheckNoUseFlags(
        SE.getMulExpr(A, SE.getOne(I32), {SCEV::FlagNone, SCEV::FlagNUW}));
    CheckNoUseFlags(
        SE.getMulExpr(A, SE.getZero(I32), {SCEV::FlagNone, SCEV::FlagNUW}));
    CheckNoUseFlags(SE.getMulExpr(A, SE.getMulExpr(B, Cc),
                                  {SCEV::FlagNone, SCEV::FlagNUW}));
    CheckNoUseFlags(SE.getMulExpr(Two, SE.getAddExpr(SE.getOne(I32), A),
                                  {SCEV::FlagNone, SCEV::FlagNUW}));
    CheckNoUseFlags(SE.getMulExpr(Two, IV, {SCEV::FlagNone, SCEV::FlagNUW}));

    // SCEV flags are valid for all subsets and orders of the operands, so
    // use-specific flags can be preserved when folding constants.
    SmallVector<SCEVUse, 3> FoldedOps = {Two, Three, A};
    SCEVUse FoldedProd = SE.getMulExpr(
        FoldedOps, {SCEV::FlagNone, SCEV::FlagNUW | SCEV::FlagNSW});
    EXPECT_EQ(FoldedProd.getCanonical(),
              SE.getMulExpr(SE.getConstant(I32, 6), A));
    EXPECT_EQ(FoldedProd.getUseNoWrapFlags(), SCEV::FlagNUW | SCEV::FlagNSW);

#ifndef NDEBUG
    EXPECT_DEATH((void)SE.getMulExpr(A, B, {SCEV::FlagNone, SCEV::FlagNW}),
                 "only nuw or nsw allowed");
#endif
  });
}

TEST_F(ScalarEvolutionsTest, AddRecExprUseFlags) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      R"(define void @f(i32 %a, i32 %b, i32 %c) {
      entry:
        br label %loop.1

      loop.1:
        %iv.1 = phi i32 [ 0, %entry ], [ %iv.1.next, %loop.1 ]
        %iv.1.next = add i32 %iv.1, 1
        %cond.1 = icmp ult i32 %iv.1.next, 10
        br i1 %cond.1, label %loop.1, label %loop.2

      loop.2:
        %iv.2 = phi i32 [ 0, %loop.1 ], [ %iv.2.next, %loop.2 ]
        %iv.2.next = add i32 %iv.2, 1
        %cond.2 = icmp ult i32 %iv.2.next, 10
        br i1 %cond.2, label %loop.2, label %exit

      exit:
        ret void
      })",
      Err, C);

  if (!M) {
    Err.print("ScalarEvolutionTest", errs());
    ASSERT_TRUE(M && "Could not parse module?");
  }
  ASSERT_TRUE(!verifyModule(*M, &errs()) && "Must have been well formed!");

  runWithSE(*M, "f", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *B = SE.getSCEV(getArgByName(F, "b"));
    const SCEV *Cc = SE.getSCEV(getArgByName(F, "c"));
    Type *I32 = A->getType();
    const Loop *L1 =
        LI.getLoopFor(getInstructionByName(F, "iv.1")->getParent());
    const Loop *L2 =
        LI.getLoopFor(getInstructionByName(F, "iv.2")->getParent());

    // The recurrence is built as-is, so the use carries the requested flags.
    SCEVUse AR = SE.getAddRecExpr(A, B, L1, {SCEV::FlagNone, SCEV::FlagNUW});
    EXPECT_TRUE(AR.hasUseFlags());
    EXPECT_EQ(AR.getUseNoWrapFlags(), SCEV::FlagNUW);

    // Same as AR, but without NUW use flags.
    const SCEV *BareAR = SE.getAddRecExpr(A, B, L1, SCEV::FlagNone);
    EXPECT_EQ(AR.getPointer(), BareAR);
    EXPECT_EQ(cast<SCEVAddRecExpr>(BareAR)->getNoWrapFlags(), SCEV::FlagNone);
    EXPECT_EQ(AR.getCanonical(), BareAR);

    // Recurrence are not commutative, different operand orders must not re-use
    // UseFlags.
    SCEVUse Swapped =
        SE.getAddRecExpr(B, A, L1, {SCEV::FlagNone, SCEV::FlagNSW});
    EXPECT_NE(Swapped.getPointer(), AR.getPointer());
    EXPECT_EQ(Swapped.getUseNoWrapFlags(), SCEV::FlagNSW);

    // The same holds for recurrences with more than two operands.
    SmallVector<SCEVUse, 3> Ops = {A, B, Cc};
    SCEVUse AR3 = SE.getAddRecExpr(Ops, L1, {SCEV::FlagNone, SCEV::FlagNSW});
    EXPECT_EQ(AR3.getUseNoWrapFlags(), SCEV::FlagNSW);
    SmallVector<SCEVUse, 3> BareOps = {A, B, Cc};
    EXPECT_EQ(AR3.getCanonical(),
              SE.getAddRecExpr(BareOps, L1, SCEV::FlagNone));

    // Flags the expression already carries add nothing to the use.
    SCEVUse NUWAR = SE.getAddRecExpr(A, Cc, L1, {SCEV::FlagNUW, SCEV::FlagNUW});
    ASSERT_TRUE(cast<SCEVAddRecExpr>(NUWAR.getPointer())->hasNoUnsignedWrap());
    EXPECT_FALSE(NUWAR.hasUseFlags());

    // A recurrence folded away to its start value, one shortened by a zero
    // trailing operand and one with its step flattened in all describe
    // different AddRec, so none of them may carry the provided use flags.
    auto CheckNoUseFlags = [](SCEVUse U) {
      EXPECT_FALSE(U.hasUseFlags());
      EXPECT_EQ(U.getUseNoWrapFlags(), SCEV::FlagNone);
    };
    CheckNoUseFlags(SE.getAddRecExpr(A, SE.getZero(I32), L1,
                                     {SCEV::FlagNone, SCEV::FlagNUW}));
    SmallVector<SCEVUse, 3> OpsWithZeroStep = {A, B, SE.getZero(I32)};
    CheckNoUseFlags(
        SE.getAddRecExpr(OpsWithZeroStep, L1, {SCEV::FlagNone, SCEV::FlagNUW}));
    const SCEV *StepAR = SE.getAddRecExpr(B, Cc, L1, SCEV::FlagNone);
    CheckNoUseFlags(
        SE.getAddRecExpr(A, StepAR, L1, {SCEV::FlagNone, SCEV::FlagNUW}));

    // A zero step folds the recurrence away, use flags must not be applied to
    // the result.
    CheckNoUseFlags(SE.getAddRecExpr(BareAR, SE.getZero(I32), L2,
                                     {SCEV::FlagNone, SCEV::FlagNUW}));

#ifndef NDEBUG
    EXPECT_DEATH(
        (void)SE.getAddRecExpr(A, B, L1, {SCEV::FlagNone, SCEV::FlagNW}),
        "only nuw or nsw allowed");
#endif
  });
}

TEST_F(ScalarEvolutionsTest, UseFlagsMayCauseUB) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      "define void @foo(i32 noundef %a, i32 noundef %x) { ret void }", Err, C);
  ASSERT_TRUE(M && "Could not parse module?");

  runWithSE(*M, "foo", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    const SCEV *A = SE.getSCEV(getArgByName(F, "a"));
    const SCEV *X = SE.getSCEV(getArgByName(F, "x"));
    Type *Ty = A->getType();
    // The use flags on (9 + %a) may not hold where the udiv is evaluated.
    SCEVUse Sum = SE.getAddExpr(SE.getConstant(Ty, 9), A,
                                {SCEV::FlagNone, SCEV::FlagNUW});
    const SCEV *Divisor = SE.getUMaxExpr(SE.getOne(Ty), Sum);
    EXPECT_FALSE(SE.isGuaranteedNotToCauseUB(SE.getUDivExpr(X, Divisor)));
    EXPECT_TRUE(SE.isGuaranteedNotToCauseUB(
        SE.getUDivExpr(X, Divisor->getCanonical())));
  });
}

TEST_F(ScalarEvolutionsTest, FoldAwayZExtAndSExtWithUseWrapFlags) {
  LLVMContext C;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseAssemblyString(
      R"(define void @f(i64 %n) {
      entry:
        br label %loop

      loop:
        %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
        %iv.next = add nuw nsw i64 %iv, 1
        %exitcond.not = icmp eq i64 %iv.next, %n
        br i1 %exitcond.not, label %exit, label %loop

      exit:
        ret void
      })",
      Err, C);

  if (!M) {
    Err.print("ScalarEvolutionTest", errs());
    ASSERT_TRUE(M && "Could not parse module?");
  }
  ASSERT_TRUE(!verifyModule(*M, &errs()) && "Must have been well formed!");

  runWithSE(*M, "f", [](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
    Instruction *IV = getInstructionByName(F, "iv");
    const Loop *L = LI.getLoopFor(IV->getParent());

    Type *I32 = Type::getInt32Ty(F.getContext());
    Type *I64 = Type::getInt64Ty(F.getContext());

    const SCEV *ZeroI32 = SE.getZero(I32);
    const SCEV *OneI32 = SE.getOne(I32);

    const SCEV *ZeroI64 = SE.getZero(I64);
    const SCEV *OneI64 = SE.getOne(I64);
    auto *AddRecI64 =
        cast<SCEVAddRecExpr>(SE.getAddRecExpr(ZeroI64, OneI64, L, {}));
    const SCEV *AddRecI32 = SE.getAddRecExpr(ZeroI32, OneI32, L, {});

    // Create an i32 AddRec with NUW use wrap flags.
    SCEVUse AddRecNUWI32(AddRecI32, SCEVFlags::FlagNUW);

    // Create an i32 AddRec with NSW use wrap flags.
    SCEVUse AddRecNSWI32(AddRecI32, SCEVFlags::FlagNSW);

    // Create an i32 AddRec with NSW NUW use wrap flags.
    SCEVUse AddRecNSWNUWI32(AddRecI32, SCEVFlags::FlagNSW | SCEVFlags::FlagNUW);

    // Extend the SCEVUses to i64.
    SCEVUse ZExtSCEVUseAR = SE.getZeroExtendExpr(AddRecNUWI32, I64);
    SCEVUse SExtSCEVUseAR = SE.getSignExtendExpr(AddRecNSWI32, I64);
    SCEVUse ZExtSCEVUseNswNuwAR = SE.getSignExtendExpr(AddRecNSWNUWI32, I64);

    // The SCEV expression should not have any flags.
    EXPECT_EQ(cast<SCEVAddRecExpr>(AddRecNSWI32)->getNoWrapFlags(),
              SCEVFlags::FlagNone);

    // The AddRec should be extend to I64, with use flags propagated.
    EXPECT_EQ(AddRecI64->getNoWrapFlags(), SCEVFlags::FlagNone);
    EXPECT_EQ(ZExtSCEVUseAR, SCEVUse(AddRecI64, SCEVFlags::FlagNUW));
    EXPECT_EQ(SExtSCEVUseAR, SCEVUse(AddRecI64, SCEVFlags::FlagNSW));
    EXPECT_EQ(ZExtSCEVUseNswNuwAR,
              SCEVUse(AddRecI64, SCEVFlags::FlagNSW | SCEVFlags::FlagNUW));

    Type *I8 = Type::getInt8Ty(F.getContext());
    Type *I9 = Type::getIntNTy(F.getContext(), 9);

    // SCEV for {-128,+,1}<nsw><u nuw>.
    SCEVUse NegAddRecI8 =
        SE.getAddRecExpr(SE.getConstant(I8, -128, true), SE.getOne(I8), L,
                         {SCEVFlags::FlagNSW, SCEVFlags::FlagNUW});

    SCEVUse I9AddRec =
        SE.getAddRecExpr(SE.getConstant(I9, 128), SE.getOne(I9), L,
                         {SCEVFlags::FlagNone, SCEVFlags::FlagNUW});

    // Extend the i8 AddRec to i9. The reasoning was based on the use flags, so
    // the global <nsw> should not be propagated.
    SCEVUse ZExtToI9 = SE.getZeroExtendExpr(NegAddRecI8, I9);

    EXPECT_EQ(cast<SCEVAddRecExpr>(I9AddRec)->getNoWrapFlags(),
              SCEVFlags::FlagNone);
    EXPECT_EQ(ZExtToI9, I9AddRec);
  });
}

// Check disjoint-or collection without modifying the IR, including on failure.
class ScalarEvolutionCanReuseInstructionTest : public ScalarEvolutionsTest {
protected:
  /// Run canReuseInstruction() on \p Name in \p Assembly, collecting disjoint
  /// ors if \p AllowDisjointOrs. Verify that the IR is unchanged and pass the
  /// results to \p Check.
  void
  runQuery(StringRef Assembly, StringRef Name, bool AllowDisjointOrs,
           function_ref<void(Function &F, bool CanReuse,
                             ArrayRef<Instruction *> DropPoisonGeneratingInsts,
                             ArrayRef<BinaryOperator *> ReplaceDisjointOrs)>
               Check) {
    LLVMContext C;
    SMDiagnostic Err;
    std::unique_ptr<Module> M = parseAssemblyString(Assembly, Err, C);
    ASSERT_TRUE(M) << "Bad assembly: " << Err.getMessage();
    ASSERT_FALSE(verifyModule(*M, &errs()));

    std::string Before;
    raw_string_ostream(Before) << *M;

    runWithSE(*M, "test", [&](Function &F, LoopInfo &LI, ScalarEvolution &SE) {
      Instruction &I = *getInstructionByName(F, Name);
      SmallVector<Instruction *> DropPoisonGeneratingInsts;
      SmallVector<BinaryOperator *, 2> ReplaceDisjointOrs;
      bool CanReuse = SE.canReuseInstruction(
          SE.getSCEV(&I), &I, DropPoisonGeneratingInsts,
          AllowDisjointOrs ? &ReplaceDisjointOrs : nullptr);

      std::string After;
      raw_string_ostream(After) << *F.getParent();
      EXPECT_EQ(Before, After) << "the query must not mutate the IR";

      Check(F, CanReuse, DropPoisonGeneratingInsts, ReplaceDisjointOrs);
    });
  }
};

// Reject disjoint ors by default: dropping the flag does not preserve the SCEV.
TEST_F(ScalarEvolutionCanReuseInstructionTest, DisjointOrRefusedByDefault) {
  const char *Assembly = R"(
    define i64 @test(i64 %a, i64 %b) {
      %or = or disjoint i64 %a, %b
      ret i64 %or
    }
  )";
  runQuery(Assembly, "or", /*AllowDisjointOrs=*/false,
           [](Function &, bool CanReuse, ArrayRef<Instruction *> Drop,
              ArrayRef<BinaryOperator *> Ors) {
             EXPECT_FALSE(CanReuse);
             EXPECT_TRUE(Ors.empty());
           });
}

// Opting in makes the candidate reusable and reports the or for replacement.
TEST_F(ScalarEvolutionCanReuseInstructionTest, DisjointOrRootCollected) {
  const char *Assembly = R"(
    define i64 @test(i64 %a, i64 %b) {
      %or = or disjoint i64 %a, %b
      ret i64 %or
    }
  )";
  runQuery(Assembly, "or", /*AllowDisjointOrs=*/true,
           [](Function &F, bool CanReuse, ArrayRef<Instruction *> Drop,
              ArrayRef<BinaryOperator *> Ors) {
             EXPECT_TRUE(CanReuse);
             EXPECT_TRUE(Drop.empty());
             ASSERT_EQ(Ors.size(), 1u);
             EXPECT_EQ(Ors[0], getInstructionByName(F, "or"));
           });
}

// Also collect disjoint ors in the candidate's operand graph.
TEST_F(ScalarEvolutionCanReuseInstructionTest, DisjointOrOperandCollected) {
  const char *Assembly = R"(
    define i64 @test(i64 %a, i64 %b) {
      %or = or disjoint i64 %a, %b
      %shl = shl i64 %or, 2
      ret i64 %shl
    }
  )";
  runQuery(Assembly, "shl", /*AllowDisjointOrs=*/false,
           [](Function &, bool CanReuse, ArrayRef<Instruction *> Drop,
              ArrayRef<BinaryOperator *> Ors) { EXPECT_FALSE(CanReuse); });
  runQuery(Assembly, "shl", /*AllowDisjointOrs=*/true,
           [](Function &F, bool CanReuse, ArrayRef<Instruction *> Drop,
              ArrayRef<BinaryOperator *> Ors) {
             EXPECT_TRUE(CanReuse);
             ASSERT_EQ(Ors.size(), 1u);
             EXPECT_EQ(Ors[0], getInstructionByName(F, "or"));
           });
}

// Collect all disjoint ors, including dependent ones.
TEST_F(ScalarEvolutionCanReuseInstructionTest, DependentDisjointOrsCollected) {
  const char *Assembly = R"(
    define i64 @test(i64 %a, i64 %b, i64 %c) {
      %or1 = or disjoint i64 %a, %b
      %or2 = or disjoint i64 %or1, %c
      ret i64 %or2
    }
  )";
  runQuery(Assembly, "or2", /*AllowDisjointOrs=*/true,
           [](Function &F, bool CanReuse, ArrayRef<Instruction *> Drop,
              ArrayRef<BinaryOperator *> Ors) {
             EXPECT_TRUE(CanReuse);
             EXPECT_THAT(Ors, testing::UnorderedElementsAre(
                                  getInstructionByName(F, "or1"),
                                  getInstructionByName(F, "or2")));
           });
}

// Collect annotation drops and replacements together, without also reporting
// replaced ors for annotation dropping.
TEST_F(ScalarEvolutionCanReuseInstructionTest, DropAnnotationsAndReplaceOr) {
  const char *Assembly = R"(
    define i64 @test(i32 %x, i64 %b) {
      %z = zext nneg i32 %x to i64
      %or = or disjoint i64 %z, %b
      ret i64 %or
    }
  )";
  runQuery(
      Assembly, "or", /*AllowDisjointOrs=*/true,
      [](Function &F, bool CanReuse, ArrayRef<Instruction *> Drop,
         ArrayRef<BinaryOperator *> Ors) {
        EXPECT_TRUE(CanReuse);
        EXPECT_THAT(Drop, testing::ElementsAre(getInstructionByName(F, "z")));
        EXPECT_THAT(Ors, testing::ElementsAre(getInstructionByName(F, "or")));
      });
}

// Collect the root or before rejecting an operand. SCEV folds out %a, but it
// can still make the or poison. Failure must leave the IR unchanged.
TEST_F(ScalarEvolutionCanReuseInstructionTest, RefusedAfterCollectingOr) {
  const char *Assembly = R"(
    define i64 @test(i64 %a, i64 %b) {
      %zero = sub i64 %a, %a
      %or = or disjoint i64 %zero, %b
      ret i64 %or
    }
  )";
  runQuery(Assembly, "or", /*AllowDisjointOrs=*/true,
           [](Function &F, bool CanReuse, ArrayRef<Instruction *> Drop,
              ArrayRef<BinaryOperator *> Ors) {
             EXPECT_FALSE(CanReuse);
             // Ensure this failure leaves partial results to discard.
             EXPECT_THAT(Ors,
                         testing::ElementsAre(getInstructionByName(F, "or")));
           });
}
}  // end namespace llvm
