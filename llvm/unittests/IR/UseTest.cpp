//===- llvm/unittest/IR/UseTest.cpp - Use unit tests ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/User.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/SourceMgr.h"
#include "gtest/gtest.h"

using namespace llvm;

// The uses of V in use-list order, as (user, operand number) pairs.
static std::vector<std::pair<Instruction *, unsigned>> useListOrder(Value *V) {
  std::vector<std::pair<Instruction *, unsigned>> Order;
  for (const Use &U : V->uses()) {
    auto *I = cast<Instruction>(U.getUser());
    Order.push_back({I, U.getOperandNo()});
  }
  return Order;
}

namespace {

// Check that growing the operand list of a `User` with hung-off uses does not
// change use-list order.
TEST(UseTest, GrowingSwitchKeepsUseListOrder) {
  // Switch reserves `NumCases + 2`. With 6 the reserved operand list has
  // capacity 8, so the switch never grows. With 0 it grows as 2 -> 6 -> 18.
  for (unsigned NumCases : {6, 0}) {
    LLVMContext C;
    Module M("m", C);
    IntegerType *I32 = Type::getInt32Ty(C);
    Function *F =
        Function::Create(FunctionType::get(Type::getVoidTy(C), {I32}, false),
                         GlobalValue::ExternalLinkage, "f", M);
    BasicBlock *Entry = BasicBlock::Create(C, "entry", F);
    BasicBlock *D = BasicBlock::Create(C, "d", F);
    BasicBlock *T = BasicBlock::Create(C, "t", F);
    SwitchInst *SI = SwitchInst::Create(F->getArg(0), D, NumCases, Entry);
    UncondBrInst *Br;
    for (unsigned I = 0; I != 6; ++I) {
      SI->addCase(ConstantInt::get(I32, I), I % 2 ? D : T);
      if (I == 1)
        Br = UncondBrInst::Create(T, D);
    }

    // The first switch operand is the condition, second is the default case.
    // Then:
    // - D branched in cases 1, 3, 5, which correspond to operands 3, 5, 7.
    // - T branched in cases 0, 2, 4, which correspond to operands 2, 4, 6.
    // So the switch operand list is:
    // [%arg0 (condition), D (default case), T, D, T, D, T, D]
    std::vector<std::pair<Instruction *, unsigned>> ExpectedD = {
        {SI, 7}, {SI, 5}, {SI, 3}, {SI, 1}};

    std::vector<std::pair<Instruction *, unsigned>> ExpectedT = {
        {SI, 6}, {SI, 4}, {Br, 0}, {SI, 2}};

    EXPECT_EQ(useListOrder(D), ExpectedD);
    EXPECT_EQ(useListOrder(T), ExpectedT);
  }
}

TEST(UseTest, sort) {
  LLVMContext C;

  const char *ModuleString = "define void @f(i32 %x) {\n"
                             "entry:\n"
                             "  %v0 = add i32 %x, 0\n"
                             "  %v2 = add i32 %x, 2\n"
                             "  %v5 = add i32 %x, 5\n"
                             "  %v1 = add i32 %x, 1\n"
                             "  %v3 = add i32 %x, 3\n"
                             "  %v7 = add i32 %x, 7\n"
                             "  %v6 = add i32 %x, 6\n"
                             "  %v4 = add i32 %x, 4\n"
                             "  ret void\n"
                             "}\n";
  SMDiagnostic Err;
  char vnbuf[8];
  std::unique_ptr<Module> M = parseAssemblyString(ModuleString, Err, C);
  Function *F = M->getFunction("f");
  ASSERT_TRUE(F);
  ASSERT_TRUE(F->arg_begin() != F->arg_end());
  Argument &X = *F->arg_begin();
  ASSERT_EQ("x", X.getName());

  X.sortUseList([](const Use &L, const Use &R) {
    return L.getUser()->getName() < R.getUser()->getName();
  });
  unsigned I = 0;
  for (User *U : X.users()) {
    format("v%u", I++).snprint(vnbuf, sizeof(vnbuf));
    EXPECT_EQ(vnbuf, U->getName());
  }
  ASSERT_EQ(8u, I);

  X.sortUseList([](const Use &L, const Use &R) {
    return L.getUser()->getName() > R.getUser()->getName();
  });
  I = 0;
  for (User *U : X.users()) {
    format("v%u", (7 - I++)).snprint(vnbuf, sizeof(vnbuf));
    EXPECT_EQ(vnbuf, U->getName());
  }
  ASSERT_EQ(8u, I);
}

TEST(UseTest, reverse) {
  LLVMContext C;

  const char *ModuleString = "define void @f(i32 %x) {\n"
                             "entry:\n"
                             "  %v0 = add i32 %x, 0\n"
                             "  %v2 = add i32 %x, 2\n"
                             "  %v5 = add i32 %x, 5\n"
                             "  %v1 = add i32 %x, 1\n"
                             "  %v3 = add i32 %x, 3\n"
                             "  %v7 = add i32 %x, 7\n"
                             "  %v6 = add i32 %x, 6\n"
                             "  %v4 = add i32 %x, 4\n"
                             "  ret void\n"
                             "}\n";
  SMDiagnostic Err;
  char vnbuf[8];
  std::unique_ptr<Module> M = parseAssemblyString(ModuleString, Err, C);
  Function *F = M->getFunction("f");
  ASSERT_TRUE(F);
  ASSERT_TRUE(F->arg_begin() != F->arg_end());
  Argument &X = *F->arg_begin();
  ASSERT_EQ("x", X.getName());

  X.sortUseList([](const Use &L, const Use &R) {
    return L.getUser()->getName() < R.getUser()->getName();
  });
  unsigned I = 0;
  for (User *U : X.users()) {
    format("v%u", I++).snprint(vnbuf, sizeof(vnbuf));
    EXPECT_EQ(vnbuf, U->getName());
  }
  ASSERT_EQ(8u, I);

  X.reverseUseList();
  I = 0;
  for (User *U : X.users()) {
    format("v%u", (7 - I++)).snprint(vnbuf, sizeof(vnbuf));
    EXPECT_EQ(vnbuf, U->getName());
  }
  ASSERT_EQ(8u, I);
}

} // end anonymous namespace
