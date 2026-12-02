//===- llvm/unittest/IR/UseTest.cpp - Use unit tests ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/User.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/SourceMgr.h"
#include "gtest/gtest.h"

using namespace llvm;

// The uses of V in use-list order, as "<user>:<operand number>", where <user>
// is the user's name or, if it has none, its opcode.
static std::vector<std::string> useListOrder(const Value &V) {
  std::vector<std::string> Order;
  for (const Use &U : V.uses()) {
    auto *I = cast<Instruction>(U.getUser());
    StringRef Name = I->hasName() ? I->getName() : I->getOpcodeName();
    Order.push_back((Name + ":" + Twine(U.getOperandNo())).str());
  }
  return Order;
}

namespace {

// Check that growing the operand list of a User does not change use-list order,
// on a PHI use list.
TEST(UseTest, GrowingPHIKeepsUseListOrder) {
  auto BuildAndGetOrder = [](unsigned NumReserved) {
    LLVMContext C;
    Module M("m", C);
    Type *I32 = Type::getInt32Ty(C);
    Function *F = Function::Create(FunctionType::get(I32, {I32, I32}, false),
                                   GlobalValue::ExternalLinkage, "f", M);
    Argument *X = F->getArg(0);
    Argument *Y = F->getArg(1);
    BasicBlock *BB = BasicBlock::Create(C, "bb", F);
    IRBuilder<> B(BB);
    PHINode *P = B.CreatePHI(I32, NumReserved, "p");
    P->addIncoming(X, BB);
    B.CreateAdd(X, B.getInt32(1), "a");
    P->addIncoming(Y, BB);
    P->addIncoming(X, BB);
    B.CreateAdd(X, B.getInt32(2), "b");
    P->addIncoming(X, BB);
    P->addIncoming(Y, BB);
    return std::make_pair(useListOrder(*X), useListOrder(*Y));
  };
  // Operands, in the order they're added:
  // - p: X, Y, X, X, Y
  // - a: X
  // - b: X
  // New uses are added at the front of the use list.
  std::pair<std::vector<std::string>, std::vector<std::string>> Expected = {
      {"p:3", "b:0", "p:2", "a:0", "p:0"}, {"p:4", "p:1"}};
  // With 5 reserved operands the PHI never grows.
  EXPECT_EQ(BuildAndGetOrder(5), Expected);
  // With 1 it grows 4 times: 1 -> 2 -> 3 -> 4 -> 6.
  EXPECT_EQ(BuildAndGetOrder(1), Expected);
}

// Similar to above, but on a switch instruction.
TEST(UseTest, GrowingSwitchKeepsUseListOrder) {
  auto BuildAndGetOrder = [](unsigned NumCases) {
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
    for (unsigned I = 0; I != 6; ++I) {
      SI->addCase(ConstantInt::get(I32, I), I % 2 ? D : T);
      if (I == 1)
        UncondBrInst::Create(T, D);
    }
    return std::make_pair(useListOrder(*D), useListOrder(*T));
  };
  // The first switch operand is the condition, second is the default case.
  // Then:
  // - D branched in cases 1, 3, 5, which correspond to operands 3, 5, 7.
  // - T branched in cases 0, 2, 4, which correspond to operands 2, 4, 6.
  // So the switch operand list is:
  // [%arg0 (condition), D (default case), T, D, T, D, T, D]
  std::pair<std::vector<std::string>, std::vector<std::string>> Expected = {
      {"switch:7", "switch:5", "switch:3", "switch:1"}, // D
      {"switch:6", "switch:4", "br:0", "switch:2"}};    // T
  // With 6 the reserved operand list has capacity 8, so the switch never grows.
  EXPECT_EQ(BuildAndGetOrder(6), Expected);
  // Switch reserves `NumCases + 2`, so this grows as 2 -> 6 -> 18.
  EXPECT_EQ(BuildAndGetOrder(0), Expected);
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
