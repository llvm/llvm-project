//===- SSAUpdaterTest.cpp - Unit tests for SSAUpdater ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Utils/SSAUpdater.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/SourceMgr.h"
#include "gtest/gtest.h"

using namespace llvm;

static std::unique_ptr<Module> parseIR(LLVMContext &C, const char *IR) {
  SMDiagnostic Err;
  std::unique_ptr<Module> Mod = parseAssemblyString(IR, Err, C);
  if (!Mod)
    Err.print("SSAUpdaterTest", errs());
  return Mod;
}

static BasicBlock *getBlock(Function &F, StringRef Name) {
  for (BasicBlock &BB : F)
    if (BB.getName() == Name)
      return &BB;
  return nullptr;
}

// A second SSAUpdater run that needs the same PHI as an earlier run must reuse
// it. %join is a predecessor of the PHI block %x where two definitions of the
// same value meet, so it needs no PHI of its own, and the PHI in %x takes that
// value directly from %join.
TEST(SSAUpdater, ReuseExistingPHIThroughSingularPredecessor) {
  LLVMContext C;
  std::unique_ptr<Module> M = parseIR(C, R"(
      define void @f(i1 %c1, i1 %c2, i32 %v, i32 %w) {
      entry:
        br i1 %c1, label %a, label %b
      a:
        br label %join
      b:
        br label %join
      join:
        br i1 %c2, label %x, label %other
      other:
        br label %x
      x:
        ret void
      }
  )");
  ASSERT_TRUE(M);
  Function &F = *M->getFunction("f");
  BasicBlock *A = getBlock(F, "a");
  BasicBlock *B = getBlock(F, "b");
  BasicBlock *Other = getBlock(F, "other");
  BasicBlock *X = getBlock(F, "x");
  Value *V = F.getArg(2);
  Value *W = F.getArg(3);

  auto Run = [&](SmallVectorImpl<PHINode *> &InsertedPHIs) {
    SSAUpdater Updater(&InsertedPHIs);
    Updater.Initialize(V->getType(), "v");
    Updater.AddAvailableValue(A, V);
    Updater.AddAvailableValue(B, V);
    Updater.AddAvailableValue(Other, W);
    return Updater.GetValueAtEndOfBlock(X);
  };

  SmallVector<PHINode *, 4> FirstPHIs;
  Value *First = Run(FirstPHIs);
  auto *PHI = dyn_cast<PHINode>(First);
  ASSERT_TRUE(PHI);
  EXPECT_EQ(PHI->getParent(), X);
  EXPECT_EQ(PHI->getIncomingValueForBlock(getBlock(F, "join")), V);
  EXPECT_EQ(PHI->getIncomingValueForBlock(Other), W);
  EXPECT_EQ(FirstPHIs.size(), 1u);

  SmallVector<PHINode *, 4> SecondPHIs;
  Value *Second = Run(SecondPHIs);
  EXPECT_EQ(Second, First);
  EXPECT_TRUE(SecondPHIs.empty());
  EXPECT_EQ(std::distance(X->phis().begin(), X->phis().end()), 1);
}
