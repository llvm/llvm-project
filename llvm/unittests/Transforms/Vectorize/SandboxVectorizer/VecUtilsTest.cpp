//===- VecUtilsTest.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Vectorize/SandboxVectorizer/VecUtils.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Dominators.h"
#include "llvm/SandboxIR/Context.h"
#include "llvm/SandboxIR/Function.h"
#include "llvm/SandboxIR/Instruction.h"
#include "llvm/SandboxIR/Module.h"
#include "llvm/SandboxIR/Type.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/InstrMaps.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace llvm;

struct VecUtilsTest : public testing::Test {
  LLVMContext C;
  std::unique_ptr<Module> M;
  std::unique_ptr<AssumptionCache> AC;
  std::unique_ptr<TargetLibraryInfoImpl> TLII;
  std::unique_ptr<TargetLibraryInfo> TLI;
  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;
  std::unique_ptr<ScalarEvolution> SE;
  void parseIR(const char *IR) {
    SMDiagnostic Err;
    M = parseAssemblyString(IR, Err, C);
    if (!M) {
      Err.print("VecUtilsTest", errs());
      return;
    }

    TLII = std::make_unique<TargetLibraryInfoImpl>(M->getTargetTriple());
    TLI = std::make_unique<TargetLibraryInfo>(*TLII);
  }

  ScalarEvolution &getSE(llvm::Function &LLVMF) {
    AC = std::make_unique<AssumptionCache>(LLVMF);
    DT = std::make_unique<DominatorTree>(LLVMF);
    LI = std::make_unique<LoopInfo>(*DT);
    SE = std::make_unique<ScalarEvolution>(LLVMF, *TLI, *AC, *DT, *LI);
    return *SE;
  }
};

sandboxir::BasicBlock &getBasicBlockByName(sandboxir::Function &F,
                                           StringRef Name) {
  for (sandboxir::BasicBlock &BB : F)
    if (BB.getName() == Name)
      return BB;
  llvm_unreachable("Expected to find basic block!");
}

TEST_F(VecUtilsTest, GetNumElements) {
  sandboxir::Context Ctx(C);
  auto *ElemTy = sandboxir::Type::getInt32Ty(Ctx);
  EXPECT_EQ(sandboxir::VecUtils::getNumElements(ElemTy), 1);
  auto *VTy = sandboxir::FixedVectorType::get(ElemTy, 2);
  EXPECT_EQ(sandboxir::VecUtils::getNumElements(VTy), 2);
  auto *VTy1 = sandboxir::FixedVectorType::get(ElemTy, 1);
  EXPECT_EQ(sandboxir::VecUtils::getNumElements(VTy1), 1);
}

TEST_F(VecUtilsTest, GetElementType) {
  sandboxir::Context Ctx(C);
  auto *ElemTy = sandboxir::Type::getInt32Ty(Ctx);
  EXPECT_EQ(sandboxir::VecUtils::getElementType(ElemTy), ElemTy);
  auto *VTy = sandboxir::FixedVectorType::get(ElemTy, 2);
  EXPECT_EQ(sandboxir::VecUtils::getElementType(VTy), ElemTy);
}

TEST_F(VecUtilsTest, AreConsecutive_gep_float) {
  parseIR(R"IR(
define void @foo(ptr %ptr) {
  %gep0 = getelementptr inbounds float, ptr %ptr, i64 0
  %gep1 = getelementptr inbounds float, ptr %ptr, i64 1
  %gep2 = getelementptr inbounds float, ptr %ptr, i64 2
  %gep3 = getelementptr inbounds float, ptr %ptr, i64 3

  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %ld2 = load float, ptr %gep2
  %ld3 = load float, ptr %gep3

  %v2ld0 = load <2 x float>, ptr %gep0
  %v2ld1 = load <2 x float>, ptr %gep1
  %v2ld2 = load <2 x float>, ptr %gep2
  %v2ld3 = load <2 x float>, ptr %gep3

  %v3ld0 = load <3 x float>, ptr %gep0
  %v3ld1 = load <3 x float>, ptr %gep1
  %v3ld2 = load <3 x float>, ptr %gep2
  %v3ld3 = load <3 x float>, ptr %gep3
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");
  const DataLayout &DL = M->getDataLayout();
  auto &SE = getSE(LLVMF);

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);

  auto &BB = *F.begin();
  auto It = std::next(BB.begin(), 4);
  auto *L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *L3 = cast<sandboxir::LoadInst>(&*It++);

  auto *V2L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2L3 = cast<sandboxir::LoadInst>(&*It++);

  auto *V3L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *V3L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *V3L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *V3L3 = cast<sandboxir::LoadInst>(&*It++);

  // Scalar
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L0, L1, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L1, L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L2, L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L1, L0, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L2, L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L3, L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L1, L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L2, L0, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L3, L1, SE, DL));

  // Check 2-wide loads
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L0, V2L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L1, V2L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L0, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L1, V2L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L2, V2L3, SE, DL));

  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));

  // Check 3-wide loads
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V3L0, V3L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, V3L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L1, V3L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L2, V3L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L1, V3L0, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L2, V3L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L3, V3L2, SE, DL));

  // Check mixes of vectors and scalar
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L0, V2L1, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L1, V2L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L0, L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V3L0, L3, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L0, V3L2, SE, DL));

  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, V2L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, V3L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, V2L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L0, V3L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, V2L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L1, L0, SE, DL));
}

TEST_F(VecUtilsTest, AreConsecutive_gep_i8) {
  parseIR(R"IR(
define void @foo(ptr %ptr) {
  %gep0 = getelementptr inbounds i8, ptr %ptr, i64 0
  %gep1 = getelementptr inbounds i8, ptr %ptr, i64 4
  %gep2 = getelementptr inbounds i8, ptr %ptr, i64 8
  %gep3 = getelementptr inbounds i8, ptr %ptr, i64 12

  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %ld2 = load float, ptr %gep2
  %ld3 = load float, ptr %gep3

  %v2ld0 = load <2 x float>, ptr %gep0
  %v2ld1 = load <2 x float>, ptr %gep1
  %v2ld2 = load <2 x float>, ptr %gep2
  %v2ld3 = load <2 x float>, ptr %gep3

  %v3ld0 = load <3 x float>, ptr %gep0
  %v3ld1 = load <3 x float>, ptr %gep1
  %v3ld2 = load <3 x float>, ptr %gep2
  %v3ld3 = load <3 x float>, ptr %gep3
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");
  const DataLayout &DL = M->getDataLayout();
  auto &SE = getSE(LLVMF);

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();
  auto It = std::next(BB.begin(), 4);
  auto *L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *L3 = cast<sandboxir::LoadInst>(&*It++);

  auto *V2L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2L3 = cast<sandboxir::LoadInst>(&*It++);

  auto *V3L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *V3L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *V3L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *V3L3 = cast<sandboxir::LoadInst>(&*It++);

  // Scalar
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L0, L1, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L1, L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L2, L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L1, L0, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L2, L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L3, L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L1, L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L2, L0, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L3, L1, SE, DL));

  // Check 2-wide loads
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L0, V2L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L1, V2L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L0, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L1, V2L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L2, V2L3, SE, DL));

  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));

  // Check 3-wide loads
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V3L0, V3L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, V3L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L1, V3L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L2, V3L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L1, V3L0, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L2, V3L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L3, V3L2, SE, DL));

  // Check mixes of vectors and scalar
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L0, V2L1, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L1, V2L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L0, L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V3L0, L3, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L0, V3L2, SE, DL));

  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, V2L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, V3L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, V2L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L0, V3L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, V2L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L1, L0, SE, DL));
}

TEST_F(VecUtilsTest, AreConsecutive_gep_i1) {
  parseIR(R"IR(
define void @foo(ptr %ptr) {
  %gep0 = getelementptr inbounds i1, ptr %ptr, i64 0
  %gep1 = getelementptr inbounds i2, ptr %ptr, i64 4
  %gep2 = getelementptr inbounds i3, ptr %ptr, i64 8
  %gep3 = getelementptr inbounds i7, ptr %ptr, i64 12

  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %ld2 = load float, ptr %gep2
  %ld3 = load float, ptr %gep3

  %v2ld0 = load <2 x float>, ptr %gep0
  %v2ld1 = load <2 x float>, ptr %gep1
  %v2ld2 = load <2 x float>, ptr %gep2
  %v2ld3 = load <2 x float>, ptr %gep3

  %v3ld0 = load <3 x float>, ptr %gep0
  %v3ld1 = load <3 x float>, ptr %gep1
  %v3ld2 = load <3 x float>, ptr %gep2
  %v3ld3 = load <3 x float>, ptr %gep3
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");
  const DataLayout &DL = M->getDataLayout();
  auto &SE = getSE(LLVMF);

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();
  auto It = std::next(BB.begin(), 4);
  auto *L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *L3 = cast<sandboxir::LoadInst>(&*It++);

  auto *V2L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2L3 = cast<sandboxir::LoadInst>(&*It++);

  auto *V3L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *V3L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *V3L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *V3L3 = cast<sandboxir::LoadInst>(&*It++);

  // Scalar
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L0, L1, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L1, L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L2, L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L1, L0, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L2, L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L3, L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L1, L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L2, L0, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L3, L1, SE, DL));

  // Check 2-wide loads
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L0, V2L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L1, V2L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L0, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L1, V2L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L2, V2L3, SE, DL));

  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L3, V2L1, SE, DL));

  // Check 3-wide loads
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V3L0, V3L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, V3L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L1, V3L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L2, V3L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L1, V3L0, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L2, V3L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L3, V3L2, SE, DL));

  // Check mixes of vectors and scalar
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L0, V2L1, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(L1, V2L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L0, L2, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V3L0, L3, SE, DL));
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2L0, V3L2, SE, DL));

  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, V2L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, V3L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(L0, V2L3, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L0, V3L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, V2L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V3L0, V2L2, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(V2L1, L0, SE, DL));
}

// Accesses of types whose size is not a whole number of bytes are never
// consecutive, because they get bit-packed when combined into a vector.
TEST_F(VecUtilsTest, AreConsecutive_non_byte_sized) {
  parseIR(R"IR(
define void @foo(ptr %ptr) {
  %gep1 = getelementptr inbounds i8, ptr %ptr, i64 1
  %gep2 = getelementptr inbounds i8, ptr %ptr, i64 2
  %gep3 = getelementptr inbounds i8, ptr %ptr, i64 3

  %i4ld0 = load i4, ptr %ptr
  %i4ld1 = load i4, ptr %ptr
  %i19ld0 = load i19, ptr %ptr
  %i19ld1 = load i19, ptr %gep2
  %i19ld2 = load i19, ptr %gep3
  %i8ld0 = load i8, ptr %ptr
  %i4ld2 = load i4, ptr %gep1
  %v2i4ld0 = load <2 x i4>, ptr %ptr
  %v2i4ld1 = load <2 x i4>, ptr %gep1
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");
  const DataLayout &DL = M->getDataLayout();
  auto &SE = getSE(LLVMF);

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();
  auto It = std::next(BB.begin(), 3);
  auto *I4L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *I4L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *I19L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *I19L1 = cast<sandboxir::LoadInst>(&*It++);
  auto *I19L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *I8L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *I4L2 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2I4L0 = cast<sandboxir::LoadInst>(&*It++);
  auto *V2I4L1 = cast<sandboxir::LoadInst>(&*It++);

  // i4 is 4 bits, so two i4 loads from the same address are not consecutive.
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(I4L0, I4L1, SE, DL));
  // i19 is 19 bits but has a store size of 3 bytes.
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(I19L0, I19L1, SE, DL));
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(I19L0, I19L2, SE, DL));
  // A byte-sized access followed by a non-byte-sized one.
  EXPECT_FALSE(sandboxir::VecUtils::areConsecutive(I8L0, I4L2, SE, DL));
  // <2 x i4> is 8 bits, which is a whole number of bytes.
  EXPECT_TRUE(sandboxir::VecUtils::areConsecutive(V2I4L0, V2I4L1, SE, DL));
}

TEST_F(VecUtilsTest, GetNumLanes) {
  parseIR(R"IR(
define <4 x float> @foo(float %v, <2 x float> %v2, <4 x float> %ret, ptr %ptr) {
  store float %v, ptr %ptr
  store <2 x float> %v2, ptr %ptr
  ret <4 x float> %ret
}
)IR");
  Function &LLVMF = *M->getFunction("foo");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();

  auto It = BB.begin();
  auto *S0 = cast<sandboxir::StoreInst>(&*It++);
  auto *S1 = cast<sandboxir::StoreInst>(&*It++);
  auto *Ret = cast<sandboxir::ReturnInst>(&*It++);
  EXPECT_EQ(sandboxir::VecUtils::getNumLanes(S0->getValueOperand()->getType()),
            1u);
  EXPECT_EQ(sandboxir::VecUtils::getNumLanes(S0), 1u);
  EXPECT_EQ(sandboxir::VecUtils::getNumLanes(S1->getValueOperand()->getType()),
            2u);
  EXPECT_EQ(sandboxir::VecUtils::getNumLanes(S1), 2u);
  EXPECT_EQ(sandboxir::VecUtils::getNumLanes(Ret->getReturnValue()->getType()),
            4u);
  EXPECT_EQ(sandboxir::VecUtils::getNumLanes(Ret), 4u);

  SmallVector<sandboxir::Value *> Bndl({S0, S1, Ret});
  EXPECT_EQ(sandboxir::VecUtils::getNumLanes(Bndl), 7u);
}

TEST_F(VecUtilsTest, GetWideType) {
  sandboxir::Context Ctx(C);

  auto *Int32Ty = sandboxir::Type::getInt32Ty(Ctx);
  auto *Int32X4Ty = sandboxir::FixedVectorType::get(Int32Ty, 4);
  EXPECT_EQ(sandboxir::VecUtils::getWideType(Int32Ty, 4), Int32X4Ty);
  auto *Int32X8Ty = sandboxir::FixedVectorType::get(Int32Ty, 8);
  EXPECT_EQ(sandboxir::VecUtils::getWideType(Int32X4Ty, 2), Int32X8Ty);
}

TEST_F(VecUtilsTest, GetCombinedVectorTypeFor) {
  parseIR(R"IR(
define void @foo(ptr %ptr, i8 %i8, i16 %i16, i32 %i32, float %f32, double %f64, <2 x i8> %v2xi8, <2 x i16> %v2xi16) {
  store i8 %i8, ptr %ptr
  store i16 %i16, ptr %ptr
  store i32 %i32, ptr %ptr
  store float %f32, ptr %ptr
  store double %f64, ptr %ptr
  store <2 x i8> %v2xi8, ptr %ptr
  store <2 x i16> %v2xi16, ptr %ptr
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();
  const auto &DL = F.getParent()->getDataLayout();
  auto It = BB.begin();
  auto *Store_i8 = &*It++;
  auto *Store_i16 = &*It++;
  auto *Store_i32 = &*It++;
  auto *Store_f32 = &*It++;
  auto *Store_f64 = &*It++;
  auto *Store_2xi8 = &*It++;
  auto *Store_2xi16 = &*It++;

  auto *I8Ty = sandboxir::IntegerType::get(Ctx, 8);
  auto *I16Ty = sandboxir::IntegerType::get(Ctx, 16);
  auto *I32Ty = sandboxir::IntegerType::get(Ctx, 32);
  auto *F32Ty = sandboxir::Type::getFloatTy(Ctx);

  // Check same type.
  EXPECT_EQ(
      sandboxir::VecUtils::getCombinedVectorTypeFor({Store_i8, Store_i8}, DL),
      sandboxir::FixedVectorType::get(I8Ty, 2));
  EXPECT_EQ(sandboxir::VecUtils::getCombinedVectorTypeFor(
                {Store_2xi8, Store_2xi8}, DL),
            sandboxir::FixedVectorType::get(I8Ty, 4));

  // Same-typed FP bundles keep that FP lane type.
  EXPECT_EQ(
      sandboxir::VecUtils::getCombinedVectorTypeFor({Store_f32, Store_f32}, DL),
      sandboxir::FixedVectorType::get(F32Ty, 2));

  // Check different types, power-of-two.
  EXPECT_EQ(sandboxir::VecUtils::getCombinedVectorTypeFor(
                {Store_i8, Store_i8, Store_i16}, DL),
            sandboxir::FixedVectorType::get(I8Ty, 4));
  EXPECT_EQ(sandboxir::VecUtils::getCombinedVectorTypeFor(
                {Store_i8, Store_i8, Store_i16, Store_i32}, DL),
            sandboxir::FixedVectorType::get(I8Ty, 8));
  EXPECT_EQ(sandboxir::VecUtils::getCombinedVectorTypeFor(
                {Store_2xi8, Store_2xi8, Store_2xi16}, DL),
            sandboxir::FixedVectorType::get(I8Ty, 8));

  // Check different types non-power-of-two. Mixed FP widths pack as integers.
  EXPECT_EQ(
      sandboxir::VecUtils::getCombinedVectorTypeFor({Store_f32, Store_f64}, DL),
      sandboxir::FixedVectorType::get(I32Ty, 3));
  EXPECT_EQ(
      sandboxir::VecUtils::getCombinedVectorTypeFor({Store_i32, Store_i16}, DL),
      sandboxir::FixedVectorType::get(I16Ty, 3));
  EXPECT_EQ(sandboxir::VecUtils::getCombinedVectorTypeFor(
                {Store_i8, Store_i16, Store_i32}, DL),
            sandboxir::FixedVectorType::get(I8Ty, 7));
  EXPECT_EQ(sandboxir::VecUtils::getCombinedVectorTypeFor(
                {Store_i8, Store_i16, Store_2xi8}, DL),
            sandboxir::FixedVectorType::get(I8Ty, 5));

  // Mix float and integer.
  {
    auto *CVTy = sandboxir::VecUtils::getCombinedVectorTypeFor(
        {Store_i32, Store_f32}, DL);
    EXPECT_EQ(cast<sandboxir::FixedVectorType>(CVTy)->getNumElements(), 2u);
    EXPECT_EQ(CVTy->getScalarSizeInBits(), 32u);
  }
  {
    auto *CVTy = sandboxir::VecUtils::getCombinedVectorTypeFor(
        {Store_f32, Store_2xi8}, DL);
    EXPECT_EQ(cast<sandboxir::FixedVectorType>(CVTy)->getNumElements(), 6u);
    EXPECT_EQ(CVTy->getScalarSizeInBits(), 8u);
  }
}

TEST_F(VecUtilsTest, GetLowest) {
  parseIR(R"IR(
define void @foo(i8 %v) {
bb0:
  br label %bb1
bb1:
  %A = add i8 %v, 1
  %B = add i8 %v, 2
  %C = add i8 %v, 3
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB0 = getBasicBlockByName(F, "bb0");
  auto It = BB0.begin();
  auto *BB0I = cast<sandboxir::UncondBrInst>(&*It++);

  auto &BB = getBasicBlockByName(F, "bb1");
  It = BB.begin();
  auto *IA = cast<sandboxir::Instruction>(&*It++);
  auto *C1 = cast<sandboxir::Constant>(IA->getOperand(1));
  auto *IB = cast<sandboxir::Instruction>(&*It++);
  auto *C2 = cast<sandboxir::Constant>(IB->getOperand(1));
  auto *IC = cast<sandboxir::Instruction>(&*It++);
  auto *C3 = cast<sandboxir::Constant>(IC->getOperand(1));
  // Check getLowest(ArrayRef<Instruction *>)
  SmallVector<sandboxir::Instruction *> A({IA});
  EXPECT_EQ(sandboxir::VecUtils::getLowest<sandboxir::Instruction>(A), IA);
  SmallVector<sandboxir::Instruction *> ABC({IA, IB, IC});
  EXPECT_EQ(sandboxir::VecUtils::getLowest<sandboxir::Instruction>(ABC), IC);
  SmallVector<sandboxir::Instruction *> ACB({IA, IC, IB});
  EXPECT_EQ(sandboxir::VecUtils::getLowest<sandboxir::Instruction>(ACB), IC);
  SmallVector<sandboxir::Instruction *> CAB({IC, IA, IB});
  EXPECT_EQ(sandboxir::VecUtils::getLowest<sandboxir::Instruction>(CAB), IC);
  SmallVector<sandboxir::Instruction *> CBA({IC, IB, IA});
  EXPECT_EQ(sandboxir::VecUtils::getLowest<sandboxir::Instruction>(CBA), IC);

  {
    // Check getHighest(ArrayRef<Instruction *>)
    SmallVector<sandboxir::Instruction *> A({IA});
    EXPECT_EQ(sandboxir::VecUtils::getHighest<sandboxir::Instruction>(A), IA);
    SmallVector<sandboxir::Instruction *> ABC({IA, IB, IC});
    EXPECT_EQ(sandboxir::VecUtils::getHighest<sandboxir::Instruction>(ABC), IA);
    SmallVector<sandboxir::Instruction *> ACB({IA, IC, IB});
    EXPECT_EQ(sandboxir::VecUtils::getHighest<sandboxir::Instruction>(ACB), IA);
    SmallVector<sandboxir::Instruction *> CAB({IC, IA, IB});
    EXPECT_EQ(sandboxir::VecUtils::getHighest<sandboxir::Instruction>(CAB), IA);
    SmallVector<sandboxir::Instruction *> CBA({IC, IB, IA});
    EXPECT_EQ(sandboxir::VecUtils::getHighest<sandboxir::Instruction>(CBA), IA);
  }

  // Check getLowest(ArrayRef<Value *>)
  SmallVector<sandboxir::Value *> C1Only({C1});
  EXPECT_EQ(sandboxir::VecUtils::getLowest(C1Only, &BB), nullptr);
  EXPECT_EQ(sandboxir::VecUtils::getLowest(C1Only, &BB0), nullptr);
  SmallVector<sandboxir::Value *> AOnly({IA});
  EXPECT_EQ(sandboxir::VecUtils::getLowest(AOnly, &BB), IA);
  EXPECT_EQ(sandboxir::VecUtils::getLowest(AOnly, &BB0), nullptr);
  SmallVector<sandboxir::Value *> AC1({IA, C1});
  EXPECT_EQ(sandboxir::VecUtils::getLowest(AC1, &BB), IA);
  EXPECT_EQ(sandboxir::VecUtils::getLowest(AC1, &BB0), nullptr);
  SmallVector<sandboxir::Value *> C1A({C1, IA});
  EXPECT_EQ(sandboxir::VecUtils::getLowest(C1A, &BB), IA);
  EXPECT_EQ(sandboxir::VecUtils::getLowest(C1A, &BB0), nullptr);
  SmallVector<sandboxir::Value *> AC1B({IA, C1, IB});
  EXPECT_EQ(sandboxir::VecUtils::getLowest(AC1B, &BB), IB);
  EXPECT_EQ(sandboxir::VecUtils::getLowest(AC1B, &BB0), nullptr);
  SmallVector<sandboxir::Value *> ABC1({IA, IB, C1});
  EXPECT_EQ(sandboxir::VecUtils::getLowest(ABC1, &BB), IB);
  EXPECT_EQ(sandboxir::VecUtils::getLowest(ABC1, &BB0), nullptr);
  SmallVector<sandboxir::Value *> AC1C2({IA, C1, C2});
  EXPECT_EQ(sandboxir::VecUtils::getLowest(AC1C2, &BB), IA);
  EXPECT_EQ(sandboxir::VecUtils::getLowest(AC1C2, &BB0), nullptr);
  SmallVector<sandboxir::Value *> C1C2C3({C1, C2, C3});
  EXPECT_EQ(sandboxir::VecUtils::getLowest(C1C2C3, &BB), nullptr);
  EXPECT_EQ(sandboxir::VecUtils::getLowest(C1C2C3, &BB0), nullptr);

  SmallVector<sandboxir::Value *> DiffBBs({BB0I, IA});
  EXPECT_EQ(sandboxir::VecUtils::getLowest(DiffBBs, &BB0), BB0I);
  EXPECT_EQ(sandboxir::VecUtils::getLowest(DiffBBs, &BB), IA);
}

TEST_F(VecUtilsTest, GetLastPHIOrSelf) {
  parseIR(R"IR(
define void @foo(i8 %v) {
entry:
  br label %bb1

bb1:
  %phi1 = phi i8 [0, %entry], [1, %bb1]
  %phi2 = phi i8 [0, %entry], [1, %bb1]
  br label %bb1

bb2:
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = getBasicBlockByName(F, "bb1");
  auto It = BB.begin();
  auto *PHI1 = cast<sandboxir::PHINode>(&*It++);
  auto *PHI2 = cast<sandboxir::PHINode>(&*It++);
  auto *Br = cast<sandboxir::UncondBrInst>(&*It++);
  EXPECT_EQ(sandboxir::VecUtils::getLastPHIOrSelf(PHI1), PHI2);
  EXPECT_EQ(sandboxir::VecUtils::getLastPHIOrSelf(PHI2), PHI2);
  EXPECT_EQ(sandboxir::VecUtils::getLastPHIOrSelf(Br), Br);
  EXPECT_EQ(sandboxir::VecUtils::getLastPHIOrSelf(nullptr), nullptr);
}

TEST_F(VecUtilsTest, GetInsertPointAfterInstrs) {
  parseIR(R"IR(
define void @foo(i8 %v) {
bb_phi:
  %phi1 = phi i8 [0, %bb_phi], [1, %bb_phi]
  %phi2 = phi i8 [0, %bb_phi], [1, %bb_phi]
  %A = add i8 %v, 1
  %B = add i8 %v, 2
  %C = add i8 %v, 3
  ret void

bb_nophi:
  %X = add i8 %v, 4
  %Y = add i8 %v, 5
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");
  llvm::BasicBlock::Create(this->C, "bb_empty", &LLVMF);

  sandboxir::Context Ctx(this->C);
  auto &F = *Ctx.createFunction(&LLVMF);

  auto &BBPhi = getBasicBlockByName(F, "bb_phi");
  auto It = BBPhi.begin();
  auto *Phi1 = cast<sandboxir::PHINode>(&*It++);
  auto *Phi2 = cast<sandboxir::PHINode>(&*It++);
  auto *A = cast<sandboxir::Instruction>(&*It++);
  auto *B = cast<sandboxir::Instruction>(&*It++);
  auto *InstC = cast<sandboxir::Instruction>(&*It++);
  auto *Ret = cast<sandboxir::Instruction>(&*It++);

  auto &BBNOPhi = getBasicBlockByName(F, "bb_nophi");
  It = BBNOPhi.begin();
  auto *X = cast<sandboxir::Instruction>(&*It++);
  auto *Y = cast<sandboxir::Instruction>(&*It++);

  auto &BBEmpty = getBasicBlockByName(F, "bb_empty");

  auto *ArgV = F.getArg(0);

  // 1. Non-PHI instructions in BB
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({A}, &BBPhi),
            B->getIterator());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({A, B}, &BBPhi),
            InstC->getIterator());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({B, A}, &BBPhi),
            InstC->getIterator());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({InstC}, &BBPhi),
            Ret->getIterator());

  // 2. PHI instructions in BB
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({Phi1}, &BBPhi),
            A->getIterator());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({Phi2}, &BBPhi),
            A->getIterator());
  EXPECT_EQ(
      sandboxir::VecUtils::getInsertPointAfterInstrs({Phi1, Phi2}, &BBPhi),
      A->getIterator());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({Phi1, B}, &BBPhi),
            InstC->getIterator());

  // 3. Fallback when BotI == nullptr (no matching instruction in BB)
  // 3a. BB has PHIs
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({}, &BBPhi),
            A->getIterator());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({ArgV}, &BBPhi),
            A->getIterator());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({X}, &BBPhi),
            A->getIterator());

  // 3b. BB has no PHIs
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({}, &BBNOPhi),
            Y->getIterator());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({ArgV}, &BBNOPhi),
            Y->getIterator());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({A}, &BBNOPhi),
            Y->getIterator());

  // 3c. Empty BB
  EXPECT_TRUE(BBEmpty.empty());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({}, &BBEmpty),
            BBEmpty.begin());
  EXPECT_EQ(sandboxir::VecUtils::getInsertPointAfterInstrs({A}, &BBEmpty),
            BBEmpty.begin());
}

TEST_F(VecUtilsTest, GetCommonScalarType) {
  parseIR(R"IR(
define void @foo(i8 %v, ptr %ptr) {
bb0:
  %add0 = add i8 %v, %v
  store i8 %v, ptr %ptr
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();
  auto It = BB.begin();
  auto *Add0 = cast<sandboxir::BinaryOperator>(&*It++);
  auto *Store = cast<sandboxir::StoreInst>(&*It++);
  auto *Ret = cast<sandboxir::ReturnInst>(&*It++);
  {
    SmallVector<sandboxir::Value *> Vec = {Add0, Store};
    EXPECT_EQ(sandboxir::VecUtils::tryGetCommonScalarType(Vec),
              Add0->getType());
    EXPECT_EQ(sandboxir::VecUtils::getCommonScalarType(Vec), Add0->getType());
  }
  {
    SmallVector<sandboxir::Value *> Vec = {Add0, Ret};
    EXPECT_EQ(sandboxir::VecUtils::tryGetCommonScalarType(Vec), nullptr);
#ifndef NDEBUG
    EXPECT_DEATH(sandboxir::VecUtils::getCommonScalarType(Vec), ".*common.*");
#endif // NDEBUG
  }
}

TEST_F(VecUtilsTest, FloorPowerOf2) {
  EXPECT_EQ(sandboxir::VecUtils::getFloorPowerOf2(0), 0u);
  EXPECT_EQ(sandboxir::VecUtils::getFloorPowerOf2(1 << 0), 1u << 0);
  EXPECT_EQ(sandboxir::VecUtils::getFloorPowerOf2(3), 2u);
  EXPECT_EQ(sandboxir::VecUtils::getFloorPowerOf2(4), 4u);
  EXPECT_EQ(sandboxir::VecUtils::getFloorPowerOf2(5), 4u);
  EXPECT_EQ(sandboxir::VecUtils::getFloorPowerOf2(7), 4u);
  EXPECT_EQ(sandboxir::VecUtils::getFloorPowerOf2(8), 8u);
  EXPECT_EQ(sandboxir::VecUtils::getFloorPowerOf2(9), 8u);
}

TEST_F(VecUtilsTest, MatchPackScalar) {
  parseIR(R"IR(
define void @foo(i8 %v0, i8 %v1) {
bb0:
  %NotPack = insertelement <2 x i8> poison, i8 %v0, i64 0
  br label %bb1

bb1:
  %Pack0 = insertelement <2 x i8> poison, i8 %v0, i64 0
  %Pack1 = insertelement <2 x i8> %Pack0, i8 %v1, i64 1

  %NotPack0 = insertelement <2 x i8> poison, i8 %v0, i64 0
  %NotPack1 = insertelement <2 x i8> %NotPack0, i8 %v1, i64 0
  %NotPack2 = insertelement <2 x i8> %NotPack1, i8 %v1, i64 1

  %NotPackBB = insertelement <2 x i8> %NotPack, i8 %v1, i64 1

  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = getBasicBlockByName(F, "bb1");
  auto It = BB.begin();
  auto *Pack0 = cast<sandboxir::InsertElementInst>(&*It++);
  auto *Pack1 = cast<sandboxir::InsertElementInst>(&*It++);
  auto *NotPack0 = cast<sandboxir::InsertElementInst>(&*It++);
  auto *NotPack1 = cast<sandboxir::InsertElementInst>(&*It++);
  auto *NotPack2 = cast<sandboxir::InsertElementInst>(&*It++);
  auto *NotPackBB = cast<sandboxir::InsertElementInst>(&*It++);
  auto *Ret = cast<sandboxir::ReturnInst>(&*It++);
  auto *Arg0 = F.getArg(0);
  auto *Arg1 = F.getArg(1);
  EXPECT_FALSE(sandboxir::VecUtils::matchPack(Pack0));
  EXPECT_FALSE(sandboxir::VecUtils::matchPack(Ret));
  {
    auto PackOpt = sandboxir::VecUtils::matchPack(Pack1);
    EXPECT_TRUE(PackOpt);
    EXPECT_THAT(PackOpt->Instrs, testing::ElementsAre(Pack1, Pack0));
    EXPECT_THAT(PackOpt->Operands, testing::ElementsAre(Arg0, Arg1));
  }
  {
    for (auto *NotPack : {NotPack0, NotPack1, NotPack2, NotPackBB})
      EXPECT_FALSE(sandboxir::VecUtils::matchPack(NotPack));
  }
}

TEST_F(VecUtilsTest, Unpack) {
  parseIR(R"IR(
define void @foo(<4 x i32> %vec, i32 %scalar) {
bb0:
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = getBasicBlockByName(F, "bb0");
  auto It = BB.begin();
  sandboxir::Value *Vec = F.getArg(0);
  [[maybe_unused]] sandboxir::Value *Scalar = F.getArg(1);

  auto *Int32Ty = sandboxir::Type::getInt32Ty(Ctx);

  // Check unpacking scalars.
  auto WhereIt = It;
  for (unsigned Lane = 0; Lane != 4; ++Lane) {
    auto *ExtrI = cast<sandboxir::ExtractElementInst>(
        sandboxir::VecUtils::unpack(Vec, Int32Ty, Lane, WhereIt));
    EXPECT_EQ(ExtrI->getOperand(0), Vec);
    EXPECT_EQ(ExtrI->getOperand(1), sandboxir::ConstantInt::get(Int32Ty, Lane));
    ExtrI->eraseFromParent();
  }
  auto *Int8Ty = sandboxir::Type::getInt8Ty(Ctx);
  // Check assertions.
#ifndef NDEBUG
  EXPECT_DEATH(sandboxir::VecUtils::unpack(Scalar, Int32Ty, 0, WhereIt),
               ".*vector.*");
  EXPECT_DEATH(sandboxir::VecUtils::unpack(Vec, Int32Ty, 4, WhereIt),
               "Out of bounds.*");
  EXPECT_DEATH(sandboxir::VecUtils::unpack(Vec, Int8Ty, 0, WhereIt),
               ".*element type.*");
#endif // NDEBUG

  // Check unpacking vectors.
  auto *ExtrTy = sandboxir::FixedVectorType::get(Int32Ty, 2);
  auto *VecTy = cast<sandboxir::FixedVectorType>(Vec->getType());
  for (unsigned Lane = 0; Lane != 2; ++Lane) {
    auto *Shuff = cast<sandboxir::ShuffleVectorInst>(
        sandboxir::VecUtils::unpack(Vec, ExtrTy, Lane, WhereIt));
    EXPECT_EQ(Shuff->getOperand(0), Vec);
    EXPECT_EQ(Shuff->getOperand(1), sandboxir::PoisonValue::get(VecTy));
    auto Mask = Shuff->getShuffleMask();
    EXPECT_THAT(Mask, testing::ElementsAre(Lane, Lane + 1));

    Shuff->eraseFromParent();
  }
  // Check out of bounds!.
  auto *Ty2xi32 = sandboxir::FixedVectorType::get(Int32Ty, 2);
  EXPECT_DEBUG_DEATH(sandboxir::VecUtils::unpack(Vec, Ty2xi32, 3, WhereIt),
                     "Out of bounds.*");
  EXPECT_DEBUG_DEATH(sandboxir::VecUtils::unpack(Vec, Ty2xi32, 4, WhereIt),
                     "Out of bounds.*");
  auto *Ty2xi8 = sandboxir::FixedVectorType::get(Int8Ty, 2);
  EXPECT_DEBUG_DEATH(sandboxir::VecUtils::unpack(Vec, Ty2xi8, 4, WhereIt),
                     ".*type.*");
}

TEST_F(VecUtilsTest, LaneValueEnumerator) {
  parseIR(R"IR(
define void @foo(i32 %s0, <4 x i32> %v0, i32 %s1, <2 x i32> %v1, <3 x i32> %v2, i32 %s2) {
bb0:
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("foo");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  unsigned Idx = 0;
  sandboxir::Value *S0 = F.getArg(Idx++);
  sandboxir::Value *V0 = F.getArg(Idx++);
  sandboxir::Value *S1 = F.getArg(Idx++);
  sandboxir::Value *V1 = F.getArg(Idx++);
  sandboxir::Value *V2 = F.getArg(Idx++);
  sandboxir::Value *S2 = F.getArg(Idx++);

  SmallVector<sandboxir::Value *, 6> Bndl({S0, V0, S1, V1, V2, S2});
  SmallVector<unsigned, 6> Lanes;
  SmallVector<sandboxir::Value *, 6> Elms;
  for (auto [Lane, Elm] : sandboxir::VecUtils::enumerateLanes(Bndl)) {
    Lanes.push_back(Lane);
    Elms.push_back(Elm);
  }

  EXPECT_EQ(Elms, Bndl);
  EXPECT_THAT(Lanes, testing::ElementsAre(0, 1, 5, 6, 8, 11));
}

TEST_F(VecUtilsTest, GetNextUserBundle_Match) {
  parseIR(R"IR(
define void @match(ptr %p) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %add0 = fadd float %ld0, %ld0
  %add1 = fadd float %ld1, %ld1
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  sandboxir::InstrMaps IMaps;
  auto *F = Ctx.createFunction(M->getFunction("match"));
  auto &BB = getBasicBlockByName(*F, "entry");
  auto It = BB.begin();
  std::advance(It, 2);
  auto *Ld0 = &*It++;
  auto *Ld1 = &*It++;
  auto *Add0 = &*It++;
  auto *Add1 = &*It++;

  ASSERT_EQ(Add0->getOperand(0), Ld0);
  ASSERT_EQ(Add1->getOperand(0), Ld1);

  SmallPtrSet<sandboxir::Instruction *, 4> Claimed;
  auto NextUserBundles =
      sandboxir::VecUtils::getNextUserBundles({Ld0, Ld1}, IMaps, Claimed);
  ASSERT_EQ(NextUserBundles.size(), 1u);
  ASSERT_EQ(NextUserBundles[0].size(), 2u);
  EXPECT_EQ(NextUserBundles[0][0], Add0);
  EXPECT_EQ(NextUserBundles[0][1], Add1);
}

TEST_F(VecUtilsTest, GetNextUserBundle_OpcodeMismatch) {
  parseIR(R"IR(
define void @opcode_mismatch(ptr %p) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %add0 = fadd float %ld0, %ld0
  %sub1 = fsub float %ld1, %ld1
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  sandboxir::InstrMaps IMaps;
  auto *F = Ctx.createFunction(M->getFunction("opcode_mismatch"));
  auto &BB = getBasicBlockByName(*F, "entry");
  auto It = BB.begin();
  std::advance(It, 2);
  auto *Ld0 = &*It++;
  auto *Ld1 = &*It++;

  SmallPtrSet<sandboxir::Instruction *, 4> Claimed;
  EXPECT_TRUE(
      sandboxir::VecUtils::getNextUserBundles({Ld0, Ld1}, IMaps, Claimed)
          .empty());
}

TEST_F(VecUtilsTest, GetNextUserBundle_TypeMismatch) {
  parseIR(R"IR(
define void @type_mismatch(ptr %pf, ptr %pd) {
entry:
  %f0 = load float, ptr %pf
  %d1 = load double, ptr %pd
  %add0 = fadd float %f0, %f0
  %add1 = fadd double %d1, %d1
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  sandboxir::InstrMaps IMaps;
  auto *F = Ctx.createFunction(M->getFunction("type_mismatch"));
  auto &BB = getBasicBlockByName(*F, "entry");
  auto It = BB.begin();
  auto *F0 = &*It++;
  auto *D1 = &*It++;

  SmallPtrSet<sandboxir::Instruction *, 4> Claimed;
  EXPECT_TRUE(sandboxir::VecUtils::getNextUserBundles({F0, D1}, IMaps, Claimed)
                  .empty());
}

TEST_F(VecUtilsTest, GetNextUserBundle_BlockMismatch) {
  parseIR(R"IR(
define void @block_mismatch(ptr %p) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %add0 = fadd float %ld0, %ld0
  br label %bb1
bb1:
  %add1 = fadd float %ld1, %ld1
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  sandboxir::InstrMaps IMaps;
  auto *F = Ctx.createFunction(M->getFunction("block_mismatch"));
  auto &Entry = getBasicBlockByName(*F, "entry");
  auto It = Entry.begin();
  std::advance(It, 2);
  auto *Ld0 = &*It++;
  auto *Ld1 = &*It++;

  SmallPtrSet<sandboxir::Instruction *, 4> Claimed;
  EXPECT_TRUE(
      sandboxir::VecUtils::getNextUserBundles({Ld0, Ld1}, IMaps, Claimed)
          .empty());
}

TEST_F(VecUtilsTest, GetNextUserBundle_OperandMismatch) {
  parseIR(R"IR(
define void @operand_mismatch(ptr %p) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %add0 = fadd float %ld0, %ld1
  %add1 = fadd float %ld0, %ld1
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  sandboxir::InstrMaps IMaps;
  auto *F = Ctx.createFunction(M->getFunction("operand_mismatch"));
  auto &BB = getBasicBlockByName(*F, "entry");
  auto It = BB.begin();
  std::advance(It, 2);
  auto *Ld0 = &*It++;
  auto *Ld1 = &*It++;

  SmallPtrSet<sandboxir::Instruction *, 4> Claimed;
  EXPECT_TRUE(
      sandboxir::VecUtils::getNextUserBundles({Ld0, Ld1}, IMaps, Claimed)
          .empty());
}

TEST_F(VecUtilsTest, GetNextUserBundle_DuplicateOperandMismatch) {
  parseIR(R"IR(
define void @duplicate_operand_mismatch(ptr %p, float %other) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %add0 = fadd float %ld0, %ld0
  %add1 = fadd float %ld1, %other
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  sandboxir::InstrMaps IMaps;
  auto *F = Ctx.createFunction(M->getFunction("duplicate_operand_mismatch"));
  auto &BB = getBasicBlockByName(*F, "entry");
  auto It = BB.begin();
  std::advance(It, 2);
  auto *Ld0 = &*It++;
  auto *Ld1 = &*It++;
  // Lane 0's user uses Ld0 at operands {0, 1} but lane 1's user
  // uses Ld1 only at operand {0}, so no bundle should form.
  SmallPtrSet<sandboxir::Instruction *, 4> Claimed;
  EXPECT_TRUE(
      sandboxir::VecUtils::getNextUserBundles({Ld0, Ld1}, IMaps, Claimed)
          .empty());
}

TEST_F(VecUtilsTest, GetNextUserBundle_MissingLaneUser) {
  parseIR(R"IR(
define void @missing_lane_user(ptr %p) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %add0 = fadd float %ld0, %ld0
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  sandboxir::InstrMaps IMaps;
  auto *F = Ctx.createFunction(M->getFunction("missing_lane_user"));
  auto &BB = getBasicBlockByName(*F, "entry");
  auto It = BB.begin();
  std::advance(It, 2);
  auto *Ld0 = &*It++;
  auto *Ld1 = &*It++;

  SmallPtrSet<sandboxir::Instruction *, 4> Claimed;
  EXPECT_TRUE(
      sandboxir::VecUtils::getNextUserBundles({Ld0, Ld1}, IMaps, Claimed)
          .empty());
}

TEST_F(VecUtilsTest, GetNextUserBundle_VectorizedUser) {
  parseIR(R"IR(
define void @vectorized_user(ptr %p) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %add0 = fadd float %ld0, %ld0
  %add1 = fadd float %ld1, %ld1
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  sandboxir::InstrMaps IMaps;
  auto *F = Ctx.createFunction(M->getFunction("vectorized_user"));
  auto &BB = getBasicBlockByName(*F, "entry");
  auto It = BB.begin();
  std::advance(It, 2);
  auto *Ld0 = &*It++;
  auto *Ld1 = &*It++;
  It++; // Add0, unused: only Add1 is marked vectorized below.
  auto *Add1 = &*It++;

  sandboxir::Action A(nullptr, {Add1}, {}, 0);
  IMaps.registerVector({Add1}, &A);
  SmallPtrSet<sandboxir::Instruction *, 4> Claimed;
  EXPECT_TRUE(
      sandboxir::VecUtils::getNextUserBundles({Ld0, Ld1}, IMaps, Claimed)
          .empty());
}

TEST_F(VecUtilsTest, DeadInstructionMorgueCollectScalar) {
  parseIR(R"IR(
define void @scalar(i8 %v) {
entry:
  %live = add i8 %v, 1
  %dead0 = add i8 %v, 2
  %dead1 = add i8 %v, 3
  %use_live = add i8 %live, %live
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("scalar");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();
  auto It = BB.begin();
  auto *Live = cast<sandboxir::Instruction>(&*It++);
  auto *Dead0 = cast<sandboxir::Instruction>(&*It++);
  auto *Dead1 = cast<sandboxir::Instruction>(&*It++);
  auto *UseLive = cast<sandboxir::Instruction>(&*It++);
  auto *Ret = cast<sandboxir::Instruction>(&*It++);

  sandboxir::VecUtils::DeadInstructionMorgue Morgue;
  Morgue.collectPotentiallyDeadInstrs<sandboxir::Instruction>(
      {Live, Dead0, Dead1});
  Morgue.tryEraseDeadInstrs();

  // %dead0 and %dead1 had no uses, so they should have been erased. %live is
  // used by %use_live, so it (and %use_live) should survive.
  It = BB.begin();
  EXPECT_EQ(&*It++, Live);
  EXPECT_EQ(&*It++, UseLive);
  EXPECT_EQ(&*It++, Ret);
  EXPECT_EQ(It, BB.end());
}

TEST_F(VecUtilsTest, DeadInstructionMorgueCollectLoad) {
  parseIR(R"IR(
define void @loadtest(ptr %p) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("loadtest");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();
  auto It = BB.begin();
  auto *Gep0 = cast<sandboxir::Instruction>(&*It++);
  It++; // %gep1, expected to be erased.
  auto *Ld0 = cast<sandboxir::LoadInst>(&*It++);
  auto *Ld1 = cast<sandboxir::LoadInst>(&*It++);
  auto *Ret = cast<sandboxir::Instruction>(&*It++);

  sandboxir::VecUtils::DeadInstructionMorgue Morgue;
  Morgue.collectPotentiallyDeadInstrs<sandboxir::Instruction>({Ld0, Ld1});
  Morgue.tryEraseDeadInstrs();

  // %ld0 and %ld1 are collected directly and have no uses, so they are
  // erased. Only the pointer operand of the non-first lane (%gep1) is
  // collected -- %gep0 (pointer of the first lane) is intentionally skipped,
  // since it would be reused as the pointer of a replacement vector load --
  // so %gep0 survives even though it is now dead.
  It = BB.begin();
  EXPECT_EQ(&*It++, Gep0);
  EXPECT_EQ(&*It++, Ret);
  EXPECT_EQ(It, BB.end());
}

TEST_F(VecUtilsTest, DeadInstructionMorgueCollectStore) {
  parseIR(R"IR(
define void @storetest(ptr %p, float %v) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  store float %v, ptr %gep0
  store float %v, ptr %gep1
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("storetest");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();
  auto It = BB.begin();
  auto *Gep0 = cast<sandboxir::Instruction>(&*It++);
  It++; // %gep1, expected to be erased.
  auto *St0 = cast<sandboxir::StoreInst>(&*It++);
  auto *St1 = cast<sandboxir::StoreInst>(&*It++);
  auto *Ret = cast<sandboxir::Instruction>(&*It++);

  sandboxir::VecUtils::DeadInstructionMorgue Morgue;
  Morgue.collectPotentiallyDeadInstrs<sandboxir::Instruction>({St0, St1});
  Morgue.tryEraseDeadInstrs();

  // %st0 and %st1 are collected directly (stores are always "used" 0 times)
  // and get erased. Only the pointer operand of the non-first lane (%gep1)
  // is collected, so %gep0 survives even though it is now dead.
  It = BB.begin();
  EXPECT_EQ(&*It++, Gep0);
  EXPECT_EQ(&*It++, Ret);
  EXPECT_EQ(It, BB.end());
}

// Make sure we can collect values of different kinds and erase the dead ones.
TEST_F(VecUtilsTest, DeadInstructionMorgueCollectValuesOfDiffKinds) {
  parseIR(R"IR(
define void @valuesOfDiffKinds(ptr %ptr, i8 %v) {
  %ld0 = load i8, ptr %ptr
  %ld1 = load i8, ptr %ptr   ; Not dead
  %add2 = add i8 %v, 42
  store i8 %ld1, ptr %ptr
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("valuesOfDiffKinds");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto *Arg1 = F.getArg(1);
  auto &BB = *F.begin();
  auto It = BB.begin();
  auto *Ld0 = cast<sandboxir::LoadInst>(&*It++);
  auto *Ld1 = cast<sandboxir::LoadInst>(&*It++);
  auto *Add2 = cast<sandboxir::BinaryOperator>(&*It++);
  auto *St = cast<sandboxir::StoreInst>(&*It++);
  auto *Ret = cast<sandboxir::ReturnInst>(&*It++);
  auto *FortyTwo = Add2->getOperand(1);

  sandboxir::VecUtils::DeadInstructionMorgue Morgue;
  Morgue.collectPotentiallyDeadInstrs<sandboxir::Value>(
      {Ld0, Ld1, Add2, Arg1, FortyTwo});
  Morgue.tryEraseDeadInstrs();

  It = BB.begin();
  EXPECT_EQ(&*It++, Ld1);
  EXPECT_EQ(&*It++, St);
  EXPECT_EQ(&*It++, Ret);
  EXPECT_EQ(It, BB.end());
}

TEST_F(VecUtilsTest, DeadInstructionMorgueClearsCandidatesAfterErase) {
  parseIR(R"IR(
define void @clears(i8 %v) {
entry:
  %dead0 = add i8 %v, 1
  ret void
}
)IR");
  Function &LLVMF = *M->getFunction("clears");

  sandboxir::Context Ctx(C);
  auto &F = *Ctx.createFunction(&LLVMF);
  auto &BB = *F.begin();
  auto It = BB.begin();
  auto *Dead0 = cast<sandboxir::Instruction>(&*It++);
  auto *Ret = cast<sandboxir::Instruction>(&*It++);

  sandboxir::VecUtils::DeadInstructionMorgue Morgue;
  Morgue.collectPotentiallyDeadInstrs<sandboxir::Instruction>(
      SmallVector<sandboxir::Instruction *, 1>({Dead0}));
  Morgue.tryEraseDeadInstrs();
  // The candidate set should have been cleared by the first call, so a
  // second call must be a safe no-op rather than trying to dereference the
  // now-erased %dead0 instruction again.
  Morgue.tryEraseDeadInstrs();

  It = BB.begin();
  EXPECT_EQ(&*It++, Ret);
  EXPECT_EQ(It, BB.end());
}

TEST_F(VecUtilsTest, GetNextUserBundle_VectorizedSeedUser) {
  parseIR(R"IR(
define void @vectorized_seed_user(ptr %p) {
entry:
  %gep0 = getelementptr float, ptr %p, i32 0
  %gep1 = getelementptr float, ptr %p, i32 1
  %ld0 = load float, ptr %gep0
  %ld1 = load float, ptr %gep1
  %add0 = fadd float %ld0, %ld0
  %add1 = fadd float %ld1, %ld1
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  sandboxir::InstrMaps IMaps;
  auto *F = Ctx.createFunction(M->getFunction("vectorized_seed_user"));
  auto &BB = getBasicBlockByName(*F, "entry");
  auto It = BB.begin();
  std::advance(It, 2);
  auto *Ld0 = &*It++;
  auto *Ld1 = &*It++;
  auto *Add0 = &*It++;

  sandboxir::Action A(nullptr, {Add0}, {}, 0);
  IMaps.registerVector({Add0}, &A);
  SmallPtrSet<sandboxir::Instruction *, 4> Claimed;
  EXPECT_TRUE(
      sandboxir::VecUtils::getNextUserBundles({Ld0, Ld1}, IMaps, Claimed)
          .empty());
}

TEST_F(VecUtilsTest, getAlignment) {
  sandboxir::Context Ctx(C);
  auto *Int8 = sandboxir::Type::getInt8Ty(Ctx);
  auto *Int16 = sandboxir::Type::getInt16Ty(Ctx);
  auto *Int32 = sandboxir::Type::getInt32Ty(Ctx);
  EXPECT_EQ(sandboxir::VecUtils::getVecAlignment(
                SmallVector<Align>{Align(1), Align(1)},
                SmallVector<sandboxir::Type *>{Int8, Int8}),
            Align(1));
  EXPECT_EQ(sandboxir::VecUtils::getVecAlignment(
                SmallVector<Align>{Align(4), Align(4), Align(8)},
                SmallVector<sandboxir::Type *>{Int32, Int32, Int32}),
            Align(4));

  EXPECT_EQ(sandboxir::VecUtils::getVecAlignment(
                SmallVector<Align>{Align(1), Align(2)},
                SmallVector<sandboxir::Type *>{Int8, Int8}),
            Align(1));
  EXPECT_EQ(sandboxir::VecUtils::getVecAlignment(
                SmallVector<Align>{Align(1), Align(2)},
                SmallVector<sandboxir::Type *>{Int16, Int16}),
            Align(1));
  EXPECT_EQ(sandboxir::VecUtils::getVecAlignment(
                SmallVector<Align>{Align(2), Align(4)},
                SmallVector<sandboxir::Type *>{Int16, Int16}),
            Align(2));
  EXPECT_EQ(sandboxir::VecUtils::getVecAlignment(
                SmallVector<Align>{Align(4), Align(2)},
                SmallVector<sandboxir::Type *>{Int16, Int16}),
            Align(4));
  EXPECT_EQ(sandboxir::VecUtils::getVecAlignment(
                SmallVector<Align>{Align(4), Align(4), Align(8)},
                SmallVector<sandboxir::Type *>{Int8, Int8, Int8}),
            Align(4));

  EXPECT_EQ(
      sandboxir::VecUtils::getVecAlignment(
          SmallVector<Align>{Align(4)}, SmallVector<sandboxir::Type *>{Int8}),
      Align(4));
#ifndef NDEBUG
  EXPECT_DEATH(
      sandboxir::VecUtils::getVecAlignment(
          SmallVector<Align>{}, SmallVector<sandboxir::Type *>{Int8, Int8}),
      ".*empty.*");
  EXPECT_DEATH(
      sandboxir::VecUtils::getVecAlignment(SmallVector<Align>{Align(1)},
                                           SmallVector<sandboxir::Type *>{}),
      ".*empty.*");
  EXPECT_DEATH(sandboxir::VecUtils::getVecAlignment(
                   SmallVector<Align>{Align(1), Align(1)},
                   SmallVector<sandboxir::Type *>{Int8}),
               ".*same.*");
#endif
}

#ifndef NDEBUG
TEST_F(VecUtilsTest, BndlRef) {
  parseIR(R"IR(
define void @vectorized_seed_user(i8 %v0, i8 %v1) {
entry:
  %add0 = add i8 %v0, 0
  %add1 = add i8 %v1, 1
  ret void
}
)IR");
  sandboxir::Context Ctx(C);
  auto *F = Ctx.createFunction(M->getFunction("vectorized_seed_user"));
  auto &BB = getBasicBlockByName(*F, "entry");
  auto It = BB.begin();
  auto *Ld0 = cast<sandboxir::Instruction>(&*It++);
  auto *Ld1 = cast<sandboxir::Instruction>(&*It++);
  std::string Str;
  raw_string_ostream SS(Str);

  SmallVector<sandboxir::Value *> ValuesVec(
      {static_cast<sandboxir::Value *>(Ld0),
       static_cast<sandboxir::Value *>(Ld1)});
  sandboxir::BndlRef ValuesBndl(ValuesVec);
  Str.clear();
  ValuesBndl.print(SS);
  EXPECT_THAT(Str, testing::MatchesRegex("0. *%add0 = add i8 %v0, 0 .*\n"
                                         "1. *%add1 = add i8 %v1, 1 .*\n"));

  SmallVector<sandboxir::Instruction *> InstrsVec({Ld0, Ld1});
  sandboxir::BndlRef InstrsBndl(InstrsVec);
  Str.clear();
  ValuesBndl.print(SS);
  EXPECT_THAT(Str, testing::MatchesRegex("0. *%add0 = add i8 %v0, 0 .*\n"
                                         "1. *%add1 = add i8 %v1, 1 .*\n"));
}
#endif // NDEBUG
