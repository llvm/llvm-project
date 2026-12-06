//===- PassthroughTest.cpp - BPF bitcode reproducibility tests ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SmallVector.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"
#include "gtest/gtest.h"
#include <memory>
#include <optional>
#include <string>

using namespace llvm;

TEST(BPFPassthroughTest, BitcodeIsIndependentOfCompilationOrder) {
  LLVMInitializeBPFTargetInfo();
  LLVMInitializeBPFTarget();
  LLVMInitializeBPFTargetMC();
  Triple TT("bpfel");
  std::string Error;
  const Target *T = TargetRegistry::lookupTarget(TT, Error);
  ASSERT_TRUE(T) << Error;

  // Rust emits optimized bitcode for separate codegen units in one process.
  auto Compile = [&](StringRef IR, SmallVectorImpl<char> &Bitcode) {
    LLVMContext Context;
    SMDiagnostic Err;
    std::unique_ptr<Module> M = parseAssemblyString(IR, Err, Context);
    ASSERT_TRUE(M) << Err.getMessage().str();
    std::unique_ptr<TargetMachine> TM(
        T->createTargetMachine(TT, "", "", TargetOptions(), std::nullopt));
    ASSERT_TRUE(TM);
    M->setTargetTriple(TT);
    M->setDataLayout(TM->createDataLayout());

    LoopAnalysisManager LAM;
    FunctionAnalysisManager FAM;
    CGSCCAnalysisManager CGAM;
    ModuleAnalysisManager MAM;
    PassBuilder PB(Context, TM.get());
    PB.registerLoopAnalyses(LAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerModuleAnalyses(MAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
    PB.buildPerModuleDefaultPipeline(OptimizationLevel::O2).run(*M, MAM);

    // Ensure the fixture exercises the pass that inserts the intrinsic.
    const Function *Passthrough = M->getFunction("llvm.bpf.passthrough.i1.i1");
    ASSERT_TRUE(Passthrough && !Passthrough->use_empty());
    raw_svector_ostream OS(Bitcode);
    WriteBitcodeToFile(*M, OS);
  };

  constexpr StringLiteral A = R"IR(
    define i1 @a(i32 %x) {
      %lo = icmp eq i32 %x, 1
      %hi = icmp eq i32 %x, 3
      %r = or i1 %lo, %hi
      ret i1 %r
    }
  )IR";
  constexpr StringLiteral B = R"IR(
    define i1 @b(i32 %x) {
      %lo = icmp eq i32 %x, 5
      %hi = icmp eq i32 %x, 7
      %r = or i1 %lo, %hi
      ret i1 %r
    }
  )IR";
  SmallVector<char, 0> AFirst, ASecond, BFirst, BSecond;
  ASSERT_NO_FATAL_FAILURE(Compile(A, AFirst));
  ASSERT_NO_FATAL_FAILURE(Compile(B, BSecond));
  ASSERT_NO_FATAL_FAILURE(Compile(B, BFirst));
  ASSERT_NO_FATAL_FAILURE(Compile(A, ASecond));
  EXPECT_TRUE(AFirst == ASecond) << "bitcode for module A changed";
  EXPECT_TRUE(BFirst == BSecond) << "bitcode for module B changed";
}
