//===--- AnalysisVerifierTest.cpp - AnalysisVerifier tests ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AnalysisVerifier.h"
#include "llvm/AsmParser/AsmParserContext.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/UBAwareInterpreter/Context.h"
#include "gtest/gtest.h"
#include <limits>
#include <string>
#include <vector>

using namespace llvm;
using namespace llvm::ubi;

namespace {

class ForwardingEventHandler final : public EventHandler {
  AnalysisVerifier &Verifier;

public:
  explicit ForwardingEventHandler(AnalysisVerifier &Verifier)
      : Verifier(Verifier) {}

  bool onFunctionEntry(Function &F, ArrayRef<AnyValue> Args, CallBase *CallSite,
                       ExecutorBase &Exec) override {
    Verifier.onFunctionEntry(F, Args, CallSite);
    return true;
  }

  bool onInstructionExecuted(Instruction &I, const AnyValue &Result) override {
    Verifier.onInstructionExecuted(I, Result);
    return true;
  }

  bool onFunctionExit(Function &F, const AnyValue &RetVal,
                      ExecutorBase &Exec) override {
    Verifier.onFunctionExit(F, RetVal);
    return true;
  }

  void onProgramExit(const ProgramExitInfo &ExitInfo) override {
    Verifier.onProgramExit(ExitInfo);
  }
};

class AnalysisVerifierTest : public testing::Test {
protected:
  LLVMContext LLVMCtx;
  AsmParserContext ParserCtx;

  std::unique_ptr<Module> parseModule(StringRef IR) {
    SMDiagnostic Err;
    std::unique_ptr<Module> M =
        parseAssemblyString(IR, Err, LLVMCtx, /*Slots=*/nullptr, &ParserCtx);
    std::string ErrMsg;
    raw_string_ostream OS(ErrMsg);
    Err.print("", OS);
    EXPECT_TRUE(M) << ErrMsg;
    return M;
  }

  static Instruction &findInst(Function &F, StringRef Name) {
    for (Instruction &I : instructions(F))
      if (I.getName() == Name)
        return I;
    llvm_unreachable("Instruction not found");
  }

  struct RunResult {
    ProgramExitInfo Exit;
    std::vector<std::pair<const Value *, std::string>> Violations;
    std::string Printed;
  };

  RunResult runWithVerifier(Module &M,
                            function_ref<void(AnalysisVerifier &)> Setup,
                            ArrayRef<AnyValue> Args = {},
                            uint32_t MaxSteps = 0) {
    Context Ctx(M, &ParserCtx);
    Ctx.setMemoryLimit(std::numeric_limits<uint64_t>::max());
    Ctx.setMaxSteps(MaxSteps);
    EXPECT_TRUE(Ctx.initGlobalValues());

    AnalysisVerifier Verifier(Ctx);
    Setup(Verifier);
    ForwardingEventHandler Handler(Verifier);
    AnyValue RetVal;
    ProgramExitInfo Exit =
        Ctx.runFunction(*M.getFunction("main"), Args, RetVal, Handler);

    RunResult Res{Exit, {}, {}};
    for (const AnalysisViolation &V : Verifier.getViolations())
      Res.Violations.emplace_back(V.Val, V.Message);
    raw_string_ostream OS(Res.Printed);
    Verifier.printViolations(OS);
    return Res;
  }
};

class FlagValueCheck final : public AnalysisCheck {
  SmallVector<StringRef, 2> TargetNames;

public:
  FlagValueCheck(std::initializer_list<StringRef> Names) : TargetNames(Names) {}

  StringRef getName() const override { return "mock"; }

  void onFunctionEntry(Function &F, ArrayRef<AnyValue> Args, CallBase *CallSite,
                       FunctionAnalysisState &State,
                       ViolationReporter Report) override {
    for (Argument &Arg : F.args())
      if (is_contained(TargetNames, Arg.getName()))
        Report(Arg, "forced violation");
  }

  void verifyInstruction(Instruction &I, const AnyValue &Result,
                         FunctionAnalysisState &State,
                         ViolationReporter Report) override {
    if (is_contained(TargetNames, I.getName()))
      Report(I, "forced violation");
  }
};

TEST_F(AnalysisVerifierTest, CustomCheckReportsViolation) {
  auto M = parseModule(R"(
    define i32 @callee(i32 %a) {
      ret i32 %a
    }

    define i32 @main() {
      %c = call i32 @callee(i32 1)
      %x = add i32 %c, 2
      ret i32 %x
    }
  )");
  ASSERT_TRUE(M);

  auto Res = runWithVerifier(*M, [](AnalysisVerifier &V) {
    V.addCheck(std::make_unique<FlagValueCheck>(
        std::initializer_list<StringRef>{"a", "x"}));
  });
  EXPECT_EQ(Res.Exit.Kind, ProgramExitInfo::ProgramExitKind::Returned);
  ASSERT_EQ(Res.Violations.size(), 2u);
  EXPECT_EQ(Res.Violations[0].first->getName(), "a");
  EXPECT_EQ(Res.Violations[1].first->getName(), "x");
  EXPECT_NE(Res.Printed.find("Analysis verification failed [mock] in @callee:"),
            std::string::npos);
  EXPECT_NE(Res.Printed.find("forced violation"), std::string::npos);
}

TEST_F(AnalysisVerifierTest, KnownBitsCheckReportsViolations) {
  auto M = parseModule(R"(
    define void @f(i32 range(i32 4, 8) %a, <2 x i32> %v) {
      %i = and i32 %a, -2
      %p = alloca i32, align 16
      %vec = and <2 x i32> %v, <i32 -2, i32 -2>
      ret void
    }
  )");
  ASSERT_TRUE(M);

  Function &F = *M->getFunction("f");
  Context Ctx(*M, &ParserCtx);
  FunctionAnalysisState State(F, Ctx.getTLIImpl());
  auto Check = createKnownBitsCheck();

  std::vector<std::pair<const Value *, std::string>> Reported;
  auto Report = [&](const Value &V, std::string Msg) {
    Reported.emplace_back(&V, std::move(Msg));
  };

  // Entry argument mismatch (concrete %a violates range).
  AnyValue EntryArgs[] = {
      AnyValue(APInt(32, 1)),
      AnyValue::getPoisonValue(Ctx, F.getArg(1)->getType())};
  Check->onFunctionEntry(F, EntryArgs, /*CallSite=*/nullptr, State, Report);
  ASSERT_EQ(Reported.size(), 1u);
  EXPECT_EQ(Reported[0].first, F.getArg(0));
  EXPECT_NE(Reported[0].second.find("i32 1 violates KnownBits"),
            std::string::npos);

  // Poison scalar must be skipped.
  Check->verifyInstruction(findInst(F, "i"), AnyValue::poison(), State, Report);
  EXPECT_EQ(Reported.size(), 1u);

  // Scalar integer mismatch.
  Check->verifyInstruction(findInst(F, "i"), AnyValue(APInt(32, 1)), State,
                           Report);
  ASSERT_EQ(Reported.size(), 2u);
  EXPECT_NE(Reported[1].second.find("i32 1 violates KnownBits"),
            std::string::npos);

  // Pointer mismatch must format address in hexadecimal (0x11, not decimal 17).
  Pointer BadPtr(APInt(64, 0x11));
  Check->verifyInstruction(findInst(F, "p"), AnyValue(BadPtr), State, Report);
  ASSERT_EQ(Reported.size(), 3u);
  EXPECT_NE(Reported[2].second.find("ptr 0x11"), std::string::npos);

  // Partial-poison vector skips poison lane 0 and reports concrete lane 1.
  std::vector<AnyValue> Lanes;
  Lanes.push_back(AnyValue::poison());
  Lanes.push_back(AnyValue(APInt(32, 3)));
  Check->verifyInstruction(findInst(F, "vec"), AnyValue(std::move(Lanes)),
                           State, Report);
  ASSERT_EQ(Reported.size(), 4u);
  EXPECT_NE(Reported[3].second.find("lane 1 i32 3"), std::string::npos);
}

TEST_F(AnalysisVerifierTest, FailedExecutionSuppressesViolations) {
  auto M = parseModule(R"(
    define i32 @main() {
    entry:
      %x = add i32 1, 2
      br label %next
    next:
      %y = add i32 3, 4
      %z = add i32 5, 6
      ret i32 %z
    }
  )");
  ASSERT_TRUE(M);

  // Stops after entry completes (step 3 is %y). Truncated runs are
  // inconclusive and must suppress all reported violations.
  auto Res = runWithVerifier(
      *M,
      [](AnalysisVerifier &V) {
        V.addCheck(std::make_unique<FlagValueCheck>(
            std::initializer_list<StringRef>{"x", "y"}));
      },
      /*Args=*/{}, /*MaxSteps=*/3);
  EXPECT_EQ(Res.Exit.Kind, ProgramExitInfo::ProgramExitKind::Failed);
  EXPECT_TRUE(Res.Violations.empty());
}

TEST_F(AnalysisVerifierTest, ViolationDeduplicatedAcrossLoop) {
  auto M = parseModule(R"(
    define i32 @main() {
    entry:
      br label %loop
    loop:
      %i = phi i32 [ 0, %entry ], [ %x, %loop ]
      %x = add i32 %i, 1
      %cond = icmp slt i32 %x, 5
      br i1 %cond, label %loop, label %exit
    exit:
      ret i32 %x
    }
  )");
  ASSERT_TRUE(M);

  auto Res = runWithVerifier(*M, [](AnalysisVerifier &V) {
    V.addCheck(std::make_unique<FlagValueCheck>(
        std::initializer_list<StringRef>{"x"}));
  });
  EXPECT_EQ(Res.Exit.Kind, ProgramExitInfo::ProgramExitKind::Returned);
  EXPECT_EQ(Res.Violations.size(), 1u);
}

} // namespace
