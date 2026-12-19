//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/InProcessPGO.h"
#include "OrcTestCommon.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/CompileUtils.h"
#include "llvm/ExecutionEngine/Orc/IRCompileLayer.h"
#include "llvm/ExecutionEngine/Orc/JITLinkRedirectableSymbolManager.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/Orc/SelfExecutorProcessControl.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Process.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

using namespace llvm;
using namespace llvm::orc;

namespace {

class InProcessPGOTest : public testing::Test {
public:
  ~InProcessPGOTest() override {
    if (ES)
      if (auto Err = ES->endSession())
        ES->reportError(std::move(Err));
  }

  void SetUp() override {
    OrcNativeTarget::initialize();

    auto JTMB = JITTargetMachineBuilder::detectHost();
    if (!JTMB) {
      consumeError(JTMB.takeError());
      GTEST_SKIP();
    }

    // Redirectable symbols are not supported on these targets.
    TT = JTMB->getTargetTriple();
    if (TT.isOSBinFormatCOFF() || TT.isSystemZ() || TT.isPPC() ||
        TT.isRISCV() || TT.isARM() || TT.isArm64e() ||
        (TT.isX86() && TT.isArch32Bit()))
      GTEST_SKIP();

    auto EPC = SelfExecutorProcessControl::Create();
    if (!EPC) {
      consumeError(EPC.takeError());
      GTEST_SKIP();
    }

    auto DL = JTMB->getDefaultDataLayoutForTarget();
    if (!DL) {
      consumeError(DL.takeError());
      GTEST_SKIP();
    }

    ES = std::make_unique<ExecutionSession>(std::move(*EPC));
    // Reoptimization failures are only reported to the session.
    ES->setErrorReporter(
        [](Error Err) { ADD_FAILURE() << toString(std::move(Err)); });
    JD = &ES->createBareJITDylib("main");
    this->DL = std::make_unique<DataLayout>(std::move(*DL));

    auto PageSize = sys::Process::getPageSize();
    if (!PageSize) {
      consumeError(PageSize.takeError());
      GTEST_SKIP();
    }
    ObjLinkingLayer = std::make_unique<ObjectLinkingLayer>(
        *ES, std::make_unique<jitlink::InProcessMemoryManager>(*PageSize));

    auto TM = JTMB->createTargetMachine();
    if (!TM) {
      consumeError(TM.takeError());
      GTEST_SKIP();
    }
    auto CompileFunction =
        std::make_unique<TMOwningSimpleCompiler>(std::move(*TM));
    CompileLayer = std::make_unique<IRCompileLayer>(*ES, *ObjLinkingLayer,
                                                    std::move(CompileFunction));
  }

protected:
  Expected<int (*)(int)> compile(ThreadSafeModule TSM) {
    if (auto Err = CompileLayer->add(*JD, std::move(TSM)))
      return std::move(Err);
    return lookupSum();
  }

  Expected<int (*)(int)> lookupSum() { return lookupIntFunction("sum"); }

  Expected<int (*)(int)> lookupIntFunction(StringRef Name) {
    MangleAndInterner Mangle(*ES, *DL);
    auto Sym = ES->lookup({{JD, JITDylibLookupFlags::MatchExportedSymbolsOnly}},
                          Mangle(Name));
    if (!Sym)
      return Sym.takeError();
    return Sym->getAddress().toPtr<int (*)(int)>();
  }

  // Returns false if the target has no redirectable symbols.
  bool setUpReoptimizer(ProfileGuidedReoptimizer &PGO) {
    auto MA = ES->getExecutorProcessControl().createDefaultMemoryAccess();
    EXPECT_THAT_ERROR(MA.takeError(), Succeeded());
    auto RSM = JITLinkRedirectableSymbolManager::Create(*ObjLinkingLayer, **MA);
    if (!RSM) {
      consumeError(RSM.takeError());
      return false;
    }

    MemoryAccess = std::move(*MA);
    RedirectableSymbols = std::move(*RSM);
    ROLayer = std::make_unique<ReOptimizeLayer>(*ES, *DL, *CompileLayer,
                                                *RedirectableSymbols);
    EXPECT_THAT_ERROR(ROLayer->addOrcRTLiteSupport(*JD, *DL), Succeeded());
    EXPECT_THAT_ERROR(ROLayer->registerRuntimeFunctions(*JD), Succeeded());
    ROLayer->setAddProfilerFunc(PGO.addProfilerFunc());
    return true;
  }

  std::unique_ptr<ExecutionSession> ES;
  JITDylib *JD = nullptr;
  std::unique_ptr<DataLayout> DL;
  std::unique_ptr<ObjectLinkingLayer> ObjLinkingLayer;
  std::unique_ptr<IRCompileLayer> CompileLayer;
  Triple TT;
  std::unique_ptr<MemoryAccess> MemoryAccess;
  std::unique_ptr<RedirectableSymbolManager> RedirectableSymbols;
  std::unique_ptr<ReOptimizeLayer> ROLayer;
};

} // namespace

// Returns a module defining
//
//   int sum(int N) {
//     int S = 0;
//     for (int I = 0; I != N; ++I)
//       S += I & 1 ? 3 : 5;
//     return S;
//   }
static ThreadSafeModule makeSumModule(const DataLayout &DL) {
  auto Ctx = std::make_unique<LLVMContext>();
  auto M = std::make_unique<Module>("sum", *Ctx);
  M->setDataLayout(DL);

  auto *I32Ty = Type::getInt32Ty(*Ctx);
  auto *Sum = Function::Create(FunctionType::get(I32Ty, {I32Ty}, false),
                               GlobalValue::ExternalLinkage, "sum", M.get());

  auto *Entry = BasicBlock::Create(*Ctx, "entry", Sum);
  auto *Loop = BasicBlock::Create(*Ctx, "loop", Sum);
  auto *Body = BasicBlock::Create(*Ctx, "body", Sum);
  auto *Odd = BasicBlock::Create(*Ctx, "odd", Sum);
  auto *Even = BasicBlock::Create(*Ctx, "even", Sum);
  auto *Latch = BasicBlock::Create(*Ctx, "latch", Sum);
  auto *Exit = BasicBlock::Create(*Ctx, "exit", Sum);

  IRBuilder<> Builder(Entry);
  Builder.CreateBr(Loop);

  Builder.SetInsertPoint(Loop);
  auto *Zero = ConstantInt::get(I32Ty, 0);
  auto *I = Builder.CreatePHI(I32Ty, 2, "i");
  auto *S = Builder.CreatePHI(I32Ty, 2, "s");
  Builder.CreateCondBr(Builder.CreateICmpNE(I, Sum->getArg(0)), Body, Exit);

  Builder.SetInsertPoint(Body);
  auto *IsOdd = Builder.CreateICmpNE(Builder.CreateAnd(I, 1), Zero);
  Builder.CreateCondBr(IsOdd, Odd, Even);

  Builder.SetInsertPoint(Odd);
  auto *OddS = Builder.CreateAdd(S, ConstantInt::get(I32Ty, 3));
  Builder.CreateBr(Latch);

  Builder.SetInsertPoint(Even);
  auto *EvenS = Builder.CreateAdd(S, ConstantInt::get(I32Ty, 5));
  Builder.CreateBr(Latch);

  Builder.SetInsertPoint(Latch);
  auto *LatchedS = Builder.CreatePHI(I32Ty, 2, "s.latch");
  LatchedS->addIncoming(OddS, Odd);
  LatchedS->addIncoming(EvenS, Even);
  auto *Next = Builder.CreateAdd(I, ConstantInt::get(I32Ty, 1));
  Builder.CreateBr(Loop);

  Builder.SetInsertPoint(Exit);
  Builder.CreateRet(S);

  I->addIncoming(Zero, Entry);
  I->addIncoming(Next, Latch);
  S->addIncoming(Zero, Entry);
  S->addIncoming(LatchedS, Latch);

  return ThreadSafeModule(std::move(M), std::move(Ctx));
}

// Returns a module defining Name(N) = step(step(N)), where step is an
// internal function that adds Step.
static ThreadSafeModule makeCallerModule(const DataLayout &DL, StringRef Name,
                                         int Step) {
  auto Ctx = std::make_unique<LLVMContext>();
  auto M = std::make_unique<Module>(Name, *Ctx);
  M->setDataLayout(DL);

  auto *I32Ty = Type::getInt32Ty(*Ctx);
  auto *FTy = FunctionType::get(I32Ty, {I32Ty}, false);
  auto *StepFn =
      Function::Create(FTy, GlobalValue::InternalLinkage, "step", M.get());
  auto *Fn = Function::Create(FTy, GlobalValue::ExternalLinkage, Name, M.get());

  IRBuilder<> Builder(BasicBlock::Create(*Ctx, "entry", StepFn));
  Builder.CreateRet(
      Builder.CreateAdd(StepFn->getArg(0), ConstantInt::get(I32Ty, Step)));

  Builder.SetInsertPoint(BasicBlock::Create(*Ctx, "entry", Fn));
  auto *Once = Builder.CreateCall(FTy, StepFn, Fn->getArg(0));
  // Call step indirectly to get a value profiling call.
  auto *PtrTy = PointerType::getUnqual(*Ctx);
  auto *StepPtr = Builder.CreateAlloca(PtrTy);
  Builder.CreateStore(StepFn, StepPtr);
  auto *IndirectStep = Builder.CreateLoad(PtrTy, StepPtr);
  Builder.CreateRet(Builder.CreateCall(FTy, IndirectStep, Once));

  return ThreadSafeModule(std::move(M), std::move(Ctx));
}

static std::optional<uint64_t> getEntryCount(const ThreadSafeModule &TSM,
                                             StringRef Name) {
  std::optional<uint64_t> Count;
  TSM.withModuleDo(
      [&](Module &M) { Count = M.getFunction(Name)->getEntryCount(); });
  return Count;
}

// Returns the (true, false) branch weights of the conditional branches in F.
static std::vector<std::pair<uint64_t, uint64_t>>
getBranchWeights(const Function &F) {
  std::vector<std::pair<uint64_t, uint64_t>> Weights;
  for (auto &BB : F) {
    auto *Br = dyn_cast<CondBrInst>(BB.getTerminator());
    if (!Br)
      continue;
    auto *Prof =
        dyn_cast_or_null<MDTuple>(Br->getMetadata(LLVMContext::MD_prof));
    if (!Prof)
      continue;
    auto getCount = [Prof](unsigned I) {
      return cast<ConstantInt>(
                 cast<ConstantAsMetadata>(Prof->getOperand(I))->getValue())
          ->getZExtValue();
    };
    Weights.emplace_back(getCount(1), getCount(2));
  }
  return Weights;
}

// Returns the result of the function defined by makeSumModule.
static int sum(int N) {
  int S = 0;
  for (int I = 0; I != N; ++I)
    S += I & 1 ? 3 : 5;
  return S;
}

// Compiles the instrumented copy of M, calls sum(5) twice, removes it again,
// and returns a copy of M annotated with the collected profile.
static Expected<ThreadSafeModule>
profileAndAnnotate(ExecutionSession &ES, JITDylib &JD,
                   IRCompileLayer &CompileLayer, const ThreadSafeModule &M) {
  auto Instrumented = instrumentModule(ES, M);
  if (!Instrumented)
    return Instrumented.takeError();
  auto Data = std::move(Instrumented->ProfileData);

  auto RT = JD.createResourceTracker();
  if (auto Err = CompileLayer.add(RT, std::move(Instrumented->TSM)))
    return std::move(Err);

  MangleAndInterner Mangle(ES);
  auto Sum = ES.lookup({{&JD, JITDylibLookupFlags::MatchExportedSymbolsOnly}},
                       Mangle("sum"));
  if (!Sum)
    return Sum.takeError();
  auto SumFn = Sum->getAddress().toPtr<int (*)(int)>();
  if (SumFn(5) != sum(5) || SumFn(5) != sum(5))
    return make_error<StringError>("Instrumented sum returned a wrong result",
                                   inconvertibleErrorCode());

  auto Profile = collectProfile(ES, JD, Data);
  if (!Profile)
    return Profile.takeError();
  if (auto Err = RT->remove())
    return std::move(Err);

  return applyProfile(M, **Profile);
}

TEST_F(InProcessPGOTest, InstrumentedCopyHasVisibleProfileData) {
  auto TSM = makeSumModule(*DL);
  auto Instrumented = instrumentModule(*ES, TSM);
  EXPECT_THAT_ERROR(Instrumented.takeError(), Succeeded());

  TSM.withModuleDo([](Module &M) { EXPECT_TRUE(M.globals().empty()); });

  ASSERT_THAT(Instrumented->ProfileData, testing::SizeIs(1));
  EXPECT_EQ(Instrumented->ProfileData[0].FuncName, "sum");
  Instrumented->TSM.withModuleDo([&Instrumented](Module &M) {
    auto *Data = M.getNamedGlobal(Instrumented->ProfileData[0].SymbolName);
    ASSERT_NE(Data, nullptr);
    EXPECT_TRUE(Data->hasExternalLinkage());
    EXPECT_TRUE(Data->hasHiddenVisibility());
  });
}

TEST_F(InProcessPGOTest, ProfilesOfTwoModulesAreKeptApart) {
  // Both modules have an internal function named "step".
  auto A = makeCallerModule(*DL, "a", 3);
  auto B = makeCallerModule(*DL, "b", 5);
  auto InstrumentedA = instrumentModule(*ES, A);
  auto InstrumentedB = instrumentModule(*ES, B);
  ASSERT_THAT_ERROR(InstrumentedA.takeError(), Succeeded());
  ASSERT_THAT_ERROR(InstrumentedB.takeError(), Succeeded());

  auto RTA = JD->createResourceTracker();
  auto RTB = JD->createResourceTracker();
  ASSERT_THAT_ERROR(CompileLayer->add(RTA, std::move(InstrumentedA->TSM)),
                    Succeeded());
  ASSERT_THAT_ERROR(CompileLayer->add(RTB, std::move(InstrumentedB->TSM)),
                    Succeeded());

  auto lookup = [this](StringRef Name) { return lookupIntFunction(Name); };
  auto FnA = lookup("a");
  auto FnB = lookup("b");
  EXPECT_THAT_ERROR(FnA.takeError(), Succeeded());
  EXPECT_THAT_ERROR(FnB.takeError(), Succeeded());

  EXPECT_EQ((*FnA)(1), 7);
  EXPECT_EQ((*FnA)(1), 7);
  EXPECT_EQ((*FnB)(1), 11);

  auto ProfileA = collectProfile(*ES, *JD, InstrumentedA->ProfileData);
  auto ProfileB = collectProfile(*ES, *JD, InstrumentedB->ProfileData);
  ASSERT_THAT_ERROR(ProfileA.takeError(), Succeeded());
  ASSERT_THAT_ERROR(ProfileB.takeError(), Succeeded());

  auto AnnotatedA = applyProfile(A, **ProfileA);
  auto AnnotatedB = applyProfile(B, **ProfileB);
  ASSERT_THAT_ERROR(AnnotatedA.takeError(), Succeeded());
  ASSERT_THAT_ERROR(AnnotatedB.takeError(), Succeeded());

  // Each call of a module's function calls its step function twice.
  EXPECT_THAT(getEntryCount(*AnnotatedA, "a"), testing::Optional(2u));
  EXPECT_THAT(getEntryCount(*AnnotatedA, "step"), testing::Optional(4u));
  EXPECT_THAT(getEntryCount(*AnnotatedB, "b"), testing::Optional(1u));
  EXPECT_THAT(getEntryCount(*AnnotatedB, "step"), testing::Optional(2u));
}

TEST_F(InProcessPGOTest, CollectsProfileOfComdatFunction) {
  if (TT.isOSBinFormatMachO())
    GTEST_SKIP() << "Mach-O has no comdat groups";
  auto TSM = makeSumModule(*DL);
  TSM.withModuleDo([](Module &M) {
    auto &Sum = *M.getFunction("sum");
    Sum.setLinkage(GlobalValue::LinkOnceODRLinkage);
    Sum.setComdat(M.getOrInsertComdat("sum"));
  });
  auto Annotated = profileAndAnnotate(*ES, *JD, *CompileLayer, TSM);
  EXPECT_THAT_ERROR(Annotated.takeError(), Succeeded());

  Annotated->withModuleDo([](Module &M) {
    EXPECT_EQ(M.getFunction("sum")->getEntryCount(),
              std::optional<uint64_t>(2u));
  });
}

#if LLVM_ENABLE_THREADS
TEST_F(InProcessPGOTest, CountsCallsFromAllThreads) {
  auto TSM = makeSumModule(*DL);
  auto Instrumented = instrumentModule(*ES, TSM);
  ASSERT_THAT_ERROR(Instrumented.takeError(), Succeeded());

  auto RT = JD->createResourceTracker();
  ASSERT_THAT_ERROR(CompileLayer->add(RT, std::move(Instrumented->TSM)),
                    Succeeded());
  auto Sum = lookupSum();
  EXPECT_THAT_ERROR(Sum.takeError(), Succeeded());

  // Enough calls for threads to race on the counters.
  constexpr unsigned NumThreads = 8;
  constexpr unsigned CallsPerThread = 2500;
  std::vector<std::thread> Threads;
  for (unsigned I = 0; I != NumThreads; ++I)
    Threads.emplace_back([&] {
      for (unsigned J = 0; J != CallsPerThread; ++J)
        EXPECT_EQ((*Sum)(5), sum(5));
    });
  for (auto &T : Threads)
    T.join();

  auto Profile = collectProfile(*ES, *JD, Instrumented->ProfileData);
  ASSERT_THAT_ERROR(Profile.takeError(), Succeeded());
  auto Annotated = applyProfile(TSM, **Profile);
  ASSERT_THAT_ERROR(Annotated.takeError(), Succeeded());

  constexpr unsigned Calls = NumThreads * CallsPerThread;
  EXPECT_THAT(getEntryCount(*Annotated, "sum"),
              testing::Optional(uint64_t(Calls)));
  std::vector<std::pair<uint64_t, uint64_t>> Weights;
  Annotated->withModuleDo(
      [&](Module &M) { Weights = getBranchWeights(*M.getFunction("sum")); });
  EXPECT_THAT(Weights,
              testing::ElementsAre(
                  std::make_pair(uint64_t(5 * Calls), uint64_t(Calls)),
                  std::make_pair(uint64_t(2 * Calls), uint64_t(3 * Calls))));
}
#endif

TEST_F(InProcessPGOTest, CollectedProfileAnnotatesBranches) {
  auto TSM = makeSumModule(*DL);
  auto Annotated = profileAndAnnotate(*ES, *JD, *CompileLayer, TSM);
  EXPECT_THAT_ERROR(Annotated.takeError(), Succeeded());

  Annotated->withModuleDo([](Module &M) {
    auto *Sum = M.getFunction("sum");
    ASSERT_NE(Sum, nullptr);

    auto EntryCount = Sum->getEntryCount();
    ASSERT_TRUE(EntryCount);
    EXPECT_EQ(*EntryCount, 2u);

    // Two calls of sum(5): the loop is entered 10 times and left twice,
    // with the "odd" edge taken 4 times and the "even" edge 6 times.
    EXPECT_THAT(
        getBranchWeights(*Sum),
        testing::ElementsAre(std::make_pair(10u, 2u), std::make_pair(4u, 6u)));
  });
}

TEST_F(InProcessPGOTest, AnnotatedFunctionKeepsItsResult) {
  auto TSM = makeSumModule(*DL);
  auto Annotated = profileAndAnnotate(*ES, *JD, *CompileLayer, TSM);
  EXPECT_THAT_ERROR(Annotated.takeError(), Succeeded());

  auto Sum = compile(std::move(*Annotated));
  EXPECT_THAT_ERROR(Sum.takeError(), Succeeded());
  for (int N : {0, 1, 5, 7})
    EXPECT_EQ((*Sum)(N), sum(N));
}

TEST_F(InProcessPGOTest, ReoptimizerRedirectsAfterThreshold) {
  ProfileGuidedReoptimizer PGO;
  if (!setUpReoptimizer(PGO))
    GTEST_SKIP() << "Redirectable symbols are not supported on this target";

  auto Reoptimize = PGO.reoptimizeFunc();
  bool HasProfile = false;
  ROLayer->setReoptimizeFunc(
      [&](ReOptimizeLayer &Parent,
          ReOptimizeLayer::ReOptMaterializationUnitID MUID, unsigned CurVersion,
          ResourceTrackerSP FirstVersion, ThreadSafeModule &TSM) -> Error {
        if (auto Err = Reoptimize(Parent, MUID, CurVersion,
                                  std::move(FirstVersion), TSM))
          return Err;
        HasProfile = TSM.withModuleDo([](Module &M) {
          return M.getFunction("sum")->getEntryCount().has_value();
        });
        return Error::success();
      });

  auto TSM = makeSumModule(*DL);
  if (auto Err = ROLayer->add(*JD, std::move(TSM)))
    ADD_FAILURE() << toString(std::move(Err));

  auto Sum = lookupSum();
  EXPECT_THAT_ERROR(Sum.takeError(), Succeeded());

  for (unsigned I = 0; I != ReOptimizeLayer::CallCountThreshold; ++I)
    EXPECT_EQ((*Sum)(5), sum(5));
  EXPECT_EQ(PGO.getNumReoptimizations(), 0u);

  EXPECT_EQ((*Sum)(5), sum(5));
  EXPECT_EQ(PGO.getNumReoptimizations(), 1u);
  EXPECT_TRUE(HasProfile);

  // The request is a one-shot event per version.
  EXPECT_EQ((*Sum)(5), sum(5));
  EXPECT_EQ(PGO.getNumReoptimizations(), 1u);

  auto ReoptimizedSum = lookupSum();
  EXPECT_THAT_ERROR(ReoptimizedSum.takeError(), Succeeded());
  for (int N : {0, 1, 5, 7})
    EXPECT_EQ((*ReoptimizedSum)(N), sum(N));
}

TEST_F(InProcessPGOTest, ReoptimizerHandlesLocalFunctionsAliasesAndComdats) {
  ProfileGuidedReoptimizer PGO;
  if (!setUpReoptimizer(PGO))
    GTEST_SKIP() << "Redirectable symbols are not supported on this target";
  ROLayer->setReoptimizeFunc(PGO.reoptimizeFunc());

  auto TSM = makeCallerModule(*DL, "a", 3);
  TSM.withModuleDo([this](Module &M) {
    Function &Step = *M.getFunction("step");
    GlobalAlias::create(GlobalValue::ExternalLinkage, "step_alias", &Step);

    Function *Twice = Function::Create(
        Step.getFunctionType(), GlobalValue::LinkOnceODRLinkage, "twice", &M);
    // Mach-O has no comdat groups.
    if (!TT.isOSBinFormatMachO()) {
      Comdat &C = *M.getOrInsertComdat("twice");
      C.setSelectionKind(Comdat::Any);
      Twice->setComdat(&C);
    }
    IRBuilder<> Builder(BasicBlock::Create(M.getContext(), "entry", Twice));
    Builder.CreateRet(Builder.CreateAdd(Twice->getArg(0), Twice->getArg(0)));
  });
  if (auto Err = ROLayer->add(*JD, std::move(TSM)))
    ADD_FAILURE() << toString(std::move(Err));

  auto lookup = [this](StringRef Name) { return lookupIntFunction(Name); };
  auto A = lookup("a");
  auto StepAlias = lookup("step_alias");
  auto Twice = lookup("twice");
  EXPECT_THAT_ERROR(A.takeError(), Succeeded());
  EXPECT_THAT_ERROR(StepAlias.takeError(), Succeeded());
  EXPECT_THAT_ERROR(Twice.takeError(), Succeeded());

  // Enough calls to pass the threshold.
  for (unsigned I = 0; I != 2 * ReOptimizeLayer::CallCountThreshold; ++I) {
    EXPECT_EQ((*A)(1), 7);
    EXPECT_EQ((*StepAlias)(1), 4);
    EXPECT_EQ((*Twice)(21), 42);
  }
  EXPECT_EQ(PGO.getNumReoptimizations(), 1u);
}
