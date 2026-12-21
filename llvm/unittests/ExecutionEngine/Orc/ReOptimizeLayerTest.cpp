#include "llvm/ExecutionEngine/Orc/ReOptimizeLayer.h"
#include "OrcTestCommon.h"
#include "llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/AbsoluteSymbols.h"
#include "llvm/ExecutionEngine/Orc/CompileUtils.h"
#include "llvm/ExecutionEngine/Orc/ExecutorProcessControl.h"
#include "llvm/ExecutionEngine/Orc/IRCompileLayer.h"
#include "llvm/ExecutionEngine/Orc/IRPartitionLayer.h"
#include "llvm/ExecutionEngine/Orc/IRTransformLayer.h"
#include "llvm/ExecutionEngine/Orc/JITLinkRedirectableSymbolManager.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/MapperJITLinkMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/Orc/ObjectTransformLayer.h"
#include "llvm/ExecutionEngine/Orc/SelfExecutorProcessControl.h"
#include "llvm/ExecutionEngine/Orc/Shared/ExecutorAddress.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::orc;
using namespace llvm::jitlink;

class ReOptimizeLayerTest : public testing::Test {
public:
  ~ReOptimizeLayerTest() override {
    if (ES)
      if (auto Err = ES->endSession())
        ES->reportError(std::move(Err));
  }

protected:
  void SetUp() override {

    OrcNativeTarget::initialize();

    auto JTMB = JITTargetMachineBuilder::detectHost();
    // Bail out if we can not detect the host.
    if (!JTMB) {
      consumeError(JTMB.takeError());
      GTEST_SKIP();
    }

    // COFF-ARM64 is not supported yet
    auto Triple = JTMB->getTargetTriple();
    if (Triple.isOSBinFormatCOFF())
      GTEST_SKIP();

    // SystemZ is not supported yet.
    if (Triple.isSystemZ())
      GTEST_SKIP();

    // 32-bit X86 is not supported yet.
    if (Triple.isX86() && Triple.isArch32Bit())
      GTEST_SKIP();

    if (Triple.isPPC())
      GTEST_SKIP();

    // RISC-V is not supported yet
    if (Triple.isRISCV())
      GTEST_SKIP();

    // ARM is not supported yet.
    if (Triple.isARM() || Triple.isArm64e())
      GTEST_SKIP();

    auto EPC = SelfExecutorProcessControl::Create();
    if (!EPC) {
      consumeError(EPC.takeError());
      GTEST_SKIP();
    }

    auto DLOrErr = JTMB->getDefaultDataLayoutForTarget();
    if (!DLOrErr) {
      consumeError(DLOrErr.takeError());
      GTEST_SKIP();
    }

    auto PageSize = sys::Process::getPageSize();
    if (!PageSize) {
      consumeError(PageSize.takeError());
      GTEST_SKIP();
    }

    ES = std::make_unique<ExecutionSession>(std::move(*EPC));
    JD = &ES->createBareJITDylib("main");

    ObjLinkingLayer = std::make_unique<ObjectLinkingLayer>(
        *ES, std::make_unique<MapperJITLinkMemoryManager>(
                 10 * 1024 * 1024,
                 std::make_unique<InProcessMemoryMapper>(*PageSize)));
    DL = std::make_unique<DataLayout>(std::move(*DLOrErr));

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

  Error addIRModule(ResourceTrackerSP RT, ThreadSafeModule TSM) {
    assert(TSM && "Can not add null module");

    TSM.withModuleDo([&](Module &M) { M.setDataLayout(*DL); });

    return ROLayer->add(std::move(RT), std::move(TSM));
  }

  // Creates a layer whose reoptimizer sets all return values to NewReturnCode.
  Error setUpReoptimization(int NewReturnCode) {
    auto MAOrErr = ES->getExecutorProcessControl().createDefaultMemoryAccess();
    if (!MAOrErr)
      return MAOrErr.takeError();
    MA = std::move(*MAOrErr);

    auto RMOrErr =
        JITLinkRedirectableSymbolManager::Create(*ObjLinkingLayer, *MA);
    if (!RMOrErr)
      return RMOrErr.takeError();
    RM = std::move(*RMOrErr);

    ROLayer = std::make_unique<ReOptimizeLayer>(*ES, *DL, *CompileLayer, *RM);
    if (auto Err = ROLayer->addOrcRTLiteSupport(*JD, *DL))
      return Err;

    ROLayer->setReoptimizeFunc(
        [NewReturnCode](ReOptimizeLayer &,
                        ReOptimizeLayer::ReOptMaterializationUnitID, unsigned,
                        ResourceTrackerSP, ThreadSafeModule &TSM) {
          TSM.withModuleDo([&](Module &M) {
            for (auto &F : M) {
              if (F.isDeclaration())
                continue;
              for (auto &B : F) {
                for (auto &I : B) {
                  if (auto *Ret = dyn_cast<ReturnInst>(&I)) {
                    Value *RetValue = ConstantInt::get(
                        M.getContext(), APInt(32, NewReturnCode));
                    Ret->setOperand(0, RetValue);
                  }
                }
              }
            }
          });
          return Error::success();
        });
    return ROLayer->registerRuntimeFunctions(*JD);
  }

  // Adds TSM to the layer under RT and checks that main returns ReturnCode
  // until it is reoptimized and NewReturnCode afterwards.
  void expectMainIsReoptimized(ResourceTrackerSP RT, ThreadSafeModule TSM,
                               int ReturnCode, int NewReturnCode) {
    MangleAndInterner Mangle(*ES, *DL);
    EXPECT_THAT_ERROR(addIRModule(std::move(RT), std::move(TSM)), Succeeded());

    auto Result = cantFail(ES->lookup({JD}, Mangle("main")));
    auto FuncPtr = Result.getAddress().toPtr<int (*)()>();
    for (size_t I = 0; I <= ReOptimizeLayer::CallCountThreshold; I++)
      EXPECT_EQ(FuncPtr(), ReturnCode);
    EXPECT_EQ(FuncPtr(), NewReturnCode);
  }

  JITDylib *JD{nullptr};
  std::unique_ptr<ExecutionSession> ES;
  std::unique_ptr<ObjectLinkingLayer> ObjLinkingLayer;
  std::unique_ptr<IRCompileLayer> CompileLayer;
  std::unique_ptr<MemoryAccess> MA;
  std::unique_ptr<RedirectableSymbolManager> RM;
  std::unique_ptr<ReOptimizeLayer> ROLayer;
  std::unique_ptr<DataLayout> DL;
};

static Function *createRetFunction(Module *M, StringRef Name,
                                   uint32_t ReturnCode) {
  Function *Result = Function::Create(
      FunctionType::get(Type::getInt32Ty(M->getContext()), {}, false),
      GlobalValue::ExternalLinkage, Name, M);

  BasicBlock *BB = BasicBlock::Create(M->getContext(), Name, Result);
  IRBuilder<> Builder(*M);
  Builder.SetInsertPoint(BB);

  Value *RetValue = ConstantInt::get(M->getContext(), APInt(32, ReturnCode));
  Builder.CreateRet(RetValue);
  return Result;
}

TEST_F(ReOptimizeLayerTest, BasicReOptimization) {
  ASSERT_THAT_ERROR(setUpReoptimization(53), Succeeded());

  auto Ctx = std::make_unique<LLVMContext>();
  auto M = std::make_unique<Module>("<main>", *Ctx);
  M->setTargetTriple(Triple(sys::getProcessTriple()));

  (void)createRetFunction(M.get(), "main", 42);

  expectMainIsReoptimized(JD->getDefaultResourceTracker(),
                          ThreadSafeModule(std::move(M), std::move(Ctx)), 42,
                          53);
}

TEST_F(ReOptimizeLayerTest, ReOptimizedModuleFailsToLink) {
  ASSERT_THAT_ERROR(setUpReoptimization(53), Succeeded());

  // The new version calls a function that does not exist. The failure is
  // only reported to the session.
  ROLayer->setReoptimizeFunc(
      [](ReOptimizeLayer &, ReOptimizeLayer::ReOptMaterializationUnitID,
         unsigned, ResourceTrackerSP, ThreadSafeModule &TSM) {
        TSM.withModuleDo([](Module &M) {
          auto *Missing = Function::Create(
              FunctionType::get(Type::getVoidTy(M.getContext()), false),
              GlobalValue::ExternalLinkage, "no_such_function", &M);
          IRBuilder<> Builder(
              &*M.getFunction("main")->getEntryBlock().getFirstInsertionPt());
          Builder.CreateCall(Missing);
        });
        return Error::success();
      });
  unsigned NumErrors = 0;
  ES->setErrorReporter([&](Error Err) {
    ++NumErrors;
    consumeError(std::move(Err));
  });

  auto Ctx = std::make_unique<LLVMContext>();
  auto M = std::make_unique<Module>("<main>", *Ctx);
  M->setTargetTriple(Triple(sys::getProcessTriple()));
  (void)createRetFunction(M.get(), "main", 42);

  MangleAndInterner Mangle(*ES, *DL);
  EXPECT_THAT_ERROR(addIRModule(JD->getDefaultResourceTracker(),
                                ThreadSafeModule(std::move(M), std::move(Ctx))),
                    Succeeded());
  auto Result = cantFail(ES->lookup({JD}, Mangle("main")));
  auto FuncPtr = Result.getAddress().toPtr<int (*)()>();
  for (size_t I = 0; I <= ReOptimizeLayer::CallCountThreshold; ++I)
    EXPECT_EQ(FuncPtr(), 42);

  // main must still run its first version.
  EXPECT_EQ(NumErrors, 2u);
  EXPECT_EQ(FuncPtr(), 42);
}

TEST_F(ReOptimizeLayerTest, ReOptimizeModuleWithLocalFunction) {
  ASSERT_THAT_ERROR(setUpReoptimization(53), Succeeded());

  auto Ctx = std::make_unique<LLVMContext>();
  auto M = std::make_unique<Module>("<main>", *Ctx);
  M->setTargetTriple(Triple(sys::getProcessTriple()));

  (void)createRetFunction(M.get(), "main", 42);
  // main does not call the local function, so that each call counts once.
  Function *Helper = createRetFunction(M.get(), "helper", 42);
  Helper->setLinkage(GlobalValue::InternalLinkage);

  expectMainIsReoptimized(JD->getDefaultResourceTracker(),
                          ThreadSafeModule(std::move(M), std::move(Ctx)), 42,
                          53);
}

TEST_F(ReOptimizeLayerTest, ReOptimizeModuleWithAlias) {
  ASSERT_THAT_ERROR(setUpReoptimization(53), Succeeded());

  auto Ctx = std::make_unique<LLVMContext>();
  auto M = std::make_unique<Module>("<main>", *Ctx);
  M->setTargetTriple(Triple(sys::getProcessTriple()));

  Function *Body = createRetFunction(M.get(), "main.body", 42);
  Body->setLinkage(GlobalValue::InternalLinkage);
  GlobalAlias::create(GlobalValue::ExternalLinkage, "main", Body);

  expectMainIsReoptimized(JD->getDefaultResourceTracker(),
                          ThreadSafeModule(std::move(M), std::move(Ctx)), 42,
                          53);
}

TEST_F(ReOptimizeLayerTest, ReOptimizeModuleAddedAfterRemovingOne) {
  ASSERT_THAT_ERROR(setUpReoptimization(53), Succeeded());

  // The versions of the first module must be removed with it, or the second
  // one can not be added.
  for (unsigned I = 0; I != 2; ++I) {
    auto Ctx = std::make_unique<LLVMContext>();
    auto M = std::make_unique<Module>("<main>", *Ctx);
    M->setTargetTriple(Triple(sys::getProcessTriple()));

    (void)createRetFunction(M.get(), "main", 42);

    auto RT = JD->createResourceTracker();
    expectMainIsReoptimized(RT, ThreadSafeModule(std::move(M), std::move(Ctx)),
                            42, 53);

    ASSERT_THAT_ERROR(RT->remove(), Succeeded());
  }
}
