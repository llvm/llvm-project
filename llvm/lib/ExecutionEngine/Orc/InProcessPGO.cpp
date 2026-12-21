//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/InProcessPGO.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/ProfileData/InstrProf.h"
#include "llvm/ProfileData/InstrProfWriter.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Transforms/Instrumentation/InstrProfiling.h"
#include "llvm/Transforms/Instrumentation/PGOInstrumentation.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>

using namespace llvm;
using namespace llvm::orc;

namespace {

// Profile data as laid out by InstrProfilingLoweringPass.
struct InstrProfData {
  using IntPtrT = intptr_t;

#define INSTR_PROF_DATA(Type, LLVMType, Name, Initializer) Type Name;
#include "llvm/ProfileData/InstrProfData.inc"
};

// Set while a first version waits to be removed. JIT'd code tests it.
std::atomic<uint8_t> ReleasePending{0};

} // namespace

static void runPipeline(Module &M,
                        function_ref<ModulePassManager(PassBuilder &)> Build) {
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;

  PassBuilder PB(M.getContext());
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

  Build(PB).run(M, MAM);
}

// Define no-op value profiling callbacks so that the module does not need
// the profile runtime.
static void defineNoOp(Function &F) {
  if (!F.isDeclaration())
    return;
  F.setLinkage(GlobalValue::InternalLinkage);
  IRBuilder<> Builder(BasicBlock::Create(F.getContext(), "entry", &F));
  Builder.CreateRetVoid();
}

static unsigned getNextProfileDataId() {
  static std::atomic<unsigned> NextId{0};
  return NextId.fetch_add(1, std::memory_order_relaxed) + 1;
}

// Give the profile data external, hidden symbols with names unique to the
// module, so that it can be looked up and does not clash across modules.
static std::vector<ProfileData> makeProfileDataVisible(Module &M, unsigned Id) {
  StringRef DataPrefix = getInstrProfDataVarPrefix();
  std::vector<ProfileData> Data;

  for (auto &F : M) {
    if (F.isDeclaration())
      continue;
    std::string FuncName = getIRPGOObjectName(F);
    // The name of the data is the PGO name of the function, with characters
    // that the assembler may not accept replaced.
    std::string DataName =
        (DataPrefix + StringRef(getPGOFuncNameVarName(FuncName, F.getLinkage()))
                          .drop_front(getInstrProfNameVarPrefix().size()))
            .str();
    auto *GV = M.getNamedGlobal(DataName);
    if (!GV) {
      // For a function in a comdat group, the name ends in the function hash.
      std::string Prefix = DataName + ".";
      for (auto &Other : M.globals())
        if (Other.getName().starts_with(Prefix)) {
          GV = &Other;
          break;
        }
    }
    if (!GV)
      continue;

    GV->setName(DataPrefix + Twine(Id) + "." + Twine(Data.size()));
    GV->setLinkage(GlobalValue::ExternalLinkage);
    GV->setVisibility(GlobalValue::HiddenVisibility);
    Data.push_back({std::move(FuncName), GV->getName().str()});
  }
  return Data;
}

static StringRef getProfileFileName() { return "<orc-pgo-profile>"; }

static void eraseModuleFlag(Module &M, StringRef Name) {
  auto *Flags = M.getModuleFlagsMetadata();
  if (!Flags)
    return;

  SmallVector<MDNode *, 8> Kept;
  for (MDNode *Flag : Flags->operands())
    if (cast<MDString>(Flag->getOperand(1))->getString() != Name)
      Kept.push_back(Flag);

  Flags->clearOperands();
  for (MDNode *Flag : Kept)
    Flags->addOperand(Flag);
}

// Returns true if no thread can enter the functions of M after they were
// replaced, and every thread leaves them before their count drops to zero.
static bool isFirstVersionReleasable(const Module &M) {
  auto isDirectCall = [](const Use &U) {
    auto *CB = dyn_cast<CallBase>(U.getUser());
    return CB && CB->getCalledOperand() == U.get();
  };

  for (auto &F : M) {
    if (F.isDeclaration())
      continue;
    for (auto &U : F.uses())
      if (!isDirectCall(U))
        return false;
  }
  for (auto &A : M.aliases())
    for (auto &U : A.uses())
      if (!isDirectCall(U))
        return false;

  // A musttail call drops the count of the caller before the called function
  // of the module takes it over.
  for (auto &F : M)
    for (auto &BB : F)
      for (auto &I : BB)
        if (auto *CB = dyn_cast<CallBase>(&I))
          if (CB->isMustTailCall()) {
            auto *Callee = dyn_cast<Function>(CB->getCalledOperand());
            if (!Callee || !Callee->isDeclaration())
              return false;
          }
  return true;
}

// Counts the calls that are running the functions of M in Counter.
static void insertActiveCounter(Module &M, GlobalVariable &Counter) {
  auto *One = ConstantInt::get(Counter.getValueType(), 1);
  auto *MinusOne = ConstantInt::get(cast<IntegerType>(Counter.getValueType()),
                                    -1, /*IsSigned=*/true);
  auto insertRMW = [&Counter](Instruction &I, Constant *Val) {
    IRBuilder<> Builder(&I);
    Builder.CreateAtomicRMW(AtomicRMWInst::Add, &Counter, Val, MaybeAlign(),
                            AtomicOrdering::Monotonic);
  };

  for (auto &F : M) {
    if (F.isDeclaration())
      continue;
    insertRMW(*F.getEntryBlock().getFirstInsertionPt(), One);
    for (auto &BB : F)
      for (auto &I : make_early_inc_range(BB)) {
        auto *CB = dyn_cast<CallBase>(&I);
        if (isa<ReturnInst>(I) || isa<ResumeInst>(I) ||
            (CB && CB->isMustTailCall()))
          insertRMW(I, MinusOne);
      }
  }
}

// Makes F remove the first versions that no thread runs anymore.
static void insertReleaseCheck(Function &F, const std::atomic<uint8_t> &Flag,
                               void (*Release)()) {
  auto &Ctx = F.getContext();
  auto *IntPtrTy = F.getDataLayout().getIntPtrType(Ctx);
  auto *IP = &*F.getEntryBlock().getFirstInsertionPt();
  IRBuilder<> Builder(IP);

  auto *FlagAddr = Builder.CreateIntToPtr(
      ConstantInt::get(IntPtrTy, reinterpret_cast<uintptr_t>(&Flag)),
      Builder.getPtrTy());
  auto *Pending = Builder.CreateLoad(Type::getInt8Ty(Ctx), FlagAddr);
  Pending->setAtomic(AtomicOrdering::Acquire);
  Pending->setVolatile(true);
  auto *IsPending =
      Builder.CreateICmpNE(Pending, ConstantInt::get(Type::getInt8Ty(Ctx), 0));

  auto *ThenTerm = SplitBlockAndInsertIfThen(IsPending, IP, false);
  IRBuilder<> Then(ThenTerm);
  Then.CreateCall(
      FunctionType::get(Type::getVoidTy(Ctx), false),
      Builder.CreateIntToPtr(
          ConstantInt::get(IntPtrTy, reinterpret_cast<uintptr_t>(Release)),
          Builder.getPtrTy()));
}

static void insertReleaseChecks(Module &M, const std::atomic<uint8_t> &Flag,
                                void (*Release)()) {
  SmallPtrSet<Function *, 8> Entries;
  auto isVisible = [](const GlobalValue &GV) { return !GV.hasLocalLinkage(); };

  // Only the functions that can be called from outside need the check.
  for (auto &F : M)
    if (!F.isDeclaration() && isVisible(F))
      Entries.insert(&F);
  for (auto &A : M.aliases())
    if (isVisible(A))
      if (auto *F = dyn_cast_or_null<Function>(A.getAliaseeObject()))
        if (!F->isDeclaration())
          Entries.insert(F);

  for (auto *F : Entries)
    insertReleaseCheck(*F, Flag, Release);
}

namespace llvm {
namespace orc {

std::vector<ProfileData> instrumentModule(ExecutionSession &ES, Module &M) {
  // The lowering pass chooses sections and comdat groups by target.
  if (M.getTargetTriple().empty())
    M.setTargetTriple(ES.getTargetTriple());

  runPipeline(M, [](PassBuilder &) {
    ModulePassManager MPM;
    MPM.addPass(PGOInstrumentationGen());
    InstrProfOptions Options;
    Options.Atomic = true;
    MPM.addPass(InstrProfilingLoweringPass(Options));
    return MPM;
  });

  // Comdat groups are of no use in the JIT, and Mach-O has none.
  for (auto &GV : M.globals())
    if (GV.getName().starts_with("__prof") ||
        GV.getName().starts_with("__llvm_pr"))
      GV.setComdat(nullptr);

  for (auto *Name :
       {"__llvm_profile_instrument_target", "__llvm_profile_instrument_memop"})
    if (auto *F = M.getFunction(Name))
      defineNoOp(*F);

  // Keep the version local, as several instrumented modules define it.
  if (auto *GV = M.getGlobalVariable("__llvm_profile_raw_version"))
    GV->setLinkage(GlobalValue::InternalLinkage);

  // The runtime hook is only used to pull the profile runtime into the link.
  if (auto *GV = M.getGlobalVariable(getInstrProfRuntimeHookVarName(), true))
    if (GV->isDeclaration()) {
      GV->setLinkage(GlobalValue::InternalLinkage);
      GV->setInitializer(ConstantInt::get(GV->getValueType(), 0));
    }

  return makeProfileDataVisible(M, getNextProfileDataId());
}

Expected<InstrumentedModule> instrumentModule(ExecutionSession &ES,
                                              const ThreadSafeModule &TSM) {
  auto Copy = cloneToNewContext(TSM);
  std::vector<ProfileData> Data;
  Error Err = Copy.withModuleDo([&](Module &M) {
    Data = instrumentModule(ES, M);
    return Error::success();
  });
  if (Err)
    return std::move(Err);
  return InstrumentedModule{std::move(Copy), std::move(Data)};
}

Expected<std::unique_ptr<MemoryBuffer>>
collectProfile(ExecutionSession &ES, JITDylib &JD, ArrayRef<ProfileData> Data) {
  InstrProfWriter Writer;
  // addRecord does not set the kind of the profile, which its reader needs.
  cantFail(Writer.mergeProfileKind(InstrProfKind::IRInstrumentation));

  JITDylibSearchOrder SearchOrder{{&JD, JITDylibLookupFlags::MatchAllSymbols}};
  MangleAndInterner Mangle(ES);

  for (const auto &D : Data) {
    auto DataSym =
        ES.lookup(SearchOrder, Mangle(D.SymbolName), SymbolState::Ready);
    if (!DataSym)
      return DataSym.takeError();

    const auto &ProfData =
        *DataSym->getAddress().toPtr<const InstrProfData *>();
    // The counter pointer is stored as an offset from the profile data.
    ArrayRef<uint64_t> Counters(
        reinterpret_cast<const uint64_t *>(
            reinterpret_cast<const char *>(&ProfData) + ProfData.CounterPtr),
        ProfData.NumCounters);

    NamedInstrProfRecord Record(D.FuncName, ProfData.FuncHash, Counters.vec());
    Writer.addRecord(std::move(Record), 1,
                     [](Error E) { consumeError(std::move(E)); });
  }

  return Writer.writeBuffer();
}

Error applyProfile(Module &M, const MemoryBuffer &Profile) {
  auto FS = makeIntrusiveRefCnt<vfs::InMemoryFileSystem>();
  auto Buffer = MemoryBuffer::getMemBuffer(Profile.getBuffer(),
                                           /*BufferName=*/"",
                                           /*RequiresNullTerminator=*/false);
  if (!FS->addFile(getProfileFileName(), 0, std::move(Buffer)))
    return make_error<StringError>("Could not add the profile to the "
                                   "in-memory file system",
                                   inconvertibleErrorCode());

  runPipeline(M, [&](PassBuilder &) {
    ModulePassManager MPM;
    MPM.addPass(PGOInstrumentationUse(getProfileFileName().str(),
                                      /*RemappingFilename=*/"", /*IsCS=*/false,
                                      FS));
    return MPM;
  });

  return Error::success();
}

Expected<ThreadSafeModule> applyProfile(const ThreadSafeModule &TSM,
                                        const MemoryBuffer &Profile) {
  auto Copy = cloneToNewContext(TSM);
  if (auto Err = Copy.withModuleDo(
          [&](Module &M) { return applyProfile(M, Profile); }))
    return std::move(Err);
  return Copy;
}

// The state is shared between the reoptimizer and its hooks.
struct ProfileGuidedReoptimizer::State {
  // A first version that is removed once no thread runs it anymore.
  struct RetiredUnit {
    ResourceTrackerSP Tracker;
    ExecutorAddr ActiveCounter;
    ReOptimizeLayer::ReOptMaterializationUnitID ID;
    unsigned NewVersion;
  };

  struct Unit {
    std::vector<ProfileData> ProfileData;
    // Names of the globals that the unit defines for the JITDylib.
    std::vector<std::string> SymbolNames;
    // Empty if the first version has to be kept.
    std::string ActiveCounterName;
  };

  static std::shared_ptr<State> create() {
    auto S = std::make_shared<State>();
    std::lock_guard<std::mutex> Lock(statesMutex());
    states().insert(S.get());
    return S;
  }

  static DenseSet<State *> &states() {
    static DenseSet<State *> S;
    return S;
  }
  static std::mutex &statesMutex() {
    static std::mutex M;
    return M;
  }

  // Removes the first versions that no thread runs anymore. Called by JIT'd
  // code.
  static void releaseQuiescent() {
    std::lock_guard<std::mutex> StatesLock(statesMutex());
    bool Pending = false;
    for (auto *S : states())
      Pending |= S->release();
    ReleasePending.store(Pending, std::memory_order_release);
  }

  // Removes the first versions that no thread runs anymore. Returns true
  // while first versions still wait to be removed.
  bool release() {
    std::lock_guard<std::mutex> Lock(Mutex);
    bool Pending = false;
    auto It = std::remove_if(
        RetiredUnits.begin(), RetiredUnits.end(), [&](RetiredUnit &U) {
          // The new version did not replace the first one.
          if (!Layer->isCurrentVersion(U.ID, U.NewVersion))
            return false;
          if (U.ActiveCounter.toPtr<std::atomic<int32_t> *>()->load() != 0) {
            Pending = true;
            return false;
          }
          if (auto Err = U.Tracker->remove())
            ES->reportError(std::move(Err));
          return true;
        });
    RetiredUnits.erase(It, RetiredUnits.end());
    return Pending;
  }

  // Forgets the first versions of units that were removed, and returns the
  // first versions that are still kept.
  size_t countFirstVersions() {
    auto IsDefunct = [](const ResourceTrackerSP &RT) {
      return RT->isDefunct();
    };
    KeptFirstVersions.erase(std::remove_if(KeptFirstVersions.begin(),
                                           KeptFirstVersions.end(), IsDefunct),
                            KeptFirstVersions.end());
    auto It = std::remove_if(
        RetiredUnits.begin(), RetiredUnits.end(),
        [&](const RetiredUnit &U) { return IsDefunct(U.Tracker); });
    RetiredUnits.erase(It, RetiredUnits.end());
    return KeptFirstVersions.size() + RetiredUnits.size();
  }

  ~State() {
    std::lock_guard<std::mutex> StatesLock(statesMutex());
    states().erase(this);
  }

  // First versions that have to be kept, as a call to them may still
  // arrive.
  std::vector<ResourceTrackerSP> KeptFirstVersions;

  // Both are set by the hooks and live as long as they do.
  ExecutionSession *ES = nullptr;
  ReOptimizeLayer *Layer = nullptr;
  std::mutex Mutex;
  size_t NumReoptimizations = 0;
  DenseMap<ReOptimizeLayer::ReOptMaterializationUnitID, Unit> Units;
  std::vector<RetiredUnit> RetiredUnits;
};

ProfileGuidedReoptimizer::ProfileGuidedReoptimizer() : S(State::create()) {}

ProfileGuidedReoptimizer::~ProfileGuidedReoptimizer() = default;

size_t ProfileGuidedReoptimizer::getNumReoptimizations() {
  auto S = this->S.lock();
  if (!S)
    return 0;
  std::lock_guard<std::mutex> Lock(S->Mutex);
  return S->NumReoptimizations;
}

size_t ProfileGuidedReoptimizer::getNumFirstVersions() {
  auto S = this->S.lock();
  if (!S)
    return 0;
  std::lock_guard<std::mutex> Lock(S->Mutex);
  return S->countFirstVersions();
}

ReOptimizeLayer::AddProfilerFunc ProfileGuidedReoptimizer::addProfilerFunc() {
  auto S = this->S.lock();
  if (!S)
    this->S = S = State::create();
  return [S = std::move(S)](ReOptimizeLayer &Parent,
                            ReOptimizeLayer::ReOptMaterializationUnitID MUID,
                            unsigned CurVersion,
                            ThreadSafeModule &TSM) -> Error {
    auto &ES = Parent.getExecutionSession();
    State::Unit Unit;
    if (auto Err = TSM.withModuleDo([&](Module &M) -> Error {
          bool CanRelease = isFirstVersionReleasable(M);
          for (auto &GV : M.global_values())
            if (ReOptimizeLayer::isUnitSymbol(GV))
              Unit.SymbolNames.emplace_back(GV.getName());
          Unit.ProfileData = instrumentModule(ES, M);
          if (CanRelease) {
            Unit.ActiveCounterName =
                ("__orc_active_" + Twine(getNextProfileDataId())).str();
            auto &Counter = *new GlobalVariable(
                M, Type::getInt32Ty(M.getContext()), false,
                GlobalValue::ExternalLinkage,
                ConstantInt::get(Type::getInt32Ty(M.getContext()), 0),
                Unit.ActiveCounterName);
            Counter.setVisibility(GlobalValue::HiddenVisibility);
            insertActiveCounter(M, Counter);
          }
          return Error::success();
        }))
      return Err;

    // Insert the call counter after the instrumentation, whose counters
    // depend on the shape of the control flow graph.
    if (auto Err = ReOptimizeLayer::reoptimizeIfCallFrequent(Parent, MUID,
                                                             CurVersion, TSM))
      return Err;

    std::lock_guard<std::mutex> Lock(S->Mutex);
    S->Units[MUID] = std::move(Unit);
    return Error::success();
  };
}

ReOptimizeLayer::ReOptimizeFunc ProfileGuidedReoptimizer::reoptimizeFunc() {
  auto S = this->S.lock();
  if (!S)
    this->S = S = State::create();
  return [S = std::move(S)](ReOptimizeLayer &Parent,
                            ReOptimizeLayer::ReOptMaterializationUnitID MUID,
                            unsigned CurVersion, ResourceTrackerSP FirstVersion,
                            ThreadSafeModule &TSM) -> Error {
    auto &ES = Parent.getExecutionSession();
    {
      std::lock_guard<std::mutex> Lock(S->Mutex);
      S->ES = &ES;
      S->Layer = &Parent;
    }
    State::releaseQuiescent();

    State::Unit Unit;
    {
      std::lock_guard<std::mutex> Lock(S->Mutex);
      auto I = S->Units.find(MUID);
      if (I == S->Units.end())
        return make_error<StringError>(
            "No instrumented version for reoptimization unit " +
                Twine(MUID).str(),
            inconvertibleErrorCode());
      Unit = std::move(I->second);
      S->Units.erase(I);
    }

    auto Profile =
        collectProfile(ES, FirstVersion->getJITDylib(), Unit.ProfileData);
    if (!Profile)
      return Profile.takeError();

    ExecutorAddr ActiveCounter;
    if (!Unit.ActiveCounterName.empty()) {
      MangleAndInterner Mangle(ES);
      auto Counter =
          ES.lookup({{&FirstVersion->getJITDylib(),
                      JITDylibLookupFlags::MatchAllSymbols}},
                    Mangle(Unit.ActiveCounterName), SymbolState::Ready);
      if (!Counter)
        return Counter.takeError();
      ActiveCounter = Counter->getAddress();
    }

    bool Releasable = !Unit.ActiveCounterName.empty();
    if (auto Err = TSM.withModuleDo([&](Module &M) -> Error {
          if (auto Err = applyProfile(M, **Profile))
            return Err;
          runPipeline(M, [](PassBuilder &PB) {
            return PB.buildPerModuleDefaultPipeline(OptimizationLevel::O2);
          });
          // The pipeline adds a call graph profile, which JITLink can not
          // link.
          eraseModuleFlag(M, "CG Profile");
          // A symbol that the new version does not define keeps resolving to
          // the first version.
          Releasable &= all_of(Unit.SymbolNames, [&](const std::string &N) {
            auto *GV = M.getNamedValue(N);
            return GV && !GV->isDeclaration();
          });
          if (Releasable)
            insertReleaseChecks(M, ReleasePending, State::releaseQuiescent);
          return Error::success();
        }))
      return Err;

    {
      std::lock_guard<std::mutex> Lock(S->Mutex);
      ++S->NumReoptimizations;
      if (!Releasable) {
        S->KeptFirstVersions.push_back(std::move(FirstVersion));
        return Error::success();
      }
      S->RetiredUnits.push_back(
          {std::move(FirstVersion), ActiveCounter, MUID, CurVersion});
    }
    ReleasePending.store(1, std::memory_order_release);
    return Error::success();
  };
}

} // end namespace orc
} // end namespace llvm
