//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/InProcessPGO.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/ProfileData/InstrProf.h"
#include "llvm/ProfileData/InstrProfWriter.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Transforms/Instrumentation/InstrProfiling.h"
#include "llvm/Transforms/Instrumentation/PGOInstrumentation.h"
#include <atomic>
#include <cstdint>

using namespace llvm;
using namespace llvm::orc;

namespace {

// Profile data as laid out by InstrProfilingLoweringPass.
struct InstrProfData {
  using IntPtrT = intptr_t;

#define INSTR_PROF_DATA(Type, LLVMType, Name, Initializer) Type Name;
#include "llvm/ProfileData/InstrProfData.inc"
};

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

size_t ProfileGuidedReoptimizer::getNumReoptimizations() {
  std::lock_guard<std::mutex> Lock(Mutex);
  return NumReoptimizations;
}

ReOptimizeLayer::AddProfilerFunc ProfileGuidedReoptimizer::addProfilerFunc() {
  return [this](ReOptimizeLayer &Parent,
                ReOptimizeLayer::ReOptMaterializationUnitID MUID,
                unsigned CurVersion, ThreadSafeModule &TSM) -> Error {
    std::vector<ProfileData> Data;
    auto &ES = Parent.getExecutionSession();
    if (auto Err = TSM.withModuleDo([&Data, &ES](Module &M) -> Error {
          Data = instrumentModule(ES, M);
          return Error::success();
        }))
      return Err;

    // Insert the call counter after the instrumentation, whose counters
    // depend on the shape of the control flow graph.
    if (auto Err = ReOptimizeLayer::reoptimizeIfCallFrequent(Parent, MUID,
                                                             CurVersion, TSM))
      return Err;

    std::lock_guard<std::mutex> Lock(Mutex);
    this->UnitProfileData[MUID] = std::move(Data);
    return Error::success();
  };
}

ReOptimizeLayer::ReOptimizeFunc ProfileGuidedReoptimizer::reoptimizeFunc() {
  return [this](ReOptimizeLayer &Parent,
                ReOptimizeLayer::ReOptMaterializationUnitID MUID,
                unsigned CurVersion, ResourceTrackerSP FirstVersion,
                ThreadSafeModule &TSM) -> Error {
    std::vector<ProfileData> Data;
    {
      std::lock_guard<std::mutex> Lock(Mutex);
      auto I = UnitProfileData.find(MUID);
      if (I == UnitProfileData.end())
        return make_error<StringError>(
            "No instrumented version for reoptimization unit " +
                Twine(MUID).str(),
            inconvertibleErrorCode());
      Data = std::move(I->second);
      UnitProfileData.erase(I);
    }

    auto Profile = collectProfile(Parent.getExecutionSession(),
                                  FirstVersion->getJITDylib(), Data);
    if (!Profile)
      return Profile.takeError();

    if (auto Err = TSM.withModuleDo([&](Module &M) -> Error {
          if (auto Err = applyProfile(M, **Profile))
            return Err;
          runPipeline(M, [](PassBuilder &PB) {
            return PB.buildPerModuleDefaultPipeline(OptimizationLevel::O2);
          });
          return Error::success();
        }))
      return Err;

    std::lock_guard<std::mutex> Lock(Mutex);
    FirstVersions.push_back(std::move(FirstVersion));
    ++NumReoptimizations;
    return Error::success();
  };
}

} // end namespace orc
} // end namespace llvm
