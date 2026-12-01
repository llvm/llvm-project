#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/Pass.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include "llvm/Analysis/InlineAdvisor.h"

using namespace llvm;

namespace {

InlineAdvisor *DefaultAdvisorFactory(Module &M, FunctionAnalysisManager &FAM,
                                     InlineParams Params, InlineContext IC) {
  return new DefaultInlineAdvisor(M, FAM, Params, IC);
}

class DynamicAdvisorPlugin : public PassPlugin {
public:
  DynamicAdvisorPlugin() : PassPlugin("DynamicDefaultAdvisor") {}

  void registerPassBuilderCallbacks(PassBuilder &PB) override {
    PB.registerAnalysisRegistrationCallback([](ModuleAnalysisManager &MAM) {
      PluginInlineAdvisorAnalysis PA(DefaultAdvisorFactory);
      MAM.registerPass([&] { return PA; });
    });
  }
};

} // namespace

llvm::PassPluginLibraryInfo getDefaultDynamicAdvisorPluginInfo() {
  return getPassPluginLibraryInfo<DynamicAdvisorPlugin>();
}

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return getDefaultDynamicAdvisorPluginInfo();
}
