#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/Pass.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include "llvm/Analysis/InlineOrder.h"

using namespace llvm;

namespace {

class NoFooInlineOrder : public InlineOrder {
public:
  NoFooInlineOrder(FunctionAnalysisManager &FAM, const InlineParams &Params,
                   ModuleAnalysisManager &MAM, Module &M) {
    DefaultInlineOrder = getDefaultInlineOrder(FAM, Params, MAM, M);
  }
  size_t size() override { return DefaultInlineOrder->size(); }
  void push(CallBase *Elt) override {
    // We ignore callees named "foo"
    if (Elt->getCalledFunction()->getName() == "foo") {
      DefaultInlineOrder->push(Elt);
    }
  }
  CallBase *pop() override { return DefaultInlineOrder->pop(); }
  void erase_if(function_ref<bool(CallBase *)> Pred) override {
    DefaultInlineOrder->erase_if(Pred);
  }

private:
  std::unique_ptr<InlineOrder> DefaultInlineOrder;
};

std::unique_ptr<InlineOrder>
NoFooInlineOrderFactory(FunctionAnalysisManager &FAM,
                        const InlineParams &Params, ModuleAnalysisManager &MAM,
                        Module &M) {
  return std::make_unique<NoFooInlineOrder>(FAM, Params, MAM, M);
}

class DynamicDefaultInlineOrderPlugin : public PassPlugin {
public:
  DynamicDefaultInlineOrderPlugin() : PassPlugin("DynamicDefaultInlineOrder") {}

  void registerPassBuilderCallbacks(PassBuilder &PB) override {
    // We use the PassBuilder's callback mechanism to register our Analysis:
    // this will register our PluginInlineOrderAnalysis instance with the
    // ModuleAnalysisManager
    PB.registerAnalysisRegistrationCallback([](ModuleAnalysisManager &MAM) {
      MAM.registerPass([] {
        // defaultInlineOrderFactory will be used to create an InlineOrder
        return PluginInlineOrderAnalysis(NoFooInlineOrderFactory);
      });
    });
  }
};

} // namespace

// /* New PM Registration */
llvm::PassPluginLibraryInfo getDefaultDynamicInlineOrderPluginInfo() {
  return getPassPluginLibraryInfo<DynamicDefaultInlineOrderPlugin>();
}

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return getDefaultDynamicInlineOrderPluginInfo();
}
