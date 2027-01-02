//===- TestACCAllocationEscapeAnalysis.cpp - Escape analysis test -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Test pass for ACCAllocationEscapeAnalysis. Operations that carry
// `test.candidate` have each result analyzed. For a tracked result the pass
// prints every recorded operation nested in the module, outermost first,
// as `access: <effect> <name>`.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/Analysis/ACCAllocationEscapeAnalysis.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/CommandLine.h"

using namespace mlir;
using namespace mlir::acc;

namespace {
struct TestACCAllocationEscapeAnalysisPass
    : public PassWrapper<TestACCAllocationEscapeAnalysisPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      TestACCAllocationEscapeAnalysisPass)

  TestACCAllocationEscapeAnalysisPass() = default;
  TestACCAllocationEscapeAnalysisPass(
      const TestACCAllocationEscapeAnalysisPass &pass)
      : PassWrapper(pass) {}

  StringRef getArgument() const override {
    return "test-acc-allocation-escape";
  }

  StringRef getDescription() const override {
    return "Test ACC allocation escape analysis";
  }

  void runOnOperation() override;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<acc::OpenACCDialect, memref::MemRefDialect,
                    func::FuncDialect>();
  }

  Option<bool> followComputeRegionInputs{
      *this, "follow-compute-region-inputs",
      llvm::cl::desc("Follow acc.compute_region inputs and treat "
                     "acc.kernel_environment as a consumer"),
      llvm::cl::init(false)};
};

static void printEffect(ModRefResult effect) {
  if (effect.isModAndRef())
    llvm::outs() << "ModRef";
  else if (effect.isMod())
    llvm::outs() << "Mod";
  else
    llvm::outs() << "Ref";
}

void TestACCAllocationEscapeAnalysisPass::runOnOperation() {
  ModuleOp module = getOperation();
  SymbolTable symTab(module);

  SmallVector<Value> candidates;
  module.walk([&](Operation *op) {
    if (!op->hasAttr("test.candidate"))
      return;
    for (Value result : op->getResults())
      candidates.push_back(result);
  });

  ACCAllocationEscapeAnalysis escape(symTab, candidates,
                                     /*symbolUsers=*/nullptr,
                                     followComputeRegionInputs);
  for (Value candidate : candidates) {
    Operation *def = candidate.getDefiningOp();
    llvm::outs() << "candidate: " << def->getName() << "\n";
    bool tracked = escape.getModRef(def, candidate).has_value();
    llvm::outs() << "tracked: " << (tracked ? "yes" : "no") << "\n";
    if (tracked) {
      // The module is an ancestor of every access. The lines below name the
      // operations nested in it.
      module.walk<WalkOrder::PreOrder>([&](Operation *op) {
        if (op == module.getOperation())
          return;
        std::optional<ModRefResult> effect = escape.getModRef(op, candidate);
        if (!effect || effect->isNoModRef())
          return;
        llvm::outs() << "access: ";
        printEffect(*effect);
        llvm::outs() << " " << op->getName() << "\n";
      });
    }
    llvm::outs() << "end\n";
  }
}
} // namespace

namespace mlir {
namespace test {
void registerTestACCAllocationEscapeAnalysisPass() {
  PassRegistration<TestACCAllocationEscapeAnalysisPass>();
}
} // namespace test
} // namespace mlir
