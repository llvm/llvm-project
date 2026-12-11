//===- OptReductionPass.cpp - Optimization Reduction Pass Wrapper ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the Opt Reduction Pass Wrapper. It creates a MLIR pass to
// run any optimization pass within it and only replaces the output module with
// the transformed version if it is smaller and interesting.
//
//===----------------------------------------------------------------------===//

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Reducer/Passes.h"
#include "mlir/Reducer/Tester.h"

#include "llvm/Support/DebugLog.h"
#include "llvm/Support/MemoryBuffer.h"

namespace mlir {
#define GEN_PASS_DEF_OPTREDUCTIONPASS
#include "mlir/Reducer/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "mlir-reduce"

using namespace mlir;

namespace {

class OptReductionPass : public impl::OptReductionPassBase<OptReductionPass> {
public:
  using Base::Base;

  /// The passses of the pipeline may need the dialects that are not
  /// loaded yet. They must be loaded before the outer pass manager
  /// starts running, since a dialect cannot be loaded while passes run.
  void getDependentDialects(DialectRegistry &registry) const override;

  /// Runs the pass instance in the pass pipeline.
  void runOnOperation() override;

private:
  /// Returns the pipeline given by `opt-pass` or read from `opt-pass-file`
  /// Returns failure if the file can't be read.
  FailureOr<std::string> getPipelineString() const;
};

} // namespace

FailureOr<std::string> OptReductionPass::getPipelineString() const {
  if (!optPass.empty() || optPassFile.empty())
    return std::string(optPass);
  auto fileOrErr = llvm::MemoryBuffer::getFile(optPassFile);
  if (!fileOrErr)
    return failure();
  return fileOrErr.get()->getBuffer().trim().str();
}

void OptReductionPass::getDependentDialects(DialectRegistry &registry) const {
  FailureOr<std::string> pipelineStr = getPipelineString();
  if (failed(pipelineStr))
    return;
  OpPassManager pipeline;
  if (succeeded(parsePassPipeline(*pipelineStr, pipeline, llvm::nulls())))
    pipeline.getDependentDialects(registry);
}

/// Runs the pass instance in the pass pipeline.
void OptReductionPass::runOnOperation() {
  LDBG() << "\nOptimization Reduction pass: ";

  Tester test(testerName, testerArgs);
  Operation *topOp = this->getOperation();

  std::string pipelineStr = optPass;
  if (pipelineStr.empty()) {
    if (!optPassFile.empty()) {
      auto fileOrErr = llvm::MemoryBuffer::getFile(optPassFile);
      if (std::error_code ec = fileOrErr.getError()) {
        topOp->emitError() << "could not open pass pipeline file: "
                           << optPassFile << " (" << ec.message() << ")";
        return signalPassFailure();
      }
      pipelineStr = fileOrErr.get()->getBuffer().trim().str();
    }
  }

  PassManager passManager(topOp->getName());
  if (failed(parsePassPipeline(pipelineStr, passManager))) {
    topOp->emitError() << "failed to parse pass pipeline";
    return signalPassFailure();
  }

  std::pair<Tester::Interestingness, int> original = test.isInteresting(topOp);
  if (original.first != Tester::Interestingness::True) {
    topOp->emitError() << "the original input is not interesting";
    return signalPassFailure();
  }
  // Owned here, so it is destroyed on every return path.
  OwningOpRef<Operation *> topOpVariant(topOp->clone());

  LogicalResult pipelineResult = passManager.run(topOpVariant.get());
  if (failed(pipelineResult)) {
    topOp->emitError() << "failed to run pass pipeline";
    return signalPassFailure();
  }

  std::pair<Tester::Interestingness, int> reduced =
      test.isInteresting(topOpVariant.get());

  if (reduced.first == Tester::Interestingness::True &&
      reduced.second < original.second) {
    topOp->getRegion(0).getBlocks().clear();
    topOp->getRegion(0).getBlocks().splice(
        topOp->getRegion(0).getBlocks().begin(),
        topOpVariant->getRegion(0).getBlocks());

    LDBG() << "\nSuccessful Transformed version\n";
  } else {
    LDBG() << "\nUnsuccessful Transformed version\n";
  }

  LDBG() << "Pass Complete\n";
}
