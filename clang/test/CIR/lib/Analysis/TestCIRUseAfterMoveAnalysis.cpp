//===- TestCIRUseAfterMoveAnalysis.cpp - Test CIR use-after-move analysis -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "clang/CIR/Dialect/Analysis/CIRUseAfterMoveAnalysis.h"

#include <utility>

using namespace mlir;

namespace {

/// Report each finding of the use-after-move analysis as a warning at the
/// copy, with a note at the move, which the tests check.
struct TestCIRUseAfterMoveAnalysisPass
    : public PassWrapper<TestCIRUseAfterMoveAnalysisPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestCIRUseAfterMoveAnalysisPass)

  StringRef getArgument() const final { return "test-cir-use-after-move"; }
  StringRef getDescription() const final {
    return "Test CIR use-after-move analysis results.";
  }
  TestCIRUseAfterMoveAnalysisPass() = default;
  TestCIRUseAfterMoveAnalysisPass(const TestCIRUseAfterMoveAnalysisPass &other)
      : PassWrapper(other) {}

  void runOnOperation() override {
    cir::analyzeUseAfterMove(
        getOperation(), [&](const cir::UseAfterMoveFinding &finding) {
          cir::AllocaOp variable = finding.variable;
          InFlightDiagnostic diag =
              emitWarning(finding.use->getLoc(), "copy of a moved-from ");
          if (finding.memberIndex)
            diag << "member " << *finding.memberIndex << " of ";
          diag << "'" << variable.getName() << "'";
          for (const cir::UseAfterMoveEvent &move : finding.moves)
            diag.attachNote(move.call->getLoc()) << "moved from here";
          return true;
        });
    markAllAnalysesPreserved();
  }
};

} // namespace

namespace cir {
namespace test {
void registerTestCIRUseAfterMoveAnalysisPass() {
  PassRegistration<TestCIRUseAfterMoveAnalysisPass>();
}
} // namespace test
} // namespace cir
