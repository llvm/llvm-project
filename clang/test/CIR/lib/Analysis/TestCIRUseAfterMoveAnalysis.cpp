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
/// use, with a note at each move, which the tests check. The name of a
/// function says what a call does with its arguments: a function named
/// "consume..." or "Consumer..." consumes its last argument, and one named
/// "inspect..." or "modify..." inspects or modifies them. Other calls read
/// their arguments.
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
    auto classify = [](cir::CallOp call, unsigned argument) {
      StringRef callee = call.getCallee().value_or("");
      if (callee.contains_insensitive("consume") &&
          argument + 1 == call.getArgOperands().size())
        return cir::CallArgumentEffect::Consume;
      if (callee.contains("inspect"))
        return cir::CallArgumentEffect::Inspect;
      if (callee.contains("modify"))
        return cir::CallArgumentEffect::Modify;
      return cir::CallArgumentEffect::Read;
    };
    cir::analyzeUseAfterMove(
        getOperation(),
        [&](const cir::UseAfterMoveFinding &finding) {
          static constexpr const char *kinds[] = {"copy of", "move from",
                                                  "use of"};
          cir::AllocaOp variable = finding.variable;
          const auto loc = finding.memberAccess
                               ? finding.memberAccess->getLoc()
                               : finding.use.call->getLoc();
          InFlightDiagnostic diag =
              emitWarning(loc)
              << kinds[static_cast<unsigned>(finding.kind)] << " a moved-from ";
          if (finding.memberIndex)
            diag << "member " << *finding.memberIndex << " of ";
          diag << "'" << variable.getName() << "'";
          for (const cir::UseAfterMoveEvent &move : finding.moves)
            diag.attachNote(move.call->getLoc()) << "moved from here";
          return true;
        },
        classify);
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
