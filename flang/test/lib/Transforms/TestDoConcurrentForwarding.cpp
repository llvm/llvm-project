//===- TestDoConcurrentForwarding.cpp - Test DO CONCURRENT forwarding -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Transforms/DoConcurrentForwarding.h"

using namespace mlir;

namespace {
/// Calls fir::forwardStoredValuesInDoConcurrent on the body of every
/// fir.do_concurrent.loop.
struct TestDoConcurrentForwardingPass
    : public PassWrapper<TestDoConcurrentForwardingPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestDoConcurrentForwardingPass)

  StringRef getArgument() const final {
    return "test-fir-do-concurrent-forwarding";
  }
  StringRef getDescription() const final {
    return "Test forwarding of stored values within DO CONCURRENT iterations.";
  }

  void runOnOperation() override {
    SmallVector<fir::DoConcurrentLoopOp> loops;
    getOperation()->walk(
        [&](fir::DoConcurrentLoopOp loop) { loops.push_back(loop); });
    IRRewriter rewriter(&getContext());
    for (fir::DoConcurrentLoopOp loop : loops)
      fir::forwardStoredValuesInDoConcurrent(loop.getRegion(), rewriter);
  }
};
} // namespace

namespace fir {
namespace test {
void registerTestDoConcurrentForwardingPass() {
  PassRegistration<TestDoConcurrentForwardingPass>();
}
} // namespace test
} // namespace fir
