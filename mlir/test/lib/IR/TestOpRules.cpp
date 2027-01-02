//===- TestOpRules.cpp - Pass to test deferred op rules -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TestOpsAttributes.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {
/// Checks the device limits of `test.rules_alloc_shared` ops.
struct TestOpDeferredRulesPass
    : public PassWrapper<TestOpDeferredRulesPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestOpDeferredRulesPass)

  TestOpDeferredRulesPass() = default;
  TestOpDeferredRulesPass(const TestOpDeferredRulesPass &pass)
      : PassWrapper(pass) {}

  StringRef getArgument() const final { return "test-op-deferred-rules"; }
  StringRef getDescription() const final {
    return "Test the methods generated for deferred op rules.";
  }

  void runOnOperation() override {
    getOperation()->walk([&](test::TestRulesAllocSharedOp op) {
      if (failed(op.verifyDeviceLimits(maxSharedMemory, maxAlignment)))
        signalPassFailure();
    });
  }

  Option<uint64_t> maxSharedMemory{*this, "max-shared-memory",
                                   llvm::cl::desc("Shared memory in bytes"),
                                   llvm::cl::init(1024)};
  Option<uint64_t> maxAlignment{*this, "max-alignment",
                                llvm::cl::desc("Maximum alignment in bytes"),
                                llvm::cl::init(16)};
};
} // namespace

namespace mlir {
namespace test {
void registerTestOpDeferredRulesPass() {
  PassRegistration<TestOpDeferredRulesPass>();
}
} // namespace test
} // namespace mlir
