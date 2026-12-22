//===- DeviceThreadprivateRemoval.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Replace the threadprivate operations in target device code by the original
// variables, since threadprivate storage cannot be provided on the device.
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/OpenMP/Passes.h"

#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;

#define GEN_PASS_DEF_DEVICETHREADPRIVATEREMOVALPASS
#include "flang/Optimizer/OpenMP/Passes.h.inc"

/// Check whether the given operation is part of target device code, i.e. it is
/// inside of an omp.target region or of a function that is declare target for
/// the device.
static bool isDeviceCode(Operation *op) {
  if (op->getParentOfType<omp::TargetOp>())
    return true;

  if (auto declareTargetOp = op->getParentOfType<omp::DeclareTargetInterface>())
    if (omp::DeclareTargetAttr declareTargetAttr =
            declareTargetOp.getDeclareTarget())
      return declareTargetAttr.getDeviceType() !=
             omp::DeclareTargetDeviceType::host;

  return false;
}

namespace {
class DeviceThreadprivateRemovalPass
    : public flangomp::impl::DeviceThreadprivateRemovalPassBase<
          DeviceThreadprivateRemovalPass> {

  void runOnOperation() override {
    // Only run when compiling for a target device.
    auto offloadModule = dyn_cast<omp::OffloadModuleInterface>(*getOperation());
    if (!offloadModule || !offloadModule.getIsTargetDevice())
      return;

    // Accesses that were not rejected by semantics have an unspecified effect
    // (OpenMP 5.2, 5.2 threadprivate directive). Let them refer to the
    // original variable instead of failing compilation after semantics.
    getOperation()->walk([](omp::ThreadprivateOp op) {
      if (!isDeviceCode(op))
        return;
      op.getTlsAddr().replaceAllUsesWith(op.getSymAddr());
      op->erase();
    });
  }
};
} // namespace
