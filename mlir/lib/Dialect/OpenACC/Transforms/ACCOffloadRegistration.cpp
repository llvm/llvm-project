//===- ACCOffloadRegistration.cpp - Register OpenACC GPU kernels ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass prepares the GPU modules whose kernels are launched from an
// acc.kernel_environment for registration with the OpenACC offload runtime.
// The GPU module gets the #acc.offload_packager offloading handler, and each of
// its kernels gets a host function of the same name that carries the
// acc.offload_entry attribute. The kernel launch passes the address of the host
// function to the runtime, and the LLVM IR translation turns the attribute into
// the offloading entry that maps that address to the device kernel.
//
// The offload runtime is initialized when the linker sees an embedded OpenACC
// device image and emits a global constructor to register it. A module with no
// OpenACC kernels still needs the runtime initialized, so if no GPU module has
// the offload packager, the default OpenACC GPU module gets it, created empty
// if needed.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/Transforms/Passes.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsGPU.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SetVector.h"

#define GEN_PASS_DEF_ACCOFFLOADREGISTRATION
#include "mlir/Dialect/OpenACC/Transforms/Passes.h.inc"

#define DEBUG_TYPE "acc-offload-registration"

using namespace mlir;

namespace {
class ACCOffloadRegistration
    : public acc::impl::ACCOffloadRegistrationBase<ACCOffloadRegistration> {
public:
  using ACCOffloadRegistrationBase::ACCOffloadRegistrationBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *context = &getContext();
    SymbolTable symbolTable(module);

    llvm::SetVector<gpu::GPUModuleOp> gpuModules;
    module.walk([&](gpu::LaunchFuncOp launch) {
      if (!launch->getParentOfType<acc::KernelEnvironmentOp>())
        return;
      if (auto gpuModule = symbolTable.lookup<gpu::GPUModuleOp>(
              launch.getKernelModuleName()))
        gpuModules.insert(gpuModule);
    });

    auto handler = acc::OffloadPackagerAttr::get(context);
    auto stubType =
        LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(context), {});
    OpBuilder builder(context);
    for (gpu::GPUModuleOp gpuModule : gpuModules) {
      gpuModule.setOffloadingHandlerAttr(handler);

      for (auto kernel : gpuModule.getOps<gpu::GPUFuncOp>()) {
        if (!kernel.isKernel())
          continue;
        StringRef name = kernel.getName();
        if (Operation *existing = symbolTable.lookup(name)) {
          if (existing->hasAttr(acc::getOffloadEntryAttrName()))
            continue;
          existing->emitError("host symbol '")
              << name << "' conflicts with the OpenACC kernel of that name";
          return signalPassFailure();
        }
        auto stub = LLVM::LLVMFuncOp::create(builder, kernel.getLoc(), name,
                                             stubType, LLVM::Linkage::Internal);
        stub->setAttr(acc::getOffloadEntryAttrName(), UnitAttr::get(context));
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(stub.addEntryBlock(builder));
        LLVM::ReturnOp::create(builder, kernel.getLoc(), ValueRange{});
        symbolTable.insert(stub);
      }
    }

    if (llvm::any_of(module.getOps<gpu::GPUModuleOp>(),
                     [](gpu::GPUModuleOp gpuModule) {
                       return isa_and_nonnull<acc::OffloadPackagerAttr>(
                           gpuModule.getOffloadingHandlerAttr());
                     }))
      return;

    std::optional<gpu::GPUModuleOp> gpuModule =
        acc::getOrCreateGPUModule(module);
    if (!gpuModule) {
      module.emitError("failed to create GPU module");
      return signalPassFailure();
    }
    gpuModule->setOffloadingHandlerAttr(handler);
  }
};
} // namespace
