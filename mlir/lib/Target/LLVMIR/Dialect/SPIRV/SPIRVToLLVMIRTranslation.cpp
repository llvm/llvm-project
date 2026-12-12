//===- SPIRVToLLVMIRTranslation.cpp - Translate SPIR-V to LLVM IR ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a translation between the MLIR SPIR-V dialect and
// LLVM IR.
//
//===----------------------------------------------------------------------===//

#include "mlir/Target/LLVMIR/Dialect/SPIRV/SPIRVToLLVMIRTranslation.h"
#include "mlir/Dialect/LLVMIR/LLVMModuleOps.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVAttributes.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/Target/LLVMIR/LLVMTranslationInterface.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Metadata.h"

using namespace mlir;
using namespace mlir::LLVM;

namespace {
class SPIRVDialectLLVMIRTranslationInterface
    : public LLVMTranslationDialectInterface {
public:
  using LLVMTranslationDialectInterface::LLVMTranslationDialectInterface;

  /// Lowers spirv.built_in to metadata the SPIR-V backend emits as BuiltIn.
  LogicalResult
  amendOperation(Operation *op, ArrayRef<llvm::Instruction *> instructions,
                 NamedAttribute attribute,
                 ModuleTranslation &moduleTranslation) const final {
    if (attribute.getName() != spirv::getBuiltInAttrName())
      return success();
    auto globalOp = dyn_cast<GlobalOp>(op);
    if (!globalOp)
      return op->emitOpError("'")
             << attribute.getName().getValue()
             << "' is only supported on 'llvm.mlir.global' operations";
    auto builtIn = cast<spirv::BuiltInAttr>(attribute.getValue());
    auto *gv =
        cast<llvm::GlobalVariable>(moduleTranslation.lookupGlobal(globalOp));
    llvm::LLVMContext &ctx = gv->getContext();
    auto getI32 = [&](uint32_t value) -> llvm::Metadata * {
      return llvm::ConstantAsMetadata::get(
          llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), value));
    };
    llvm::MDNode *decoration = llvm::MDNode::get(
        ctx, {getI32(static_cast<uint32_t>(spirv::Decoration::BuiltIn)),
              getI32(static_cast<uint32_t>(builtIn.getValue()))});
    gv->addMetadata("spirv.Decorations", *llvm::MDNode::get(ctx, decoration));
    return success();
  }
};
} // namespace

void mlir::registerSPIRVDialectTranslation(DialectRegistry &registry) {
  registry.insert<spirv::SPIRVDialect>();
  registry.addExtension(+[](MLIRContext *ctx, spirv::SPIRVDialect *dialect) {
    dialect->addInterfaces<SPIRVDialectLLVMIRTranslationInterface>();
  });
}

void mlir::registerSPIRVDialectTranslation(MLIRContext &context) {
  DialectRegistry registry;
  registerSPIRVDialectTranslation(registry);
  context.appendDialectRegistry(registry);
}
