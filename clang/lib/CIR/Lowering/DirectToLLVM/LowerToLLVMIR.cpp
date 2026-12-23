//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements lowering of CIR attributes and operations directly to
// LLVMIR.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/LLVMIR/LLVMConstantOps.h"
#include "mlir/Dialect/LLVMIR/LLVMModuleOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Target/LLVMIR/LLVMTranslationInterface.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Frontend/Offloading/Utility.h"
#include "llvm/IR/Constant.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Metadata.h"
#include "llvm/Support/AMDGPUAddrSpace.h"

using namespace llvm;

namespace cir {
namespace direct {

namespace {
/// Emits the -fgpu-rdc offloading entries once the globals they refer to have
/// been translated.
class CUDAOffloadEntries : public mlir::LLVM::ModuleTranslation::Extension {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CUDAOffloadEntries)

  CUDAOffloadEntries(mlir::ModuleOp mod, mlir::ArrayAttr entries,
                     llvm::Module &llvmModule)
      : mod(mod), entries(entries), llvmModule(llvmModule) {}

  mlir::LogicalResult finalize() override {
    for (auto entry : entries.getAsRange<cir::CUDAOffloadEntryAttr>()) {
      mlir::FlatSymbolRefAttr aux = entry.getAuxAddr();
      llvm::GlobalValue *addr =
          llvmModule.getNamedValue(entry.getAddr().getValue());
      llvm::GlobalValue *auxAddr =
          aux ? llvmModule.getNamedValue(aux.getValue()) : nullptr;
      if (!addr || (aux && !auxAddr))
        return mod.emitError("offloading entry refers to undefined symbol ")
               << (addr ? aux : entry.getAddr());
      llvm::offloading::emitOffloadingEntry(
          llvmModule, static_cast<llvm::object::OffloadKind>(entry.getKind()),
          addr, entry.getName(), entry.getSize(), entry.getFlags(),
          entry.getData(), auxAddr);
    }
    return mlir::success();
  }

private:
  mlir::ModuleOp mod;
  mlir::ArrayAttr entries;
  llvm::Module &llvmModule;
};

/// Distinct type id nodes for internal types, one per id in the module.
class InternalTypeIds : public mlir::LLVM::ModuleTranslation::Extension {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InternalTypeIds)

  llvm::DenseMap<mlir::StringAttr, llvm::MDNode *> ids;
};
} // namespace

/// The "Code Model" module flag holds an llvm::CodeModel::Model value, as
/// written by llvm::Module::setCodeModel.
static llvm::CodeModel::Model convertCodeModelToLLVMIR(cir::CodeModel model) {
  switch (model) {
  case cir::CodeModel::Tiny:
    return llvm::CodeModel::Tiny;
  case cir::CodeModel::Small:
    return llvm::CodeModel::Small;
  case cir::CodeModel::Kernel:
    return llvm::CodeModel::Kernel;
  case cir::CodeModel::Medium:
    return llvm::CodeModel::Medium;
  case cir::CodeModel::Large:
    return llvm::CodeModel::Large;
  }
  llvm_unreachable("Unknown CIR code model");
}

/// Implementation of the dialect interface that converts CIR attributes to LLVM
/// IR metadata.
class CIRDialectLLVMIRTranslationInterface
    : public mlir::LLVMTranslationDialectInterface {
public:
  using LLVMTranslationDialectInterface::LLVMTranslationDialectInterface;

  /// Translates the given operation to LLVM IR using the provided IR builder
  /// and saving the state in `moduleTranslation`.
  mlir::LogicalResult convertOperation(
      mlir::Operation *op, llvm::IRBuilderBase &builder,
      mlir::LLVM::ModuleTranslation &moduleTranslation) const final {

    if (auto cirOp = llvm::dyn_cast<mlir::LLVM::ZeroOp>(op))
      moduleTranslation.mapValue(cirOp.getResult()) =
          llvm::Constant::getNullValue(
              moduleTranslation.convertType(cirOp.getType()));

    return mlir::success();
  }

  /// Any named attribute in the CIR dialect, i.e, with name started with
  /// "cir.", will be handled here.
  virtual mlir::LogicalResult amendOperation(
      mlir::Operation *op, llvm::ArrayRef<llvm::Instruction *> instructions,
      mlir::NamedAttribute attribute,
      mlir::LLVM::ModuleTranslation &moduleTranslation) const override {
    if (auto func = dyn_cast<mlir::LLVM::LLVMFuncOp>(op)) {
      if (mlir::failed(
              amendFunction(func, instructions, attribute, moduleTranslation)))
        return mlir::failure();
    } else if (auto mod = dyn_cast<mlir::ModuleOp>(op)) {
      if (mlir::failed(amendModule(mod, attribute, moduleTranslation)))
        return mlir::failure();
    } else if (attribute.getName() ==
               cir::CIRDialect::getTypeMetadataAttrName()) {
      if (mlir::failed(amendTypeMetadata(op, attribute, moduleTranslation)))
        return mlir::failure();
    } else if (attribute.getName() ==
               cir::CIRDialect::getInternalTypeIdAttrName()) {
      if (mlir::failed(amendInternalTypeId(op, instructions, attribute,
                                           moduleTranslation)))
        return mlir::failure();
    } else if (attribute.getName() ==
               cir::CIRDialect::getVCallVisibilityAttrName()) {
      if (mlir::failed(amendVCallVisibility(op, attribute, moduleTranslation)))
        return mlir::failure();
    } else if (auto global = dyn_cast<mlir::LLVM::GlobalOp>(op)) {
      if (mlir::failed(amendGlobal(global, attribute, moduleTranslation)))
        return mlir::failure();
    } else if (attribute.getName() == "cir.riscv_nontemporal_domain") {
      if (mlir::failed(amendRISCVNontemporalDomain(op, instructions, attribute,
                                                   moduleTranslation)))
        return mlir::failure();
    } else if (attribute.getName() ==
               cir::CIRDialect::getNoSanitizeAttrName()) {
      llvm::MDNode *node =
          llvm::MDNode::get(moduleTranslation.getLLVMContext(),
                            llvm::ArrayRef<llvm::Metadata *>());
      for (llvm::Instruction *inst : instructions)
        inst->setMetadata(llvm::LLVMContext::MD_nosanitize, node);
    } else if (attribute.getName() == cir::CIRDialect::getSrcLocAttrName()) {
      if (mlir::failed(amendSrcLoc(instructions, attribute, moduleTranslation)))
        return mlir::failure();
    } else if (attribute.getName() ==
                   cir::CIRDialect::getAMDGPUNoFineGrainedMemoryAttrName() ||
               attribute.getName() ==
                   cir::CIRDialect::getAMDGPUNoRemoteMemoryAttrName() ||
               attribute.getName() ==
                   cir::CIRDialect::getAMDGPUIgnoreDenormalModeAttrName() ||
               attribute.getName() ==
                   cir::CIRDialect::getAMDGPUNoPrivateAddrSpaceAttrName()) {
      amendAMDGPUAtomicMetadata(instructions, attribute, moduleTranslation);
    }
    return mlir::success();
  }

private:
  // Attach !type metadata to a global.
  mlir::LogicalResult
  amendTypeMetadata(mlir::Operation *op, mlir::NamedAttribute attribute,
                    mlir::LLVM::ModuleTranslation &moduleTranslation) const {
    auto entries = mlir::dyn_cast<mlir::ArrayAttr>(attribute.getValue());
    auto *gv = llvm::dyn_cast_if_present<llvm::GlobalVariable>(
        moduleTranslation.lookupGlobal(op));
    if (!entries || !gv)
      return op->emitError() << "unexpected " << attribute.getName();

    llvm::LLVMContext &ctx = moduleTranslation.getLLVMContext();
    for (auto entry : entries.getAsRange<cir::TypeMetadataAttr>()) {
      llvm::Metadata *id;
      if (entry.getInternal())
        id = getInternalTypeId(entry.getTypeId(), moduleTranslation);
      else
        id = llvm::MDString::get(ctx, entry.getTypeId().getValue());
      gv->addTypeMetadata(entry.getOffset(), id);
    }
    return mlir::success();
  }

  static llvm::MDNode *
  getInternalTypeId(mlir::StringAttr typeId,
                    mlir::LLVM::ModuleTranslation &moduleTranslation) {
    llvm::MDNode *&node =
        moduleTranslation.getOrCreateExtension<InternalTypeIds>().ids[typeId];
    if (!node)
      node = llvm::MDNode::getDistinct(moduleTranslation.getLLVMContext(), {});
    return node;
  }

  // Replace the type id operand of a type test with the distinct node of an
  // internal type.
  mlir::LogicalResult
  amendInternalTypeId(mlir::Operation *op,
                      llvm::ArrayRef<llvm::Instruction *> instructions,
                      mlir::NamedAttribute attribute,
                      mlir::LLVM::ModuleTranslation &moduleTranslation) const {
    auto typeId = mlir::dyn_cast<mlir::StringAttr>(attribute.getValue());
    auto *call = instructions.empty()
                     ? nullptr
                     : llvm::dyn_cast<llvm::IntrinsicInst>(instructions.back());
    if (!typeId || !call ||
        (call->getIntrinsicID() != llvm::Intrinsic::type_test &&
         call->getIntrinsicID() != llvm::Intrinsic::public_type_test))
      return op->emitError() << "unexpected " << attribute.getName();
    call->setArgOperand(1, llvm::MetadataAsValue::get(
                               moduleTranslation.getLLVMContext(),
                               getInternalTypeId(typeId, moduleTranslation)));
    return mlir::success();
  }

  // Attach !vcall_visibility metadata to a vtable.
  mlir::LogicalResult
  amendVCallVisibility(mlir::Operation *op, mlir::NamedAttribute attribute,
                       mlir::LLVM::ModuleTranslation &moduleTranslation) const {
    auto vis = mlir::dyn_cast<cir::VCallVisibilityAttr>(attribute.getValue());
    auto *gv = llvm::dyn_cast_if_present<llvm::GlobalVariable>(
        moduleTranslation.lookupGlobal(op));
    if (!vis || !gv)
      return op->emitError() << "unexpected " << attribute.getName();
    if (vis.getValue() != cir::VCallVisibility::Public)
      gv->setVCallVisibilityMetadata(
          static_cast<llvm::GlobalObject::VCallVisibility>(vis.getValue()));
    return mlir::success();
  }

  // Convert the raw-encoded clang::SourceLocation into !srcloc, so that
  // dontcall-error/warn works.
  mlir::LogicalResult
  amendSrcLoc(llvm::ArrayRef<llvm::Instruction *> instructions,
              mlir::NamedAttribute attribute,
              mlir::LLVM::ModuleTranslation &moduleTranslation) const {
    auto srcLoc = mlir::dyn_cast<mlir::IntegerAttr>(attribute.getValue());
    if (!srcLoc)
      return mlir::failure();

    llvm::LLVMContext &llvmContext = moduleTranslation.getLLVMContext();
    llvm::MDNode *node = llvm::MDNode::get(
        llvmContext, llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                         llvm::Type::getInt64Ty(llvmContext),
                         srcLoc.getValue().getZExtValue())));
    for (llvm::Instruction *inst : instructions)
      inst->setMetadata("srcloc", node);
    return mlir::success();
  }

  /// Attach the AMDGPU atomic metadata that lets the backend select a native
  /// atomic instruction instead of expanding to a cmpxchg loop.
  void amendAMDGPUAtomicMetadata(
      llvm::ArrayRef<llvm::Instruction *> instructions,
      mlir::NamedAttribute attribute,
      mlir::LLVM::ModuleTranslation &moduleTranslation) const {
    if (attribute.getName() ==
        cir::CIRDialect::getAMDGPUNoPrivateAddrSpaceAttrName()) {
      llvm::MDBuilder mdHelper(moduleTranslation.getLLVMContext());
      llvm::MDNode *asRange = mdHelper.createRange(
          llvm::APInt(32, llvm::AMDGPUAS::PRIVATE_ADDRESS),
          llvm::APInt(32, llvm::AMDGPUAS::PRIVATE_ADDRESS + 1));
      for (llvm::Instruction *inst : instructions)
        inst->setMetadata(llvm::LLVMContext::MD_noalias_addrspace, asRange);
      return;
    }
    llvm::MDNode *empty =
        llvm::MDNode::get(moduleTranslation.getLLVMContext(), {});
    // !atomic.ignore.denormal.mode is a fixed metadata kind so it has to be
    // attached via its enum rather than by name.
    if (attribute.getName() ==
        cir::CIRDialect::getAMDGPUIgnoreDenormalModeAttrName()) {
      for (llvm::Instruction *inst : instructions)
        inst->setMetadata(llvm::LLVMContext::MD_atomic_ignore_denormal_mode,
                          empty);
      return;
    }
    llvm::StringRef mdName;
    if (attribute.getName() ==
        cir::CIRDialect::getAMDGPUNoFineGrainedMemoryAttrName())
      mdName = "amdgpu.no.fine.grained.memory";
    else if (attribute.getName() ==
             cir::CIRDialect::getAMDGPUNoRemoteMemoryAttrName())
      mdName = "amdgpu.no.remote.memory";
    for (llvm::Instruction *inst : instructions)
      inst->setMetadata(mdName, empty);
  }

  mlir::LogicalResult amendRISCVNontemporalDomain(
      mlir::Operation *op, llvm::ArrayRef<llvm::Instruction *> instructions,
      mlir::NamedAttribute attribute,
      mlir::LLVM::ModuleTranslation &moduleTranslation) const {
    auto domain = mlir::dyn_cast<mlir::IntegerAttr>(attribute.getValue());
    if (!domain)
      return op->emitError()
             << "expected cir.riscv_nontemporal_domain to be an integer";

    llvm::LLVMContext &llvmContext = moduleTranslation.getLLVMContext();
    llvm::MDNode *node = llvm::MDNode::get(
        llvmContext, llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                         llvm::Type::getInt32Ty(llvmContext),
                         domain.getValue().getZExtValue())));
    for (llvm::Instruction *inst : instructions)
      inst->setMetadata("riscv-nontemporal-domain", node);
    return mlir::success();
  }

  // Translate CIR function attributes to LLVM function attributes.
  mlir::LogicalResult
  amendFunction(mlir::LLVM::LLVMFuncOp func,
                llvm::ArrayRef<llvm::Instruction *> instructions,
                mlir::NamedAttribute attribute,
                mlir::LLVM::ModuleTranslation &moduleTranslation) const {
    llvm::Function *llvmFunc = moduleTranslation.lookupFunction(func.getName());
    llvm::StringRef attrName = attribute.getName().strref();

    // Strip the "cir." prefix to get the LLVM attribute name.
    llvm::StringRef llvmAttrName = attrName.substr(strlen("cir."));
    if (auto strAttr = mlir::dyn_cast<mlir::StringAttr>(attribute.getValue()))
      llvmFunc->addFnAttr(llvmAttrName, strAttr.getValue());
    return mlir::success();
  }

  // Mirrors ModuleTranslation::createTBAAMetadata and must stay in sync with
  // it: amendModule runs first, and MDNode uniquing makes both produce the
  // same nodes.
  static llvm::MDNode *buildTBAANode(llvm::LLVMContext &ctx,
                                     mlir::Attribute node) {
    llvm::IntegerType *offsetTy = llvm::IntegerType::get(ctx, 64);
    auto offset = [&](int64_t value) {
      return llvm::ConstantAsMetadata::get(
          llvm::ConstantInt::get(offsetTy, value));
    };
    if (auto root = mlir::dyn_cast<mlir::LLVM::TBAARootAttr>(node))
      return llvm::MDNode::get(ctx, llvm::MDString::get(ctx, root.getId()));
    if (auto tag = mlir::dyn_cast<mlir::LLVM::TBAATagAttr>(node)) {
      llvm::SmallVector<llvm::Metadata *, 4> operands{
          buildTBAANode(ctx, tag.getBaseType()),
          buildTBAANode(ctx, tag.getAccessType()), offset(tag.getOffset())};
      if (tag.getConstant())
        operands.push_back(offset(1));
      return llvm::MDNode::get(ctx, operands);
    }
    auto descriptor = mlir::cast<mlir::LLVM::TBAATypeDescriptorAttr>(node);
    llvm::SmallVector<llvm::Metadata *> operands{
        llvm::MDString::get(ctx, descriptor.getId())};
    for (mlir::LLVM::TBAAMemberAttr member : descriptor.getMembers()) {
      operands.push_back(buildTBAANode(ctx, member.getTypeDesc()));
      operands.push_back(offset(member.getOffset()));
    }
    return llvm::MDNode::get(ctx, operands);
  }

  // Translate CIR's module attributes to LLVM's module metadata
  mlir::LogicalResult
  amendModule(mlir::ModuleOp mod, mlir::NamedAttribute attribute,
              mlir::LLVM::ModuleTranslation &moduleTranslation) const {
    llvm::Module *llvmModule = moduleTranslation.getLLVMModule();
    llvm::LLVMContext &llvmContext = llvmModule->getContext();

    if (attribute.getName() == cir::CIRDialect::getErrnoTBAAAttrName()) {
      if (auto tag =
              mlir::dyn_cast<mlir::LLVM::TBAATagAttr>(attribute.getValue()))
        llvmModule->getOrInsertNamedMetadata("llvm.errno.tbaa")
            ->addOperand(buildTBAANode(llvmContext, tag));
    }

    if (attribute.getName() ==
        cir::CIRDialect::getAMDGPUCodeObjectVersionAttrName()) {
      if (auto intAttr =
              mlir::dyn_cast<mlir::IntegerAttr>(attribute.getValue())) {
        llvmModule->addModuleFlag(llvm::Module::Error,
                                  "amdhsa_code_object_version",
                                  static_cast<uint32_t>(intAttr.getInt()));
      }
    }

    if (attribute.getName() == cir::CIRDialect::getAMDGPUPrintfKindAttrName()) {
      if (auto strAttr =
              mlir::dyn_cast<mlir::StringAttr>(attribute.getValue())) {
        llvm::MDString *mdStr =
            llvm::MDString::get(llvmContext, strAttr.getValue());
        llvmModule->addModuleFlag(llvm::Module::Error, "amdgpu_printf_kind",
                                  mdStr);
      }
    }

    if (attribute.getName() == cir::CIRDialect::getAMDGPUXnackAttrName()) {
      if (auto intAttr =
              mlir::dyn_cast<mlir::IntegerAttr>(attribute.getValue())) {
        llvmModule->addModuleFlag(llvm::Module::Error, "amdgpu.xnack",
                                  static_cast<uint32_t>(intAttr.getInt()));
      }
    }

    if (attribute.getName() ==
        cir::CIRDialect::getCUDAOffloadEntriesAttrName()) {
      if (auto entries = mlir::dyn_cast<mlir::ArrayAttr>(attribute.getValue()))
        moduleTranslation.getOrCreateExtension<CUDAOffloadEntries>(mod, entries,
                                                                   *llvmModule);
    }

    if (attribute.getName() == cir::CIRDialect::getAMDGPUSramEccAttrName()) {
      if (auto intAttr =
              mlir::dyn_cast<mlir::IntegerAttr>(attribute.getValue())) {
        llvmModule->addModuleFlag(llvm::Module::Error, "amdgpu.sramecc",
                                  static_cast<uint32_t>(intAttr.getInt()));
      }
    }
    if (attribute.getName() == cir::CIRDialect::getCodeModelAttrName()) {
      if (auto codeModel =
              mlir::dyn_cast<cir::CodeModelAttr>(attribute.getValue()))
        llvmModule->setCodeModel(
            convertCodeModelToLLVMIR(codeModel.getValue()));
    }

    if (attribute.getName() ==
        cir::CIRDialect::getLargeDataThresholdAttrName()) {
      if (auto intAttr =
              mlir::dyn_cast<mlir::IntegerAttr>(attribute.getValue()))
        llvmModule->setLargeDataThreshold(intAttr.getValue().getZExtValue());
    }

    if (attribute.getName() ==
        cir::CIRDialect::getVirtualFunctionElimAttrName()) {
      if (auto vfe = mlir::dyn_cast<mlir::BoolAttr>(attribute.getValue()))
        llvmModule->addModuleFlag(llvm::Module::Error, "Virtual Function Elim",
                                  vfe.getValue());
    }

    if (attribute.getName() ==
        cir::CIRDialect::getS390xVisibleVectorABIAttrName())
      llvmModule->addModuleFlag(llvm::Module::Warning,
                                "s390x-visible-vector-ABI", 1);

    return mlir::success();
  }

  // Translate CIR global variable attributes to LLVM global variable fields.
  mlir::LogicalResult
  amendGlobal(mlir::LLVM::GlobalOp global, mlir::NamedAttribute attribute,
              mlir::LLVM::ModuleTranslation &moduleTranslation) const {
    if (attribute.getName() ==
        cir::CIRDialect::getSanitizerMetadataAttrName()) {
      if (auto attr = mlir::dyn_cast<cir::SanitizerMetadataAttr>(
              attribute.getValue())) {
        llvm::GlobalVariable::SanitizerMetadata metadata;
        metadata.NoAddress = attr.getNoAddress();
        metadata.NoHWAddress = attr.getNoHwAddress();
        cast<llvm::GlobalVariable>(moduleTranslation.lookupGlobal(global))
            ->setSanitizerMetadata(metadata);
      }
    }
    return mlir::success();
  }
};

void registerCIRDialectTranslation(mlir::DialectRegistry &registry) {
  registry.insert<cir::CIRDialect>();
  registry.addExtension(+[](mlir::MLIRContext *ctx, cir::CIRDialect *dialect) {
    dialect->addInterfaces<CIRDialectLLVMIRTranslationInterface>();
  });
}

} // namespace direct
} // namespace cir

namespace mlir {
void registerCIRDialectTranslation(mlir::MLIRContext &context) {
  mlir::DialectRegistry registry;
  cir::direct::registerCIRDialectTranslation(registry);
  context.appendDialectRegistry(registry);
}
} // namespace mlir
