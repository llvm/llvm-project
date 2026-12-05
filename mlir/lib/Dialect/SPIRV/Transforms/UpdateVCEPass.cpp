//===- DeduceVersionExtensionCapabilityPass.cpp ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass to deduce minimal version/extension/capability
// requirements for a spirv::ModuleOp.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/SPIRV/Transforms/Passes.h"

#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVTypes.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Visitors.h"
#include "llvm/ADT/StringExtras.h"
#include <optional>

namespace mlir {
namespace spirv {
#define GEN_PASS_DEF_SPIRVUPDATEVCEPASS
#include "mlir/Dialect/SPIRV/Transforms/Passes.h.inc"
} // namespace spirv
} // namespace mlir

using namespace mlir;

namespace {
/// Pass to deduce minimal version/extension/capability requirements for a
/// spirv::ModuleOp.
class UpdateVCEPass final
    : public spirv::impl::SPIRVUpdateVCEPassBase<UpdateVCEPass> {
  void runOnOperation() override;
};
} // namespace

/// Checks that `candidates` extension requirements are possible to be satisfied
/// with the given `targetEnv` and updates `deducedExtensions` if so. Emits
/// errors attaching to the given `op` on failures.
///
///  `candidates` is a vector of vector for extension requirements following
/// ((Extension::A OR Extension::B) AND (Extension::C OR Extension::D))
/// convention.
static LogicalResult checkAndUpdateExtensionRequirements(
    Operation *op, const spirv::TargetEnv &targetEnv,
    const spirv::SPIRVType::ExtensionArrayRefVector &candidates,
    SetVector<spirv::Extension> &deducedExtensions) {
  for (const auto &ors : candidates) {
    if (std::optional<spirv::Extension> chosen = targetEnv.allows(ors)) {
      deducedExtensions.insert(*chosen);
    } else {
      SmallVector<StringRef, 4> extStrings;
      for (spirv::Extension ext : ors)
        extStrings.push_back(spirv::stringifyExtension(ext));

      return op->emitError("'")
             << op->getName() << "' requires at least one extension in ["
             << llvm::join(extStrings, ", ")
             << "] but none allowed in target environment";
    }
  }
  return success();
}

/// Checks that `candidates`capability requirements are possible to be satisfied
/// with the given `targetEnv` and updates `deducedCapabilities` if so. Emits
/// errors attaching to the given `op` on failures.
///
///  `candidates` is a vector of vector for capability requirements following
/// ((Capability::A OR Capability::B) AND (Capability::C OR Capability::D))
/// convention.
static LogicalResult checkAndUpdateCapabilityRequirements(
    Operation *op, const spirv::TargetEnv &targetEnv,
    const spirv::SPIRVType::CapabilityArrayRefVector &candidates,
    SetVector<spirv::Capability> &deducedCapabilities) {
  for (const auto &ors : candidates) {
    if (std::optional<spirv::Capability> chosen = targetEnv.allows(ors)) {
      deducedCapabilities.insert(*chosen);
    } else {
      SmallVector<StringRef, 4> capStrings;
      for (spirv::Capability cap : ors)
        capStrings.push_back(spirv::stringifyCapability(cap));

      return op->emitError("'")
             << op->getName() << "' requires at least one capability in ["
             << llvm::join(capStrings, ", ")
             << "] but none allowed in target environment";
    }
  }
  return success();
}

static void addAllImpliedCapabilities(SetVector<spirv::Capability> &caps) {
  SetVector<spirv::Capability> tmp;
  for (spirv::Capability cap : caps)
    tmp.insert_range(getRecursiveImpliedCapabilities(cap));
  caps.insert_range(std::move(tmp));
}

/// Updates deduced capabilities/extensions for an enum value that carries its
/// own SPIR-V availability requirements (e.g., `LinkageType`, `BuiltIn`).
template <typename EnumClass>
static LogicalResult requireEnumAvailability(
    Operation *op, const spirv::TargetEnv &targetEnv, EnumClass enumValue,
    SetVector<spirv::Capability> &deducedCapabilities,
    SetVector<spirv::Extension> &deducedExtensions) {
  if (auto caps = spirv::getCapabilities(enumValue)) {
    SmallVector<ArrayRef<spirv::Capability>, 1> capCandidates = {*caps};
    if (failed(checkAndUpdateCapabilityRequirements(
            op, targetEnv, capCandidates, deducedCapabilities)))
      return failure();
  }
  if (auto exts = spirv::getExtensions(enumValue)) {
    SmallVector<ArrayRef<spirv::Extension>, 1> extCandidates = {*exts};
    if (failed(checkAndUpdateExtensionRequirements(
            op, targetEnv, extCandidates, deducedExtensions)))
      return failure();
  }
  return success();
}

void UpdateVCEPass::runOnOperation() {
  spirv::ModuleOp moduleOp = getOperation();

  spirv::TargetEnvAttr targetAttr = spirv::lookupTargetEnv(moduleOp);
  if (!targetAttr) {
    moduleOp.emitError("missing 'spirv.target_env' attribute");
    return signalPassFailure();
  }

  spirv::TargetEnv targetEnv(targetAttr);
  spirv::Version allowedVersion = targetAttr.getVersion();

  spirv::Version deducedVersion = spirv::Version::V_1_0;
  SetVector<spirv::Extension> deducedExtensions;
  SetVector<spirv::Capability> deducedCapabilities;

  // Walk each SPIR-V op to deduce the minimal version/extension/capability
  // requirements.
  WalkResult walkResult = moduleOp.walk([&](Operation *op) -> WalkResult {
    // Op min version requirements
    if (auto minVersionIfx = dyn_cast<spirv::QueryMinVersionInterface>(op)) {
      std::optional<spirv::Version> minVersion = minVersionIfx.getMinVersion();
      if (minVersion) {
        deducedVersion = std::max(deducedVersion, *minVersion);
        if (deducedVersion > allowedVersion) {
          return op->emitError("'")
                 << op->getName() << "' requires min version "
                 << spirv::stringifyVersion(deducedVersion)
                 << " but target environment allows up to "
                 << spirv::stringifyVersion(allowedVersion);
        }
      }
    }

    // Op max version requirements
    if (auto maxVersionIfx = dyn_cast<spirv::QueryMaxVersionInterface>(op)) {
      std::optional<spirv::Version> maxVersion = maxVersionIfx.getMaxVersion();
      if (maxVersion && *maxVersion < allowedVersion) {
        return op->emitError("'")
               << op->getName() << "' is missing after version "
               << spirv::stringifyVersion(*maxVersion)
               << " but target environment is "
               << spirv::stringifyVersion(allowedVersion);
      }
    }

    // Op extension requirements
    if (auto extensions = dyn_cast<spirv::QueryExtensionInterface>(op))
      if (failed(checkAndUpdateExtensionRequirements(
              op, targetEnv, extensions.getExtensions(), deducedExtensions)))
        return WalkResult::interrupt();

    // Op capability requirements
    if (auto capabilities = dyn_cast<spirv::QueryCapabilityInterface>(op))
      if (failed(checkAndUpdateCapabilityRequirements(
              op, targetEnv, capabilities.getCapabilities(),
              deducedCapabilities)))
        return WalkResult::interrupt();

    SmallVector<Type, 4> valueTypes;
    valueTypes.append(op->operand_type_begin(), op->operand_type_end());
    valueTypes.append(op->result_type_begin(), op->result_type_end());

    // Special treatment for global variables, whose type requirements are
    // conveyed by type attributes.
    if (auto globalVar = dyn_cast<spirv::GlobalVariableOp>(op)) {
      valueTypes.push_back(globalVar.getType());

      // Data type requirements depend on the variable storage class.
      if (std::optional<Type> dataType = globalVar.getDataType()) {
        auto spirvDataType = cast<spirv::SPIRVType>(*dataType);
        SmallVector<ArrayRef<spirv::Extension>, 4> exts;
        spirvDataType.getExtensions(exts, globalVar.storageClass());
        if (failed(checkAndUpdateExtensionRequirements(op, targetEnv, exts,
                                                       deducedExtensions)))
          return WalkResult::interrupt();
        SmallVector<ArrayRef<spirv::Capability>, 8> caps;
        spirvDataType.getCapabilities(caps, globalVar.storageClass());
        if (failed(checkAndUpdateCapabilityRequirements(op, targetEnv, caps,
                                                        deducedCapabilities)))
          return WalkResult::interrupt();
      }

      // The `DescriptorSet` and `Binding` decorations (represented by the
      // `binding` and `descriptor_set` attributes) require the `Shader`
      // capability per the SPIR-V spec Decoration table.
      if (globalVar.getBinding() || globalVar.getDescriptorSet()) {
        spirv::Capability shader = spirv::Capability::Shader;
        SmallVector<ArrayRef<spirv::Capability>, 1> caps = {shader};
        if (failed(checkAndUpdateCapabilityRequirements(op, targetEnv, caps,
                                                        deducedCapabilities)))
          return WalkResult::interrupt();
      }

      // The `BuiltIn` decoration's operand carries its own requirements per
      // the SPIR-V spec BuiltIn table. These are not implied by the variable's
      // type or storage class, so they have to be queried separately.
      if (std::optional<StringRef> builtInName = globalVar.getBuiltIn()) {
        std::optional<spirv::BuiltIn> builtIn =
            spirv::symbolizeBuiltIn(*builtInName);
        if (!builtIn)
          return globalVar.emitError("unknown 'built_in' value '")
                 << *builtInName << "'";
        if (failed(requireEnumAvailability(op, targetEnv, *builtIn,
                                           deducedCapabilities,
                                           deducedExtensions)))
          return WalkResult::interrupt();
        // A few builtins are only available from a later version.
        // `getMinVersion` is only generated for enums that carry a version
        // requirement, so this cannot be folded into the helper above.
        if (std::optional<spirv::Version> minVersion =
                spirv::getMinVersion(*builtIn)) {
          deducedVersion = std::max(deducedVersion, *minVersion);
          if (deducedVersion > allowedVersion)
            return globalVar.emitError("BuiltIn '")
                   << *builtInName << "' requires min version "
                   << spirv::stringifyVersion(deducedVersion)
                   << " but target environment allows up to "
                   << spirv::stringifyVersion(allowedVersion);
        }
      }

      // Per the SPIR-V spec Decoration table, the `LinkageAttributes`
      // decoration requires the `Linkage` capability, and specific linkage
      // types pull in additional extensions (e.g., `LinkOnceODR` ->
      // `SPV_KHR_linkonce_odr`).
      if (auto linkage = globalVar.getLinkageAttributes())
        if (failed(requireEnumAvailability(
                op, targetEnv, linkage->getLinkageType().getValue(),
                deducedCapabilities, deducedExtensions)))
          return WalkResult::interrupt();
    }

    // Spec constants have no results, so their types are conveyed by
    // attributes.
    if (auto specConst = dyn_cast<spirv::SpecConstantOp>(op))
      valueTypes.push_back(specConst.getDefaultValue().getType());
    if (auto specComposite = dyn_cast<spirv::SpecConstantCompositeOp>(op))
      valueTypes.push_back(specComposite.getType());
    if (auto specReplicate =
            dyn_cast<spirv::EXTSpecConstantCompositeReplicateOp>(op))
      valueTypes.push_back(specReplicate.getType());

    if (auto funcOp = dyn_cast<spirv::FuncOp>(op))
      if (auto linkage = funcOp.getLinkageAttributes())
        if (failed(requireEnumAvailability(
                op, targetEnv, linkage->getLinkageType().getValue(),
                deducedCapabilities, deducedExtensions)))
          return WalkResult::interrupt();

    // If the op is FunctionLike make sure to process input and result types.
    if (auto funcOpInterface = dyn_cast<FunctionOpInterface>(op)) {
      llvm::append_range(valueTypes, funcOpInterface.getArgumentTypes());
      llvm::append_range(valueTypes, funcOpInterface.getResultTypes());
    }

    // Requirements from values' types
    SmallVector<ArrayRef<spirv::Extension>, 4> typeExtensions;
    SmallVector<ArrayRef<spirv::Capability>, 8> typeCapabilities;
    for (Type valueType : valueTypes) {
      typeExtensions.clear();
      cast<spirv::SPIRVType>(valueType).getExtensions(typeExtensions);
      if (failed(checkAndUpdateExtensionRequirements(
              op, targetEnv, typeExtensions, deducedExtensions)))
        return WalkResult::interrupt();

      typeCapabilities.clear();
      cast<spirv::SPIRVType>(valueType).getCapabilities(typeCapabilities);
      if (failed(checkAndUpdateCapabilityRequirements(
              op, targetEnv, typeCapabilities, deducedCapabilities)))
        return WalkResult::interrupt();
    }

    return WalkResult::advance();
  });

  if (walkResult.wasInterrupted())
    return signalPassFailure();

  addAllImpliedCapabilities(deducedCapabilities);

  // Update min version requirement for capabilities after deducing them.
  for (spirv::Capability cap : deducedCapabilities) {
    if (std::optional<spirv::Version> minVersion = spirv::getMinVersion(cap)) {
      deducedVersion = std::max(deducedVersion, *minVersion);
      if (deducedVersion > allowedVersion) {
        moduleOp.emitError("Capability '")
            << spirv::stringifyCapability(cap) << "' requires min version "
            << spirv::stringifyVersion(deducedVersion)
            << " but target environment allows up to "
            << spirv::stringifyVersion(allowedVersion);
        return signalPassFailure();
      }
    }
  }

  auto triple = spirv::VerCapExtAttr::get(
      deducedVersion, deducedCapabilities.getArrayRef(),
      deducedExtensions.getArrayRef(), &getContext());
  moduleOp.setVceTripleAttr(triple);
}
