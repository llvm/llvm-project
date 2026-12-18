//===- FunctionAttr.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
/// \file
/// This is a generic pass for adding attributes to functions.
//===----------------------------------------------------------------------===//
#include "flang/Optimizer/Dialect/FIROpsSupport.h"
#include "flang/Optimizer/Support/InternalNames.h"
#include "flang/Optimizer/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMModuleOps.h"
#include "llvm/ADT/Twine.h"
#include <string>

#define GEN_PASS_DEF_FUNCTIONATTR
#include "flang/Optimizer/Transforms/Passes.h.inc"

#define DEBUG_TYPE "func-attr"

namespace {

/// Names of LLVM dialect function properties on `func.func` must use the
/// `llvm.` prefix so convert-func-to-llvm can recognize them and lower them
/// into `llvm.func` properties (bare ODS names are ignored as legacy spellings)
static mlir::StringAttr getLlvmFuncPropertyAttrName(mlir::MLIRContext *ctx,
                                                    mlir::StringAttr baseName) {
  return mlir::StringAttr::get(ctx, llvm::Twine("llvm.") + baseName.getValue());
}

class FunctionAttrPass : public fir::impl::FunctionAttrBase<FunctionAttrPass> {
public:
  FunctionAttrPass(const fir::FunctionAttrOptions &options) : Base{options} {}
  FunctionAttrPass() = default;
  void runOnOperation() override;
};

} // namespace

void FunctionAttrPass::runOnOperation() {
  LLVM_DEBUG(llvm::dbgs() << "=== Begin " DEBUG_TYPE " ===\n");
  mlir::func::FuncOp func = getOperation();

  LLVM_DEBUG(llvm::dbgs() << "Func-name:" << func.getSymName() << "\n");

  llvm::StringRef name = func.getSymName();
  auto deconstructed = fir::NameUniquer::deconstruct(name);
  bool isFromModule = !deconstructed.second.modules.empty();

  if (isFromModule || !func.isDeclaration()) {
    const bool isBindC = fir::hasBindcAttr(func.getOperation());
    const bool isDefinition = !func.isDeclaration();
    llvm::StringRef captures = mlir::LLVM::LLVMDialect::getCapturesAttrName();
    llvm::StringRef noalias = mlir::LLVM::LLVMDialect::getNoAliasAttrName();
    llvm::StringRef readonly = mlir::LLVM::LLVMDialect::getReadonlyAttrName();
    mlir::UnitAttr unitAttr = mlir::UnitAttr::get(func.getContext());

    for (auto [index, argType] : llvm::enumerate(func.getArgumentTypes())) {
      std::optional<llvm::CaptureComponents> captureComponents;
      bool isNoAlias = false;
      bool isReadOnly = false;
      if (mlir::isa<fir::ReferenceType>(argType)) {
        // The read-only marker is attached to by-reference dummies the callee
        // is guaranteed not to write through (see CallInterface). Unlike
        // noalias/nocapture, it is valid even for TARGET arguments, so it is
        // computed independently of the target/asynchronous/volatile gating.
        isReadOnly = static_cast<bool>(
            func.getArgAttr(index, fir::getReadOnlyAttrName()));
        if (!func.getArgAttr(index, fir::getTargetAttrName()) &&
            !func.getArgAttr(index, fir::getAsynchronousAttrName()) &&
            !func.getArgAttr(index, fir::getVolatileAttrName())) {
          // The dummy cannot be accessed through its address after the call,
          // so its provenance is not captured. Its address may be captured:
          // standard Fortran cannot observe it, but extensions like LOC can.
          // The address of the host association tuple and of the result
          // buffer of a function cannot be observed.
          bool isAddressHidden =
              func.getArgAttr(index, fir::getHostAssocAttrName()) ||
              func.getArgAttr(index,
                              mlir::LLVM::LLVMDialect::getStructRetAttrName());
          captureComponents = isAddressHidden
                                  ? llvm::CaptureComponents::None
                                  : llvm::CaptureComponents::Address;
          isNoAlias = !fir::isPointerType(argType);
        }
      } else if (mlir::isa<fir::BaseBoxType>(argType)) {
        // !fir.box arguments will be passed as descriptor pointers
        // at LLVM IR dialect level - they cannot alias with anything within
        // the function, and they cannot be captured: the descriptor address is
        // an implementation detail, only compared to null when the dummy is
        // OPTIONAL.
        captureComponents = func.getArgAttr(index, fir::getOptionalAttrName())
                                ? llvm::CaptureComponents::AddressIsNull
                                : llvm::CaptureComponents::None;
        isNoAlias = true;
      }
      // captures/noalias are not applied to BIND(C) interfaces (C ABI).
      if (captureComponents && setNoCapture && !isBindC)
        func.setArgAttr(
            index, captures,
            mlir::LLVM::CapturesAttr::get(
                func.getContext(), llvm::CaptureInfo(*captureComponents)));
      if (isNoAlias && setNoAlias && !isBindC)
        func.setArgAttr(index, noalias, unitAttr);
      // readonly is also valid for BIND(C) definitions (the Fortran body must
      // honor INTENT(IN)), but not for declarations of external C functions.
      if (isReadOnly && setReadOnly && (!isBindC || isDefinition))
        func.setArgAttr(index, readonly, unitAttr);
    }
  }

  mlir::MLIRContext *context = &getContext();
  auto llvmFuncOpName =
      mlir::OperationName(mlir::LLVM::LLVMFuncOp::getOperationName(), context);

  if (framePointerKind != mlir::LLVM::framePointerKind::FramePointerKind::None)
    func->setAttr(
        getLlvmFuncPropertyAttrName(
            context,
            mlir::LLVM::LLVMFuncOp::getFramePointerAttrName(llvmFuncOpName)),
        mlir::LLVM::FramePointerKindAttr::get(context, framePointerKind));

  if (!instrumentFunctionEntry.empty())
    func->setAttr(
        getLlvmFuncPropertyAttrName(
            context, mlir::LLVM::LLVMFuncOp::getInstrumentFunctionEntryAttrName(
                         llvmFuncOpName)),
        mlir::StringAttr::get(context, instrumentFunctionEntry));
  if (!instrumentFunctionExit.empty())
    func->setAttr(
        getLlvmFuncPropertyAttrName(
            context, mlir::LLVM::LLVMFuncOp::getInstrumentFunctionExitAttrName(
                         llvmFuncOpName)),
        mlir::StringAttr::get(context, instrumentFunctionExit));
  if (noSignedZerosFPMath)
    func->setAttr(
        getLlvmFuncPropertyAttrName(
            context, mlir::LLVM::LLVMFuncOp::getNoSignedZerosFpMathAttrName(
                         llvmFuncOpName)),
        mlir::BoolAttr::get(context, true));
  if (!reciprocals.empty())
    func->setAttr(
        getLlvmFuncPropertyAttrName(
            context, mlir::LLVM::LLVMFuncOp::getReciprocalEstimatesAttrName(
                         llvmFuncOpName)),
        mlir::StringAttr::get(context, reciprocals));
  if (!preferVectorWidth.empty())
    func->setAttr(
        getLlvmFuncPropertyAttrName(
            context, mlir::LLVM::LLVMFuncOp::getPreferVectorWidthAttrName(
                         llvmFuncOpName)),
        mlir::StringAttr::get(context, preferVectorWidth));
  if (UseSampleProfile)
    func->setAttr(
        getLlvmFuncPropertyAttrName(
            context, mlir::LLVM::LLVMFuncOp::getUseSampleProfileAttrName(
                         llvmFuncOpName)),
        mlir::BoolAttr::get(context, true));
  if (UniqueInternalLinkageNames && fir::isInternalProcedure(func))
    func->setAttr(
        getLlvmFuncPropertyAttrName(
            context,
            mlir::LLVM::LLVMFuncOp::getSampleProfileSuffixElisionPolicyAttrName(
                llvmFuncOpName)),
        mlir::StringAttr::get(context, "selected"));

  if (disableTailCalls)
    func->setAttr(
        getLlvmFuncPropertyAttrName(
            context, mlir::LLVM::LLVMFuncOp::getDisableTailCallsAttrName(
                         llvmFuncOpName)),
        mlir::BoolAttr::get(context, true));

  if (uwtableKind != mlir::LLVM::uwtable::UWTableKind::None &&
      !func.isDeclaration())
    func->setAttr(getLlvmFuncPropertyAttrName(
                      context, mlir::LLVM::LLVMFuncOp::getUwtableKindAttrName(
                                   llvmFuncOpName)),
                  mlir::LLVM::UWTableKindAttr::get(context, uwtableKind));

  LLVM_DEBUG(llvm::dbgs() << "=== End " DEBUG_TYPE " ===\n");
}
