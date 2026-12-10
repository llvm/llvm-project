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
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include <string>

namespace fir {
#define GEN_PASS_DEF_FUNCTIONATTR
#include "flang/Optimizer/Transforms/Passes.h.inc"
} // namespace fir

#define DEBUG_TYPE "func-attr"

namespace {

/// Names of LLVM dialect function properties on `func.func` must use the
/// `llvm.` prefix so convert-func-to-llvm can recognize them and lower them
/// into `llvm.func` properties (bare ODS names are ignored as legacy spellings)
static mlir::StringAttr getLlvmFuncPropertyAttrName(mlir::MLIRContext *ctx,
                                                    mlir::StringAttr baseName) {
  return mlir::StringAttr::get(ctx, llvm::Twine("llvm.") + baseName.getValue());
}

/// Does the function body convert the address of argument \p arg (or an
/// address derived from it) to an integer, as the LOC extension does? Standard
/// Fortran cannot observe the address of a dummy argument without the TARGET
/// attribute, which is what makes llvm.nocapture valid for such dummies. LOC
/// can, and then marking the argument nocapture lets LLVM replace the actual
/// argument with another object holding the same value (MemCpyOpt does this),
/// so that the observed address changes.
/// This only looks at the body of the function itself: it does not see an
/// address forwarded to another procedure that applies LOC, nor LOC applied
/// by an internal procedure to a host-associated dummy, nor declarations of
/// module procedures, which have no body.
static bool isAddressConvertedToInteger(mlir::BlockArgument arg) {
  llvm::SmallVector<mlir::Value> worklist{arg};
  llvm::SmallPtrSet<mlir::Value, 16> visited{arg};
  while (!worklist.empty()) {
    mlir::Value value = worklist.pop_back_val();
    for (mlir::Operation *user : value.getUsers()) {
      // A load produces a value read from the memory, not an address derived
      // from the argument; a call result is unrelated to its operands.
      if (mlir::isa<fir::LoadOp>(user) ||
          mlir::isa<mlir::CallOpInterface>(user))
        continue;
      if (auto convert = mlir::dyn_cast<fir::ConvertOp>(user))
        if (mlir::isa<mlir::IntegerType, mlir::IndexType>(convert.getType()))
          return true;
      // Follow the results that still carry the address: declarations, boxes,
      // box_addr, coordinate and pointer conversions.
      for (mlir::Value result : user->getResults())
        if ((fir::isa_ref_type(result.getType()) ||
             fir::isa_box_type(result.getType())) &&
            visited.insert(result).second)
          worklist.push_back(result);
    }
  }
  return false;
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
    llvm::StringRef nocapture = mlir::LLVM::LLVMDialect::getNoCaptureAttrName();
    llvm::StringRef noalias = mlir::LLVM::LLVMDialect::getNoAliasAttrName();
    llvm::StringRef readonly = mlir::LLVM::LLVMDialect::getReadonlyAttrName();
    mlir::UnitAttr unitAttr = mlir::UnitAttr::get(func.getContext());

    for (auto [index, argType] : llvm::enumerate(func.getArgumentTypes())) {
      bool isNoCapture = false;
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
          isNoCapture = true;
          isNoAlias = !fir::isPointerType(argType);
          // The address of the dummy is observed (LOC extension): it is
          // captured.
          if (isDefinition && setNoCapture &&
              isAddressConvertedToInteger(func.getArgument(index)))
            isNoCapture = false;
        }
      } else if (mlir::isa<fir::BaseBoxType>(argType)) {
        // !fir.box arguments will be passed as descriptor pointers
        // at LLVM IR dialect level - they cannot be captured,
        // and cannot alias with anything within the function.
        isNoCapture = isNoAlias = true;
      }
      // nocapture/noalias are not applied to BIND(C) interfaces (C ABI).
      if (isNoCapture && setNoCapture && !isBindC)
        func.setArgAttr(index, nocapture, unitAttr);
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

  LLVM_DEBUG(llvm::dbgs() << "=== End " DEBUG_TYPE " ===\n");
}
