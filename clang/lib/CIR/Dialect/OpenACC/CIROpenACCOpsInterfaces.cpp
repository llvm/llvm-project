//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implementation of external OpenACC operation interfaces for CIR.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/OpenACC/CIROpenACCOpsInterfaces.h"

#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/Dialect/OpenACC/CIROpenACCUtils.h"

namespace cir::acc {

static mlir::Value getEnclosingObject(cir::GetMemberOp op) {
  return op.getAddr();
}
static mlir::Value getEnclosingObject(cir::GetElementOp op) {
  return op.getBase();
}
static mlir::Value getEnclosingObject(cir::GetRuntimeMemberOp op) {
  return op.getAddr();
}
static mlir::Value getEnclosingObject(cir::BaseClassAddrOp op) {
  return op.getSrcAddr();
}
static mlir::Value getEnclosingObject(cir::DerivedClassAddrOp op) {
  return op.getSrcAddr();
}
static mlir::Value getEnclosingObject(cir::ComplexRealPtrOp op) {
  return op.getOperand();
}
static mlir::Value getEnclosingObject(cir::ComplexImagPtrOp op) {
  return op.getOperand();
}

template <typename Op>
mlir::Value
PartialEntityAccessModel<Op>::getBaseEntity(mlir::Operation *op) const {
  return getEnclosingObject(llvm::cast<Op>(op));
}

template struct PartialEntityAccessModel<cir::GetMemberOp>;
template struct PartialEntityAccessModel<cir::GetElementOp>;
template struct PartialEntityAccessModel<cir::GetRuntimeMemberOp>;
template struct PartialEntityAccessModel<cir::BaseClassAddrOp>;
template struct PartialEntityAccessModel<cir::DerivedClassAddrOp>;
template struct PartialEntityAccessModel<cir::ComplexRealPtrOp>;
template struct PartialEntityAccessModel<cir::ComplexImagPtrOp>;

mlir::SymbolRefAttr AddressOfGlobalModel::getSymbol(mlir::Operation *op) const {
  return llvm::cast<cir::GetGlobalOp>(op).getNameAttr();
}

bool GlobalVariableModel::isConstant(mlir::Operation *op) const {
  return llvm::cast<cir::GlobalOp>(op).getConstant();
}

bool GlobalVariableModel::hasInitializer(mlir::Operation *op) const {
  return llvm::cast<cir::GlobalOp>(op).hasInitializer();
}

mlir::Region *GlobalVariableModel::getInitRegion(mlir::Operation *op) const {
  mlir::Region &ctorRegion = llvm::cast<cir::GlobalOp>(op).getCtorRegion();
  return ctorRegion.empty() ? nullptr : &ctorRegion;
}

// Only language address spaces describe where data lives relative to the
// device. A target address space is a target-defined number, typically picked
// by the user through an attribute, so nothing is assumed about it: such a
// global is reported as neither device accessible nor in device memory.
bool GlobalVariableModel::isDeviceAccessible(mlir::Operation *op) const {
  auto lang = llvm::dyn_cast_if_present<cir::LangAddressSpaceAttr>(
      llvm::cast<cir::GlobalOp>(op).getAddrSpaceAttr());
  return lang && isDeviceAccessibleAddressSpace(lang.getValue());
}

bool GlobalVariableModel::isInDeviceMemory(mlir::Operation *op) const {
  auto lang = llvm::dyn_cast_if_present<cir::LangAddressSpaceAttr>(
      llvm::cast<cir::GlobalOp>(op).getAddrSpaceAttr());
  return lang && isDeviceResidentAddressSpace(lang.getValue());
}

// A leading '.' marks a symbol that is not a source identifier. A leading `__`
// marks a symbol reserved for the implementation. Ideally this should be a
// property of the global itself, but having a property puts burden on every
// creation site to decide it and this is a reasonable approximation for now.
bool GlobalVariableModel::isCompilerGenerated(mlir::Operation *op) const {
  llvm::StringRef name = llvm::cast<cir::GlobalOp>(op).getSymName();
  return name.starts_with(".") || name.starts_with("__");
}

bool GlobalVariableModel::hasLocalLinkage(mlir::Operation *op) const {
  return llvm::cast<cir::GlobalOp>(op).hasLocalLinkage();
}

} // namespace cir::acc
