//===---- SystemZ.cpp - SystemZ-specific CIR CodeGen ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This provides SystemZ-specific CIR CodeGen logic.
//
//===----------------------------------------------------------------------===//

#include "ABIInfo.h"
#include "CIRGenModule.h"
#include "TargetInfo.h"
#include "clang/AST/Attr.h"
#include "clang/AST/DeclCXX.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace clang;
using namespace clang::CIRGen;

namespace {

class SystemZABIInfo : public ABIInfo {
public:
  SystemZABIInfo(CIRGenTypes &cgt) : ABIInfo(cgt) {}
  QualType getSingleElementType(QualType ty) const;
};

class SystemZTargetCIRGenInfo : public TargetCIRGenInfo {
  // Types already checked by isVectorTypeBased(). This also stops infinite
  // recursion on self-referential types.
  mutable llvm::SmallPtrSet<const Type *, 8> seenTypes;

  bool isVectorTypeBased(const Type *ty, bool isParam) const;

  // The vector ABI differs depending on whether the vector facility is
  // present. If a module exposes it through an externally visible variable
  // or function, mark the module so a GNU attribute describing the vector
  // ABI is eventually emitted.
  void handleExternallyVisibleObjABI(const Type *ty, CIRGenModule &cgm,
                                     bool isParam) const;

public:
  SystemZTargetCIRGenInfo(CIRGenTypes &cgt)
      : TargetCIRGenInfo(std::make_unique<SystemZABIInfo>(cgt)) {}

  void setTargetAttributes(const Decl *d, mlir::Operation *gv,
                           CIRGenModule &cgm) const override;
};

QualType SystemZABIInfo::getSingleElementType(QualType ty) const {
  const ASTContext &context = cgt.getASTContext();
  const auto *rd = ty->getAsRecordDecl();
  if (rd && rd->isStructureOrClass()) {
    QualType found;

    // If this is a C++ record, check the bases first.
    if (const auto *cxxrd = dyn_cast<CXXRecordDecl>(rd))
      if (cxxrd->hasDefinition())
        for (const auto &base : cxxrd->bases()) {
          QualType baseTy = base.getType();
          // Empty bases don't affect things either way.
          if (isEmptyRecordForABI(context, baseTy))
            continue;
          if (!found.isNull())
            return ty;
          found = getSingleElementType(baseTy);
        }

    // Check the fields.
    for (const auto *fd : rd->fields()) {
      // Ignore C++20 empty data members.
      if (fd->hasAttr<NoUniqueAddressAttr>() &&
          isEmptyRecordForABI(context, fd->getType()))
        continue;
      // Arrays do not count; nested structures do.
      if (!found.isNull())
        return ty;
      found = getSingleElementType(fd->getType());
    }

    // Trailing padding is allowed.
    if (!found.isNull())
      return found;
  }
  return ty;
}

void SystemZTargetCIRGenInfo::handleExternallyVisibleObjABI(
    const Type *ty, CIRGenModule &cgm, bool isParam) const {
  // Classic codegen also sets the flag for vectors passed through varargs
  // (in computeInfo) and for va_arg of a vector type (in EmitVAArg). Those
  // belong to calling-convention and va_arg lowering, which aren't implemented
  // for SystemZ yet.
  assert(!cir::MissingFeatures::s390xVectorABIVarArgs());
  assert(!cir::MissingFeatures::s390xVectorABIVaArg());

  mlir::ModuleOp module = cgm.getModule();
  llvm::StringRef name = cir::CIRDialect::getS390xVisibleVectorABIAttrName();
  if (!module->hasAttr(name) && isVectorTypeBased(ty, isParam))
    module->setAttr(name, mlir::UnitAttr::get(module.getContext()));
}

void SystemZTargetCIRGenInfo::setTargetAttributes(const Decl *d,
                                                  mlir::Operation *gv,
                                                  CIRGenModule &cgm) const {
  if (!d)
    return;

  // z/OS vectors are always 8-byte aligned, and z/OS doesn't use GNU
  // attributes, so the vector-ABI flag is only needed for ELF.
  if (cgm.getTriple().isOSzOS())
    return;

  // Check if the vector ABI becomes visible by an externally visible
  // variable or function.
  if (const auto *vd = dyn_cast<VarDecl>(d)) {
    if (vd->isExternallyVisible())
      handleExternallyVisibleObjABI(vd->getType().getTypePtr(), cgm,
                                    /*isParam=*/false);
  } else if (const auto *fd = dyn_cast<FunctionDecl>(d)) {
    if (fd->isExternallyVisible())
      handleExternallyVisibleObjABI(fd->getType().getTypePtr(), cgm,
                                    /*isParam=*/false);
  }
}

bool SystemZTargetCIRGenInfo::isVectorTypeBased(const Type *ty,
                                                bool isParam) const {
  if (!seenTypes.insert(ty).second)
    return false;

  const ASTContext &context = getABIInfo().cgt.getASTContext();

  if (isParam) {
    // A narrow (<= 16 bytes) vector will as a parameter also expose the ABI
    // as it will be passed in a vector register. A wide (> 16 bytes) vector
    // will be passed via "hidden" pointer where any extra alignment is not
    // required (per GCC).
    const Type *singleEltTy = static_cast<const SystemZABIInfo &>(getABIInfo())
                                  .getSingleElementType(QualType(ty, 0))
                                  .getTypePtr();
    bool singleVecEltStruct =
        singleEltTy != ty && singleEltTy->isVectorType() &&
        context.getTypeSize(singleEltTy) == context.getTypeSize(ty);
    if (ty->isVectorType() || singleVecEltStruct)
      return context.getTypeSize(ty) / 8 <= 16;
  }

  // Assume pointers are dereferenced.
  while (ty->isPointerType() || ty->isArrayType())
    ty = ty->getPointeeOrArrayElementType();

  // Vectors >= 16 bytes expose the ABI through alignment requirements.
  if (ty->isVectorType() && context.getTypeSize(ty) / 8 >= 16)
    return true;

  if (const auto *rd = ty->getAsRecordDecl()) {
    if (const auto *cxxrd = dyn_cast<CXXRecordDecl>(rd))
      if (cxxrd->hasDefinition())
        for (const auto &base : cxxrd->bases())
          if (isVectorTypeBased(base.getType().getTypePtr(),
                                /*isParam=*/false))
            return true;
    for (const auto *field : rd->fields())
      if (isVectorTypeBased(field->getType().getTypePtr(), /*isParam=*/false))
        return true;
  }

  if (const auto *ft = ty->getAs<FunctionType>())
    if (isVectorTypeBased(ft->getReturnType().getTypePtr(), /*isParam=*/true))
      return true;
  if (const auto *proto = ty->getAs<FunctionProtoType>())
    for (QualType paramTy : proto->getParamTypes())
      if (isVectorTypeBased(paramTy.getTypePtr(), /*isParam=*/true))
        return true;

  return false;
}

} // namespace

std::unique_ptr<TargetCIRGenInfo>
clang::CIRGen::createSystemZTargetCIRGenInfo(CIRGenTypes &cgt) {
  return std::make_unique<SystemZTargetCIRGenInfo>(cgt);
}
