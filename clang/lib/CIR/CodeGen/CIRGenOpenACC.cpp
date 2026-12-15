//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generic OpenACC lowering functions not Stmt, Decl, or clause specific.
//
//===----------------------------------------------------------------------===//

#include "CIRGenFunction.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "clang/AST/ExprCXX.h"

using namespace clang;
using namespace clang::CIRGen;

namespace {
mlir::Value createBound(CIRGenFunction &cgf, CIRGen::CIRGenBuilderTy &builder,
                        mlir::Location boundLoc, mlir::Value lowerBound,
                        mlir::Value upperBound, mlir::Value extent,
                        QualType elementTy) {
  // Arrays always have a start-idx of 0.
  mlir::Value startIdx = cgf.createOpenACCConstantInt(boundLoc, 64, 0);
  // Consecutive elements of a dimension are separated by all the elements of
  // the dimensions inside it, which is what an element of this one holds.
  mlir::Value stride = cgf.emitOpenACCElementCount(boundLoc, elementTy);

  auto bound = mlir::acc::DataBoundsOp::create(builder, boundLoc, lowerBound,
                                               upperBound);
  bound.getStartIdxMutable().assign(startIdx);
  if (extent)
    bound.getExtentMutable().assign(extent);
  bound.getStrideMutable().assign(stride);

  return bound;
}
} // namespace

mlir::Value CIRGenFunction::emitOpenACCIntExprWithSemantics(
    const Expr *intExpr, mlir::IntegerType::SignednessSemantics semantics) {
  mlir::Value expr = emitScalarExpr(intExpr);
  mlir::Location exprLoc = cgm.getLoc(intExpr->getBeginLoc());

  mlir::IntegerType targetType = mlir::IntegerType::get(
      &getMLIRContext(), getContext().getIntWidth(intExpr->getType()),
      semantics);

  return builder.createBuiltinIntCast(exprLoc, expr, targetType);
}

mlir::Value CIRGenFunction::emitOpenACCIntExpr(const Expr *intExpr) {
  return emitOpenACCIntExprWithSemantics(
      intExpr, intExpr->getType()->isSignedIntegerOrEnumerationType()
                   ? mlir::IntegerType::SignednessSemantics::Signed
                   : mlir::IntegerType::SignednessSemantics::Unsigned);
}

mlir::Value CIRGenFunction::emitOpenACCSignlessIntExpr(const Expr *intExpr) {
  return emitOpenACCIntExprWithSemantics(
      intExpr, mlir::IntegerType::SignednessSemantics::Signless);
}

mlir::Value CIRGenFunction::createOpenACCConstantInt(mlir::Location loc,
                                                     unsigned width,
                                                     int64_t value) {
  mlir::IntegerType ty =
      mlir::IntegerType::get(&getMLIRContext(), width,
                             mlir::IntegerType::SignednessSemantics::Signless);
  auto constOp = mlir::arith::ConstantOp::create(
      builder, loc, builder.getIntegerAttr(ty, value));

  return constOp;
}

mlir::Value CIRGenFunction::emitOpenACCElementCount(mlir::Location loc,
                                                    QualType elementTy) {
  int64_t constantElements = 1;
  mlir::Value dynamicElements;

  if (getContext().getAsVariableArrayType(elementTy)) {
    VlaSizePair vla = getVLASize(elementTy);
    dynamicElements = vla.numElts;
    elementTy = vla.type;
  }
  if (const auto *arrayTy = getContext().getAsConstantArrayType(elementTy))
    constantElements = ASTContext::getConstantArrayElementCount(arrayTy);

  if (!dynamicElements)
    return createOpenACCConstantInt(loc, 64, constantElements);

  if (constantElements != 1)
    dynamicElements = builder.createMul(
        loc, dynamicElements, builder.getUInt64(constantElements, loc),
        cir::OverflowFlags::NoUnsignedWrap);
  return builder.createBuiltinIntCast(
      loc, dynamicElements, mlir::IntegerType::get(&getMLIRContext(), 64));
}

CIRGenFunction::OpenACCDataOperandInfo
CIRGenFunction::getOpenACCDataOperandInfo(const Expr *e) {
  const Expr *curVarExpr = e->IgnoreParenImpCasts();
  QualType origType =
      curVarExpr->getType().getNonReferenceType().getUnqualifiedType();
  // Array sections are special, and we have to treat them that way.
  if (const auto *section =
          dyn_cast<ArraySectionExpr>(curVarExpr->IgnoreParenImpCasts()))
    origType = section->getElementType();

  mlir::Location exprLoc = cgm.getLoc(curVarExpr->getBeginLoc());
  llvm::SmallVector<mlir::Value> bounds;
  llvm::SmallVector<QualType> boundTypes;

  std::string exprString;
  llvm::raw_string_ostream os(exprString);
  e->printPretty(os, nullptr, getContext().getPrintingPolicy());

  auto addBoundType = [&](const Expr *e) {
    if (const auto *section = dyn_cast<ArraySectionExpr>(curVarExpr))
      boundTypes.push_back(section->getElementType());
    else
      boundTypes.push_back(curVarExpr->getType());
  };

  addBoundType(curVarExpr);

  if (isa<ArraySectionExpr, ArraySubscriptExpr>(curVarExpr)) {
    while (isa<ArraySectionExpr, ArraySubscriptExpr>(curVarExpr)) {
      mlir::Location boundLoc = cgm.getLoc(curVarExpr->getBeginLoc());
      mlir::Value lowerBound;
      mlir::Value upperBound;
      mlir::Value extent;
      QualType elementTy;

      if (const auto *section = dyn_cast<ArraySectionExpr>(curVarExpr)) {
        elementTy = section->getElementType();
        if (const Expr *lb = section->getLowerBound())
          lowerBound = emitOpenACCIntExpr(lb);
        else
          lowerBound = createOpenACCConstantInt(boundLoc, 64, 0);

        if (const Expr *len = section->getLength()) {
          extent = emitOpenACCIntExpr(len);
        } else {
          QualType baseTy = section->getBaseType();
          // We know this is the case as implicit lengths are only allowed for
          // array types with a constant size, or a dependent size.  AND since
          // we are codegen we know we're not dependent.
          auto *arrayTy = getContext().getAsConstantArrayType(baseTy);
          // Rather than trying to calculate the extent based on the
          // lower-bound, we can just emit this as an upper bound.
          upperBound = createOpenACCConstantInt(boundLoc, 64,
                                                arrayTy->getLimitedSize() - 1);
        }

        curVarExpr = section->getBase()->IgnoreParenImpCasts();
      } else {
        const auto *subscript = cast<ArraySubscriptExpr>(curVarExpr);
        elementTy = subscript->getType();

        lowerBound = emitOpenACCIntExpr(subscript->getIdx());
        // Length of an array index is always 1.
        extent = createOpenACCConstantInt(boundLoc, 64, 1);
        curVarExpr = subscript->getBase()->IgnoreParenImpCasts();
      }

      bounds.push_back(createBound(*this, this->builder, boundLoc, lowerBound,
                                   upperBound, extent, elementTy));
      addBoundType(curVarExpr);
    }
  } else if (QualType varTy = curVarExpr->getType().getNonReferenceType();
             getContext().getAsVariableArrayType(varTy)) {
    // A whole variable-length array has no indexing expression, so add a bound
    // for it so that the runtime maps all of it.
    VlaSizePair vla = getVLASize(varTy);
    mlir::Value zero = createOpenACCConstantInt(exprLoc, 64, 0);
    mlir::Value extent = builder.createBuiltinIntCast(
        exprLoc, vla.numElts, mlir::IntegerType::get(&getMLIRContext(), 64));
    bounds.push_back(createBound(*this, this->builder, exprLoc, zero,
                                 /*upperBound=*/{}, extent, vla.type));
    boundTypes.push_back(vla.type);
  }

  if (const auto *memExpr = dyn_cast<MemberExpr>(curVarExpr))
    return {exprLoc,
            emitMemberExpr(memExpr).getPointer(),
            exprString,
            origType,
            curVarExpr->getType().getNonReferenceType().getUnqualifiedType(),
            std::move(bounds),
            std::move(boundTypes)};

  // Sema has made sure that only 4 types of things can get here, array
  // subscript, array section, member expr, or DRE to a var decl (or the
  // former 3 wrapping a var-decl), so we should be able to assume this is
  // right.
  const auto *dre = cast<DeclRefExpr>(curVarExpr);
  return {exprLoc,
          emitDeclRefLValue(dre).getPointer(),
          exprString,
          origType,
          curVarExpr->getType().getNonReferenceType().getUnqualifiedType(),
          std::move(bounds),
          std::move(boundTypes)};
}
