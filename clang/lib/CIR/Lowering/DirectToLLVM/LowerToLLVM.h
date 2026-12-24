//====- LowerToLLVM.h- Lowering from CIR to LLVM --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares an interface for converting CIR modules to LLVM IR.
//
//===----------------------------------------------------------------------===//
#ifndef CLANG_LIB_CIR_LOWERING_DIRECTTOLLVM_LOWERTOLLVM_H
#define CLANG_LIB_CIR_LOWERING_DIRECTTOLLVM_LOWERTOLLVM_H

#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Interfaces/CIROpInterfaces.h"
#include "clang/CIR/LowerToLLVM.h"
#include "clang/CIR/LoweringHelpers.h"

namespace cir {

namespace direct {

/// Convert a CIR attribute to an LLVM value, or return null on failure.
/// May use the datalayout for lowering attributes to-be-stored in memory. When
/// the attribute may contain block address attributes, `blockInfoAddr` is used
/// to resolve them. Symbol references are resolved in the nearest symbol table
/// of `symbolScope`.
mlir::Value
lowerCirAttrAsValue(mlir::Location parentLoc, mlir::ModuleOp parentModule,
                    mlir::Operation *symbolScope, mlir::Attribute attr,
                    mlir::ConversionPatternRewriter &rewriter,
                    mlir::SymbolTableCollection &symbolTables,
                    const mlir::TypeConverter *converter,
                    const CIRPreConversionTypeMap &preConversionTypes,
                    LLVMBlockAddressInfo *blockInfoAddr = nullptr);

mlir::LLVM::Linkage convertLinkage(cir::GlobalLinkageKind linkage);

/// Declare `fnName` with type `fnTy` before the function enclosing `srcOp`,
/// unless the module already has a symbol of that name.
void createLLVMFuncOpIfNotExist(mlir::ConversionPatternRewriter &rewriter,
                                mlir::SymbolTableCollection &symbolTables,
                                mlir::Operation *srcOp, llvm::StringRef fnName,
                                mlir::Type fnTy,
                                mlir::ArrayAttr argAttrs = nullptr,
                                mlir::ArrayAttr resAttrs = nullptr);

mlir::LogicalResult lowerToConstrainedFPIntrinsic(
    mlir::Operation *op, mlir::ValueRange operands, cir::FenvAttr fenv,
    mlir::Type llvmResTy, mlir::ConversionPatternRewriter &rewriter,
    llvm::StringRef constrainedMnemonic, bool hasRoundingMode,
    mlir::LLVM::FastmathFlags fastmathFlags = {});

template <typename LLVMOp>
mlir::LogicalResult lowerFPOp(mlir::Operation *op, mlir::ValueRange operands,
                              cir::FastMathFlagsAttr fastmath,
                              const mlir::TypeConverter &typeConverter,
                              mlir::ConversionPatternRewriter &rewriter);

template <typename LLVMOp>
mlir::LogicalResult lowerConstrainableFPOp(
    mlir::Operation *op, mlir::ValueRange operands, cir::FenvAttr fenv,
    cir::FastMathFlagsAttr fastmath, const mlir::TypeConverter &typeConverter,
    mlir::ConversionPatternRewriter &rewriter,
    llvm::StringRef constrainedMnemonic, bool hasRoundingMode);

// Convert the value of a CIR attribute or property to the LLVM property that
// a generated lowering forwards it to (`llvmOpProps`). The overload is picked
// by the C++ type of the CIR value.
mlir::LLVM::IntegerOverflowFlags
convertToLLVMProperty(mlir::MLIRContext *ctx, cir::OverflowFlags flags);
mlir::LLVM::FastmathFlagsAttr
convertToLLVMProperty(mlir::MLIRContext *ctx,
                      std::optional<cir::FastMathFlags> flags);
mlir::IntegerAttr convertToLLVMProperty(mlir::MLIRContext *ctx,
                                        cir::FPClassTest flags);
mlir::IntegerAttr convertToLLVMProperty(mlir::MLIRContext *ctx, bool flag);

#define GET_LLVM_LOWERING_PATTERNS
#include "clang/CIR/Dialect/IR/CIRLowering.inc"
#undef GET_LLVM_LOWERING_PATTERNS

} // namespace direct
} // namespace cir

#endif // CLANG_LIB_CIR_LOWERING_DIRECTTOLLVM_LOWERTOLLVM_H
