//===- ACCAllocPatterns.cpp - Lower acc.alloc and acc.free ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/OpenACCToLLVM/ACCToLLVM.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/OpenACCToLLVM/ACCToLLVMUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMArithOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/OpenACC/Analysis/OpenACCSupport.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCRuntimeUtils.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace {
static Value castToI64(Location loc, Value val,
                       ConversionPatternRewriter &rewriter) {
  Type i64Ty = rewriter.getI64Type();
  if (val.getType() == i64Ty)
    return val;
  auto intTy = cast<IntegerType>(val.getType());
  if (intTy.getWidth() < 64)
    return LLVM::SExtOp::create(rewriter, loc, i64Ty, val);
  return LLVM::TruncOp::create(rewriter, loc, i64Ty, val);
}

/// Lowers `acc.alloc` to a `__tgt_acc_alloc` runtime call.
struct AllocOpLowering : public ConvertOpToLLVMPattern<acc::AllocOp> {
  AllocOpLowering(const LLVMTypeConverter &converter,
                  acc::OpenACCSupport &accSupport, Region &globalSymbolRegion,
                  SymbolTable &symbolTable,
                  const acc::ACCRuntimeCallConfig &runtimeConfig)
      : ConvertOpToLLVMPattern<acc::AllocOp>(converter), accSupport(accSupport),
        globalSymbolRegion(globalSymbolRegion), symbolTable(symbolTable),
        runtimeConfig(runtimeConfig) {}

  LogicalResult
  matchAndRewrite(acc::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value size;
    if (Value byteSize = adaptor.getSize())
      size = castToI64(loc, byteSize, rewriter);
    else {
      Type allocTy = *op.getAllocType();
      ModuleOp module = op->getParentOfType<ModuleOp>();
      int64_t staticCount = 1;
      auto sizeAndAlign = accSupport.getTypeSizeAndAlignment(allocTy, module);
      if (!sizeAndAlign) {
        if (auto shapedTy = dyn_cast<ShapedType>(allocTy);
            shapedTy && shapedTy.hasRank()) {
          for (int64_t dim : shapedTy.getShape())
            if (!ShapedType::isDynamic(dim))
              staticCount *= dim;
          sizeAndAlign = accSupport.getTypeSizeAndAlignment(
              shapedTy.getElementType(), module);
        } else if (Type convertedTy = getTypeConverter()->convertType(allocTy))
          sizeAndAlign =
              accSupport.getTypeSizeAndAlignment(convertedTy, module);
      }
      if (!sizeAndAlign || sizeAndAlign->first.isScalable() ||
          sizeAndAlign->second.isScalable())
        return op.emitOpError("cannot determine size of allocated type: ")
               << allocTy;
      uint64_t elemBytes = llvm::alignTo(sizeAndAlign->first.getFixedValue(),
                                         sizeAndAlign->second.getFixedValue());
      size = acc::constantI64(
          loc, static_cast<int64_t>(elemBytes) * staticCount, rewriter);
      for (Value count : adaptor.getCounts())
        size = LLVM::MulOp::create(rewriter, loc, size,
                                   castToI64(loc, count, rewriter));
    }

    Value deviceType = acc::constantI64(
        loc, runtimeConfig.getDeviceTypeRuntimeValue(acc::DeviceType::None),
        rewriter);
    Value ident = acc::createIdent(
        loc, acc::getParentFunctionName(op.getOperation()), rewriter,
        globalSymbolRegion, runtimeConfig, &symbolTable);
    Value asyncQueue =
        acc::getAsyncQueue(loc, adaptor.getAsyncOperand(), op.getAsyncOnly(),
                           rewriter, runtimeConfig);

    FailureOr<LLVM::CallOp> call = acc::createRuntimeCall(
        loc, rewriter, globalSymbolRegion, symbolTable,
        acc::RuntimeFunction::ACCRTL_tgt_acc_alloc, runtimeConfig,
        {ident, deviceType, size, asyncQueue});
    if (failed(call))
      return failure();
    rewriter.replaceOp(op, call->getResult());
    return success();
  }

private:
  acc::OpenACCSupport &accSupport;
  Region &globalSymbolRegion;
  SymbolTable &symbolTable;
  const acc::ACCRuntimeCallConfig &runtimeConfig;
};

/// Lowers `acc.free` to a `__tgt_acc_free` runtime call.
struct FreeOpLowering : public ConvertOpToLLVMPattern<acc::FreeOp> {
  FreeOpLowering(const LLVMTypeConverter &converter, Region &globalSymbolRegion,
                 SymbolTable &symbolTable,
                 const acc::ACCRuntimeCallConfig &runtimeConfig)
      : ConvertOpToLLVMPattern<acc::FreeOp>(converter),
        globalSymbolRegion(globalSymbolRegion), symbolTable(symbolTable),
        runtimeConfig(runtimeConfig) {}

  LogicalResult
  matchAndRewrite(acc::FreeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value deviceType = acc::constantI64(
        loc, runtimeConfig.getDeviceTypeRuntimeValue(acc::DeviceType::None),
        rewriter);
    Value ident = acc::createIdent(
        loc, acc::getParentFunctionName(op.getOperation()), rewriter,
        globalSymbolRegion, runtimeConfig, &symbolTable);
    Value asyncQueue =
        acc::getAsyncQueue(loc, adaptor.getAsyncOperand(), op.getAsyncOnly(),
                           rewriter, runtimeConfig);

    FailureOr<LLVM::CallOp> call = acc::createRuntimeCall(
        loc, rewriter, globalSymbolRegion, symbolTable,
        acc::RuntimeFunction::ACCRTL_tgt_acc_free, runtimeConfig,
        {ident, deviceType, adaptor.getPtr(), asyncQueue});
    if (failed(call))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }

private:
  Region &globalSymbolRegion;
  SymbolTable &symbolTable;
  const acc::ACCRuntimeCallConfig &runtimeConfig;
};
} // namespace

void mlir::configureACCAllocConversionLegality(ConversionTarget &target) {
  target.addIllegalOp<acc::AllocOp, acc::FreeOp>();
}

void mlir::populateACCAllocPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns,
    acc::OpenACCSupport &accSupport, Region &globalSymbolRegion,
    SymbolTable &symbolTable, const acc::ACCRuntimeCallConfig &runtimeConfig) {
  patterns.add<AllocOpLowering>(converter, accSupport, globalSymbolRegion,
                                symbolTable, runtimeConfig);
  patterns.add<FreeOpLowering>(converter, globalSymbolRegion, symbolTable,
                               runtimeConfig);
}
