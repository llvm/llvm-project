//===- LegalizeForLLVMExport.cpp - Prepare X86 for LLVM translation -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/X86/Transforms.h"

#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/X86/X86Dialect.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace mlir::x86;

namespace {
/// Generic one-to-one conversion of simply mappable operations into calls
/// to their respective LLVM intrinsics.
struct X86IntrinsicOpConversion
    : public ConvertOpInterfaceToLLVMPattern<x86::X86IntrinsicOp> {
  using ConvertOpInterfaceToLLVMPattern::ConvertOpInterfaceToLLVMPattern;

  LogicalResult
  matchAndRewrite(x86::X86IntrinsicOp op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    const LLVMTypeConverter &typeConverter = *getTypeConverter();
    SmallVector<Value> args =
        op.getIntrinsicOperands(operands, typeConverter, rewriter);
    // AVX and AMX memory intrinsics require pointers in address space zero.
    // Only allow no-op casts as defined by
    // X86TargetMachine::isNoopAddrSpaceCast. In particular, casting a
    // segment-relative pointer can lose its segment.
    for (Value &arg : args) {
      auto ptr = dyn_cast<LLVM::LLVMPointerType>(arg.getType());
      if (!ptr || ptr.getAddressSpace() == 0)
        continue;
      unsigned space = ptr.getAddressSpace();
      if (space >= 256 || typeConverter.getPointerBitwidth(space) !=
                              typeConverter.getPointerBitwidth())
        return rewriter.notifyMatchFailure(
            op, "expected a no-op cast to the default address space");
      arg = LLVM::AddrSpaceCastOp::create(
          rewriter, op.getLoc(), LLVM::LLVMPointerType::get(op.getContext()),
          arg);
    }
    return LLVM::detail::intrinsicRewrite(
        op, rewriter.getStringAttr(op.getIntrinsicName()), args, typeConverter,
        rewriter);
  }
};

/// The intrinsic always returns the raw row as v16i32; bitcast it to the
/// converted result type.
struct TileMovRowOpConversion
    : public ConvertOpToLLVMPattern<amx::TileMovRowOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(amx::TileMovRowOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());
    if (!resultType)
      return failure();

    Location loc = op.getLoc();
    SmallVector<Value> operands(adaptor.getOperands());
    auto rawType = VectorType::get({16}, rewriter.getI32Type());
    Value row =
        LLVM::CallIntrinsicOp::create(
            rewriter, loc, rawType,
            rewriter.getStringAttr(op.getIntrinsicName()),
            op.getIntrinsicOperands(operands, *getTypeConverter(), rewriter))
            .getResult(0);
    if (resultType != rawType)
      row = LLVM::BitcastOp::create(rewriter, loc, resultType, row);
    rewriter.replaceOp(op, row);
    return success();
  }
};
} // namespace

/// Populate the given list with patterns that convert from X86 to LLVM.
void mlir::populateX86LegalizeForLLVMExportPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns) {
  patterns.add<X86IntrinsicOpConversion, TileMovRowOpConversion>(converter);
  converter.addConversion([&](x86::amx::TileType type) {
    return LLVM::LLVMX86AMXType::get(&converter.getContext());
  });
}

void mlir::configureX86LegalizeForExportTarget(LLVMConversionTarget &target) {
  target.addIllegalDialect<X86Dialect>();
}

namespace {
/// Implement the interface to convert X86 to LLVM.
struct X86ToLLVMDialectInterface : public ConvertToLLVMPatternInterface {
  X86ToLLVMDialectInterface(Dialect *dialect)
      : ConvertToLLVMPatternInterface(dialect) {}

  void populateConvertToLLVMConversionPatterns(
      ConversionTarget &target, LLVMTypeConverter &typeConverter,
      RewritePatternSet &patterns) const final {
    populateX86LegalizeForLLVMExportPatterns(typeConverter, patterns);
  }
};
} // namespace

void mlir::registerConvertX86ToLLVMInterface(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, x86::X86Dialect *dialect) {
    dialect->addInterfaces<X86ToLLVMDialectInterface>();
  });
}
