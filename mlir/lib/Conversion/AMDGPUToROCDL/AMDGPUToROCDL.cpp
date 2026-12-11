//===- AMDGPUToROCDL.cpp - AMDGPU to ROCDL dialect conversion -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.h"

#include "AMDGPUToROCDLPatterns.h"

#include "mlir/Conversion/GPUCommon/GPUCommonPass.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialect.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUEnums.h"
#include "mlir/Dialect/LLVMIR/LLVMConstantOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConversionOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialectDecl.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include <cstdint>
#include <optional>

namespace mlir {
#define GEN_PASS_DEF_CONVERTAMDGPUTOROCDLPASS
#include "mlir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::amdgpu;

Value mlir::amdgpu::createI32Constant(ConversionPatternRewriter &rewriter,
                                      Location loc, int32_t value) {
  return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(), value);
}

Value mlir::amdgpu::createI64Constant(ConversionPatternRewriter &rewriter,
                                      Location loc, int64_t value) {
  return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), value);
}

Value mlir::amdgpu::packSmallFloatVectorOperand(
    ConversionPatternRewriter &rewriter, Location loc, Value input,
    bool allowBf16) {
  Type inputType = input.getType();
  if (auto vectorType = dyn_cast<VectorType>(inputType)) {
    if (vectorType.getElementType().isBF16() && !allowBf16)
      return LLVM::BitcastOp::create(
          rewriter, loc, vectorType.clone(rewriter.getI16Type()), input);
    if (vectorType.getElementType().isInteger(8) &&
        vectorType.getNumElements() <= 8)
      return LLVM::BitcastOp::create(
          rewriter, loc,
          rewriter.getIntegerType(vectorType.getNumElements() * 8), input);
    if (isa<IntegerType>(vectorType.getElementType()) &&
        vectorType.getElementTypeBitWidth() <= 8) {
      int64_t numWords = llvm::divideCeil(
          vectorType.getNumElements() * vectorType.getElementTypeBitWidth(),
          32);
      return LLVM::BitcastOp::create(
          rewriter, loc, VectorType::get(numWords, rewriter.getI32Type()),
          input);
    }
  }
  return input;
}

Value mlir::amdgpu::convertPackedVectorOperand(
    ConversionPatternRewriter &rewriter, Location loc, Value input,
    bool allowBf16) {
  Type inputType = input.getType();
  auto vectorType = cast<VectorType>(inputType);
  // bf16 -> i16 when not allowed (pre-gfx950).
  if (vectorType.getElementType().isBF16() && !allowBf16)
    return LLVM::BitcastOp::create(
        rewriter, loc, vectorType.clone(rewriter.getI16Type()), input);
  // i8/fp8 vectors -> vector<Nxi32>.
  if (isa<IntegerType>(vectorType.getElementType()) &&
      vectorType.getElementTypeBitWidth() <= 8) {
    int64_t numWords = llvm::divideCeil(
        vectorType.getNumElements() * vectorType.getElementTypeBitWidth(), 32);
    Type castType = (numWords > 1)
                        ? Type{VectorType::get(numWords, rewriter.getI32Type())}
                        : rewriter.getI32Type();
    return LLVM::BitcastOp::create(rewriter, loc, castType, input);
  }
  return input;
}

Value mlir::amdgpu::castScaleOperand(ConversionPatternRewriter &rewriter,
                                     Location loc, Value input) {
  return TypeSwitch<Type, Value>(input.getType())
      .Case([&](IntegerType) {
        // Handle scalar i8: zero extend to i32.
        return LLVM::ZExtOp::create(rewriter, loc, rewriter.getI32Type(),
                                    input);
      })
      .Case([&](VectorType vectorType) {
        // Handle vector<4xi8> -> i32 or vector<8xi8> -> i64.
        int64_t numElements = vectorType.getNumElements();
        assert((numElements == 4 || numElements == 8) &&
               "scale operand must be a vector of length 4 or 8");
        IntegerType outputType =
            (numElements == 4) ? rewriter.getI32Type() : rewriter.getI64Type();
        return LLVM::BitcastOp::create(rewriter, loc, outputType, input);
      })
      .DefaultUnreachable("unexpected input type for scale operand");
}

bool mlir::amdgpu::typeIsExpectedBf8ForTarget(const ROCDL::TargetInfo &target,
                                              Type type) {
  return (target.hasFnuzFp8() && isa<Float8E5M2FNUZType>(type)) ||
         (target.hasOcpFp8() && isa<Float8E5M2Type>(type));
}

bool mlir::amdgpu::typeIsExpectedFp8ForTarget(const ROCDL::TargetInfo &target,
                                              Type type) {
  return (target.hasFnuzFp8() && isa<Float8E4M3FNUZType>(type)) ||
         (target.hasOcpFp8() && isa<Float8E4M3FNType>(type));
}

std::optional<ROCDL::MatrixFormat>
mlir::amdgpu::smallFloatTypeToMatrixFormat(Type mlirElemType) {
  return llvm::TypeSwitch<Type, std::optional<ROCDL::MatrixFormat>>(
             mlirElemType)
      .Case([](Float8E4M3FNType) { return ROCDL::MatrixFormat::fp8_e4m3; })
      .Case([](Float8E5M2Type) { return ROCDL::MatrixFormat::fp8_e5m2; })
      .Case([](Float6E2M3FNType) { return ROCDL::MatrixFormat::fp6_e2m3; })
      .Case([](Float6E3M2FNType) { return ROCDL::MatrixFormat::fp6_e3m2; })
      .Case([](Float4E2M1FNType) { return ROCDL::MatrixFormat::fp4_e2m1; })
      .Default(std::nullopt);
}

namespace {
struct ConvertAMDGPUToROCDLPass
    : public impl::ConvertAMDGPUToROCDLPassBase<ConvertAMDGPUToROCDLPass> {
  using Base::Base;

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    FailureOr<ROCDL::TargetInfo> targetInfo = ROCDL::TargetInfo::get(
        ROCDL::resolveArchOption(arch, chipset),
        /*waveSize=*/0, [&] { return emitError(UnknownLoc::get(ctx)); });
    if (failed(targetInfo))
      return signalPassFailure();

    RewritePatternSet patterns(ctx);
    LLVMTypeConverter converter(ctx);

    populateAMDGPUToROCDLConversionPatterns(converter, patterns, *targetInfo);
    amdgpu::populateCommonGPUTypeAndAttributeConversions(converter);
    LLVMConversionTarget target(getContext());
    target.addIllegalDialect<::mlir::amdgpu::AMDGPUDialect>();
    target.addLegalDialect<::mlir::LLVM::LLVMDialect>();
    target.addLegalDialect<::mlir::ROCDL::ROCDLDialect>();
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

void mlir::amdgpu::populateCommonGPUTypeAndAttributeConversions(
    TypeConverter &typeConverter) {
  populateGpuMemorySpaceAttributeConversions(
      typeConverter, [](gpu::AddressSpace space) {
        switch (space) {
        case gpu::AddressSpace::Global:
          return ROCDL::ROCDLDialect::kGlobalMemoryAddressSpace;
        case gpu::AddressSpace::Workgroup:
          return ROCDL::ROCDLDialect::kSharedMemoryAddressSpace;
        case gpu::AddressSpace::Private:
          return ROCDL::ROCDLDialect::kPrivateMemoryAddressSpace;
        case gpu::AddressSpace::Constant:
          return ROCDL::ROCDLDialect::kConstantMemoryAddressSpace;
        }
        llvm_unreachable("unknown address space enum value");
      });
  typeConverter.addConversion([](gpu::NamedBarrierType type) {
    return LLVM::LLVMPointerType::get(
        type.getContext(), ROCDL::ROCDLDialect::kBarrierAddressSpace);
  });
}

void mlir::populateAMDGPUTypeAndAttributeConversions(
    TypeConverter &typeConverter) {
  typeConverter.addTypeAttributeConversion(
      [](BaseMemRefType type, amdgpu::AddressSpaceAttr as)
          -> TypeConverter::AttributeConversionResult {
        MLIRContext *ctx = as.getContext();
        Type i64 = IntegerType::get(ctx, 64);
        switch (as.getValue()) {
        case amdgpu::AddressSpace::FatRawBuffer:
          return IntegerAttr::get(i64, 7);
        case amdgpu::AddressSpace::BufferRsrc:
          return IntegerAttr::get(i64, 8);
        case amdgpu::AddressSpace::FatStructuredBuffer:
          return IntegerAttr::get(i64, 9);
        }
        return TypeConverter::AttributeConversionResult::abort();
      });
  typeConverter.addConversion([&](DsBarrierStateType type) -> Type {
    return IntegerType::get(type.getContext(), 64);
  });
  typeConverter.addConversion([&](TDMBaseType type) -> Type {
    Type i32 = IntegerType::get(type.getContext(), 32);
    return typeConverter.convertType(VectorType::get(4, i32));
  });
  typeConverter.addConversion([&](TDMGatherBaseType type) -> Type {
    Type i32 = IntegerType::get(type.getContext(), 32);
    return typeConverter.convertType(VectorType::get(4, i32));
  });
  typeConverter.addConversion(
      [&](TDMDescriptorType type,
          SmallVectorImpl<Type> &result) -> std::optional<LogicalResult> {
        Type i32 = IntegerType::get(type.getContext(), 32);
        Type v4i32 = typeConverter.convertType(VectorType::get(4, i32));
        Type v8i32 = typeConverter.convertType(VectorType::get(8, i32));
        llvm::append_values(result, v4i32, v8i32, v4i32, v4i32);
        return success();
      });

  auto addUnrealizedCast = [](OpBuilder &builder, TypeRange types,
                              ValueRange inputs,
                              Location loc) -> SmallVector<Value> {
    // Only create unrealized_conversion_cast for TDMDescriptorType.
    // All other types which are not expected, should be
    // materialized by other target materialization functions.
    if (inputs.size() != 1)
      return {};

    if (!isa<TDMDescriptorType>(inputs[0].getType()))
      return {};

    auto cast = UnrealizedConversionCastOp::create(builder, loc, types, inputs);
    return cast.getResults();
  };

  typeConverter.addTargetMaterialization(addUnrealizedCast);
}

void mlir::populateAMDGPUToROCDLConversionPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    const ROCDL::TargetInfo &target) {
  populateAMDGPUTypeAndAttributeConversions(converter);
  populateAMDGPUToROCDLBufferPatterns(converter, patterns, target);
  populateAMDGPUToROCDLConvertPatterns(converter, patterns, target);
  populateAMDGPUToROCDLDotPatterns(converter, patterns, target);
  populateAMDGPUToROCDLLDSDMAPatterns(converter, patterns, target);
  populateAMDGPUToROCDLLanePatterns(converter, patterns, target);
  populateAMDGPUToROCDLMemoryPatterns(converter, patterns, target);
  populateAMDGPUToROCDLMfmaPatterns(converter, patterns, target);
  populateAMDGPUToROCDLSchedPatterns(converter, patterns, target);
  populateAMDGPUToROCDLSyncPatterns(converter, patterns, target);
  populateAMDGPUToROCDLWmmaPatterns(converter, patterns, target);
}
