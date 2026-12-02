//===- DotPatterns.cpp - AMDGPU dot ops to ROCDL ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the lowering of the AMDGPU dialect ops that lower to
// the ROCDL dialect's `Dot` op partition: dot products, which is `amdgpu.dot`.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.h"

#include "AMDGPUToROCDLPatterns.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDotOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/Support/Casting.h"
#include <optional>

using namespace mlir;
using namespace mlir::amdgpu;

namespace {
enum class DotFamily {
  /// ROCDL_Dot_IntrOp: single `clamp` attribute.
  Clamp,
  /// ROCDL_Dot_NoClamp_IntrOp: no attributes.
  NoClamp,
  /// ROCDL_Sudot_IntrOp: `signA`, `signB`, and `clamp` attributes.
  Sudot,
};

static std::optional<std::pair<StringRef, DotFamily>>
dotOpToIntrinsic(DotOp op, const ROCDL::TargetInfo &target) {
  Type aElem = cast<VectorType>(op.getSourceA().getType()).getElementType();
  Type bElem = cast<VectorType>(op.getSourceB().getType()).getElementType();
  Type dest = op.getDestC().getType();
  bool uA = op.getUnsignedA();
  bool uB = op.getUnsignedB();

  // f16 x f16 -> f32 / f16.
  if (aElem.isF16() && bElem.isF16()) {
    if (dest.isF32() && target.has(llvm::AMDGPU::FEAT_DOT10_INSTS))
      return {{ROCDL::fdot2::getOperationName(), DotFamily::Clamp}};
    if (dest.isF16() && target.has(llvm::AMDGPU::FEAT_DOT9_INSTS))
      return {{ROCDL::fdot2_f16_f16::getOperationName(), DotFamily::NoClamp}};
    return std::nullopt;
  }

  // bf16 x bf16 -> f32 / bf16.
  if (aElem.isBF16() && bElem.isBF16()) {
    if (dest.isF32() && target.has(llvm::AMDGPU::FEAT_DOT12_INSTS))
      return {{ROCDL::fdot2_f32_bf16::getOperationName(), DotFamily::Clamp}};
    if (dest.isBF16() && target.has(llvm::AMDGPU::FEAT_DOT9_INSTS))
      return {{ROCDL::fdot2_bf16_bf16::getOperationName(), DotFamily::NoClamp}};
    return std::nullopt;
  }

  // Integer sources -> i32.
  if (isa<IntegerType>(aElem) && isa<IntegerType>(bElem) &&
      dest.isInteger(32)) {
    bool mixedSign = (uA != uB);
    unsigned elemWidth = aElem.getIntOrFloatBitWidth();

    if (mixedSign) {
      if (!target.has(llvm::AMDGPU::FEAT_DOT8_INSTS))
        return std::nullopt;
      StringRef name;
      switch (elemWidth) {
      case 8:
        name = ROCDL::sudot4::getOperationName();
        break;
      case 4:
        name = ROCDL::sudot8::getOperationName();
        break;
      default:
        return std::nullopt;
      }
      return {{name, DotFamily::Sudot}};
    }

    StringRef name;
    bool supported = false;
    switch (elemWidth) {
    case 16:
      supported = target.has(llvm::AMDGPU::FEAT_DOT2_INSTS);
      name = uA ? ROCDL::udot2::getOperationName()
                : ROCDL::sdot2::getOperationName();
      break;
    case 8:
      supported = uA ? target.has(llvm::AMDGPU::FEAT_DOT7_INSTS)
                     : target.has(llvm::AMDGPU::FEAT_DOT1_INSTS) ||
                           target.has(llvm::AMDGPU::FEAT_DOT8_INSTS);
      name = uA ? ROCDL::udot4::getOperationName()
                : ROCDL::sdot4::getOperationName();
      break;
    case 4:
      supported = uA ? target.has(llvm::AMDGPU::FEAT_DOT7_INSTS)
                     : target.has(llvm::AMDGPU::FEAT_DOT1_INSTS) ||
                           target.has(llvm::AMDGPU::FEAT_DOT8_INSTS);
      name = uA ? ROCDL::udot8::getOperationName()
                : ROCDL::sdot8::getOperationName();
      break;
    default:
      return std::nullopt;
    }
    if (!supported)
      return std::nullopt;
    return {{name, DotFamily::Clamp}};
  }

  // fp8/bf8 x fp8/bf8 -> f32.
  bool aIsFp8 = isa<Float8E4M3FNType>(aElem);
  bool aIsBf8 = isa<Float8E5M2Type>(aElem);
  bool bIsFp8 = isa<Float8E4M3FNType>(bElem);
  bool bIsBf8 = isa<Float8E5M2Type>(bElem);
  if ((aIsFp8 || aIsBf8) && (bIsFp8 || bIsBf8) && dest.isF32()) {
    if (!target.has(llvm::AMDGPU::FEAT_DOT11_INSTS))
      return std::nullopt;
    StringRef name;
    if (aIsFp8 && bIsFp8)
      name = ROCDL::dot4_f32_fp8_fp8::getOperationName();
    else if (aIsFp8 && bIsBf8)
      name = ROCDL::dot4_f32_fp8_bf8::getOperationName();
    else if (aIsBf8 && bIsFp8)
      name = ROCDL::dot4_f32_bf8_fp8::getOperationName();
    else
      name = ROCDL::dot4_f32_bf8_bf8::getOperationName();
    return {{name, DotFamily::NoClamp}};
  }

  return std::nullopt;
}

struct DotOpLowering : public ConvertOpToLLVMPattern<DotOp> {
  DotOpLowering(const LLVMTypeConverter &converter,
                const ROCDL::TargetInfo &target)
      : ConvertOpToLLVMPattern<DotOp>(converter), target(target) {}

  ROCDL::TargetInfo target;

  LogicalResult
  matchAndRewrite(DotOp op, DotOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    std::optional<std::pair<StringRef, DotFamily>> maybeIntrinsic =
        dotOpToIntrinsic(op, target);
    if (!maybeIntrinsic)
      return op.emitOpError("no intrinsic matching dot on the given chipset: ")
             << op.getSourceA().getType() << " * " << op.getSourceB().getType()
             << " + " << op.getDestC().getType();

    auto [intrinsicName, family] = maybeIntrinsic.value();

    Value a = convertPackedVectorOperand(rewriter, loc, adaptor.getSourceA());
    Value b = convertPackedVectorOperand(rewriter, loc, adaptor.getSourceB());
    Value c = adaptor.getDestC();

    SmallVector<NamedAttribute, 3> attrs;
    if (family == DotFamily::Sudot) {
      attrs.push_back(rewriter.getNamedAttr(
          "signA", rewriter.getBoolAttr(!op.getUnsignedA())));
      attrs.push_back(rewriter.getNamedAttr(
          "signB", rewriter.getBoolAttr(!op.getUnsignedB())));
    }

    if (family != DotFamily::NoClamp && op.getClamp())
      attrs.push_back(
          rewriter.getNamedAttr("clamp", rewriter.getBoolAttr(true)));

    Type resultType = typeConverter->convertType(op.getDestD().getType());

    OperationState loweredOp(loc, intrinsicName);
    loweredOp.addTypes(resultType);
    loweredOp.addOperands({a, b, c});
    loweredOp.addAttributes(attrs);
    Operation *lowered = rewriter.create(loweredOp);
    rewriter.replaceOp(op, lowered->getResults());
    return success();
  }
};
} // namespace

void mlir::populateAMDGPUToROCDLDotPatterns(const LLVMTypeConverter &converter,
                                            RewritePatternSet &patterns,
                                            const ROCDL::TargetInfo &target) {
  patterns.add<DotOpLowering>(converter, target);
}
