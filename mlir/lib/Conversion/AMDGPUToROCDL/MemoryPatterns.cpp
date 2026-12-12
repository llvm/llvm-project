//===- MemoryPatterns.cpp - AMDGPU memory ops to ROCDL ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the lowering of the AMDGPU dialect ops that lower to
// the ROCDL dialect's `Memory` op partition: other memory accesses, such as
// `amdgpu.transpose_load` and `amdgpu.global_prefetch`.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.h"

#include "AMDGPUToROCDLPatterns.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMConversionOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLMemoryOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "../LLVMCommon/MemRefDescriptor.h"

#include "llvm/Support/Casting.h"
#include <cstdint>

using namespace mlir;
using namespace mlir::amdgpu;

namespace {
struct TransposeLoadOpLowering
    : public ConvertOpToLLVMPattern<TransposeLoadOp> {
  TransposeLoadOpLowering(const LLVMTypeConverter &converter,
                          const ROCDL::TargetInfo &target)
      : ConvertOpToLLVMPattern<TransposeLoadOp>(converter), target(target) {}

  ROCDL::TargetInfo target;

  LogicalResult
  matchAndRewrite(TransposeLoadOp op, TransposeLoadOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!target.has(llvm::AMDGPU::FEAT_GFX950_INSTS) &&
        !target.has(llvm::AMDGPU::FEAT_GFX1250_INSTS))
      return op.emitOpError(
          "transpose_load is only supported on gfx950 and gfx1250+");

    Location loc = op.getLoc();
    auto srcMemRefType = cast<MemRefType>(op.getSrc().getType());

    // Elements in subbyte memrefs are stored non-contiguously,
    // reject if source is sub-byte memref. Use emulated memrefs instead.
    size_t srcElementSize =
        srcMemRefType.getElementType().getIntOrFloatBitWidth();
    if (srcElementSize < 8)
      return op.emitOpError("Expect source memref to have at least 8 bits "
                            "element size, got ")
             << srcElementSize;

    auto resultType = cast<VectorType>(op.getResult().getType());
    Value srcPtr =
        getStridedElementPtr(rewriter, loc, srcMemRefType, adaptor.getSrc(),
                             (adaptor.getSrcIndices()));

    size_t numElements = resultType.getNumElements();
    size_t elementTypeSize =
        resultType.getElementType().getIntOrFloatBitWidth();

    Type llvmResultType = typeConverter->convertType(resultType);
    // ROCDL transpose load intrinsics return vectors of 32-bit integers for
    // sub-16-bit element types, and otherwise return the converted result type.
    Type rocdlResultType =
        elementTypeSize < 16
            ? VectorType::get((numElements * elementTypeSize) / 32,
                              rewriter.getIntegerType(32))
            : llvmResultType;

    auto emitNumElementsError = [&](size_t expected, StringRef chipsetName) {
      return op.emitOpError()
             << elementTypeSize << "-bit transpose_load requires " << expected
             << " elements on " << chipsetName;
    };

    Value intrinsic;
    if (target.has(llvm::AMDGPU::FEAT_GFX1250_INSTS)) {
      switch (elementTypeSize) {
      case 4: {
        if (numElements != 16)
          return emitNumElementsError(16, "gfx1250+");
        intrinsic =
            ROCDL::DsLoadTr4_B64::create(rewriter, loc, rocdlResultType, srcPtr,
                                         /*alias_scopes=*/{},
                                         /*noalias_scopes=*/{}, /*tbaa=*/{})
                .getResult();
        break;
      }
      case 6: {
        if (numElements != 16)
          return emitNumElementsError(16, "gfx1250+");
        intrinsic =
            ROCDL::DsLoadTr6_B96::create(rewriter, loc, rocdlResultType, srcPtr,
                                         /*alias_scopes=*/{},
                                         /*noalias_scopes=*/{}, /*tbaa=*/{})
                .getResult();
        break;
      }
      case 8: {
        if (numElements != 8)
          return emitNumElementsError(8, "gfx1250+");
        intrinsic =
            ROCDL::DsLoadTr8_B64::create(rewriter, loc, rocdlResultType, srcPtr,
                                         /*alias_scopes=*/{},
                                         /*noalias_scopes=*/{}, /*tbaa=*/{})
                .getResult();
        break;
      }
      case 16: {
        if (numElements != 8)
          return emitNumElementsError(8, "gfx1250+");
        intrinsic = ROCDL::DsLoadTr16_B128::create(
                        rewriter, loc, rocdlResultType, srcPtr,
                        /*alias_scopes=*/{}, /*noalias_scopes=*/{}, /*tbaa=*/{})
                        .getResult();
        break;
      }
      default:
        return op.emitOpError("Unsupported element size for transpose load");
      }
    } else {
      switch (elementTypeSize) {
      case 4: {
        if (numElements != 16)
          return emitNumElementsError(16, "gfx950");
        intrinsic = ROCDL::ds_read_tr4_b64::create(
                        rewriter, loc, rocdlResultType, srcPtr,
                        /*alias_scopes=*/{}, /*noalias_scopes=*/{}, /*tbaa=*/{})
                        .getResult();
        break;
      }
      case 6: {
        if (numElements != 16)
          return emitNumElementsError(16, "gfx950");
        intrinsic = ROCDL::ds_read_tr6_b96::create(
                        rewriter, loc, rocdlResultType, srcPtr,
                        /*alias_scopes=*/{}, /*noalias_scopes=*/{}, /*tbaa=*/{})
                        .getResult();
        break;
      }
      case 8: {
        if (numElements != 8)
          return emitNumElementsError(8, "gfx950");
        intrinsic = ROCDL::ds_read_tr8_b64::create(
                        rewriter, loc, rocdlResultType, srcPtr,
                        /*alias_scopes=*/{}, /*noalias_scopes=*/{}, /*tbaa=*/{})
                        .getResult();
        break;
      }
      case 16: {
        if (numElements != 4)
          return emitNumElementsError(4, "gfx950");
        intrinsic = ROCDL::ds_read_tr16_b64::create(
                        rewriter, loc, rocdlResultType, srcPtr,
                        /*alias_scopes=*/{}, /*noalias_scopes=*/{}, /*tbaa=*/{})
                        .getResult();
        break;
      }
      default:
        return op.emitOpError("Unsupported element size for transpose load");
      }
    }

    assert(intrinsic && "expected ROCDL transpose load intrinsic");
    if (intrinsic.getType() == llvmResultType) {
      rewriter.replaceOp(op, intrinsic);
      return success();
    }
    rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, llvmResultType, intrinsic);
    return success();
  }
};

struct GlobalTransposeLoadOpLowering
    : public ConvertOpToLLVMPattern<GlobalTransposeLoadOp> {
  GlobalTransposeLoadOpLowering(const LLVMTypeConverter &converter,
                                const ROCDL::TargetInfo &target)
      : ConvertOpToLLVMPattern<GlobalTransposeLoadOp>(converter),
        target(target) {}

  ROCDL::TargetInfo target;

  LogicalResult
  matchAndRewrite(GlobalTransposeLoadOp op,
                  GlobalTransposeLoadOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!target.has(llvm::AMDGPU::FEAT_GFX12_INSTS))
      return op.emitOpError(
          "global_transpose_load is only supported on gfx1200+");

    Location loc = op.getLoc();
    auto srcMemRefType = cast<MemRefType>(op.getSrc().getType());
    auto resultType = cast<VectorType>(op.getResult().getType());

    Value srcPtr = getStridedElementPtr(
        rewriter, loc, srcMemRefType, adaptor.getSrc(), adaptor.getSrcIndices(),
        LLVM::GEPNoWrapFlags::inbounds | LLVM::GEPNoWrapFlags::nuw);

    size_t numElements = resultType.getNumElements();
    size_t elementTypeSize =
        resultType.getElementType().getIntOrFloatBitWidth();

    // ROCDL global transpose load intrinsics return vectors of i32 for
    // sub-16-bit elements, matching the LDS lowering convention.
    Type rocdlResultType =
        elementTypeSize < 16
            ? VectorType::get((numElements * elementTypeSize) / 32,
                              rewriter.getIntegerType(32))
            : typeConverter->convertType(resultType);
    Type llvmResultType = typeConverter->convertType(resultType);

    switch (elementTypeSize) {
    case 4: {
      assert(numElements == 16);
      if (!target.has(llvm::AMDGPU::FEAT_GFX1250_INSTS))
        return op.emitOpError("4-bit global_transpose_load requires gfx1250+");
      auto rocdlOp = ROCDL::GlobalLoadTr4_B64::create(
          rewriter, loc, rocdlResultType, srcPtr, ArrayAttr{}, ArrayAttr{},
          ArrayAttr{});
      rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, llvmResultType, rocdlOp);
      break;
    }
    case 6: {
      assert(numElements == 16);
      if (!target.has(llvm::AMDGPU::FEAT_GFX1250_INSTS))
        return op.emitOpError("6-bit global_transpose_load requires gfx1250+");
      auto rocdlOp = ROCDL::GlobalLoadTr6_B96::create(
          rewriter, loc, rocdlResultType, srcPtr, ArrayAttr{}, ArrayAttr{},
          ArrayAttr{});
      rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, llvmResultType, rocdlOp);
      break;
    }
    case 8: {
      assert(numElements == 8);
      auto rocdlOp = ROCDL::GlobalLoadTr8_B64::create(
          rewriter, loc, rocdlResultType, srcPtr, ArrayAttr{}, ArrayAttr{},
          ArrayAttr{});
      rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, llvmResultType, rocdlOp);
      break;
    }
    case 16: {
      assert(numElements == 8);
      rewriter.replaceOpWithNewOp<ROCDL::GlobalLoadTr8_B128>(
          op, llvmResultType, srcPtr, ArrayAttr{}, ArrayAttr{}, ArrayAttr{});
      break;
    }
    default:
      return op.emitOpError(
          "unsupported element size for global transpose load");
    }
    return success();
  }
};

struct GlobalPrefetchOpLowering
    : public ConvertOpToLLVMPattern<GlobalPrefetchOp> {
  GlobalPrefetchOpLowering(const LLVMTypeConverter &converter,
                           const ROCDL::TargetInfo &target)
      : ConvertOpToLLVMPattern<GlobalPrefetchOp>(converter), target(target) {}

  LogicalResult
  matchAndRewrite(GlobalPrefetchOp op, GlobalPrefetchOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!target.has(llvm::AMDGPU::FEAT_GFX1250_INSTS))
      return op->emitOpError("is only supported on gfx1250+");

    const bool isSpeculative = op.getSpeculative();
    const int32_t immArgValue = getGlobalPrefetchLLVMEncoding(
        op.getTemporalHint(), op.getCacheScope(), isSpeculative);
    // amdgpu.global_prefetch is gfx1250+, so its policy bits use gfx12
    // encoding.
    Attribute cachePolicy = ROCDL::Gfx12CachePolicyAttr::get(
        rewriter.getContext(),
        static_cast<ROCDL::Gfx12CachePolicy>(immArgValue));

    ValueRange indices = adaptor.getIndices();
    Value memRef = adaptor.getSrc();
    MemRefDescriptor descriptor(memRef);
    MemRefType memRefType = op.getSrc().getType();
    Location loc = op->getLoc();
    auto inboundsFlags = isSpeculative ? LLVM::GEPNoWrapFlags::none
                                       : LLVM::GEPNoWrapFlags::inbounds |
                                             LLVM::GEPNoWrapFlags::nuw;
    Value prefetchPtr = getStridedElementPtr(
        rewriter, loc, memRefType, descriptor, indices, inboundsFlags);

    rewriter.replaceOpWithNewOp<ROCDL::GlobalPrefetchOp>(
        op, prefetchPtr, cachePolicy, mlir::ArrayAttr{}, mlir::ArrayAttr{},
        mlir::ArrayAttr{});
    return success();
  }

private:
  ROCDL::TargetInfo target;
};
} // namespace

void mlir::populateAMDGPUToROCDLMemoryPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns,
    const ROCDL::TargetInfo &target) {
  patterns.add<TransposeLoadOpLowering, GlobalTransposeLoadOpLowering,
               GlobalPrefetchOpLowering>(converter, target);
}
