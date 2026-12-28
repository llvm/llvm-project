//===- AMDGPUToROCDLPatterns.h - AMDGPU to ROCDL internals ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the helpers shared between the source files of the
// AMDGPU to ROCDL conversion. The patterns of the conversion are split into
// one source file per ROCDL dialect op partition that they lower to, so that
// each file only includes the ROCDL ops it needs.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LIB_CONVERSION_AMDGPUTOROCDL_AMDGPUTOROCDLPATTERNS_H
#define MLIR_LIB_CONVERSION_AMDGPUTOROCDL_AMDGPUTOROCDLPATTERNS_H

#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"
#include "mlir/Dialect/LLVMIR/ROCDLTargetInfo.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"

#include <cstdint>
#include <optional>

namespace mlir {
class ConversionPatternRewriter;

namespace amdgpu {
//===----------------------------------------------------------------------===//
// Helpers used by the patterns of more than one partition
//===----------------------------------------------------------------------===//

Value createI32Constant(ConversionPatternRewriter &rewriter, Location loc,
                        int32_t value);

Value createI64Constant(ConversionPatternRewriter &rewriter, Location loc,
                        int64_t value);

/// Pack small float vector operands (fp4/fp6/fp8/bf16) into the format
/// expected by scaled matrix multiply intrinsics (MFMA/WMMA).
///
/// Specifically:
/// 1. If the element type is bfloat16, bitcast it to i16 unless rocdl intrinsic
/// allows bf16. Newer MFMAs support bf16 types on operand, check
/// IntrinsicsAMDGPU.td file for reference.
/// 2. If instead we have a more than 64-bit quantity, use a <N / 4 x i32>
/// instead, which is what the f8f6f4 intrinsics use.
/// 3. If `input` is a vector of N <= 8 bytes, bitcast it to a (N * 8)-bit
/// integer.
///
/// Note that the type of `input` has already been LLVM type converted:
/// therefore 8-bit and smaller floats are represented as their corresponding
/// `iN` integers.
Value packSmallFloatVectorOperand(ConversionPatternRewriter &rewriter,
                                  Location loc, Value input,
                                  bool allowBf16 = true);

/// Converts packed vector operands to the expected ROCDL types.
Value convertPackedVectorOperand(ConversionPatternRewriter &rewriter,
                                 Location loc, Value input,
                                 bool allowBf16 = true);

/// Converts the scaled MFMA/WMMA operands, `scalesA` and `scalesB`, from MLIR
/// AMDGPU dialect convention to ROCDL and LLVM AMDGPU intrinsics convention.
///
/// Specifically:
/// 1. If `input` is a i8 value, zero extend it to i32
/// 2. If `input` is a vector of length 4 or 8 and type i8, cast it to i32
///
/// Note that the type of `input` has already been LLVM type converted:
/// therefore 8-bit and smaller floats are represented as their corresponding
/// `iN` integers.
Value castScaleOperand(ConversionPatternRewriter &rewriter, Location loc,
                       Value input);

/// Return true if `type` is the E5M2 variant of an 8-bit float that is
/// supported by the `_bf8` instructions on `target`.
bool typeIsExpectedBf8ForTarget(const ROCDL::TargetInfo &target, Type type);

/// Return true if `type` is the E4M3FN variant of an 8-bit float that is
/// supported by the `_fp8` instructions on `target`.
bool typeIsExpectedFp8ForTarget(const ROCDL::TargetInfo &target, Type type);

std::optional<ROCDL::MatrixFormat>
smallFloatTypeToMatrixFormat(Type mlirElemType);
} // namespace amdgpu
} // namespace mlir

#endif // MLIR_LIB_CONVERSION_AMDGPUTOROCDL_AMDGPUTOROCDLPATTERNS_H
