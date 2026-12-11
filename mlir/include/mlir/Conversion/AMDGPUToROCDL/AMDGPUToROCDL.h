//===- AMDGPUToROCDL.h - Convert AMDGPU to ROCDL dialect --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef MLIR_CONVERSION_AMDGPUTOROCDL_AMDGPUTOROCDL_H_
#define MLIR_CONVERSION_AMDGPUTOROCDL_AMDGPUTOROCDL_H_

#include "mlir/Dialect/LLVMIR/ROCDLTargetInfo.h"
#include <memory>
#include <string>

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
class TypeConverter;
class Pass;
} // namespace mlir

#define GEN_PASS_DECL_CONVERTAMDGPUTOROCDLPASS
#include "mlir/Conversion/Passes.h.inc"

namespace mlir {
/// Note: This function will also add conversions for the AMDGPU-specific
/// address spaces and types, but those can be added separately using
/// populateAMDGPUTypeAndAttributeConversions().
void populateAMDGPUToROCDLConversionPatterns(LLVMTypeConverter &converter,
                                             RewritePatternSet &patterns,
                                             const ROCDL::TargetInfo &target);

// Functions that add subsets of the conversion patterns corresponding to a
// single ROCDL partition. Unlike populateAMDGPUToROCDLConversionPatterns(),
// they don't implicitly call populateAMDGPUTypeAndAttributeConversions().

void populateAMDGPUToROCDLBufferPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns,
                                         const ROCDL::TargetInfo &target);
void populateAMDGPUToROCDLConvertPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns,
                                          const ROCDL::TargetInfo &target);
void populateAMDGPUToROCDLDotPatterns(const LLVMTypeConverter &converter,
                                      RewritePatternSet &patterns,
                                      const ROCDL::TargetInfo &target);
void populateAMDGPUToROCDLLDSDMAPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns,
                                         const ROCDL::TargetInfo &target);
void populateAMDGPUToROCDLLanePatterns(const LLVMTypeConverter &converter,
                                       RewritePatternSet &patterns,
                                       const ROCDL::TargetInfo &target);
void populateAMDGPUToROCDLMemoryPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns,
                                         const ROCDL::TargetInfo &target);
void populateAMDGPUToROCDLMfmaPatterns(const LLVMTypeConverter &converter,
                                       RewritePatternSet &patterns,
                                       const ROCDL::TargetInfo &target);
void populateAMDGPUToROCDLSchedPatterns(const LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns,
                                        const ROCDL::TargetInfo &target);
void populateAMDGPUToROCDLSyncPatterns(const LLVMTypeConverter &converter,
                                       RewritePatternSet &patterns,
                                       const ROCDL::TargetInfo &target);
void populateAMDGPUToROCDLWmmaPatterns(const LLVMTypeConverter &converter,
                                       RewritePatternSet &patterns,
                                       const ROCDL::TargetInfo &target);

namespace amdgpu {
/// Remap common GPU memory spaces (Workgroup, Private, etc) to LLVM address
/// spaces.
void populateCommonGPUTypeAndAttributeConversions(TypeConverter &typeConverter);
} // namespace amdgpu

/// Remap AMDGPU memory spaces to LLVM address spaces
/// by mapping amdgpu::AddressSpace::fat_raw_buffer to ptr addrspace(7),
/// amdgpu::AddressSpace::buffer_rsrc to ptr addrspace(8), and
/// amdgpu::AddressSpace::fat_strided_buffer to ptr addrspace(9).
void populateAMDGPUTypeAndAttributeConversions(TypeConverter &typeConverter);
} // namespace mlir

#endif // MLIR_CONVERSION_AMDGPUTOROCDL_AMDGPUTOROCDL_H_
