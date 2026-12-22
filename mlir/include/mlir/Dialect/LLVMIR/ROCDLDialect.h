//===- ROCDLDialect.h - MLIR ROCDL IR dialect -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ROCDL dialect in MLIR with all its ops, attributes
// and enums. The ROCDL dialect contains MLIR-based wrappers around
// AMDGPU-specific LLVM intrinsics and attributes, as well as some wrappers
// around the ROCm device libraries.
//
// Unfortunately there does not exists a formal definition of ROCDL IR that be
// pointed to here. However the following links contain more information about
// ROCDL (ROCm-Device-Library)
//
// https://github.com/ROCm/llvm-project/blob/amd-staging/amd/device-libs/doc/OCML.md
// https://github.com/ROCm/llvm-project/blob/amd-staging/amd/device-libs/doc/OCKL.md
// https://llvm.org/docs/AMDGPUUsage.html
//
// Prefer the narrower headers: this umbrella header only exists for
// compatibility. Including all ops of the ROCDL dialect is expensive to
// compile, so include this header only if most of the headers below are
// needed anyway. Otherwise include:
//  - ROCDLDialectDecl.h for the dialect declaration,
//  - ROCDLAttributes.h for its attributes and enums,
//  - ROCDL<Partition>Ops.h for the ops of an op partition, such as
//    ROCDLIndexOps.h for `rocdl.workitem.id.x` and ROCDLMfmaOps.h for
//    `rocdl.mfma.f32.32x32x8f16`.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLDIALECT_H_
#define MLIR_DIALECT_LLVMIR_ROCDLDIALECT_H_

#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialectDecl.h"

///// Ops /////
#include "mlir/Dialect/LLVMIR/ROCDLBufferOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLConvertOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLDeprecatedOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLDotOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLIndexOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLLDSDMAOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLLaneOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLMathOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLMemoryOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLMfmaOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLSchedOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLSyncOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLWmmaOps.h"

#endif /* MLIR_DIALECT_LLVMIR_ROCDLDIALECT_H_ */
