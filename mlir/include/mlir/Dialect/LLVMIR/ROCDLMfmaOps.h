//===- ROCDLMfmaOps.h - ROCDL dialect MFMA ops ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Mfma` partition, which
// holds the matrix fused multiply-add operations available on various gfx9
// chips, including their scaled and sparse variants.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLMFMAOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLMFMAOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLMfmaOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLMFMAOPS_H_
