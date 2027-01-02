//===- ROCDLWmmaOps.h - ROCDL dialect WMMA ops ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Wmma` partition, which
// contains the wave matrix multiply-accumulate (WMMA) ops that began to be
// introduced in gfx11, including their scaled and sparse variants.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLWMMAOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLWMMAOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLWmmaOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLWMMAOPS_H_
