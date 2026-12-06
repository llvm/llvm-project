//===- ROCDLMathOps.h - ROCDL dialect math ops ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Math` partition, which
// includes intrinsics for floating-point math operations. LLVM intrinsics
// should generally be used, but these operations are provided to allow access
// to operations that either have slightly nonstandard semantics or that need to
// go through the device libraries.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLMATHOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLMATHOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLMathOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLMATHOPS_H_
