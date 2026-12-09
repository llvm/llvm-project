//===- ROCDLDeprecatedOps.h - ROCDL dialect deprecated ops ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Deprecated` partition,
// where deprecated intrinsics are placed so they don't blow up build times for
// people who don't need them.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLDEPRECATEDOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLDEPRECATEDOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLDeprecatedOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLDEPRECATEDOPS_H_
