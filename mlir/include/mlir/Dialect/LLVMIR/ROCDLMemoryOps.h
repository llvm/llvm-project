//===- ROCDLMemoryOps.h - ROCDL dialect memory ops --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Memory` partition, which
// holds memory operations that don't fit in the `Buffer` or `LDSDMA`
// partitions, such as transposing loads and prefetches.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLMEMORYOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLMEMORYOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLMemoryOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLMEMORYOPS_H_
