//===- ROCDLBufferOps.h - ROCDL dialect buffer ops --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Buffer` partition, which
// deal with buffer resource (V#) creation and the loads, stores and atomics on
// those resources, such as `rocdl.make.buffer.rsrc` and
// `rocdl.raw.ptr.buffer.load`.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLBUFFEROPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLBUFFEROPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLBufferOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLBUFFEROPS_H_
