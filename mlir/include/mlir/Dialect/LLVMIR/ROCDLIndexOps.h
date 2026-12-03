//===- ROCDLIndexOps.h - ROCDL dialect index ops ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Index` partition, which
// holds operations that read IDs and sizes for the execution hierarchy on the
// GPUs, such as `rocdl.workitem.id.x`.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLINDEXOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLINDEXOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLIndexOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLINDEXOPS_H_
