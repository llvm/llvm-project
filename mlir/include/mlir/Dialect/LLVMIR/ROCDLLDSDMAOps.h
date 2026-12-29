//===- ROCDLLDSDMAOps.h - ROCDL dialect LDS DMA ops -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `LDSDMA` partition, which
// includes operations related to copying data between global memory and LDS,
// such as `rocdl.load.to.lds` or `rocdl.tensor.store.from.lds`.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLLDSDMAOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLLDSDMAOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLLDSDMAOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLLDSDMAOPS_H_
