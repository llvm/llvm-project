//===- ROCDLSchedOps.h - ROCDL dialect scheduling ops -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Sched` partition, which
// includes operations used to control instruction scheduling in the compiler
// (such as `rocdl.sched.barrier`) and runtime execution (such as
// `rocdl.s.setprio` and `rocdl.s.nop`).
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLSCHEDOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLSCHEDOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLSchedOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLSCHEDOPS_H_
