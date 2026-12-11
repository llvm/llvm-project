//===- ROCDLSyncOps.h - ROCDL dialect synchronization ops -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Sync` partition, which
// includes operations related to barriers and memory counter waits, such as
// `rocdl.s.barrier` and `rocdl.asyncmark`. Some of these operations are
// low-level and may violate the LLVM memory model if used incorrectly; please
// take care.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLSYNCOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLSYNCOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLSyncOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLSYNCOPS_H_
