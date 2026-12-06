//===- ROCDLConvertOps.h - ROCDL dialect conversion ops ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Convert` partition, which
// contains operations that convert between specialized types, like
// `rocdl.cvt.pkrtz` and the scaled `rocdl.cvt.scalef32.*` operations. These are
// separated from other math operations since scaled float conversions are
// generally handled separately from them.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLCONVERTOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLCONVERTOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLConvertOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLCONVERTOPS_H_
