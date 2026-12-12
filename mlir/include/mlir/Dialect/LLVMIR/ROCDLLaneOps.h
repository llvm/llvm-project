//===- ROCDLLaneOps.h - ROCDL dialect cross-lane ops ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ops of the ROCDL dialect's `Lane` partition, which
// contains operations used for cross-lane communication, such as
// `rocdl.readlane` or `rocdl.update.dpp`.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLLANEOPS_H_
#define MLIR_DIALECT_LLVMIR_ROCDLLANEOPS_H_

#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/ROCDLAttributes.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLLaneOps.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLLANEOPS_H_
