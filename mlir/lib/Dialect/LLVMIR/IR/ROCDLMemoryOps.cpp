//===- ROCDLMemoryOps.cpp - ROCDL dialect memory ops ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/LLVMIR/ROCDLMemoryOps.h"

#include "IR/ROCDLOps.h"

using namespace mlir;
using namespace mlir::ROCDL;

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLMemoryOps.cpp.inc"
