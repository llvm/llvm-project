//===- ROCDLAttributes.h - ROCDL enums and attributes -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the ROCDL dialect enums and attributes.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_ROCDLATTRIBUTES_H_
#define MLIR_DIALECT_LLVMIR_ROCDLATTRIBUTES_H_

#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/Dialect/LLVMIR/LLVMInterfaces.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialectDecl.h"

#include "mlir/Dialect/LLVMIR/ROCDLOpsEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "mlir/Dialect/LLVMIR/ROCDLOpsAttributes.h.inc"

#endif // MLIR_DIALECT_LLVMIR_ROCDLATTRIBUTES_H_
