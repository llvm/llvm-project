//===- XeVMAttributes.h - XeVM enums and attributes -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the XeVM dialect enums and attributes.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_XEVMATTRIBUTES_H
#define MLIR_DIALECT_LLVMIR_XEVMATTRIBUTES_H

#include "mlir/Dialect/LLVMIR/XeVMDialectDecl.h"

#include "mlir/Dialect/LLVMIR/XeVMOpsEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "mlir/Dialect/LLVMIR/XeVMOpsAttributes.h.inc"

#endif // MLIR_DIALECT_LLVMIR_XEVMATTRIBUTES_H
