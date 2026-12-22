//===-- XeVMDialect.h - MLIR XeVM target definitions ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the XeVM dialect with all its ops, attributes and enums.
//
// Including the XeVM ops is expensive to compile. If the ops are not needed,
// include instead:
//  - XeVMDialectDecl.h for the dialect declaration,
//  - XeVMAttributes.h for its attributes and enums.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LLVMIR_XEVMDIALECT_H_
#define MLIR_DIALECT_LLVMIR_XEVMDIALECT_H_

#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/Dialect/LLVMIR/XeVMAttributes.h"
#include "mlir/Dialect/LLVMIR/XeVMDialectDecl.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/LLVMIR/XeVMOps.h.inc"

#endif /* MLIR_DIALECT_LLVMIR_XEVMDIALECT_H_ */
