//===- PassDetail.h - Optimizer code gen Pass class details -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef OPTMIZER_CODEGEN_PASSDETAIL_H
#define OPTMIZER_CODEGEN_PASSDETAIL_H

#include "mlir/Pass/Pass.h"

#define GEN_PASS_DECL
#include "flang/Optimizer/CodeGen/CGPasses.h.inc"

#endif // OPTMIZER_CODEGEN_PASSDETAIL_H
