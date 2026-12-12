//===- AsmPrinterDetail.h - MLIR Assembly Printer details -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This holds the printing helpers that the assembly printer shares with other
// parts of the IR library.
//
//===----------------------------------------------------------------------===//

#ifndef ASMPRINTERDETAIL_H_
#define ASMPRINTERDETAIL_H_

#include "mlir/Support/LLVM.h"

namespace mlir {
namespace detail {
void printFloatValue(const APFloat &apValue, raw_ostream &os,
                     bool *printedHex = nullptr);
} // namespace detail
} // namespace mlir

#endif // ASMPRINTERDETAIL_H_
