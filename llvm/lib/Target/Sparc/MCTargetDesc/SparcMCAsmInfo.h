//===- SparcMCAsmInfo.h - Sparc asm properties -----------------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the declaration of the SparcMCAsmInfo class.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_SPARC_MCTARGETDESC_SPARCMCASMINFO_H
#define LLVM_LIB_TARGET_SPARC_MCTARGETDESC_SPARCMCASMINFO_H

#include "llvm/MC/MCAsmInfoELF.h"

namespace llvm {

class MCExpr;
class Triple;

class SparcELFMCAsmInfo : public MCAsmInfoELF {
public:
  explicit SparcELFMCAsmInfo(const Triple &TheTriple,
                             const MCTargetOptions &Options);
};

namespace Sparc {
uint16_t parseSpecifier(StringRef name);
uint16_t parseDataSpecifier(StringRef name);
StringRef getSpecifierName(uint16_t S);
// R_SPARC_OLO10 is %lo(expr)+N, with the constant N held in the upper 24 bits
// of the relocation type. These return expr and N of such an expression.
const MCExpr *getOLO10Operand(const MCExpr *E);
int64_t getOLO10Addend(const MCExpr *E);
} // namespace Sparc

} // end namespace llvm

#endif // LLVM_LIB_TARGET_SPARC_MCTARGETDESC_SPARCMCASMINFO_H
