//===- SpliceSpecifier.cpp - SpliceSpecifier AST Node Implementation ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//  This file implements internal methods of SpliceSpecifier.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/SpliceSpecifier.h"
#include "clang/AST/ASTContext.h"

namespace clang {

SpliceSpecifier *SpliceSpecifier::Create(ASTContext &C,
                                         SourceLocation LSpliceLoc,
                                         Expr *Operand,
                                         SourceLocation RSpliceLoc) {
  return new (C) SpliceSpecifier(LSpliceLoc, Operand, RSpliceLoc);
}

} // end namespace clang
