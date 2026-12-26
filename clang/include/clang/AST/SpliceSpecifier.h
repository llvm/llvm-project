//===- SpliceSpecifier.h - Representation of splice-specifiers --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//  This file defines SpliceSpecifier for splice-specifiers.
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_CLANG_AST_SPLICESPECIFIER_H
#define LLVM_CLANG_AST_SPLICESPECIFIER_H

#include "clang/Basic/SourceLocation.h"

namespace clang {

class ASTContext;
class Expr;

/// Represents a splice-specifier (C++26 [basic.splice])
///
/// splice-specifier:
///   [: constant-expression :]
class alignas(void *) SpliceSpecifier {
  SourceLocation LSpliceLoc;
  Expr *Operand;
  SourceLocation RSpliceLoc;

  SpliceSpecifier(SourceLocation LSpliceLoc, Expr *Operand,
                  SourceLocation RSpliceLoc)
      : LSpliceLoc(LSpliceLoc), Operand(Operand), RSpliceLoc(RSpliceLoc) {}

public:
  static SpliceSpecifier *Create(ASTContext &C, SourceLocation LSpliceLoc,
                                 Expr *Operand, SourceLocation RSpliceLoc);

  Expr *getOperand() const { return Operand; }

  SourceLocation getLSpliceLoc() const { return LSpliceLoc; }
  SourceLocation getRSpliceLoc() const { return RSpliceLoc; }

  SourceLocation getBeginLoc() const { return LSpliceLoc; }
  SourceLocation getEndLoc() const { return RSpliceLoc; }
  SourceRange getSourceRange() const {
    return SourceRange(LSpliceLoc, RSpliceLoc);
  }
};

} // namespace clang

#endif // LLVM_CLANG_AST_SPLICESPECIFIER_H
