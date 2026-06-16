//===- InvalidationCause.cpp - Cause of a region invalidation -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/StaticAnalyzer/Core/PathSensitive/InvalidationCause.h"
#include "clang/AST/Expr.h"
#include "llvm/Support/raw_ostream.h"

using namespace clang;
using namespace ento;

LLVM_DUMP_METHOD void InvalidationCause::dump() const {
  dumpToStream(llvm::errs());
}

raw_ostream &ento::operator<<(raw_ostream &OS, const InvalidationCause &C) {
  C.dumpToStream(OS);
  return OS;
}

void InvalidationCause::dumpToStream(raw_ostream &OS) const {
  switch (K) {
  case UnmodeledCallKind:
    OS << "unmodeled-call";
    break;
  case UnmodeledExprKind:
    OS << "unmodeled-expr " << S->getStmtClassName();
    break;
  case LoopWideningKind:
    OS << "loop-widening";
    break;
  }
}

UnmodeledCall::UnmodeledCall(const CallExpr *CE)
    : InvalidationCause(UnmodeledCallKind, CE) {}

const CallExpr *UnmodeledCall::getCallExpr() const {
  return cast_or_null<CallExpr>(getStmt());
}

void UnmodeledCall::Profile(llvm::FoldingSetNodeID &ID, const CallExpr *CE) {
  InvalidationCause::Profile(ID, UnmodeledCallKind, CE);
}
