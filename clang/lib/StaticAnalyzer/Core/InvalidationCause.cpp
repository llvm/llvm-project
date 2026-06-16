//===- InvalidationCause.cpp - Cause of a region invalidation -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/StaticAnalyzer/Core/PathSensitive/InvalidationCause.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Expr.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/InterleavedRange.h"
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

void InvalidationCause::dumpToStream(raw_ostream &OS,
                                     const ASTContext *Ctx) const {
  switch (K) {
  case UnmodeledCallKind:
    OS << "unmodeled-call";
    break;
  case UnmodeledExprKind:
    OS << "unmodeled-expr";
    break;
  case LoopWideningKind:
    OS << "loop-widening";
    break;
  }

  SmallVector<std::string, 2> Parts;
  // The statement class is the only thing telling unmodeled exprs apart.
  if (K == UnmodeledExprKind)
    Parts.push_back(S->getStmtClassName());
  if (S && Ctx)
    Parts.push_back("S" + std::to_string(S->getID(*Ctx)));

  if (!Parts.empty())
    OS << interleaved(Parts, /*Separator=*/" ", /*Prefix=*/"(", /*Suffix=*/")");
}

UnmodeledCall::UnmodeledCall(const Expr *Origin)
    : InvalidationCause(UnmodeledCallKind, Origin) {}

const Expr *UnmodeledCall::getOriginExpr() const {
  return cast_or_null<Expr>(getStmt());
}

const CallExpr *UnmodeledCall::getCallExpr() const {
  return dyn_cast_or_null<CallExpr>(getStmt());
}

void UnmodeledCall::Profile(llvm::FoldingSetNodeID &ID, const Expr *Origin) {
  InvalidationCause::Profile(ID, UnmodeledCallKind, Origin);
}
