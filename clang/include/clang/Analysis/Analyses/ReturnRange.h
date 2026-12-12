//===- ReturnRange.h - Return value range analysis --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Helpers and CFG-based verification for the return_range attribute, which
// specifies an inclusive integer range for a function's return value.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_ANALYSIS_ANALYSES_RETURNRANGE_H
#define LLVM_CLANG_ANALYSIS_ANALYSES_RETURNRANGE_H

#include "clang/AST/Type.h"
#include "clang/Basic/SourceLocation.h"
#include "llvm/ADT/APSInt.h"
#include <optional>
#include <utility>

namespace clang {

class ASTContext;
class AnalysisDeclContext;
class CallExpr;
class Decl;
class ReturnRangeAttr;

namespace threadSafety {
class ThreadSafetyCache;
}

namespace returnRange {

/// Whether \p Ty is a valid return type for the return_range attribute
/// (a non-boolean integer or unscoped enumeration type).
bool isReturnRangeReturnType(QualType Ty);

/// Whether \p V fits in a signed or unsigned 64-bit integer
/// (INT64_MIN <= V <= UINT64_MAX).
bool fitsIn64BitInt(const llvm::APSInt &V);

/// Evaluates the inclusive bounds [Min, Max] of \p A if both arguments are
/// non-dependent non-boolean integer or unscoped enumeration constant
/// expressions that fit in a 64-bit integer and satisfy Min <= Max.
std::optional<std::pair<llvm::APSInt, llvm::APSInt>>
getReturnRangeBounds(const ReturnRangeAttr *A, const ASTContext &Ctx);

/// Returns the declared inclusive return range [Min, Max] of \p D (a function,
/// function pointer, or function reference), if any.
std::optional<std::pair<llvm::APSInt, llvm::APSInt>>
getDeclReturnRange(const Decl *D, const ASTContext &Ctx);

/// Returns the declared inclusive return range [Min, Max] for the callee of
/// \p CE, if any and applicable to the call's return type.
std::optional<std::pair<llvm::APSInt, llvm::APSInt>>
getCallReturnRange(const CallExpr *CE, const ASTContext &Ctx);

/// Handler for diagnostics produced by return_range body verification.
class ReturnRangeHandler {
public:
  virtual ~ReturnRangeHandler() = default;

  /// Called when a return statement definitely returns a value outside the
  /// declared inclusive range [DeclMin, DeclMax]. If \p SingleVal is set, the
  /// returned expression evaluates to that exact value.
  virtual void handleReturnOutsideRange(SourceLocation Loc,
                                        const llvm::APSInt &DeclMin,
                                        const llvm::APSInt &DeclMax,
                                        std::optional<llvm::APSInt> SingleVal,
                                        SourceLocation AttrLoc) = 0;

  /// Called when it cannot be verified that a return statement's value fits
  /// within the declared inclusive range [DeclMin, DeclMax].
  virtual void handleReturnUnverified(SourceLocation Loc,
                                      const llvm::APSInt &DeclMin,
                                      const llvm::APSInt &DeclMax,
                                      SourceLocation AttrLoc) = 0;
};

/// Verify that all reachable return statements in the function described by
/// \p AC satisfy its return_range attribute.
void runReturnRangeAnalysis(AnalysisDeclContext &AC,
                            ReturnRangeHandler &Handler,
                            threadSafety::ThreadSafetyCache **Cache);

} // namespace returnRange
} // namespace clang

#endif // LLVM_CLANG_ANALYSIS_ANALYSES_RETURNRANGE_H
