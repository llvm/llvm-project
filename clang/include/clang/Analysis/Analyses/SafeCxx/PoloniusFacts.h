//===- PoloniusFacts.h - Safe C++ borrow facts for Polonius -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Writes the input facts of Polonius, Rust's rule-based borrow checker, for
// one function, so that an independent solver can check the same function:
// the control flow graph, the loans and where they are issued, ended and
// conflicted with, the outlives-constraints, liveness and initialization,
// and the universal regions with their declared relations. Next to them it
// writes the verdict this checker reached, for comparison.
//
// What the facts share with this checker: the MIR, the constraints each
// statement generates, which accesses conflict with which loans, and the
// two-phase reservations. What Polonius computes on its own from them: the
// liveness of each local and region, which locals may hold a value, which
// loans each region holds at each point, and so which conflicts are errors
// and which universal regions must outlive which.
//
// Points: each statement or terminator P of the MIR is two Polonius points,
// Start(P) = 2P and Mid(P) = 2P + 1, as in rustc. Loans are issued, ended
// and constrained at Mid, and conflicted with at Start. Each universal region
// has a placeholder loan, numbered after the real ones.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_POLONIUSFACTS_H
#define LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_POLONIUSFACTS_H

#include "clang/Analysis/Analyses/SafeCxx/RegionInference.h"
#include "llvm/ADT/StringRef.h"
#include <string>
#include <utility>
#include <vector>

namespace clang {
namespace safecxx {
namespace mir {

/// What this checker reported for a function.
struct ForkVerdict {
  /// The points where an access conflicted with a loan in scope.
  std::vector<PointId> LoanErrors;
  /// The pairs of universal regions (indexes into getUniversalRegions())
  /// where the first must outlive the second and the signature doesn't say
  /// so.
  std::vector<std::pair<unsigned, unsigned>> SubsetErrors;
};

/// Writes the facts for the function \p RI was computed for, and \p Verdict,
/// into a new directory under \p Root. Returns an error message, or an empty
/// string.
std::string writePoloniusFacts(const ASTContext &Ctx,
                               const RegionInference &RI,
                               const ForkVerdict &Verdict,
                               llvm::StringRef Root);

} // namespace mir
} // namespace safecxx
} // namespace clang

#endif // LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_POLONIUSFACTS_H
