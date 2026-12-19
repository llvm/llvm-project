//===- BorrowCheck.h - Safe C++ borrow conflict checks ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests every access at every point of a function against the loans in
// scope there (see RegionInference): a new mutable borrow, a write, a move,
// a drop or the end of storage conflicts with any loan of an overlapping
// place; a read or a shared borrow conflicts with mutable loans.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_BORROWCHECK_H
#define LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_BORROWCHECK_H

#include "clang/Analysis/Analyses/SafeCxx/RegionInference.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <optional>
#include <string>

namespace clang {
namespace safecxx {
namespace mir {

struct BorrowConflict {
  /// What the conflicting access does. The order matches the %select of
  /// err_safecxx_borrow_conflict.
  enum AccessKind : uint8_t {
    Read,
    Write,
    Move,
    SharedBorrow,
    MutableBorrow,
    MutableAddress,
    Drop,
    /// The end of the storage of a local (it goes out of scope).
    StorageDead,
  };
  AccessKind Access;
  Place AccessPlace;
  SourceLocation Loc;
  /// The loan in scope that the access conflicts with. Unused when
  /// ThroughSharedBorrow is set.
  LoanId Loan;
  /// A later use that keeps the loan in scope past the access, if found:
  /// the first use, on some path from the access, of a local whose value
  /// holds the borrow.
  SourceLocation UseLoc;
  std::optional<LocalId> UseLocal;
  /// The access conflicts with no loan: it changes a place that is reached
  /// through a shared borrow.
  bool ThroughSharedBorrow = false;
  /// The point where the conflict was found: the access's statement or
  /// terminator, or the activation of a two-phase borrow.
  PointId Point = 0;
  /// A conflict was already reported at Loc. The conflict is still passed
  /// on, so that a caller can see every point where one is found, but it is
  /// not worth another diagnostic.
  bool Repeat = false;
};

/// Reports each access that conflicts with a loan in scope: the first loan
/// it conflicts with. Later conflicts at a source location already reported
/// come with Repeat set.
void checkBorrows(const RegionInference &RI,
                  llvm::function_ref<void(const BorrowConflict &)> Report);

/// Whether the checker leaves loan \p L out: it borrows a place behind a
/// shared borrow, which nothing can change through it.
bool isLoanIgnored(const RegionInference &RI, LoanId L);

/// Calls \p F for each access at each reachable point and each loan the
/// checker does not leave out that the access would conflict with if the
/// loan were in scope there, whether it is or not. These are the
/// loan_invalidated_at facts of Polonius.
void forEachInvalidation(const RegionInference &RI,
                         llvm::function_ref<void(PointId, LoanId)> F);

/// Spells \p P in source terms (x, x.f, *p, p->f), or returns an empty
/// string if it is rooted in a temporary.
std::string describePlace(const Body &B, const Place &P);

} // namespace mir
} // namespace safecxx
} // namespace clang

#endif // LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_BORROWCHECK_H
