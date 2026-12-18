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
};

/// Reports each access that conflicts with a loan in scope, once per loan.
void checkBorrows(const RegionInference &RI,
                  llvm::function_ref<void(const BorrowConflict &)> Report);

/// Spells \p P in source terms (x, x.f, *p, p->f), or returns an empty
/// string if it is rooted in a temporary.
std::string describePlace(const Body &B, const Place &P);

} // namespace mir
} // namespace safecxx
} // namespace clang

#endif // LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_BORROWCHECK_H
