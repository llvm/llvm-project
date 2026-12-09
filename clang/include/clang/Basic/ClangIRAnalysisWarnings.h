//===--- ClangIRAnalysisWarnings.h ------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The analysis-based warnings ClangIR can issue instead of Clang's CFG
// (-fclangir-analysis-warnings=).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_BASIC_CLANGIRANALYSISWARNINGS_H
#define LLVM_CLANG_BASIC_CLANGIRANALYSISWARNINGS_H

#include "llvm/ADT/Bitset.h"

namespace clang {

/// The analysis-based warnings ClangIR can issue, one per value of
/// -fclangir-analysis-warnings= in Options/ClangIRAnalysisWarnings.td.
enum class ClangIRAnalysisWarning { ReturnType, NumWarnings };

/// A set of analysis-based warnings issued by ClangIR.
class ClangIRAnalysisWarningSet {
  llvm::Bitset<static_cast<unsigned>(ClangIRAnalysisWarning::NumWarnings)>
      Warnings;

public:
  void insert(ClangIRAnalysisWarning W) {
    Warnings.set(static_cast<unsigned>(W));
  }
  bool contains(ClangIRAnalysisWarning W) const {
    return Warnings.test(static_cast<unsigned>(W));
  }
  bool operator==(const ClangIRAnalysisWarningSet &RHS) const {
    return Warnings == RHS.Warnings;
  }
  bool operator!=(const ClangIRAnalysisWarningSet &RHS) const {
    return !(*this == RHS);
  }
};

} // namespace clang

#endif // LLVM_CLANG_BASIC_CLANGIRANALYSISWARNINGS_H
