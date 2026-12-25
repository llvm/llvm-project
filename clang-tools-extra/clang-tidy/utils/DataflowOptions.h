//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_UTILS_DATAFLOWOPTIONS_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_UTILS_DATAFLOWOPTIONS_H

#include "../ClangTidyCheck.h"
#include "clang/Analysis/FlowSensitive/DataflowAnalysisContext.h"
#include "clang/Basic/LLVM.h"
#include <utility>

namespace clang::tidy {

/// Maps the ``BoolSolverModel`` checker option string of dataflow-based checks
/// to ``BoolModelKind``.
template <> struct OptionEnumMapping<dataflow::BoolModelKind> {
  static ArrayRef<std::pair<dataflow::BoolModelKind, StringRef>>
  getEnumMapping() {
    static constexpr std::pair<dataflow::BoolModelKind, StringRef> Mapping[] = {
        {dataflow::BoolModelKind::SAT, "SAT"},
        {dataflow::BoolModelKind::Simple, "Simple"}};
    return {Mapping};
  }
};

} // namespace clang::tidy

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_UTILS_DATAFLOWOPTIONS_H
