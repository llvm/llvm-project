//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_CIR_USEAFTERMOVECHECK_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_CIR_USEAFTERMOVECHECK_H

#include "../ClangTidyCIR.h"

namespace clang::tidy::cir_check {

/// Diagnoses the copies of local objects that were moved from earlier in the
/// function, found by cir::analyzeUseAfterMove.
///
/// For the user-facing documentation see:
/// https://clang.llvm.org/extra/clang-tidy/checks/cir/use-after-move.html
void checkUseAfterMove(const cir::CIRGenerator &Generator, ASTContext &AST,
                       ClangTidyContext &Context);

} // namespace clang::tidy::cir_check

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_CIR_USEAFTERMOVECHECK_H
