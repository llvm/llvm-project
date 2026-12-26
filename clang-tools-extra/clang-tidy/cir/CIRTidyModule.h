//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_CIR_CIRTIDYMODULE_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_CIR_CIRTIDYMODULE_H

#include "../ClangTidyCIR.h"

namespace clang::tidy::cir_check {

/// Adds the module of the experimental checks that analyze ClangIR to the
/// registry, so that clang-tidy lists, enables and verifies them like other
/// checks. clang-tidy calls it when --experimental-cir-checks is given.
void registerCIRModule();

/// Returns a consumer that runs the checks of the module that are enabled for
/// the current translation unit, as createCIRConsumer does. clang-tidy passes
/// it to runClangTidy when --experimental-cir-checks is given.
std::unique_ptr<ASTConsumer> createCIRModuleConsumer(CompilerInstance &Compiler,
                                                     ClangTidyContext &Context);

} // namespace clang::tidy::cir_check

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_CIR_CIRTIDYMODULE_H
