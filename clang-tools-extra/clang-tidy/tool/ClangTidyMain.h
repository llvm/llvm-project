//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
///  \file This file declares the main function for the clang-tidy tool.
///
///  This tool uses the Clang Tooling infrastructure, see
///    https://clang.llvm.org/docs/HowToSetupToolingForLLVM.html
///  for details on setting it up with LLVM source tree.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_TOOL_CLANGTIDYMAIN_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_TOOL_CLANGTIDYMAIN_H

namespace clang::tidy {

/// Entry point for the clang-tidy executable. Sets up llvm::InitLLVM.
int clangTidyMain(int argc, const char **argv);

/// Same as clangTidyMain, but assumes the caller has already constructed an
/// llvm::InitLLVM that outlives this call. Use this to inject or rewrite
/// arguments: on Windows, InitLLVM re-reads the process command line and
/// would discard them.
int clangTidyMainWithoutInitLLVM(int argc, const char **argv);

} // namespace clang::tidy

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_TOOL_CLANGTIDYMAIN_H
