//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Runs analyses of ClangIR (CIR) as part of clang-tidy. Tools that link the
// optional clangTidyCIR library can pass a factory to runClangTidy that calls
// createCIRConsumer with their list of checks. CIR and the AST that the other
// checks match on come from the same parse.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_CLANGTIDYCIR_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_CLANGTIDYCIR_H

#include "llvm/ADT/ArrayRef.h"
#include <functional>
#include <memory>
#include <string>

namespace cir {
class CIRGenerator;
} // namespace cir

namespace clang {
class ASTConsumer;
class ASTContext;
class CompilerInstance;
class LangOptions;

namespace tidy {
class ClangTidyContext;

/// An analysis of the CIR of a translation unit, enabled like a check by
/// matching `Name` against the Checks option of the file.
struct CIRCheck {
  std::string Name;

  /// Analyze the verified module of `Generator`. All the enabled checks share
  /// the module and see it unchanged, so they must not modify it or its
  /// context. The generator maps operations back to the AST: see
  /// CIRGenerator::getSourceExpr and CIRGenerator::getSourceDecl.
  /// Report diagnostics with ClangTidyContext::diag, so that they are
  /// filtered and exported like those of other checks; diagnostics emitted
  /// through MLIR are not.
  std::function<void(const cir::CIRGenerator &Generator, ASTContext &AST,
                     ClangTidyContext &Context)>
      Run;

  /// Whether the check analyzes translation units in the language `Lang`, as
  /// ClangTidyCheck::isLanguageVersionSupported. If not set, it analyzes all
  /// of them.
  std::function<bool(const LangOptions &Lang)> IsLanguageVersionSupported =
      nullptr;
};

/// Return a consumer that generates and verifies the CIR of the current
/// translation unit and runs the checks enabled for it, or null if none of
/// `Checks` is enabled for the file and its language. Meant to be called from
/// the ExtraASTConsumerFactory passed to runClangTidy.
///
/// When CIR generation or verification fails, including for the targets with
/// a C++ ABI that CIRGen does not support yet, like the Microsoft one, the
/// consumer reports a single remark under the name of the first enabled check
/// and runs none of them.
std::unique_ptr<ASTConsumer> createCIRConsumer(CompilerInstance &Compiler,
                                               ClangTidyContext &Context,
                                               llvm::ArrayRef<CIRCheck> Checks);

} // namespace tidy
} // namespace clang

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_TIDY_CLANGTIDYCIR_H
