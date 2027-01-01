//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CIRTidyModule.h"
#include "../ClangTidyCheck.h"
#include "../ClangTidyModule.h"
#include "UseAfterMoveCheck.h"
#include "clang/AST/ASTConsumer.h"
#include "clang/Basic/LangOptions.h"

namespace clang::tidy::cir_check {

/// The checks of the module. They analyze ClangIR, and the consumer that
/// createCIRConsumer returns runs the enabled ones.
static llvm::ArrayRef<CIRCheck> getChecks() {
  static const CIRCheck Checks[] = {
      {"cir-use-after-move", checkUseAfterMove,
       [](const LangOptions &Lang) { return Lang.CPlusPlus; }},
  };
  return Checks;
}

namespace {

class CIRModule : public ClangTidyModule {
public:
  void addCheckFactories(ClangTidyCheckFactories &CheckFactories) override {
    // A plain ClangTidyCheck stands for each check, so that clang-tidy lists,
    // enables and verifies it like the others. It registers no matchers, and
    // MatchFinder doesn't traverse the AST without any.
    for (const CIRCheck &Check : getChecks())
      CheckFactories.registerCheck<ClangTidyCheck>(Check.Name);
  }
};

} // namespace

void registerCIRModule() {
  // Unlike the other modules, this one is only registered when asked for. The
  // registry links the next entry through this one, so it can't be const.
  // NOLINTNEXTLINE(misc-const-correctness)
  static ClangTidyModuleRegistry::Add<CIRModule> X(
      "cir-module", "Adds experimental checks that analyze ClangIR.");
}

std::unique_ptr<ASTConsumer>
createCIRModuleConsumer(CompilerInstance &Compiler, ClangTidyContext &Context) {
  return createCIRConsumer(Compiler, Context, getChecks());
}

} // namespace clang::tidy::cir_check
