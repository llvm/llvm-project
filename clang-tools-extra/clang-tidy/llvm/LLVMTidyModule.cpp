//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../ClangTidy.h"
#include "../ClangTidyModule.h"
#include "../readability/ElseAfterReturnCheck.h"
#include "../readability/NamespaceCommentCheck.h"
#include "../readability/QualifiedAutoCheck.h"
#include "FormatvStringCheck.h"
#include "HeaderGuardCheck.h"
#include "IncludeOrderCheck.h"
#include "InvalidRegexPatternCheck.h"
#include "UseDebugLocOverDILocationChecks.h"
#include "PreferIsaOrDynCastInConditionalsCheck.h"
#include "PreferRegisterOverUnsignedCheck.h"
#include "PreferStaticOverAnonymousNamespaceCheck.h"
#include "RedundantCastingCheck.h"
#include "TwineLocalCheck.h"
#include "TypeSwitchCaseTypesCheck.h"
#include "UseNewMLIROpBuilderCheck.h"
#include "UseRangesCheck.h"
#include "UseVectorUtilsCheck.h"

namespace clang::tidy {
namespace llvm_check {
namespace {

class LLVMModule : public ClangTidyModule {
public:
  void addCheckFactories(ClangTidyCheckFactories &CheckFactories) override {
    CheckFactories.registerCheck<readability::ElseAfterReturnCheck>(
        "llvm-else-after-return");
    CheckFactories.registerCheck<FormatvStringCheck>("llvm-formatv-string");
    CheckFactories.registerCheck<LLVMHeaderGuardCheck>("llvm-header-guard");
    CheckFactories.registerCheck<IncludeOrderCheck>("llvm-include-order");
    CheckFactories.registerCheck<readability::NamespaceCommentCheck>(
        "llvm-namespace-comment");
    CheckFactories.registerCheck<PreferIsaOrDynCastInConditionalsCheck>(
        "llvm-prefer-isa-or-dyn-cast-in-conditionals");
    CheckFactories.registerCheck<PreferRegisterOverUnsignedCheck>(
        "llvm-prefer-register-over-unsigned");
    CheckFactories.registerCheck<PreferStaticOverAnonymousNamespaceCheck>(
        "llvm-prefer-static-over-anonymous-namespace");
    CheckFactories.registerCheck<readability::QualifiedAutoCheck>(
        "llvm-qualified-auto");
    CheckFactories.registerCheck<RedundantCastingCheck>(
        "llvm-redundant-casting");
    CheckFactories.registerCheck<InvalidRegexPatternCheck>(
        "llvm-invalid-regex-pattern");
    CheckFactories.registerCheck<TwineLocalCheck>("llvm-twine-local");
    CheckFactories.registerCheck<TypeSwitchCaseTypesCheck>(
        "llvm-type-switch-case-types");
    CheckFactories.registerCheck<UseNewMlirOpBuilderCheck>(
        "llvm-use-new-mlir-op-builder");
    CheckFactories.registerCheck<UseRangesCheck>("llvm-use-ranges");
    CheckFactories.registerCheck<UseVectorUtilsCheck>("llvm-use-vector-utils");
    // DebugLocFix Checks
    CheckFactories.registerCheck<UseDebugLocStaticMethodsCheck>("llvm-debug-loc-static-methods");
    CheckFactories.registerCheck<UseDebugLocVariablesCheck>("llvm-debug-loc-variables");
    CheckFactories.registerCheck<UseDebugLocDirectMethodsCheck>("llvm-debug-loc-direct-methods");
    CheckFactories.registerCheck<AvoidDILocationAutoVarsCheck>("llvm-debug-loc-auto-vars");
  }

  ClangTidyOptions getModuleOptions() override {
    ClangTidyOptions Options;
    Options.CheckOptions["llvm-qualified-auto.AddConstToQualified"] = "false";
    Options.CheckOptions["llvm-else-after-return.WarnOnUnfixable"] = "false";
    Options.CheckOptions["llvm-else-after-return.WarnOnConditionVariables"] =
        "false";
    return Options;
  }
};

} // namespace

// Register the LLVMTidyModule using this statically initialized variable.
static ClangTidyModuleRegistry::Add<LLVMModule> X("llvm-module",
                                                  "Adds LLVM lint checks.");

} // namespace llvm_check

// This anchor is used to force the linker to link in the generated object file
// and thus register the LLVMModule.
volatile int LLVMModuleAnchorSource = 0; // NOLINT(misc-use-internal-linkage)

} // namespace clang::tidy
