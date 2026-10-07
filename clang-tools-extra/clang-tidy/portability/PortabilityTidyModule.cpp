//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../ClangTidy.h"
#include "../ClangTidyModule.h"
#include "AvoidPragmaCommentCheck.h"
#include "AvoidPragmaOnceCheck.h"
#include "FunctionPointerEqualityCheck.h"
#include "NoAssemblerCheck.h"
#include "RestrictSystemIncludesCheck.h"
#include "SIMDIntrinsicsCheck.h"
#include "StdAllocatorConstCheck.h"
#include "TemplateVirtualMemberFunctionCheck.h"

namespace clang::tidy {
namespace portability {
namespace {

class PortabilityModule : public ClangTidyModule {
public:
  void addCheckFactories(ClangTidyCheckFactories &CheckFactories) override {
    CheckFactories.registerCheck<AvoidPragmaCommentCheck>(
        "portability-avoid-pragma-comment");
    CheckFactories.registerCheck<AvoidPragmaOnceCheck>(
        "portability-avoid-pragma-once");
    CheckFactories.registerCheck<FunctionPointerEqualityCheck>(
        "portability-function-pointer-equality");
    CheckFactories.registerCheck<NoAssemblerCheck>("portability-no-assembler");
    CheckFactories.registerCheck<RestrictSystemIncludesCheck>(
        "portability-restrict-system-includes");
    CheckFactories.registerCheck<SIMDIntrinsicsCheck>(
        "portability-simd-intrinsics");
    CheckFactories.registerCheck<StdAllocatorConstCheck>(
        "portability-std-allocator-const");
    CheckFactories.registerCheck<TemplateVirtualMemberFunctionCheck>(
        "portability-template-virtual-member-function");
  }
};

} // namespace

// Register the PortabilityModule using this statically initialized variable.
static ClangTidyModuleRegistry::Add<PortabilityModule>
    X("portability-module", "Adds portability-related checks.");

} // namespace portability

// This anchor is used to force the linker to link in the generated object file
// and thus register the PortabilityModule.
// NOLINTNEXTLINE(misc-use-internal-linkage)
volatile int PortabilityModuleAnchorSource = 0;

} // namespace clang::tidy
