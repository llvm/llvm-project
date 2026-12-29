//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../ClangTidy.h"
#include "../ClangTidyModule.h"
#include "MarkSafeCheck.h"
#include "PanickingCallCheck.h"
#include "ParamToBorrowCheck.h"

namespace clang::tidy {
namespace safecxx {
namespace {

/// Checks that move C++ toward Safe C++ (P3390): each suggests the Safe C++
/// form of a construct, in code where '#feature on safety' is in effect.
class SafeCxxModule : public ClangTidyModule {
public:
  void addCheckFactories(ClangTidyCheckFactories &CheckFactories) override {
    CheckFactories.registerCheck<MarkSafeCheck>("safecxx-mark-safe");
    CheckFactories.registerCheck<PanickingCallCheck>("safecxx-panicking-call");
    CheckFactories.registerCheck<ParamToBorrowCheck>("safecxx-param-to-borrow");
  }
};

} // namespace

// Register the SafeCxxModule using this statically initialized variable.
static ClangTidyModuleRegistry::Add<SafeCxxModule>
    X("safecxx-module", "Adds checks for migrating C++ to Safe C++.");

} // namespace safecxx

// This anchor is used to force the linker to link in the generated object file
// and thus register the SafeCxxModule.
// NOLINTNEXTLINE(misc-use-internal-linkage)
volatile int SafeCxxModuleAnchorSource = 0;

} // namespace clang::tidy
