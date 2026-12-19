//===- PassManager.cpp - Runs a pipeline of Sandbox IR passes -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/SandboxIR/PassManager.h"
#include "SandboxIROptions.h"
#include "llvm/SandboxIR/Function.h"
#include "llvm/SandboxIR/Region.h"

namespace llvm::sandboxir {

bool FunctionPassManager::runOnFunction(Function &F, const Analyses &A) {
  Opts = &getSandboxIROptions(F.getContext());
  bool Change = false;
  for (auto &Pass : Passes) {
#if !defined(NDEBUG) && defined(EXPENSIVE_CHECKS)
    auto HashBefore = F.hash();
#endif
    // TODO: Print parent pass name.
    if (Opts->sb_print_before_all) {
      dbgs() << "; *** IR Dump Before " << Pass->getName() << " on "
             << F.getName() << " ***\n";
      dbgs() << F << "\n";
    }
    bool PassChange = Pass->runOnFunction(F, A);
    if (Opts->sb_print_after_all) {
      dbgs() << "; *** IR Dump After " << Pass->getName() << " on "
             << F.getName() << " ***\n";
      dbgs() << F << "\n";
    }
#if !defined(NDEBUG) && defined(EXPENSIVE_CHECKS)
    auto HashAfter = F.hash();
    assert((PassChange || HashAfter == HashBefore) &&
           "The pass returned false (i.e., no change) but the IR changed!");
#endif
    Change |= PassChange;
    // TODO: run the verifier.
  }
  return Change;
}

bool RegionPassManager::runOnRegion(Region &R, const Analyses &A) {
  Opts = &getSandboxIROptions(R.getContext());
  bool Change = false;
  for (auto &Pass : Passes) {
#if !defined(NDEBUG) && defined(EXPENSIVE_CHECKS)
    auto &F = R.getParentFunction();
    auto HashBefore = F.hash();
#endif
    // TODO: Print parent pass name
    if (Opts->sb_print_before_all) {
      auto &F = R.getParentFunction();
      dbgs() << "; *** IR Dump Before " << Pass->getName() << " on Region "
             << R.getName() << " of " << F.getName() << " ***\n";
      dbgs() << F << "\n";
    }
    bool PassChange = Pass->runOnRegion(R, A);
    if (Opts->sb_print_after_all) {
      auto &F = R.getParentFunction();
      dbgs() << "; *** IR Dump After " << Pass->getName() << " on Region "
             << R.getName() << " of " << F.getName() << " ***\n";
      dbgs() << F << "\n";
    }
#if !defined(NDEBUG) && defined(EXPENSIVE_CHECKS)
    auto HashAfter = F.hash();
    assert((PassChange || HashAfter == HashBefore) &&
           "The pass returned false (i.e., no change) but the IR changed!");
#endif
    Change |= PassChange;
    // TODO: run the verifier.
  }
  return Change;
}

} // namespace llvm::sandboxir
