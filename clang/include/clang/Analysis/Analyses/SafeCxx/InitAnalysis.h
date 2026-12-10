//===- InitAnalysis.h - Safe C++ initialization analysis --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Initialization analysis over the MIR (the draft's "Relocation object
// model" and "Scope and liveness"): a forward dataflow analysis that finds,
// for every owned place (a local and its fields and bases, not anything
// reached through a dereference), whether it may be initialized and whether
// it may be uninitialized at each point. A use of a place that isn't
// definitely initialized is an error.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_INITANALYSIS_H
#define LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_INITANALYSIS_H

#include "clang/Analysis/Analyses/SafeCxx/MIR.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <string>

namespace clang {
namespace safecxx {
namespace mir {

struct UninitializedUse {
  enum Kind : uint8_t {
    /// Uninitialized on every path.
    Uninitialized,
    /// Initialized on some paths only.
    PotentiallyUninitialized,
    /// Some subobjects are initialized and others aren't.
    PartiallyInitialized,
  };
  Kind K;
  SourceLocation Loc;
  /// The variable or parameter the place belongs to.
  const ValueDecl *Decl = nullptr;
  /// The place as written: the variable's name followed by member names.
  std::string Name;
  QualType Type;
};

/// Reports the first use of each owned place of a variable or parameter
/// that isn't definitely initialized at that use.
void checkInitialization(const Body &B,
                         llvm::function_ref<void(const UninitializedUse &)>
                             Report);

} // namespace mir
} // namespace safecxx
} // namespace clang

#endif // LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_INITANALYSIS_H
