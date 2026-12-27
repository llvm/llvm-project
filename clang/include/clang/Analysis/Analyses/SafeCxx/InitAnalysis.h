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
#include "llvm/ADT/SmallVector.h"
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
  /// What needs the place initialized.
  enum Site : uint8_t {
    /// A read, borrow, move or drop of the place.
    Use,
    /// In a constructor, a use of 'this' itself (a member function call,
    /// passing or capturing 'this', a borrow of '*this'): every member must
    /// be initialized. Members lists those that aren't.
    ThisBeforeInit,
    /// The end of a constructor, which must have initialized every member.
    /// Members holds the one that isn't.
    ConstructorEnd,
  };
  Site S = Use;
  SourceLocation Loc;
  /// The variable or parameter the place belongs to; for a place in the
  /// object under construction, the member or base class it is in.
  const NamedDecl *Decl = nullptr;
  struct Member {
    /// A FieldDecl, or the CXXRecordDecl of a base class.
    const NamedDecl *D;
    Kind K;
  };
  llvm::SmallVector<Member, 2> Members;
  /// The place as written: the variable's name followed by member names.
  std::string Name;
  QualType Type;
  /// A 'rel' or 'drp' of the place, or of a part of it or an object that
  /// contains it, from which the use can be reached without the place being
  /// initialized again.
  struct Move {
    SourceLocation Loc;
    bool Dropped = false;
    /// The place moved, as written: the place used, a part of it, or an
    /// object that contains it.
    std::string Name;
  };
  llvm::SmallVector<Move, 2> Moves;
  /// Every path that reaches the use without a value goes through one of
  /// Moves (none starts from a declaration without an initializer).
  bool OnlyMoved = false;
};

/// Reports the uses of each owned place of a variable or parameter that isn't
/// definitely initialized at that use: the first one for each declaration,
/// 'rel' or 'drp' that left the place without a value.
void checkInitialization(const Body &B,
                         llvm::function_ref<void(const UninitializedUse &)>
                             Report);

} // namespace mir
} // namespace safecxx
} // namespace clang

#endif // LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_INITANALYSIS_H
