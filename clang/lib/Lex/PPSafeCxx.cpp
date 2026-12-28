//===--- PPSafeCxx.cpp - The Safe C++ #feature directive ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the #feature directive, which turns Safe C++ on and off
// for the rest of a file, and the record of where it is on.
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/SourceManager.h"
#include "clang/Lex/LexDiagnostic.h"
#include "clang/Lex/PPCallbacks.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Lex/Token.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"

using namespace clang;

/// Handle a Safe C++ `#feature on|off name...` directive. The new state
/// applies from this directive to the end of the file that contains it, or
/// to the next #feature directive in that file.
void Preprocessor::HandleFeatureDirective(Token &Tok) {
  Token OnOffTok;
  LexUnexpandedToken(OnOffTok);
  const IdentifierInfo *OnOff = OnOffTok.getIdentifierInfo();
  bool Enable;
  if (OnOff && OnOff->isStr("on")) {
    Enable = true;
  } else if (OnOff && OnOff->isStr("off")) {
    Enable = false;
  } else {
    Diag(OnOffTok, diag::err_pp_feature_expected_on_off);
    if (OnOffTok.isNot(tok::eod))
      DiscardUntilEndOfDirective();
    return;
  }

  Token NameTok;
  LexUnexpandedToken(NameTok);
  if (NameTok.is(tok::eod)) {
    Diag(NameTok, diag::err_pp_feature_expected_name);
    return;
  }

  unsigned Mask = 0;
  for (; NameTok.isNot(tok::eod); LexUnexpandedToken(NameTok)) {
    const IdentifierInfo *Name = NameTok.getIdentifierInfo();
    if (!Name) {
      Diag(NameTok, diag::err_pp_feature_expected_name);
      DiscardUntilEndOfDirective();
      break;
    }
    if (Name->isStr("safety"))
      Mask |= static_cast<unsigned>(SafeCxxFeature::Safety);
    else
      Diag(NameTok, diag::err_pp_unknown_feature) << Name;
  }
  if (!Mask)
    return;

  if (Enable && (Mask & static_cast<unsigned>(SafeCxxFeature::Safety)) &&
      !LangOpts.CPlusPlus20) {
    Diag(Tok, diag::err_pp_feature_safety_requires_cxx20);
    return;
  }

  // Where safety is on, '^' forms a borrow, so blocks can't be written.
  if (Enable && (Mask & static_cast<unsigned>(SafeCxxFeature::Safety)) &&
      LangOpts.Blocks && LangOpts.CPlusPlus)
    Diag(Tok, diag::warn_pp_feature_safety_blocks);

  auto [FID, Offset] = SourceMgr.getDecomposedExpansionLoc(Tok.getLocation());
  if (!SafeCxxIdentChoice)
    SafeCxxIdentChoice = getIdentifierInfo("choice");
  unsigned Current = getSafeCxxFeaturesAt(FID, Offset);
  SafeCxxFeatureTransitions[FID].push_back(
      {Offset, Enable ? (Current | Mask) : (Current & ~Mask)});
  if (Callbacks)
    Callbacks->SafeCxxFeatureDirective(Tok.getLocation());
}

unsigned Preprocessor::getSafeCxxFeaturesAt(FileID FID, unsigned Offset) const {
  auto It = SafeCxxFeatureTransitions.find(FID);
  if (It != SafeCxxFeatureTransitions.end()) {
    const auto &Transitions = It->second;
    auto After = llvm::upper_bound(
        Transitions, Offset,
        [](unsigned Off, const std::pair<unsigned, unsigned> &Entry) {
          return Off < Entry.first;
        });
    if (After != Transitions.begin())
      return std::prev(After)->second;
  }
  // The start of the main file may have been read from a precompiled preamble,
  // where it is a file of its own.
  FileID Preamble = SourceMgr.getPreambleFileID();
  if (Preamble.isValid() && FID == SourceMgr.getMainFileID())
    return getSafeCxxFeaturesAt(Preamble, Offset);
  return 0;
}

bool Preprocessor::isSafeCxxFeatureEnabled(SafeCxxFeature Feature,
                                           SourceLocation Loc) const {
  if (SafeCxxFeatureTransitions.empty() || Loc.isInvalid())
    return false;
  auto [FID, Offset] = SourceMgr.getDecomposedExpansionLoc(Loc);
  return (getSafeCxxFeaturesAt(FID, Offset) & static_cast<unsigned>(Feature)) !=
         0;
}

SmallVector<std::pair<SourceLocation, unsigned>, 8>
Preprocessor::serializeSafeCxxFeatureTransitions() const {
  SmallVector<std::pair<SourceLocation, unsigned>, 8> Result;
  for (const auto &[FID, Transitions] : SafeCxxFeatureTransitions) {
    // The directives of a loaded AST file are written by that file.
    if (SourceMgr.isLoadedFileID(FID))
      continue;
    SourceLocation Start = SourceMgr.getLocForStartOfFile(FID);
    for (const auto &[Offset, Mask] : Transitions)
      Result.push_back({Start.getLocWithOffset(Offset), Mask});
  }
  return Result;
}

void Preprocessor::addDeserializedSafeCxxFeatureTransitions(
    ArrayRef<std::pair<SourceLocation, unsigned>> Transitions) {
  for (const auto &[Loc, Mask] : Transitions) {
    auto [FID, Offset] = SourceMgr.getDecomposedExpansionLoc(Loc);
    auto &FileTransitions = SafeCxxFeatureTransitions[FID];
    auto Pos = llvm::upper_bound(
        FileTransitions, Offset,
        [](unsigned Off, const std::pair<unsigned, unsigned> &Entry) {
          return Off < Entry.first;
        });
    FileTransitions.insert(Pos, {Offset, Mask});
  }
  if (!Transitions.empty() && !SafeCxxIdentChoice)
    SafeCxxIdentChoice = getIdentifierInfo("choice");
}
